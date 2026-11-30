"""Paper's ColBERT scorer: projected token vectors and mean query-token MaxSim."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer
from transformers.utils.hub import cached_file

from .config import Config

TQDM_KW = {"mininterval": 10.0}
log = print


class ColBERTScorer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model,
            cache_dir=str(Path(cfg.cache_dir).expanduser().resolve() / "huggingface"),
            local_files_only=cfg.local_files_only,
        )
        self.model = (
            AutoModel.from_pretrained(
                cfg.model,
                cache_dir=str(
                    Path(cfg.cache_dir).expanduser().resolve() / "huggingface"
                ),
                local_files_only=cfg.local_files_only,
            )
            .eval()
            .to(self.device)
        )
        self.proj: torch.nn.Linear | None = self._load_colbert_projection()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = (
                self.tokenizer.eos_token or self.tokenizer.sep_token
            )

    def _load_colbert_projection(self):
        weights = cached_file(
            self.cfg.model,
            "model.safetensors",
            cache_dir=str(
                Path(self.cfg.cache_dir).expanduser().resolve() / "huggingface"
            ),
            revision=getattr(self.model.config, "_commit_hash", None),
            local_files_only=self.cfg.local_files_only,
        )
        with safe_open(weights, framework="pt") as handle:
            if "linear.weight" not in handle.keys():
                raise ValueError(
                    "ColBERT checkpoint is missing its learned linear projection"
                )
            weight = handle.get_tensor("linear.weight").float()
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        layer.weight.data.copy_(weight)
        return layer.eval().to(self.device)

    @torch.no_grad()
    def encode(
        self,
        texts: list[str],
        kind: str,
        batch_size: int | None = None,
        desc: str | None = None,
        show_progress: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = batch_size or self.cfg.encode_batch_size
        embs: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for start in tqdm(
            range(0, len(texts), batch_size),
            desc=desc,
            leave=False,
            disable=not show_progress,
            **TQDM_KW,
        ):
            batch = texts[start : start + batch_size]
            toks = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.cfg.max_length,
                return_tensors="pt",
            )
            toks = {k: v.to(self.device) for k, v in toks.items()}
            out = self.model(**toks)
            hidden = out.last_hidden_state.float()
            if self.proj is not None:
                hidden = self.proj(hidden)
            emb = F.normalize(hidden, p=2, dim=-1)
            mask = toks["attention_mask"].bool()
            embs.append(emb.cpu())
            masks.append(mask.cpu())
        max_len = max(x.shape[1] for x in embs)
        dim = embs[0].shape[-1]
        padded_e, padded_m = [], []
        for emb, mask in zip(embs, masks):
            pad = max_len - emb.shape[1]
            if pad:
                emb = torch.cat(
                    [emb, torch.zeros((emb.shape[0], pad, dim), dtype=emb.dtype)], dim=1
                )
                mask = torch.cat(
                    [mask, torch.zeros((mask.shape[0], pad), dtype=mask.dtype)], dim=1
                )
            padded_e.append(emb)
            padded_m.append(mask)
        return torch.cat(padded_e, dim=0), torch.cat(padded_m, dim=0)

    @staticmethod
    def score_pairs(
        q_emb: torch.Tensor,
        q_mask: torch.Tensor,
        d_emb: torch.Tensor,
        d_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Batched ColBERT MaxSim: sum_q max_d <q_i, d_j>, ignoring padding tokens.
        sims = torch.einsum("bqd,bkd->bqk", q_emb, d_emb)
        sims = sims.masked_fill(~d_mask[:, None, :], -1e4)
        maxsim = sims.max(dim=2).values
        maxsim = maxsim.masked_fill(~q_mask, 0.0)
        denom = q_mask.sum(dim=1).clamp(min=1).float()
        return maxsim.sum(dim=1) / denom

    def score_query_docs(
        self,
        query_emb: torch.Tensor,
        query_mask: torch.Tensor,
        doc_embs: torch.Tensor,
        doc_masks: torch.Tensor,
        batch_size: int,
        desc: str,
        show_progress: bool = False,
    ) -> np.ndarray:
        scores: list[np.ndarray] = []
        q_e = query_emb.to(self.device)
        q_m = query_mask.to(self.device)
        for start in tqdm(
            range(0, doc_embs.shape[0], batch_size),
            desc=desc,
            leave=False,
            disable=not show_progress,
            **TQDM_KW,
        ):
            d_e = doc_embs[start : start + batch_size].to(self.device)
            d_m = doc_masks[start : start + batch_size].to(self.device)
            q_rep = q_e.expand(d_e.shape[0], -1, -1)
            m_rep = q_m.expand(d_e.shape[0], -1)
            scores.append(self.score_pairs(q_rep, m_rep, d_e, d_m).cpu().numpy())
        return np.concatenate(scores)

    def score_candidates(self, query_state, candidate_state, indices=None):
        q, qm = query_state
        d, dm = candidate_state
        if indices is not None:
            q, qm = q[indices], qm[indices]
        return (
            self.score_pairs(
                q.to(self.device),
                qm.to(self.device),
                d.to(self.device),
                dm.to(self.device),
            )
            .cpu()
            .numpy()
        )

    def score_corpus(self, query_state, corpus):
        # Stream document batches instead of retaining all token vectors in RAM.
        q, qm = query_state
        scores = np.empty((len(q), len(corpus)), dtype=np.float32)
        size = self.cfg.corpus_batch_size
        for start in tqdm(range(0, len(corpus), size), desc="ColBERT corpus"):
            batch = corpus[start : start + size]
            d, dm = self.encode(
                [p.text for p in batch], "passage", size, show_progress=False
            )
            for i in range(len(q)):
                scores[i, start : start + len(batch)] = self.score_query_docs(
                    q[i : i + 1], qm[i : i + 1], d, dm, size, "Score corpus"
                )
        return scores
