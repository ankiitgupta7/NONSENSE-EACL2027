from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from .config import Config

TQDM_KW = {"mininterval": 10.0}


def last_token_pool(
    last_hidden: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    lengths = attention_mask.sum(dim=1) - 1
    batch = torch.arange(last_hidden.shape[0], device=last_hidden.device)
    return last_hidden[batch, lengths]


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)


class DenseEncoder:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = cfg.device
        dtype = None
        if cfg.torch_dtype == "float16":
            dtype = torch.float16
        elif cfg.torch_dtype == "bfloat16":
            dtype = torch.bfloat16
        kwargs: dict[str, Any] = {
            "cache_dir": str(
                Path(cfg.cache_dir).expanduser().resolve() / "huggingface"
            ),
            "local_files_only": cfg.local_files_only,
            "trust_remote_code": cfg.trust_remote_code,
        }
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model,
            cache_dir=str(Path(cfg.cache_dir).expanduser().resolve() / "huggingface"),
            local_files_only=cfg.local_files_only,
            trust_remote_code=cfg.trust_remote_code,
        )
        self.tokenizer.padding_side = "right"
        self.model = (
            AutoModel.from_pretrained(cfg.model, **kwargs).eval().to(self.device)
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = (
                self.tokenizer.eos_token or self.tokenizer.sep_token
            )

    def format_texts(self, texts: list[str], kind: str) -> list[str]:
        prompt = self.cfg.query_prompt if kind == "query" else self.cfg.passage_prompt
        return [prompt + text for text in texts]

    @torch.no_grad()
    def encode(
        self,
        texts: list[str],
        kind: str,
        batch_size: int,
        desc: str | None = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        formatted = self.format_texts(texts, kind)
        vectors: list[np.ndarray] = []
        iterator = range(0, len(formatted), batch_size)
        if desc:
            iterator = tqdm(
                iterator,
                total=(len(formatted) + batch_size - 1) // batch_size,
                desc=desc,
                leave=False,
                disable=not show_progress,
                **TQDM_KW,
            )
        for start in iterator:
            batch = formatted[start : start + batch_size]
            toks = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.cfg.max_length,
                return_tensors="pt",
            )
            toks = {k: v.to(self.device) for k, v in toks.items()}
            out = self.model(**toks)
            hidden = out.last_hidden_state
            if self.cfg.pooling == "last":
                pooled = last_token_pool(hidden, toks["attention_mask"])
            elif self.cfg.pooling == "cls":
                pooled = hidden[:, 0]
            elif self.cfg.pooling == "mean":
                pooled = mean_pool(hidden, toks["attention_mask"])
            else:
                raise ValueError(f"Unknown pooling {self.cfg.pooling!r}")
            pooled = F.normalize(pooled.float(), p=2, dim=1)
            vectors.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(vectors, axis=0)

    @staticmethod
    def score_candidates(query_embs, candidate_embs, indices=None):
        if indices is not None:
            query_embs = query_embs[indices]
        return np.sum(candidate_embs * query_embs, axis=1)


def make_encoder(cfg):
    if cfg.model_key == "colbertv2":
        from .colbert import ColBERTScorer

        return ColBERTScorer(cfg)
    return DenseEncoder(cfg)
