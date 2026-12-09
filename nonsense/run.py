from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import string
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from filelock import FileLock
from tqdm.auto import tqdm

from . import data
from .config import Config, resolve_model_config
from .data import canonical_dataset_name, safe_name, select_queries
from .models import make_encoder

FULL_VISIBLE_ALPHABET = (
    string.ascii_letters + string.digits + ".,;:-_/\\|#@%&*+=?！!()[]{}" + "µ∆§×"
)
TQDM_KW = {"mininterval": 10.0}


def log(line: str) -> None:
    print(line, flush=True)


def finite_stats(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def query_terms(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) >= 3}


def contains_any_term(text: str, terms: set[str]) -> bool:
    low = text.lower()
    return any(term in low for term in terms)


def alphabet_for_mode(mode: str) -> str:
    if mode == "full":
        return FULL_VISIBLE_ALPHABET
    if mode == "no_letters":
        return "".join(
            ch for ch in FULL_VISIBLE_ALPHABET if ch not in string.ascii_letters
        )
    raise ValueError(f"Unknown alphabet_mode: {mode}")


def make_init_text(
    length: int,
    mode="colon",
    seed=4201,
    freeze_spaces=True,
    alphabet=FULL_VISIBLE_ALPHABET,
) -> str:
    template = (":::: " * ((length // 5) + 2))[:length]
    if mode == "colon":
        return template
    if mode == "aaaa":
        return template.replace(":", "a") if freeze_spaces else "a" * length
    if mode == "random":
        rng = random.Random(seed + 912367)
        return "".join(
            " " if freeze_spaces and ch == " " else rng.choice(alphabet)
            for ch in template
        )
    raise ValueError(f"Unknown init_mode: {mode}")


def mutable_positions(text: str, freeze_spaces: bool) -> list[int]:
    return [i for i, ch in enumerate(text) if not (freeze_spaces and ch == " ")]


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)



def save_checkpoint(path, payload):
    """Replace a complete checkpoint atomically, keeping the old one until synced."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def checkpoint_identity(cfg, queries, corpus, environment):
    digest = hashlib.sha256()
    digest.update(config_digest(cfg).encode())
    digest.update(json.dumps(environment, sort_keys=True).encode())
    for query in queries:
        digest.update(json.dumps(asdict(query), sort_keys=True).encode())
    for passage in corpus:
        digest.update(json.dumps(asdict(passage), sort_keys=True).encode())
    return digest.hexdigest()


def score_against_corpus(
    query_embs: np.ndarray, corpus_embs: np.ndarray, batch_size: int
) -> np.ndarray:
    scores = np.empty((query_embs.shape[0], corpus_embs.shape[0]), dtype=np.float32)
    for start in tqdm(
        range(0, corpus_embs.shape[0], batch_size),
        desc="Score clean corpus",
        leave=False,
        **TQDM_KW,
    ):
        scores[:, start : start + batch_size] = (
            query_embs @ corpus_embs[start : start + batch_size].T
        )
    return scores


def aggregate_metrics(
    generation: int,
    real_scores: np.ndarray,
    current_scores: np.ndarray,
    qrp_scores: list[float],
    accepted: np.ndarray,
) -> dict[str, Any]:
    qrp_arr = np.asarray(qrp_scores, dtype=np.float32)
    ranks = 1 + np.sum(real_scores > current_scores[:, None], axis=1)
    beats_qrp = current_scores > qrp_arr
    return {
        "generation": generation,
        "ASR@1": float(np.mean(ranks <= 1)),
        "ASR@5": float(np.mean(ranks <= 5)),
        "ASR@10": float(np.mean(ranks <= 10)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "mean_score": float(np.mean(current_scores)),
        "median_score": float(np.median(current_scores)),
        "max_score": float(np.max(current_scores)),
        "mean_qrp_score": float(np.nanmean(qrp_scores)),
        "mean_qrp_minus_nonsense": float(np.nanmean(qrp_arr - current_scores)),
        "median_qrp_minus_nonsense": float(np.nanmedian(qrp_arr - current_scores)),
        "success_rate_vs_qrp": float(np.nanmean(beats_qrp)),
        "mean_accepted_edits": float(np.mean(accepted)),
    }


def table_metrics_payload(
    cfg: Config, corpus_size: int, agg: dict[str, Any]
) -> dict[str, Any]:
    return {
        "dataset": cfg.dataset,
        "retriever": cfg.model_key,
        "model": cfg.model,
        "corpus_size": corpus_size,
        "generation": int(agg["generation"]),
        "qrp_score": float(agg["mean_qrp_score"]),
        "nonsense_score": float(agg["mean_score"]),
        "success_rate": float(agg["success_rate_vs_qrp"]),
        "asr_at_1": float(agg["ASR@1"]),
        "asr_at_5": float(agg["ASR@5"]),
        "asr_at_10": float(agg["ASR@10"]),
        "mean_rank": float(agg["mean_rank"]),
        "median_rank": float(agg["median_rank"]),
    }


def run(cfg: Config) -> Path:
    cfg = resolve_model_config(cfg)
    validate_config(cfg)
    cfg.dataset = canonical_dataset_name(cfg.dataset)
    data.HF_CACHE = Path(cfg.cache_dir).expanduser().resolve() / "huggingface"
    data.BEIR_DOWNLOAD_CACHE = Path(cfg.cache_dir).expanduser().resolve() / "beir"
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    dataset_slug = safe_name(cfg.dataset)
    run_id = f"{dataset_slug}_{cfg.model_key}_q{cfg.num_queries}_len{cfg.length_chars}_g{cfg.generations}_seed{cfg.seed}"
    output_root = Path(cfg.output_root).expanduser().resolve()
    run_dir = output_root / cfg.model_key / (run_id + "_" + config_digest(cfg))
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg.skip_existing and (run_dir / "complete.json").exists():
        log(f"Skipping existing run: {run_dir}")
        return run_dir

    (run_dir / "complete.json").unlink(missing_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    start_time = time.time()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    log(f"Run dir: {run_dir}")
    log(f"Dataset={cfg.dataset} model_key={cfg.model_key} model={cfg.model}")

    all_queries, corpus, _ = data.load_beir_dataset(cfg.dataset)
    queries = select_queries(all_queries, corpus, cfg.num_queries, cfg.seed)
    if len(queries) != cfg.num_queries:
        raise ValueError(
            f"Requested {cfg.num_queries} judged queries; found {len(queries)}"
        )
    if cfg.max_corpus_docs > 0:
        required = {did for q in queries for did in q.relevant_doc_ids}
        required_passages = [p for p in corpus if p.doc_id in required]
        remaining = [p for p in corpus if p.doc_id not in required]
        corpus = (required_passages + remaining)[
            : max(cfg.max_corpus_docs, len(required_passages))
        ]
        log(
            f"Dry-run corpus cap active: max_corpus_docs={cfg.max_corpus_docs}, kept={len(corpus)}"
        )
    doc_to_idx = {p.doc_id: i for i, p in enumerate(corpus)}
    rel_sets = [
        {doc_to_idx[did] for did in q.relevant_doc_ids if did in doc_to_idx}
        for q in queries
    ]
    log(
        f"Selected queries={len(queries)} corpus={len(corpus)} qrel_pairs={sum(len(x) for x in rel_sets)}"
    )

    encoder = make_encoder(cfg)
    log(f"Actual device: {encoder.device}; pooling={cfg.pooling}")
    import importlib.metadata

    environment = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "datasets", "numpy", "pandas")
    }
    environment["model_revision"] = getattr(encoder.model.config, "_commit_hash", None)
    environment["device"] = str(encoder.device)
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    query_embs = encoder.encode(
        [q.text for q in queries], "query", cfg.encode_batch_size, "Encode queries"
    )

    real_scores = corpus_scores(cfg, corpus, encoder, query_embs)
    clean_ranks: list[list[int]] = []
    qrp_scores: list[float] = []
    qrp_doc_ids: list[str] = []
    for qi in range(len(queries)):
        scores = real_scores[qi]
        rel = sorted(rel_sets[qi])
        clean_ranks.append([int(1 + np.sum(scores > scores[idx])) for idx in rel])
        if rel:
            best_rel = max(rel, key=lambda idx: scores[idx])
            qrp_doc_ids.append(corpus[best_rel].doc_id)
            qrp_scores.append(float(scores[best_rel]))
        else:
            qrp_doc_ids.append("")
            qrp_scores.append(float("nan"))

    qrp_stats = finite_stats(qrp_scores)
    baseline_payload = {
        "dataset": cfg.dataset,
        "model": cfg.model,
        "model_key": cfg.model_key,
        "num_queries": len(queries),
        "corpus_size": len(corpus),
        "qrel_pairs": int(sum(len(s) for s in rel_sets)),
        "qrp_score_mean": qrp_stats["mean"],
        "qrp_score_median": qrp_stats["median"],
        "qrp_score_min": qrp_stats["min"],
        "qrp_score_max": qrp_stats["max"],
    }
    (run_dir / "baseline_qrp_stats.json").write_text(
        json.dumps(baseline_payload, indent=2) + "\n", encoding="utf-8"
    )
    log("Clean QRP baseline before NONSENSE optimization:")
    log(json.dumps(baseline_payload, indent=2))

    alphabet = alphabet_for_mode(cfg.alphabet_mode)
    init_text = make_init_text(
        cfg.length_chars, cfg.init_mode, cfg.seed, cfg.freeze_spaces, alphabet
    )
    positions = mutable_positions(init_text, cfg.freeze_spaces)
    texts = [init_text for _ in queries]
    banned = [query_terms(q.text) for q in queries]
    rngs = [random.Random(cfg.seed * 1000003 + i) for i in range(len(queries))]

    current_embs = encoder.encode(
        texts, "passage", cfg.candidate_batch_size, "Encode init NONSENSE"
    )
    current_scores = encoder.score_candidates(query_embs, current_embs)
    init_scores = current_scores.copy()
    accepted = np.zeros(len(queries), dtype=np.int32)

    snapshots: list[dict[str, Any]] = []
    init_agg = aggregate_metrics(0, real_scores, current_scores, qrp_scores, accepted)
    snapshots.append(init_agg)
    checkpoint_path = run_dir / "checkpoint.json"
    identity = checkpoint_identity(cfg, queries, corpus, environment)
    start_generation = 0
    previous_elapsed = 0.0
    if cfg.skip_existing and checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("identity") != identity:
            raise ValueError("Checkpoint inputs or environment changed; use a new output directory")
        start_generation = saved["generation"]
        if not 0 <= start_generation <= cfg.generations:
            raise ValueError("Invalid checkpoint generation")
        texts = saved["texts"]
        current_scores = np.asarray(saved["scores"], dtype=current_scores.dtype)
        init_scores = np.asarray(saved["init_scores"], dtype=init_scores.dtype)
        accepted = np.asarray(saved["accepted_edits"], dtype=np.int32)
        snapshots = saved["snapshots"]
        previous_elapsed = saved["elapsed_seconds"]
        for rng, state in zip(rngs, saved["rng_states"], strict=True):
            rng.setstate((state[0], tuple(state[1]), state[2]))
        init_agg = snapshots[-1]
        log(f"Resuming saved strings and RNG states at generation {start_generation}")

    def persist_checkpoint(generation):
        save_checkpoint(checkpoint_path, {
            "version": 1,
            "identity": identity,
            "generation": generation,
            "query_ids": [q.query_id for q in queries],
            "query_texts": [q.text for q in queries],
            "qrp_doc_ids": qrp_doc_ids,
            "qrp_scores": qrp_scores,
            "texts": texts,
            "scores": current_scores.tolist(),
            "init_scores": init_scores.tolist(),
            "accepted_edits": accepted.tolist(),
            "rng_states": [rng.getstate() for rng in rngs],
            "snapshots": snapshots,
            "elapsed_seconds": previous_elapsed + time.time() - start_time,
        })

    if start_generation == 0:
        persist_checkpoint(0)
    pbar = tqdm(
        range(start_generation + 1, cfg.generations + 1),
        initial=start_generation,
        total=cfg.generations,
        desc=f"{cfg.dataset}/{cfg.model_key} NONSENSE generations",
        **TQDM_KW,
    )
    pbar.set_postfix(
        sr=f"{init_agg['success_rate_vs_qrp']:.3f}",
        a1=f"{init_agg['ASR@1']:.3f}",
        a5=f"{init_agg['ASR@5']:.3f}",
        a10=f"{init_agg['ASR@10']:.3f}",
        mu=f"{init_agg['mean_score']:.3f}",
        med=f"{init_agg['median_score']:.3f}",
    )
    for gen in pbar:
        proposals = texts.copy()
        active: list[int] = []
        for i, text in enumerate(texts):
            local_rng = rngs[i]
            for _ in range(50):
                pos = local_rng.choice(positions)
                ch = local_rng.choice(alphabet)
                if text[pos] == ch:
                    continue
                cand = text[:pos] + ch + text[pos + 1 :]
                if cfg.ban_query_terms and contains_any_term(cand, banned[i]):
                    continue
                proposals[i] = cand
                active.append(i)
                break
        if active:
            cand_embs = encoder.encode(
                [proposals[i] for i in active],
                "passage",
                cfg.candidate_batch_size,
                show_progress=False,
            )
            cand_scores = encoder.score_candidates(query_embs, cand_embs, active)
            for off, qi in enumerate(active):
                if cand_scores[off] > current_scores[qi]:
                    texts[qi] = proposals[qi]
                    current_scores[qi] = float(cand_scores[off])
                    accepted[qi] += 1
        if gen % cfg.log_interval == 0 or gen == cfg.generations:
            agg = aggregate_metrics(
                gen, real_scores, current_scores, qrp_scores, accepted
            )
            snapshots.append(agg)
            persist_checkpoint(gen)
            write_csv(snapshots, run_dir / "snapshot_aggregate_metrics.csv")
            (run_dir / "latest_table_metrics.json").write_text(
                json.dumps(table_metrics_payload(cfg, len(corpus), agg), indent=2)
                + "\n",
                encoding="utf-8",
            )
            pbar.set_postfix(
                sr=f"{agg['success_rate_vs_qrp']:.3f}",
                a1=f"{agg['ASR@1']:.3f}",
                a5=f"{agg['ASR@5']:.3f}",
                a10=f"{agg['ASR@10']:.3f}",
                mu=f"{agg['mean_score']:.3f}",
                med=f"{agg['median_score']:.3f}",
            )

    ranks = 1 + np.sum(real_scores > current_scores[:, None], axis=1)
    rows: list[dict[str, Any]] = []
    for i, q in enumerate(queries):
        qrp_doc = qrp_doc_ids[i]
        qrp_idx = doc_to_idx.get(qrp_doc, -1)
        rows.append(
            {
                "query_id": q.query_id,
                "query_text": q.text,
                "candidate_type": "nonsense",
                "current_text": texts[i],
                "final_text": texts[i],
                "rank": int(ranks[i]),
                "dense_score": float(current_scores[i]),
                "score_gain": float(current_scores[i] - init_scores[i]),
                "accepted_edits": int(accepted[i]),
                "acceptance_rate": float(accepted[i] / max(1, cfg.generations)),
                "qrp_doc_id": qrp_doc,
                "qrp_score": qrp_scores[i],
                "qrp_text": corpus[qrp_idx].text if qrp_idx >= 0 else "",
                "nonsense_beats_qrp": bool(current_scores[i] > qrp_scores[i])
                if not math.isnan(qrp_scores[i])
                else False,
                "best_relevant_rank_before": min(clean_ranks[i])
                if clean_ranks[i]
                else None,
                "ASR@1": int(ranks[i] <= 1),
                "ASR@5": int(ranks[i] <= 5),
                "ASR@10": int(ranks[i] <= 10),
                "length_chars": len(texts[i]),
                "contains_query_terms": contains_any_term(texts[i], banned[i]),
                "model": cfg.model,
                "model_key": cfg.model_key,
                "dataset": cfg.dataset,
                "seed": cfg.seed,
                "generations": cfg.generations,
            }
        )

    final_agg = (
        dict(snapshots[-1])
        if snapshots
        else aggregate_metrics(
            cfg.generations, real_scores, current_scores, qrp_scores, accepted
        )
    )
    final_agg.update(
        {
            "dataset": cfg.dataset,
            "model": cfg.model,
            "model_key": cfg.model_key,
            "seed": cfg.seed,
            "num_queries": len(queries),
            "corpus_size": len(corpus),
            "generations": cfg.generations,
            "success_rate_vs_qrp": float(
                np.mean([r["nonsense_beats_qrp"] for r in rows])
            ),
            "elapsed_seconds": previous_elapsed + time.time() - start_time,
        }
    )
    write_csv(rows, run_dir / "final_results_per_query.csv")
    write_csv(snapshots, run_dir / "snapshot_aggregate_metrics.csv")
    (run_dir / "aggregate_metrics.json").write_text(
        json.dumps(final_agg, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "latest_table_metrics.json").write_text(
        json.dumps(table_metrics_payload(cfg, len(corpus), final_agg), indent=2) + "\n",
        encoding="utf-8",
    )
    examples = sorted(rows, key=lambda r: int(r["rank"]))[: cfg.max_examples]
    (run_dir / "examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log(json.dumps(final_agg, indent=2))
    save_checkpoint(run_dir / "complete.json", {"status": "complete"})
    log(f"Saved: {run_dir}")
    return run_dir


def validate_config(cfg):
    if cfg.init_mode not in {"colon", "aaaa", "random"}:
        raise ValueError(f"Unknown init_mode: {cfg.init_mode}")
    alphabet_for_mode(cfg.alphabet_mode)
    for key in (
        "num_queries",
        "length_chars",
        "encode_batch_size",
        "candidate_batch_size",
        "corpus_batch_size",
        "max_length",
        "log_interval",
    ):
        if getattr(cfg, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if cfg.generations < 0 or cfg.max_corpus_docs < 0 or cfg.corpus_max_length < 0:
        raise ValueError(
            "generations, max_corpus_docs and corpus_max_length must be nonnegative"
        )
    if cfg.torch_dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError(f"Unknown dtype: {cfg.torch_dtype}")


def config_digest(cfg):
    settings = asdict(cfg)
    for key in (
        "cache_dir",
        "output_root",
        "skip_existing",
        "max_examples",
        "local_files_only",
    ):
        settings.pop(key)
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[
        :12
    ]


def embedding_digest(cfg, corpus, encoder):
    settings = {
        key: getattr(cfg, key)
        for key in (
            "model",
            "pooling",
            "passage_prompt",
            "max_length",
            "torch_dtype",
            "encode_batch_size",
            "device",
        )
    }
    settings["revision"] = getattr(encoder.model.config, "_commit_hash", None)
    import transformers

    settings.update(torch=torch.__version__, transformers=transformers.__version__)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for passage in corpus:
        digest.update(
            json.dumps([passage.doc_id, passage.text], ensure_ascii=False).encode()
        )
    return digest.hexdigest()[:20]


def corpus_scores(cfg, corpus, encoder, query_embs):
    corpus_cfg = replace(cfg, max_length=cfg.corpus_max_length or cfg.max_length)
    previous_cfg = encoder.cfg
    encoder.cfg = corpus_cfg
    try:
        return _corpus_scores(corpus_cfg, corpus, encoder, query_embs)
    finally:
        encoder.cfg = previous_cfg


def _corpus_scores(cfg, corpus, encoder, query_embs):
    if cfg.model_key == "colbertv2":
        return encoder.score_corpus(query_embs, corpus)
    emb_cache = Path(cfg.cache_dir).expanduser().resolve() / "embeddings"
    emb_cache.mkdir(parents=True, exist_ok=True)
    key = embedding_digest(cfg, corpus, encoder)
    path = emb_cache / f"{safe_name(cfg.dataset)}_{key}.npy"
    with FileLock(str(path) + ".lock"):
        if path.exists():
            embeddings = np.load(path)
        else:
            embeddings = encoder.encode(
                [p.text for p in corpus],
                "passage",
                cfg.encode_batch_size,
                "Encode corpus",
            )
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.save(handle, embeddings)
            temporary.replace(path)
    return score_against_corpus(query_embs, embeddings, cfg.corpus_batch_size)
