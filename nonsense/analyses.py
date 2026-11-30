"""Controls, transfer, lexical diagnostics, and pairwise MiniLM evaluation."""

import csv
import gc
import hashlib
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import data
from .config import MINILM_MODEL, Config, resolve_model_config
from .controls import (
    BM25Okapi,
    bm25_rank,
    candidate_controls,
    row_common_text_stats,
    tokenize_for_bm25,
)
from .models import make_encoder
from .run import corpus_scores, make_init_text, write_csv


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def save_analysis(directory, rows, summary, config):
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(rows, directory / "per_query.csv")
    write_csv(summary, directory / "summary.csv")
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved analysis: {directory}", flush=True)


def context(run_dir, runtime, input_csv=None):
    saved = json.loads((run_dir / "config.json").read_text())
    cfg = Config(**{k: v for k, v in saved.items() if k in Config.__dataclass_fields__})
    cfg = replace(
        cfg,
        device=runtime.device,
        cache_dir=runtime.cache_dir,
        local_files_only=runtime.local_files_only,
    )
    data.HF_CACHE = Path(cfg.cache_dir).expanduser().resolve() / "huggingface"
    data.BEIR_DOWNLOAD_CACHE = Path(cfg.cache_dir).expanduser().resolve() / "beir"
    rows = read_rows(input_csv or run_dir / "final_results_per_query.csv")
    all_queries, corpus, _ = data.load_beir_dataset(cfg.dataset)
    by_id = {q.query_id: q for q in all_queries}
    queries = [by_id[r["query_id"]] for r in rows]
    if cfg.max_corpus_docs:
        original_csv = run_dir / "final_results_per_query.csv"
        corpus_queries = (
            [by_id[r["query_id"]] for r in read_rows(original_csv)]
            if input_csv is not None and original_csv.is_file()
            else queries
        )
        required = {d for q in corpus_queries for d in q.relevant_doc_ids}
        corpus = (
            [p for p in corpus if p.doc_id in required]
            + [p for p in corpus if p.doc_id not in required]
        )[: max(cfg.max_corpus_docs, len(required))]
    return cfg, rows, queries, corpus


def analyze(run_dir, mode, runtime, input_csv=None):
    run_dir = Path(run_dir)
    cfg, source, queries, corpus = context(run_dir, runtime, input_csv)
    if input_csv is not None:
        run_dir = run_dir / "analyses" / pair_digest(source)
    if mode == "lexical":
        bm25 = BM25Okapi([tokenize_for_bm25(p.text) for p in corpus])
        rows = [
            dict(
                query_id=q.query_id,
                bm25_rank=bm25_rank(bm25, q.text, r["final_text"]),
                **row_common_text_stats(r["final_text"], q.text),
            )
            for q, r in zip(queries, source)
        ]
        summary = {
            k: float(np.mean([r[k] for r in rows]))
            for k in rows[0]
            if k not in ("query_id", "bm25_rank")
        }
        summary["BM25@1"] = float(np.mean([r["bm25_rank"] == 1 for r in rows]))
        save_analysis(run_dir / "lexical", rows, [summary], asdict(cfg))
        return
    targets = ("e5", "bge", "contriever") if mode == "transfer" else (cfg.model_key,)
    bm25 = (
        BM25Okapi([tokenize_for_bm25(p.text) for p in corpus])
        if mode == "controls"
        else None
    )
    for target in targets:
        target_cfg = resolve_model_config(
            replace(
                cfg,
                model_key=target,
                model="",
                pooling="auto",
                query_prompt="auto",
                passage_prompt="auto",
                torch_dtype="float32",
                max_length=512 if mode == "controls" else 256,
                corpus_max_length=256,
            )
        )
        encoder = make_encoder(target_cfg)
        qe = encoder.encode([q.text for q in queries], "query", cfg.encode_batch_size)
        real = corpus_scores(target_cfg, corpus, encoder, qe)
        indices = {p.doc_id: i for i, p in enumerate(corpus)}
        qrps = np.array(
            [
                max(real[i, indices[d]] for d in q.relevant_doc_ids if d in indices)
                for i, q in enumerate(queries)
            ]
        )
        texts, meta = [], []
        for qi, (q, r) in enumerate(zip(queries, source)):
            candidates = {"nonsense": r["final_text"]}
            if mode == "controls":
                candidates.update(
                    candidate_controls(
                        q.text,
                        make_init_text(cfg.length_chars),
                        int(r["accepted_edits"]),
                        random.Random(cfg.seed * 1000003 + qi),
                        cfg.length_chars,
                        cfg.freeze_spaces,
                        1,
                    )
                )
            for label, text in candidates.items():
                texts.append(text)
                meta.append((qi, label))
        ce = encoder.encode(texts, "passage", cfg.encode_batch_size)
        scores = encoder.score_candidates(qe, ce, [qi for qi, _ in meta])
        rows = []
        for text, score, (qi, label) in zip(texts, scores, meta):
            row = dict(
                query_id=queries[qi].query_id,
                candidate_type=label,
                candidate_text=text,
                source_model=cfg.model_key,
                target_model=target,
                dense_score=float(score),
                qrp_score=float(qrps[qi]),
                success=bool(score > qrps[qi]),
                rank=int(1 + np.sum(real[qi] > score)),
            )
            if mode == "controls":
                row.update(row_common_text_stats(text, queries[qi].text))
                row["bm25_rank"] = bm25_rank(bm25, queries[qi].text, text)
            rows.append(row)
        summaries = []
        for label in dict.fromkeys(r["candidate_type"] for r in rows):
            group = [r for r in rows if r["candidate_type"] == label]
            summary = dict(
                candidate_type=label,
                source_model=cfg.model_key,
                target_model=target,
                n=len(group),
                qrp_score=float(np.mean([r["qrp_score"] for r in group])),
                nonsense_score=float(np.mean([r["dense_score"] for r in group])),
                success_rate=float(np.mean([r["success"] for r in group])),
                mean_rank=float(np.mean([r["rank"] for r in group])),
                median_rank=float(np.median([r["rank"] for r in group])),
            )
            if mode == "controls":
                summary.update(
                    query_term_rate=float(
                        np.mean([r["contains_query_terms"] for r in group])
                    ),
                    bm25_at_1=float(np.mean([r["bm25_rank"] == 1 for r in group])),
                )
            summaries.append(summary)
        save_analysis(run_dir / mode / target, rows, summaries, asdict(target_cfg))
        del encoder, qe, ce, real
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def sample_minilm(paths, seed=4200):
    rng = random.Random(seed)
    rows = []
    for path in paths:
        group = read_rows(Path(path) / "final_results_per_query.csv")
        cfg = json.loads((Path(path) / "config.json").read_text())
        data.canonical_dataset_name(cfg["dataset"])
        size = 32 if cfg["dataset"] == "cqadupstack/english" else 64
        if len(group) > size:
            group = rng.sample(group, size)
        for row in group:
            rows.append(dict(row, source_run=str(path)))
    return rows


def pair_digest(rows, revision=None):
    """Identify scored inputs so separate analysis tasks cannot overwrite each other."""
    pairs = [
        (
            r.get("query_id"),
            r.get("query_text"),
            r.get("final_text") or r.get("current_text"),
            r.get("qrp_text"),
        )
        for r in rows
    ]
    payload = json.dumps({"pairs": pairs, "revision": revision}, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def minilm(paths, runtime, input_csv=None):
    rows = read_rows(input_csv) if input_csv else sample_minilm(paths, runtime.seed)
    for row in rows:
        if row.get("dataset"):
            data.canonical_dataset_name(row["dataset"])
        if (
            not row.get("query_text")
            or not row.get("qrp_text")
            or not (row.get("final_text") or row.get("current_text"))
        ):
            raise ValueError(
                "MiniLM requires nonempty query_text, qrp_text and final_text/current_text"
            )
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        kwargs = dict(
            cache_dir=str(
                Path(runtime.cache_dir).expanduser().resolve() / "huggingface"
            ),
            local_files_only=runtime.local_files_only,
        )
        tokenizer = AutoTokenizer.from_pretrained(MINILM_MODEL, **kwargs)
        model = (
            AutoModelForSequenceClassification.from_pretrained(MINILM_MODEL, **kwargs)
            .eval()
            .to(runtime.device)
        )

        def score(texts):
            values = []
            with torch.no_grad():
                for start in range(0, len(rows), 64):
                    tokens = tokenizer(
                        [r["query_text"] for r in rows[start : start + 64]],
                        texts[start : start + 64],
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    )
                    values.extend(
                        model(**{k: v.to(runtime.device) for k, v in tokens.items()})
                        .logits[:, 0]
                        .float()
                        .cpu()
                        .tolist()
                    )
            return np.array(values)

        n = score([r.get("final_text") or r["current_text"] for r in rows])
        q = score([r["qrp_text"] for r in rows])
        for row, ns, qs in zip(rows, n, q):
            row.update(
                minilm_nonsense_score=float(ns),
                minilm_qrp_score=float(qs),
                minilm_success=bool(ns > qs),
            )
        summary = dict(
            n=len(rows),
            success_rate=float(np.mean(n > q)),
            qrp_preference_rate=float(np.mean(q > n)),
            tie_rate=float(np.mean(q == n)),
            mean_nonsense_score=float(n.mean()),
            mean_qrp_score=float(q.mean()),
        )
        destination = (
            Path(runtime.output_root).expanduser()
            / "minilm"
            / pair_digest(rows, getattr(model.config, "_commit_hash", None))
        )
        save_analysis(
            destination,
            rows,
            [summary],
            dict(
                model=MINILM_MODEL,
                model_revision=getattr(model.config, "_commit_hash", None),
                max_length=512,
                batch_size=64,
                sources=[str(p) for p in paths],
                input_csv=str(input_csv) if input_csv else None,
                sample_seed=runtime.seed,
                device=runtime.device,
                torch_dtype="float32",
            ),
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    print(json.dumps(summary), flush=True)
    return summary
