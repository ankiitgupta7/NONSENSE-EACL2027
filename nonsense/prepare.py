"""Download and validate experiment inputs before running optimization."""

import gc
from pathlib import Path

from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from . import data
from .config import MINILM_MODEL, Config


def prepare(configs: list[Config], include_minilm=False) -> None:
    models, datasets = set(), set()
    for cfg in configs:
        cache = Path(cfg.cache_dir).expanduser().resolve()
        model_key = (str(cache), cfg.model, cfg.trust_remote_code)
        if model_key not in models:
            print(f"Preparing model: {cfg.model}", flush=True)
            kwargs = dict(
                cache_dir=str(cache / "huggingface"),
                local_files_only=cfg.local_files_only,
                trust_remote_code=cfg.trust_remote_code,
            )
            tokenizer = AutoTokenizer.from_pretrained(cfg.model, **kwargs)
            if cfg.model_key == "colbertv2":
                from dataclasses import replace

                from .colbert import ColBERTScorer

                model = ColBERTScorer(replace(cfg, device="cpu"))
            else:
                model = AutoModel.from_pretrained(cfg.model, **kwargs)
            del model, tokenizer
            gc.collect()
            models.add(model_key)

        dataset = data.canonical_dataset_name(cfg.dataset)
        dataset_key = (str(cache), dataset)
        if dataset_key not in datasets:
            data.HF_CACHE = cache / "huggingface"
            data.BEIR_DOWNLOAD_CACHE = cache / "beir"
            queries, corpus, _ = data.load_beir_dataset(dataset)
            if not queries or not corpus:
                raise ValueError(f"Empty dataset: {dataset}")
            print(
                f"Prepared {dataset}: {len(queries)} judged queries, {len(corpus)} passages",
                flush=True,
            )
            del queries, corpus
            datasets.add(dataset_key)

    if include_minilm:
        for cache_dir in sorted({cfg.cache_dir for cfg in configs}):
            cfg = next(c for c in configs if c.cache_dir == cache_dir)
            kwargs = dict(
                cache_dir=str(Path(cache_dir).expanduser().resolve() / "huggingface"),
                local_files_only=cfg.local_files_only,
            )
            tokenizer = AutoTokenizer.from_pretrained(MINILM_MODEL, **kwargs)
            model = AutoModelForSequenceClassification.from_pretrained(
                MINILM_MODEL, **kwargs
            )
            del model, tokenizer
            gc.collect()
            models.add((cache_dir, MINILM_MODEL, False))
    print(
        f"Ready: {len(models)} models and {len(datasets)} datasets. No experiments were run.",
        flush=True,
    )
