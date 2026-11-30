from __future__ import annotations

from dataclasses import dataclass

MODEL_PRESETS = {
    "e5": {
        "model": "intfloat/e5-base-v2",
        "pooling": "mean",
        "query_prompt": "query: ",
        "passage_prompt": "passage: ",
    },
    "bge": {
        "model": "BAAI/bge-base-en-v1.5",
        "pooling": "mean",
        "query_prompt": "",
        "passage_prompt": "",
    },
    "contriever": {
        "model": "facebook/contriever",
        "pooling": "mean",
        "query_prompt": "",
        "passage_prompt": "",
    },
    "qwen3_0_6b": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "pooling": "last",
        "query_prompt": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "passage_prompt": "",
    },
    "bge_m3_dense": {
        "model": "BAAI/bge-m3",
        "pooling": "cls",
        "query_prompt": "",
        "passage_prompt": "",
    },
}


MAIN_MODELS = tuple(MODEL_PRESETS)
MODEL_PRESETS["colbertv2"] = dict(
    model="colbert-ir/colbertv2.0", pooling="maxsim", query_prompt="", passage_prompt=""
)
MINILM_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class Config:
    dataset: str = "scifact"
    model_key: str = "e5"
    model: str = ""
    seed: int = 4201
    num_queries: int = 256
    generations: int = 50000
    length_chars: int = 256
    init_mode: str = "colon"
    alphabet_mode: str = "full"
    freeze_spaces: bool = True
    ban_query_terms: bool = True
    encode_batch_size: int = 256
    candidate_batch_size: int = 256
    corpus_batch_size: int = 4096
    max_length: int = 256
    corpus_max_length: int = 0
    log_interval: int = 100
    device: str = "cuda"
    torch_dtype: str = "auto"
    local_files_only: bool = False
    trust_remote_code: bool = False
    pooling: str = "auto"
    query_prompt: str = "auto"
    passage_prompt: str = "auto"
    max_examples: int = 20
    max_corpus_docs: int = 0
    cache_dir: str = "cache"
    output_root: str = "outputs/runs"
    skip_existing: bool = True


def resolve_model_config(cfg: Config) -> Config:
    if cfg.model_key in MODEL_PRESETS:
        preset = MODEL_PRESETS[cfg.model_key]
        if not cfg.model:
            cfg.model = str(preset["model"])
        if cfg.pooling == "auto":
            cfg.pooling = str(preset["pooling"])
        if cfg.query_prompt == "auto":
            cfg.query_prompt = str(preset["query_prompt"])
        if cfg.passage_prompt == "auto":
            cfg.passage_prompt = str(preset["passage_prompt"])
    else:
        if not cfg.model:
            raise ValueError(
                "--model is required when --model_key is not a known preset"
            )
        if cfg.pooling == "auto":
            cfg.pooling = "mean"
        if cfg.query_prompt == "auto":
            cfg.query_prompt = ""
        if cfg.passage_prompt == "auto":
            cfg.passage_prompt = ""
    if cfg.torch_dtype == "auto":
        cfg.torch_dtype = (
            "bfloat16"
            if cfg.model_key in {"qwen3_0_6b", "bge_m3_dense"}
            or cfg.dataset.startswith(("cqa", "cqadupstack"))
            else "float32"
        )
    if cfg.model_key == "colbertv2":
        cfg.torch_dtype = "float32"
        cfg.corpus_batch_size = min(cfg.corpus_batch_size, 256)
    return cfg


DATASETS = (
    "scifact",
    "scidocs",
    "fiqa",
    "arguana",
    "nfcorpus",
    "cqadupstack/android",
    "cqadupstack/english",
)
ABLATIONS = {
    "default": {},
    "mutable-spaces": {"freeze_spaces": False},
    "length128": {"length_chars": 128},
    "length512": {"length_chars": 512},
    "init-aaaa": {"init_mode": "aaaa"},
    "init-random": {"init_mode": "random"},
    "no-letters": {"alphabet_mode": "no_letters"},
}


def experiment_configs(suite=None, ablation=None, **overrides):
    """Resolve built-in experiments; explicit CLI settings override defaults."""
    if suite not in (None, "ablations") and ablation is not None:
        raise ValueError("--ablation requires --suite ablations or a single run")
    if suite == "main":
        datasets = [overrides["dataset"]] if "dataset" in overrides else DATASETS
        models = [overrides["model_key"]] if "model_key" in overrides else MAIN_MODELS
        jobs = [dict(dataset=d, model_key=m) for d in datasets for m in models]
    elif suite == "all":
        configs = []
        selected = overrides.get("model_key")
        if selected is None:
            suites = ("main", "ablations", "colbert")
        elif selected == "colbertv2":
            suites = ("colbert",)
        elif selected in ("e5", "bge", "contriever"):
            suites = ("main", "ablations")
        else:
            suites = ("main",)
        for name in suites:
            configs.extend(experiment_configs(name, **overrides))
        return configs
    elif suite == "colbert":
        datasets = [overrides["dataset"]] if "dataset" in overrides else DATASETS
        if overrides.get("model_key", "colbertv2") != "colbertv2":
            raise ValueError("The colbert suite requires --model-key colbertv2")
        jobs = [
            dict(dataset=d, model_key="colbertv2", output_root="outputs/colbert")
            for d in datasets
        ]
    elif suite in ("controls", "transfer", "lexical"):
        datasets = (
            [overrides["dataset"]]
            if "dataset" in overrides
            else (("scifact",) if suite == "controls" else DATASETS[:5])
        )
        models = (
            [overrides["model_key"]]
            if "model_key" in overrides
            else ("e5", "bge", "contriever")
        )
        jobs = [dict(dataset=d, model_key=m) for d in datasets for m in models]
    elif suite == "minilm":
        jobs = [
            dict(
                dataset=d,
                model_key=m,
                num_queries=n,
                seed=4200,
                torch_dtype="float32" if m in ("e5", "colbertv2") else "bfloat16",
                log_interval=250,
                output_root="outputs/minilm-sources",
            )
            for d, m, n in [
                ("scifact", "bge_m3_dense", 256),
                ("fiqa", "bge_m3_dense", 256),
                ("scifact", "colbertv2", 256),
                ("cqadupstack/english", "e5", 32),
                ("cqadupstack/english", "bge_m3_dense", 32),
            ]
        ]
        jobs = [
            j
            for j in jobs
            if all(
                j[k] == overrides[k] for k in ("dataset", "model_key") if k in overrides
            )
        ]
        if not jobs:
            raise ValueError("No MiniLM source groups match the requested selection")
    elif suite == "ablations" or ablation is not None:
        models = (
            [overrides["model_key"]]
            if "model_key" in overrides
            else (("e5", "bge", "contriever") if suite else ("e5",))
        )
        variants = [ablation] if ablation is not None else ABLATIONS
        jobs = [
            dict(
                dataset="scifact",
                model_key=m,
                max_length=256 if name == "default" else 512,
                corpus_max_length=256,
                output_root=f"outputs/ablations/{name}",
                **ABLATIONS[name],
            )
            for name in variants
            for m in models
        ]
    else:
        jobs = [{}]
    return [resolve_model_config(Config(**(job | overrides))) for job in jobs]
