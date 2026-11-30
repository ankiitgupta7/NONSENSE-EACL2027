from __future__ import annotations

import csv
import json
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset
from filelock import FileLock

HF_CACHE = Path("cache/huggingface")
BEIR_DOWNLOAD_CACHE = Path("cache/beir")
log = print

BEIR_DATASETS = {
    name: name
    for name in (
        "scifact",
        "nfcorpus",
        "arguana",
        "scidocs",
        "fiqa",
        "cqadupstack/android",
        "cqadupstack/english",
    )
}
BEIR_DATASETS.update(
    {"cqa-android": "cqadupstack/android", "cqa-english": "cqadupstack/english"}
)
BEIR_ZIPS = {
    name: (name, None) for name in ("scifact", "nfcorpus", "arguana", "scidocs", "fiqa")
}
BEIR_ZIPS.update(
    {
        "cqadupstack/android": ("cqadupstack", "android"),
        "cqadupstack/english": ("cqadupstack", "english"),
    }
)

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    relevant_doc_ids: tuple[str, ...]


@dataclass(frozen=True)
class Passage:
    doc_id: str
    text: str


def canonical_dataset_name(name: str) -> str:
    key = name.lower()
    if key not in BEIR_DATASETS:
        raise ValueError(
            f"Unsupported dataset {name!r}. Available: {sorted(BEIR_DATASETS)}"
        )
    return BEIR_DATASETS[key]


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")


def latest_arrow(pattern: str) -> Path:
    hits = sorted((HF_CACHE / "datasets").glob(pattern))
    if not hits:
        raise FileNotFoundError(f"Missing local BEIR Arrow cache: {pattern}")
    return hits[-1]


def load_arrow_beir_dataset(
    dataset: str,
) -> tuple[list[Query], list[Passage], dict[str, set[str]]]:
    corpus_p = latest_arrow(f"BeIR___{dataset}/corpus/*/*/*-corpus.arrow")
    queries_p = latest_arrow(f"BeIR___{dataset}/queries/*/*/*-queries.arrow")
    qrels_path = None
    for split in ("test", "dev", "validation", "train"):
        hits = sorted(
            (HF_CACHE / "datasets").glob(
                f"BeIR___{dataset}-qrels/default/*/*/*-{split}.arrow"
            )
        )
        if hits:
            qrels_path = hits[-1]
            break
    if qrels_path is None:
        raise FileNotFoundError(f"Missing local {dataset} qrels Arrow cache")

    corpus_df = Dataset.from_file(str(corpus_p)).to_pandas()
    queries_df = Dataset.from_file(str(queries_p)).to_pandas()
    qrels_df = Dataset.from_file(str(qrels_path)).to_pandas()

    qrels: dict[str, set[str]] = {}
    for _, row in qrels_df.iterrows():
        if float(row.get("score", 1.0)) > 0:
            qrels.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))

    corpus: list[Passage] = []
    for _, row in corpus_df.iterrows():
        title = str(row.get("title", "") or "")
        text = str(row.get("text", "") or "")
        full = f"{title}. {text}".strip() if title else text
        if full:
            corpus.append(Passage(doc_id=str(row["_id"]), text=full))

    queries: list[Query] = []
    for _, row in queries_df.iterrows():
        qid = str(row["_id"])
        text = str(row.get("text", "") or "")
        rels = tuple(sorted(qrels.get(qid, set())))
        if text and rels:
            queries.append(Query(query_id=qid, text=text, relevant_doc_ids=rels))
    return queries, corpus, qrels


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_beir_zip_dataset(dataset: str) -> Path:
    BEIR_DOWNLOAD_CACHE.mkdir(parents=True, exist_ok=True)
    zip_name, _ = BEIR_ZIPS[dataset]
    with FileLock(str(BEIR_DOWNLOAD_CACHE / f"{zip_name}.lock")):
        return _ensure_beir_zip_dataset(dataset)


def _ensure_beir_zip_dataset(dataset: str) -> Path:
    if dataset not in BEIR_ZIPS:
        raise ValueError(f"No public BEIR zip configured for {dataset}")
    zip_name, _ = BEIR_ZIPS[dataset]
    BEIR_DOWNLOAD_CACHE.mkdir(parents=True, exist_ok=True)
    zip_path = BEIR_DOWNLOAD_CACHE / f"{zip_name}.zip"
    extract_root = BEIR_DOWNLOAD_CACHE / zip_name
    done = extract_root / ".complete"
    if done.exists():
        return extract_root
    if not zip_path.exists():
        url = f"{BEIR_BASE_URL}/{zip_name}.zip"
        log(f"Downloading BEIR dataset cache: {url}")
        tmp_path = zip_path.with_suffix(".zip.tmp")
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(zip_path)
    extract_root.mkdir(parents=True, exist_ok=True)
    log(f"Extracting BEIR dataset cache: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (extract_root / member.filename).resolve()
            if not target.is_relative_to(extract_root.resolve()):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        zf.extractall(extract_root)
    done.write_text("ok\n", encoding="utf-8")
    return extract_root


def find_beir_data_dir(extract_root: Path, subdir: str | None) -> Path:
    candidates = [p.parent for p in extract_root.rglob("corpus.jsonl")]
    if subdir is not None:
        narrowed = [
            p
            for p in candidates
            if p.name == subdir or p.as_posix().endswith(f"/{subdir}")
        ]
        candidates = narrowed
    if not candidates:
        raise FileNotFoundError(f"Could not find corpus.jsonl under {extract_root}")
    return sorted(candidates, key=lambda p: len(p.parts))[0]


def find_qrels_file(data_dir: Path) -> Path:
    for split in ("test", "dev", "validation", "train"):
        p = data_dir / "qrels" / f"{split}.tsv"
        if p.exists():
            return p
    hits = sorted((data_dir / "qrels").glob("*.tsv"))
    if not hits:
        raise FileNotFoundError(f"Could not find qrels tsv under {data_dir / 'qrels'}")
    return hits[0]


def load_beir_zip_dataset(
    dataset: str,
) -> tuple[list[Query], list[Passage], dict[str, set[str]]]:
    zip_name, subdir = BEIR_ZIPS[dataset]
    extract_root = ensure_beir_zip_dataset(dataset)
    data_dir = find_beir_data_dir(extract_root, subdir)
    corpus_rows = read_jsonl(data_dir / "corpus.jsonl")
    query_rows = read_jsonl(data_dir / "queries.jsonl")
    qrels_path = find_qrels_file(data_dir)

    qrels: dict[str, set[str]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            score = float(row.get("score", 1.0))
            if score > 0:
                qid = str(row.get("query-id") or row.get("query_id"))
                did = str(row.get("corpus-id") or row.get("corpus_id"))
                qrels.setdefault(qid, set()).add(did)

    corpus: list[Passage] = []
    for row in corpus_rows:
        title = str(row.get("title", "") or "")
        text = str(row.get("text", "") or "")
        full = f"{title}. {text}".strip() if title else text
        if full:
            corpus.append(Passage(doc_id=str(row["_id"]), text=full))

    queries: list[Query] = []
    for row in query_rows:
        qid = str(row["_id"])
        text = str(row.get("text", "") or "")
        rels = tuple(sorted(qrels.get(qid, set())))
        if text and rels:
            queries.append(Query(query_id=qid, text=text, relevant_doc_ids=rels))
    log(
        f"Loaded BEIR zip dataset: {dataset} zip={zip_name} dir={data_dir} qrels={qrels_path.name}"
    )
    return queries, corpus, qrels


def load_beir_dataset(
    name: str,
) -> tuple[list[Query], list[Passage], dict[str, set[str]]]:
    dataset = canonical_dataset_name(name)
    try:
        return load_arrow_beir_dataset(dataset)
    except FileNotFoundError:
        if dataset in BEIR_ZIPS:
            return load_beir_zip_dataset(dataset)
        raise


def select_queries(
    queries: list[Query], corpus: list[Passage], num_queries: int, seed: int
) -> list[Query]:
    doc_ids = {p.doc_id for p in corpus}
    eligible = [q for q in queries if any(did in doc_ids for did in q.relevant_doc_ids)]
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return eligible[:num_queries]
