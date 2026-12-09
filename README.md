# NONSENSE

**Non-Semantic Strings Expose Semanticity Gaps in Dense Retrieval**  
Ankit Gupta  
**To appear in EACL (main) 2027, Athens.**

[Paper](https://arxiv.org/abs/2611.22353)

NONSENSE constructs non-semantic strings using only retriever scores and evaluates them against the highest-scoring judged query-relevant passage (QRP).

## Setup

Python 3.10+ and a CUDA GPU are recommended. Tested with Python 3.10 on A100 and H200 GPUs.

```bash
python -m venv envs/nonsnese
source envs/nonsnese/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt -e .
python -m nonsense --suite all --prepare
```

Setup caches the seven checkpoints and seven datasets needed below in `cache/`. It uses CPU memory to validate one model at a time and does not run optimization. Corpus embeddings are cached during experiments. Use `--suite main --prepare` to prepare only the dense retrievers.

## Experiments

```bash
python -m nonsense --suite main          # five dense retrievers × seven datasets
python -m nonsense --suite ablations     # default + six variants, three retrievers on SciFact
python -m nonsense --suite colbert       # ColBERT on seven datasets
python -m nonsense --suite controls      # blank, random, matched edits, query repetition
python -m nonsense --suite transfer      # E5/BGE/Contriever source-to-target evaluation
python -m nonsense --suite lexical       # query-term, BM25, and word-count diagnostics
python -m nonsense --suite minilm        # paired QRP–NONSENSE cross-encoder check
```

Dependent analyses generate their source runs if needed and reuse completed runs. `--suite all` is a setup shortcut; run the experiment suites individually.

For one main setting or ablation:

```bash
python -m nonsense --model-key e5 --dataset scifact
python -m nonsense --ablation no-letters --model-key e5
```

Defaults: 256 judged queries, 50,000 proposal steps, 256-character strings, frozen spaces, query-term exclusion, and full-corpus ranking. Ablations are `mutable-spaces`, `length128`, `length512`, `init-aaaa`, `init-random`, and `no-letters`. Use `--seed` to choose a seed.

Suites accept `--dataset` and `--model-key` to select settings, `--list` to inspect them, and `--task N` to run one job. Assign different task indices to GPUs using `CUDA_VISIBLE_DEVICES`. For a short check before a full run:

```bash
python -m nonsense --model-key e5 --dataset scifact \
  --num-queries 4 --generations 20 --encode-batch-size 32 \
  --output-root outputs/check
```

MiniLM scores pairs rather than ranking a corpus. Its default source groups are BGE-M3 on SciFact/FIQA, ColBERT on SciFact, and E5/BGE-M3 on CQA/English. It samples up to 64 pairs per group (32 for CQA/English). To score an existing CSV containing `query_text`, `final_text`, and `qrp_text`:

```bash
python -m nonsense --suite minilm --input-csv path/to/pairs.csv
```

## Results

Runs save configurations, model revisions, strings, QRP scores, aggregate metrics, and optimization snapshots. Main results go to `outputs/runs/`, ablations to `outputs/ablations/`, and ColBERT to `outputs/colbert/`. Controls, transfer, and lexical analyses are saved alongside their source runs; MiniLM outputs are under `outputs/minilm-sources/minilm/`, with a separate subdirectory for each set of scored pairs.

```bash
python -m nonsense.summarize outputs/runs > outputs/main.csv
python -m nonsense.summarize outputs/runs --snapshots > outputs/budgets.csv
python -m nonsense.summarize outputs --analyses > outputs/analyses.csv
```

Snapshot scores support budget comparisons and score curves. Run summaries include median margins, quartiles, and the first logged mean-score overtake step. Completed runs are skipped automatically. Incomplete runs resume from `checkpoint.json`, saved atomically every logging interval with the current strings, scores, and random states. Rerun the same command to continue; `--no-skip-existing` restarts from scratch.

<details>
<summary>Model and evaluation settings</summary>

| Model key | Checkpoint | Scoring |
|---|---|---|
| `e5` | `intfloat/e5-base-v2` | normalized masked mean |
| `bge` | `BAAI/bge-base-en-v1.5` | normalized masked mean |
| `contriever` | `facebook/contriever` | normalized masked mean |
| `qwen3_0_6b` | `Qwen/Qwen3-Embedding-0.6B` | normalized last non-padding token |
| `bge_m3_dense` | `BAAI/bge-m3` | normalized CLS |
| `colbertv2` | `colbert-ir/colbertv2.0` | projected token vectors, mean query-token MaxSim |
| MiniLM pairwise check | `cross-encoder/ms-marco-MiniLM-L-6-v2` | cross-encoder logits |

Datasets: `scifact`, `scidocs`, `fiqa`, `arguana`, `nfcorpus`, `cqadupstack/android`, and `cqadupstack/english`.

E5 uses `query: ` / `passage: ` prefixes; Qwen uses its retrieval instruction. BGE-base uses mean pooling to match the experiments. ColBERT preserves the experiment runner's raw-text tokenization and masked mean-MaxSim scoring. MiniLM uses 512-token paired inputs in float32.

Main dense runs use a 256-token limit. Ablation variants and controls use 512 tokens for queries/candidates and 256 for corpus passages, preserving the recorded corpus cache settings; `--corpus-max-length` makes this distinction explicit. Qwen, BGE-M3, and main CQA dense runs use bfloat16; ColBERT and other main runs use float32. Precision and batch size can affect the greedy search trajectory.

Success means **NONSENSE score > QRP score** and is saved as a fraction. Corpus rank is `1 + count(corpus_score > candidate_score)`. Matched-random controls use the optimized string's accepted-edit count. BM25 diagnostics use the corpus IDF and length statistics; dictionary-word counts use the original fixed common-word list in `nonsense/controls.py`.

Use `--cache-dir` and `--output-root` to change paths, or `--encode-batch-size` and `--candidate-batch-size` to reduce GPU memory use. `--input-csv` also supports controls, transfer, and lexical analysis of a run's `final_results_per_query.csv`, with its adjacent `config.json`. See `python -m nonsense --help` for all options.

</details>

## Citation

```bibtex
@article{gupta2026nonsense,
  title={NONSENSE: Non-Semantic Strings Expose Semanticity Gaps in Dense Retrieval},
  author={Gupta, Ankit},
  journal={arXiv preprint arXiv:2611.22353},
  year={2026}
}
```

## License

[MIT](LICENSE). Models and datasets retain their respective licenses.
