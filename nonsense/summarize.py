"""Summarize completed runs: python -m nonsense.summarize outputs/runs."""

import argparse
import csv
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--snapshots", action="store_true", help="Export optimization-budget curves"
    )
    mode.add_argument(
        "--analyses",
        action="store_true",
        help="Combine control, transfer, lexical or MiniLM summaries",
    )
    args = parser.parse_args()
    rows = []
    if args.analyses:
        for path in sorted(args.root.rglob("summary.csv")):
            with path.open() as handle:
                rows.extend(
                    dict(r, analysis=str(path.parent)) for r in csv.DictReader(handle)
                )
    for marker in [] if args.analyses else sorted(args.root.rglob("complete.json")):
        metrics = json.loads((marker.parent / "aggregate_metrics.json").read_text())
        config = json.loads((marker.parent / "config.json").read_text())
        with (marker.parent / "snapshot_aggregate_metrics.csv").open() as handle:
            snapshots = list(csv.DictReader(handle))
        if args.snapshots:
            rows.extend(
                dict(
                    r,
                    dataset=metrics["dataset"],
                    model=metrics["model_key"],
                    seed=metrics["seed"],
                    run=str(marker.parent),
                )
                for r in snapshots
            )
            continue
        with (marker.parent / "final_results_per_query.csv").open() as handle:
            per_query = list(csv.DictReader(handle))
        import numpy as np

        margins = [float(r["dense_score"]) - float(r["qrp_score"]) for r in per_query]
        rows.append(
            {
                "dataset": metrics["dataset"],
                "model": metrics["model_key"],
                "seed": metrics["seed"],
                "queries": metrics["num_queries"],
                **{
                    key: config[key]
                    for key in (
                        "length_chars",
                        "max_length",
                        "freeze_spaces",
                        "init_mode",
                        "alphabet_mode",
                    )
                },
                "corpus_max_length": config.get("corpus_max_length", 0)
                or config["max_length"],
                "corpus_size": metrics["corpus_size"],
                "generations": metrics["generations"],
                "qrp_score": metrics["mean_qrp_score"],
                "nonsense_score": metrics["mean_score"],
                "success_rate": metrics["success_rate_vs_qrp"],
                "median_rank": metrics["median_rank"],
                "median_margin": float(np.median(margins)),
                "margin_q25": float(np.quantile(margins, 0.25)),
                "margin_q75": float(np.quantile(margins, 0.75)),
                "mean_curve_overtake_step": next(
                    (
                        r["generation"]
                        for r in snapshots
                        if float(r["mean_score"]) > float(r["mean_qrp_score"])
                    ),
                    "",
                ),
                "run": str(marker.parent),
            }
        )
    if not rows:
        parser.error(f"No completed runs found under {args.root}")
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(dict.fromkeys(key for row in rows for key in row))
    )
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
