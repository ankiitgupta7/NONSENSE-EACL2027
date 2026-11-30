"""Run one experiment or a row of a reproducible experiment suite."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import ABLATIONS, Config, experiment_configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=[
            "main",
            "ablations",
            "colbert",
            "minilm",
            "controls",
            "transfer",
            "lexical",
            "all",
        ],
        help="Run a built-in experiment suite",
    )
    parser.add_argument(
        "--ablation", choices=list(ABLATIONS), help="Run one ablation variant"
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        help="Evaluate an existing result CSV with minilm, controls, transfer or lexical",
    )
    parser.add_argument(
        "--task", type=int, help="Zero-based job index; omit to run the entire suite"
    )
    parser.add_argument(
        "--list", action="store_true", help="Print resolved jobs without loading models"
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Cache models and datasets without running experiments",
    )
    for key, value in asdict(Config()).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=None
            )
        else:
            parser.add_argument(flag, type=type(value), default=None)
    args = vars(parser.parse_args())
    suite, task, list_only = args.pop("suite"), args.pop("task"), args.pop("list")
    prepare_only = args.pop("prepare")
    input_csv = args.pop("input_csv")
    ablation = args.pop("ablation")
    if input_csv is not None:
        if suite not in ("minilm", "controls", "transfer", "lexical"):
            parser.error("--input-csv requires minilm, controls, transfer or lexical")
        if prepare_only or list_only or task is not None:
            parser.error(
                "--input-csv cannot be combined with --prepare, --list or --task"
            )
        if not input_csv.is_file():
            parser.error(f"Input CSV does not exist: {input_csv}")
    overrides = {k: v for k, v in args.items() if v is not None}
    try:
        configs = experiment_configs(suite, ablation, **overrides)
    except ValueError as exc:
        parser.error(str(exc))
    if task is not None:
        if not 0 <= task < len(configs):
            parser.error(f"--task must be between 0 and {len(configs) - 1}")
        configs = [configs[task]]
    if list_only:
        print(json.dumps([asdict(cfg) for cfg in configs], indent=2))
        return
    if prepare_only:
        from .prepare import prepare

        prepare(configs, include_minilm=suite in ("all", "minilm"))
        return
    if suite == "all":
        parser.error(
            "--suite all is for --prepare or --list; run individual experiment suites afterward"
        )
    if input_csv is not None:
        from .analyses import analyze, minilm

        if suite == "minilm":
            minilm([], configs[0], input_csv=input_csv)
        elif suite in ("controls", "transfer", "lexical"):
            analyze(input_csv.parent, suite, configs[0], input_csv=input_csv)
        else:
            parser.error("--input-csv requires minilm, controls, transfer or lexical")
        return
    from .run import run

    paths = []
    for cfg in configs:
        path = run(cfg)
        paths.append(path)
        if suite in ("controls", "transfer", "lexical"):
            from .analyses import analyze

            analyze(path, suite, cfg)
    if suite == "minilm":
        from .analyses import minilm

        minilm(paths, configs[0])


if __name__ == "__main__":
    main()
