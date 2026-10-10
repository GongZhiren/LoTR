#!/usr/bin/env python3
"""Re-score ``run_paradigm.py`` records and report dataset and macro averages.

Scores are recomputed from the stored predictions with the benchmark-native
scorer. HumanEval records need the benchmark JSONL (``--data``) for the tests.
Per (paradigm, arm), the macro is the equal-weight mean over datasets.

    python scripts/score_predictions.py runs/*.jsonl --data data/humaneval.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lotr.scoring import dataset_macro, score_prediction


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument(
        "--data", nargs="*", default=[], type=Path, help="benchmark JSONLs with tests"
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    tests = {
        str(row["id"]): row
        for path in args.data
        for row in read_jsonl(path)
        if row.get("tests") is not None
    }
    cells: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for path in args.records:
        for record in read_jsonl(path):
            reference = tests.get(str(record["id"]), {})
            if record["task_type"] == "code_generation" and not reference:
                raise SystemExit(
                    f"no tests for HumanEval item {record['id']}; pass --data"
                )
            score = score_prediction(
                record["prediction"],
                task_type=record["task_type"],
                gold=record["gold"],
                tests=reference.get("tests"),
                entry_point=reference.get("entry_point"),
            )
            cells[(record["paradigm"], record["arm"], record["dataset"])].append(
                score.value
            )

    per_dataset = {key: sum(values) / len(values) for key, values in cells.items()}
    grouped: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for (paradigm, arm, dataset), value in sorted(per_dataset.items()):
        grouped[(paradigm, arm)][dataset] = value
        count = len(cells[(paradigm, arm, dataset)])
        print(f"{paradigm:18s} {arm:9s} {dataset:16s} n={count:4d} {100 * value:6.2f}")
    summary = []
    for (paradigm, arm), datasets in sorted(grouped.items()):
        macro = dataset_macro(datasets)
        count = len(datasets)
        print(f"{paradigm:18s} {arm:9s} {'MACRO':16s} k={count:4d} {100 * macro:6.2f}")
        summary.append(
            {"paradigm": paradigm, "arm": arm, "datasets": datasets, "macro": macro}
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
