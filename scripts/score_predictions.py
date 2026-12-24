#!/usr/bin/env python3
"""Rescore matched predictions and average cells equally within each model."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from lotr.scoring import score_prediction


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def aggregate(
    records,
    tests=None,
    allow_code=False,
    single_arm=False,
    reference_arm="identity",
    legacy_open=False,
):
    cells = defaultdict(dict)
    contracts = {}
    for r in records:
        model, program, dataset, arm, uid = (
            r[k] for k in ("model_key", "paradigm", "dataset", "arm", "id")
        )
        cell = (model, program, dataset)
        key = (*cell, arm)
        if uid in cells[key]:
            raise ValueError(f"duplicate {key} item {uid}")
        protocol = r["protocol"]
        count = r.get("choice_count", 8 if dataset == "qasc" else 0)
        if dataset == "qasc" and (protocol != "extended-options" or count != 8):
            raise ValueError("QASC requires the full eight-option protocol")
        contract = (
            r["input_digest"],
            r["gold"],
            r["task_type"],
            r["seed"],
            r["settings"],
            protocol,
            count,
        )
        if contracts.setdefault((*cell, uid), contract) != contract:
            raise ValueError(f"unmatched input, seed or settings for {cell} item {uid}")
        reference = (tests or {}).get(uid, {})
        if r["task_type"] == "code_generation":
            if not allow_code or not reference.get("tests"):
                raise ValueError(
                    "HumanEval requires --data and --allow-code-execution inside an isolated environment"
                )
            import hashlib

            value = json.dumps(
                [
                    reference["question"].strip(),
                    reference.get("choices"),
                    reference["tests"],
                    reference.get("entry_point"),
                ],
                ensure_ascii=False,
            )
            if hashlib.sha256(value.encode()).hexdigest() != r["input_digest"]:
                raise ValueError(f"HumanEval test data changed for {uid}")
        score = score_prediction(
            r["prediction"],
            task_type=r["task_type"],
            gold=r["gold"],
            choice_count=count,
            legacy_open=legacy_open,
            tests=reference.get("tests"),
            entry_point=reference.get("entry_point"),
        )
        cells[key][uid] = (score.value, r["completion_tokens"])
    if not cells:
        raise ValueError("no predictions")
    result = []
    groups = defaultdict(list)
    for (model, program, dataset, arm), items in sorted(cells.items()):
        if not single_arm:
            ref = cells.get((model, program, dataset, reference_arm))
            if not ref or items.keys() != ref.keys():
                raise ValueError(
                    f"missing or unmatched {reference_arm} predictions for {model}/{program}/{dataset}"
                )
        row = dict(
            model=model,
            paradigm=program,
            dataset=dataset,
            arm=arm,
            n=len(items),
            score_pct=100 * fmean(x[0] for x in items.values()),
            mean_completion_tokens=fmean(x[1] for x in items.values()),
        )
        result.append(row)
        groups[model, arm].append(row)
    summary = []
    for (model, arm), rows in sorted(groups.items()):
        if not single_arm:
            paired = groups.get((model, reference_arm), [])
            if [(x["paradigm"], x["dataset"]) for x in rows] != [
                (x["paradigm"], x["dataset"]) for x in paired
            ]:
                raise ValueError(
                    "arms cover different cells; score each matched panel separately"
                )
            if len({k[1] for k in groups if k[0] == model}) < 2:
                raise ValueError(
                    "one arm only; pass --single-arm to summarize it without comparison"
                )
        macro = fmean(x["score_pct"] for x in rows)
        stats = dict(
            model=model,
            arm=arm,
            cells=len(rows),
            macro_pct=macro,
            mean_completion_tokens=fmean(x["mean_completion_tokens"] for x in rows),
        )
        if not single_arm:
            base = fmean(x["score_pct"] for x in paired)
            stats.update(
                delta_pp=macro - base,
                relative_pct=100 * (macro - base) / base if base else None,
            )
            if reference_arm != "identity":
                stats["reference_arm"] = reference_arm
        summary.append(stats)
    return dict(cells=result, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument(
        "--data",
        nargs="+",
        type=Path,
        default=[],
        help="HumanEval JSONL containing tests",
    )
    parser.add_argument("--allow-code-execution", action="store_true")
    parser.add_argument(
        "--single-arm",
        action="store_true",
        help="report scores without paired comparisons",
    )
    parser.add_argument(
        "--reference",
        choices=("identity", "shuffle"),
        default="identity",
        help="reference arm for paired differences (shuffle for the layout panel)",
    )
    parser.add_argument(
        "--legacy-open",
        action="store_true",
        help="Retain a repeated final-answer label in open QA for comparison.",
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    tests = {}
    for path in args.data:
        for r in read_jsonl(path):
            if r.get("tests"):
                if str(r["id"]) in tests:
                    raise ValueError("duplicate test ID")
                tests[str(r["id"])] = r
    report = aggregate(
        (r for p in args.records for r in read_jsonl(p)),
        tests,
        args.allow_code_execution,
        args.single_arm,
        args.reference,
        legacy_open=args.legacy_open,
    )
    report["open_answer_rule"] = "legacy" if args.legacy_open else "single-label"
    for row in report["cells"]:
        print("{model} {paradigm} {dataset} {arm} n={n} {score_pct:.3f}%".format(**row))
    for row in report["summary"]:
        print(
            "{model} {arm} macro {macro_pct:.3f}% ({cells} cells)".format(**row),
            f"{row['delta_pp']:+.3f} pp" if "delta_pp" in row else "",
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("x", encoding="utf-8") as out:
            print(json.dumps(report, indent=2), file=out)


if __name__ == "__main__":
    main()
