"""Rescore three matched Self-Consistency draws on one panel."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import yaml

from lotr.generation import sample_seed
from lotr.scoring import normalize_open_answer, score_prediction
from run_panel import MODELS
from run_paradigm import vote_parser
from score_predictions import aggregate, read_jsonl


def check_record(row, model, dataset, arm, uid, seed, settings):
    if (
        row["model_key"] != model
        or row["arm"] != arm
        or row["dataset"] != dataset
        or row["id"] != uid
        or row["paradigm"] != "self_consistency"
        or row["seed"] != sample_seed(uid, seed)
        or row["settings"] != settings
        or row["generation_calls"] != settings["num_samples"]
    ):
        raise ValueError(f"unexpected run for {model}/{dataset}/{arm}/{uid}, seed {seed}")


def collect(runs, model, on_accuracy_pair=None, *, qwen_extra=False, scale=False, on_drop=None):
    if qwen_extra and scale:
        raise ValueError("Select only one evaluation panel")
    config = yaml.safe_load(Path("configs/paper_panels.yaml").read_text())
    panel = config["scale_panel" if scale else "shared_panel"]
    if scale and model not in {MODELS[key] for key in panel["models"]}:
        raise ValueError("The scale panel requires qwen32 or llama70")
    splits = json.loads(Path("configs/splits.json").read_text())
    params = yaml.safe_load(Path("configs/paradigms.yaml").read_text())
    if qwen_extra:
        if model != MODELS["qwen"]:
            raise ValueError("The additional tasks use Qwen2.5 14B")
        datasets = {"mmlu": "accuracy", "codah": "accuracy"}
        sources = {"mmlu": "qwen", "codah": "mixtral"}
    else:
        datasets = panel["datasets"]
        sources = dict.fromkeys(datasets, "scale" if scale else "shared")
    inputs = {}
    for seed in panel["sampling_seeds"]:
        for d, metric in datasets.items():
            key = splits["panels"][sources[d]][d]
            ids = splits["selections"][key]["items"]
            count = panel["questions_per_task"]
            n = count[d] if scale else count
            if qwen_extra:
                ids = ids[:n]
            if len(ids) != n:
                raise ValueError(f"Expected {n} questions for {d}")
            settings = dict(
                params["paradigms"]["self_consistency"],
                vote_choice_parser=vote_parser(model, d, shared=True),
            )
            records = []
            for arm in ("identity", "lotr"):
                path = runs / str(seed) / f"{d}-self_consistency-{arm}.jsonl"
                for row, (uid, _) in zip(read_jsonl(path), ids, strict=True):
                    check_record(row, model, d, arm, uid, seed, settings)
                    content = row["input_digest"], row["gold"], row["task_type"]
                    if inputs.setdefault((d, uid), content) != content:
                        raise ValueError(f"input changed for {d}/{uid}")
                    records.append(row)
            cells = {v["arm"]: v for v in aggregate(records)["cells"]}
            if d == "drop" and on_drop:
                on_drop(records)
            if on_accuracy_pair and metric == "accuracy":
                n = len(ids)
                for a, b in zip(records[:n], records[n:], strict=True):
                    on_accuracy_pair((seed, d, a["id"]), a, b)
            yield dict(
                sampling_seed=seed,
                dataset=d,
                paradigm=panel["paradigm"],
                questions=len(ids),
                metric=metric,
                identity_pct=cells["identity"]["score_pct"],
                lotr_pct=cells["lotr"]["score_pct"],
                identity_completion_tokens=cells["identity"]["mean_completion_tokens"],
                lotr_completion_tokens=cells["lotr"]["mean_completion_tokens"],
            )


def summarize(rows):
    def avg(key):
        return fmean(r[key] for r in rows)

    base, routed = avg("identity_pct"), avg("lotr_pct")
    tokens = avg("lotr_completion_tokens") / avg("identity_completion_tokens")
    return dict(identity=base, lotr=routed, delta_pp=routed - base, token_pct=100 * (tokens - 1))


def label_comparison(rows, drop_records):
    """Compare the two extraction rules without changing a vote or reference."""
    if not drop_records:
        raise ValueError("No DROP records")
    report = {}
    pairs = {}
    kept = {"identity": [], "lotr": []}
    for r in drop_records:
        if r["task_type"] != "multihop_qa":
            raise ValueError("Expected an open answer")
        args = {"task_type": r["task_type"], "gold": r["gold"]}
        old = score_prediction(r["prediction"], legacy_open=True, **args)
        new = score_prediction(r["prediction"], **args)
        arm = r["arm"]
        key = (r["seed"], r["id"])
        correct = normalize_open_answer(new.parsed) == normalize_open_answer(r["gold"])
        if arm in pairs.setdefault(key, {}):
            raise ValueError("Duplicate DROP prediction")
        pairs[key][arm] = (correct, old.value)
        counts = report.setdefault(arm, {"n": 0, "repetitions": 0, "exact": 0})
        counts["n"] += 1
        counts["repetitions"] += new.parsed != old.parsed
        counts["exact"] += correct
        kept[arm].append(old.value)
    if any(p.keys() != kept.keys() for p in pairs.values()):
        raise ValueError("Unpaired DROP prediction")
    same = [
        (p["identity"][1], p["lotr"][1])
        for p in pairs.values()
        if p["identity"][0] and p["lotr"][0]
    ]
    report["both_exact"] = len(same)
    report["keep_favors_identity"] = sum(x > y for x, y in same)
    report["keep_favors_lotr"] = sum(y > x for x, y in same)
    # DROP has the same question count at each seed and carries a quarter of the mean.
    old_drop = 100 * (fmean(kept["lotr"]) - fmean(kept["identity"]))
    selected = [r for r in rows if r["dataset"] == "drop"]
    if len(pairs) != sum(int(r["questions"]) for r in selected):
        raise ValueError("DROP count differs from the summary")
    new_drop = summarize(selected)["delta_pp"]
    report["remove_pp"] = summarize(rows)["delta_pp"]
    report["keep_pp"] = report["remove_pp"] + (old_drop - new_drop) * len(selected) / len(rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--runs", type=Path, required=True, help="contains 42/, 43/ and 44/")
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--compare-labels", action="store_true",
        help="Compare four-task gains and DROP exact matches on the same votes.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--scale", action="store_true",
        help="summarize the 1,000-question Qwen3 32B or Llama 70B evaluation",
    )
    group.add_argument(
        "--qwen-extra", action="store_true",
        help="summarize the two Qwen2.5 14B appendix tasks separately from the shared tasks",
    )
    args = parser.parse_args()
    if args.qwen_extra and args.model != "qwen":
        parser.error("--qwen-extra requires --model qwen")
    if args.scale and args.model not in ("qwen32", "llama70"):
        parser.error("--scale requires --model qwen32 or llama70")
    if args.qwen_extra and args.compare_labels:
        parser.error("The extra Qwen tasks do not include DROP")
    drop_records = []
    rows = list(collect(
        args.runs, MODELS[args.model], qwen_extra=args.qwen_extra, scale=args.scale,
        on_drop=drop_records.extend if args.compare_labels else None,
    ))
    if args.csv:
        with args.csv.open("x", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    for seed in sorted({r["sampling_seed"] for r in rows}):
        print(seed, summarize([r for r in rows if r["sampling_seed"] == seed]))
    if args.qwen_extra:
        for dataset in ("mmlu", "codah"):
            print(dataset, summarize([r for r in rows if r["dataset"] == dataset]))
    print("Mean", summarize(rows))
    if args.compare_labels:
        print("Answer labels", json.dumps(label_comparison(rows, drop_records)))


if __name__ == "__main__":
    main()
