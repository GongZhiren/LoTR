"""Group paired PS answers by whether the solver received the same plan text."""

import argparse
import json
from pathlib import Path
from statistics import fmean

TASKS = ("qasc", "scienceqa_text", "boolq", "drop")


def read(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def compare(pairs, decode):
    counts = [0, 0]
    contributions = [0.0, 0.0]
    seen = set()
    model = None
    for left, right in pairs:
        for key in ("id", "input_digest", "dataset", "seed", "gold", "settings", "model_key"):
            if left[key] != right[key]:
                raise ValueError(f"Unmatched {key}")
        model = model or left["model_key"]
        identity = (left["dataset"], left["id"])
        if model != left["model_key"] or identity in seen:
            raise ValueError("Mixed models or repeated input")
        seen.add(identity)
        plans = []
        for row, arm in ((left, "identity"), (right, "lotr")):
            if row["arm"] != arm or row["paradigm"] != "plan_and_solve" or len(row["segments"]) != 2:
                raise ValueError("Expected a paired two-stage Plan-and-Solve run")
            plans.append(decode(row["segments"][0]["completion_ids"]).strip())
        same = int(plans[0] == plans[1])
        counts[same] += 1
        contributions[same] += right["score"] - left["score"]
    if not seen:
        raise ValueError("No paired predictions")
    return counts + [100 * v / len(seen) for v in contributions]


def summarize(results):
    if set(results) != set(TASKS):
        raise ValueError("Expected all four tasks")
    return [fun(r[i] for r in results.values()) for i, fun in enumerate((sum, sum, fmean, fmean))]


def main():
    import yaml
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output folder from reproduce.sh")
    parser.add_argument("--checkpoint", help="Local directory containing the matching tokenizer")
    args = parser.parse_args()
    spec = Path(__file__).resolve().parents[1] / "configs/models.yaml"
    models = yaml.safe_load(spec.read_text(encoding="utf8"))["models"]
    results = {}
    tokenizer = None
    for task in TASKS:
        sides = [read(args.run / f"{task}-{arm}.jsonl") for arm in ("identity", "lotr")]
        if tokenizer is None:
            key = sides[0][0]["model_key"]
            cfg = models[key]
            tokenizer = AutoTokenizer.from_pretrained(
                args.checkpoint or cfg["checkpoint"],
                revision=None if args.checkpoint else cfg["revision"],
            )
        if any(len(side) != 200 or any(r["dataset"] != task or r["model_key"] != key
                                      for r in side) for side in sides):
            raise ValueError(f"Expected 200 matched questions for {task}")
        results[task] = compare(zip(*sides, strict=True),
                                lambda ids: tokenizer.decode(ids, skip_special_tokens=True))
    print("Group            Different  Identical   Different pp   Identical pp")
    for label, (d, s, a, b) in {**results, "Overall": summarize(results)}.items():
        print(f"{label:<16} {d:>9} {s:>10} {a:>+14.2f} {b:>+14.2f}")


if __name__ == "__main__":
    main()
