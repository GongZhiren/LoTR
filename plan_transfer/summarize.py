"""Compute equal-task scores for Plan-and-Solve on the shared evaluation set."""
import csv
from pathlib import Path
from statistics import fmean

MODELS = ["llama", "mixtral", "qwen32", "llama70", "qwen"]
TASKS = {"qasc", "scienceqa_text", "boolq", "drop"}


def summarize(filename):
    with filename.open(encoding="utf-8") as stream:
        cells = list(csv.DictReader(stream))
    if len(cells) != len(MODELS) * len(TASKS):
        raise ValueError("Expected five backbones and four tasks")
    results = {}
    for name in MODELS:
        rows = [r for r in cells if r["model"] == name]
        if len(rows) != 4 or {r["dataset"] for r in rows} != TASKS:
            raise ValueError(f"Incomplete or repeated task for {name}")
        for row in rows:
            metric = "answer_f1" if row["dataset"] == "drop" else "accuracy"
            if (int(row["questions"]), row["procedure"], row["metric"]) != (200, "plan_and_solve", metric):
                raise ValueError("Inconsistent panel")
            if abs(float(row["lotr_pct"]) - float(row["identity_pct"]) - float(row["delta_pp"])) > 1e-8:
                raise ValueError("Inconsistent score difference")
        a, b, x, y = (fmean(float(r[k]) for r in rows) for k in [
            "identity_pct", "lotr_pct", "identity_completion_tokens", "lotr_completion_tokens"
        ])
        results[name] = (a, b, b - a, 100 * (y / x - 1))
    results["transfer"] = tuple(fmean(col) for col in zip(*(results[m] for m in MODELS[1:])))
    return results


if __name__ == "__main__":
    print("Model         Identity     LoTR      Gain    Tokens")
    for key, (a, b, gain, tokens) in summarize(Path(__file__).with_name("shared_ps.csv")).items():
        print(f"{key:<13} {a:8.2f} {b:8.2f} {gain:+9.2f} {tokens:+8.2f}%")


def plan_contributions(filename):
    from compare_plans import TASKS as ORDER, summarize as combine

    with filename.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(MODELS) * len(ORDER):
        raise ValueError("Expected one breakdown per model and task")
    values = {}
    for model in MODELS:
        results = {r["dataset"]: [int(r["different"]), int(r["identical"]),
                                  float(r["different_pp"]), float(r["identical_pp"])]
                   for r in rows if r["model"] == model}
        if any(v[0] + v[1] != 200 for v in results.values()):
            raise ValueError(f"Incorrect task size for {model}")
        values[model] = combine(results)
    return values


if __name__ == "__main__":
    print("\nModel         Different  Identical   Different pp   Identical pp")
    changes = plan_contributions(Path(__file__).with_name("plan_agreement.csv"))
    for label, (d, s, a, b) in changes.items():
        print(f"{label:<13} {d:>9} {s:>10} {a:>+14.2f} {b:>+14.2f}")
