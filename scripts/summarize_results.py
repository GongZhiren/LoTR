"""Recompute the main, shared and state-count results from the bundled CSVs."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name: str, size: int) -> list[dict[str, str]]:
    with (ROOT / name).open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    keys = {(r["dataset"], r["paradigm"]) for r in rows}
    if len(rows) != size or len(keys) != size:
        raise ValueError(f"Expected {size} distinct cells in {name}")
    return rows


def mean(rows, column: str) -> float:
    return fmean(float(row[column]) for row in rows)


def gain(rows, baseline, method) -> str:
    """Absolute and relative changes of the same task-balanced mean."""
    left, right = mean(rows, baseline), mean(rows, method)
    if left <= 0:
        raise ValueError("A positive baseline mean is required for a relative gain.")
    delta = right - left
    return f"{left:.2f} -> {right:.2f} ({delta:+.2f} pp, {100 * delta / left:+.2f}%)"


def comparison(rows, field="pct") -> str:
    if field == "pct":
        return gain(rows, "identity_pct", "lotr_pct")
    left = mean(rows, "identity_" + field)
    right = mean(rows, "lotr_" + field)
    relative = 100 * (right - left) / left
    return f"{left:.1f} -> {right:.1f} ({relative:+.2f}%)"


def main() -> None:
    primary = read("llama/main.csv", 64)
    print("Llama 3.1 8B | 8 tasks x 8 procedures")
    print("Mean score        ", comparison(primary))
    print("Completion tokens ", comparison(primary, "completion_tokens"))
    held_out = [r for r in primary if r["dataset"] not in {"mmlu", "folio"}]
    print("Six held-out tasks", comparison(held_out))
    for procedure in dict.fromkeys(r["paradigm"] for r in primary):
        print(f"{procedure:18s}", comparison([r for r in primary if r["paradigm"] == procedure]))
    print("\nSelf-Consistency | 200 questions per task, three seeds")
    for model, label in [
        ("llama", "Llama 3.1 8B"),
        ("qwen", "Qwen2.5 14B"),
        ("mixtral", "Mixtral 8x7B"),
        ("qwen32", "Qwen3 32B"),
        ("llama70", "Llama 3.1 70B"),
    ]:
        rows = read(model + "/shared.csv", 4)
        gains = [float(r["lotr_pct"]) - float(r["identity_pct"]) for r in rows]
        wins = sum(g > 0 for g in gains)
        losses = sum(g < 0 for g in gains)
        ties = len(gains) - wins - losses
        print(f"{label:18s}", comparison(rows), f" W/T/L {wins}/{ties}/{losses}")
        print("Completion tokens ", comparison(rows, "completion_tokens"))
    print("\nSelf-Consistency | 1,000 questions, four equally weighted tasks, three seeds")
    for model, label in [("qwen32", "Qwen3 32B"), ("llama70", "Llama 3.1 70B")]:
        print(f"{label:18s}", comparison(read(model + "/scale.csv", 4)))
    states = read("llama/state_count.csv", 12)
    print("\nLlama 3.1 8B | 3 tasks x 4 procedures")
    print("Identity to six states", gain(states, "identity_pct", "k6_pct"))
    print("One to six states     ", gain(states, "k1_pct", "k6_pct"))
    layout = read("llama/layout.csv", 12)
    print("\nHead layout | 4 tasks x 3 procedures")
    print("Shuffled to learned", gain(layout, "shuffle_pct", "matched_pct"))
    for procedure in dict.fromkeys(r["paradigm"] for r in layout):
        group = [r for r in layout if r["paradigm"] == procedure]
        print(f"{procedure:18s}", gain(group, "shuffle_pct", "matched_pct"))
    matching = read("llama/matching.csv", 4)
    print("\nState assignment | Self-Refine")
    print("Identity to learned ", gain(matching, "identity_pct", "matched_pct"))
    print("Identity to permuted", gain(matching, "identity_pct", "mismatch_pct"))


if __name__ == "__main__":
    main()
