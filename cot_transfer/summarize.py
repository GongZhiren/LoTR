"""Print score differences in points and relative gains in percent from the bundled result tables."""

import csv
import json
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parent / "results"
MODELS = ("llama", "qwen", "mixtral", "qwen32", "llama70")
PANELS = {
    "shared": {"qasc": 200, "scienceqa_text": 200, "boolq": 200, "drop": 200},
    "replication": {"qasc": 200, "scienceqa_text": 200, "boolq": 200, "drop": 200},
}


def scores(panel):
    expected = PANELS[panel]
    procedures = ["chain_of_thought"]
    if panel == "shared":
        procedures.append("self_consistency")
    with (RESULTS / f"{panel}.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(MODELS) * len(expected) * len(procedures):
        raise ValueError(f"Unexpected row count for {panel}")
    for procedure in procedures:
        for model in MODELS:
            cells = [r for r in rows if r["model"] == model and r["procedure"] == procedure]
            if {r["dataset"]: int(r["questions"]) for r in cells} != expected:
                raise ValueError(f"Unexpected task coverage for {model} on {panel}")
            by_metric = {"accuracy": [], "answer_f1": []}
            for row in cells:
                delta = float(row["lotr_pct"]) - float(row["identity_pct"])
                if abs(delta - float(row["delta_pp"])) > 1e-8:
                    raise ValueError(f"Inconsistent gain for {model} on {row['dataset']}")
                expected_metric = "answer_f1" if row["dataset"] == "drop" else "accuracy"
                if row["metric"] != expected_metric:
                    raise ValueError(f"Unexpected metric for {model} on {row['dataset']}")
                by_metric[row["metric"]].append(delta)
            tokens = [fmean(float(r[f"{arm}_completion_tokens"]) for r in cells)
                      for arm in ("identity", "lotr")]
            gain = fmean(float(r["delta_pp"]) for r in cells)
            yield procedure, model, by_metric, gain, 100 * (tokens[1] / tokens[0] - 1)


def show(values):
    return f"{fmean(values):+.2f}" if values else "  --"


def transfer_summary():
    """Return accuracy, DROP F1 and four-task gain for SC and greedy CoT."""
    panels = {}
    for panel in ("shared", "replication"):
        for procedure, model, groups, gain, _ in scores(panel):
            if len(groups["accuracy"]) != 3 or len(groups["answer_f1"]) != 1:
                raise ValueError(f"Expected three accuracies and one DROP F1 for {model}")
            panels[panel, procedure, model] = (
                fmean(groups["accuracy"]), groups["answer_f1"][0], gain
            )
    summary = {}
    for model in MODELS:
        sc = panels["shared", "self_consistency", model]
        cot = tuple(
            fmean(pair)
            for pair in zip(
                panels["shared", "chain_of_thought", model],
                panels["replication", "chain_of_thought", model],
                strict=True,
            )
        )
        summary[model] = sc + cot
    summary["transfer"] = tuple(
        fmean(summary[model][j] for model in MODELS if model != "llama")
        for j in range(6)
    )
    return summary


def paper_comparison():
    """Return each procedure's gains in accuracy, DROP F1 and four-task mean."""
    scores = transfer_summary()
    with (RESULTS.parents[1] / "plan_transfer/shared_ps.csv").open(encoding="utf8") as handle:
        plans = list(csv.DictReader(handle))
    if len(plans) != 4 * len(MODELS):
        raise ValueError("Expected four PS tasks for each of five models")
    for model in MODELS:
        rows = [r for r in plans if r["model"] == model]
        if len(rows) != 4 or {r["dataset"] for r in rows} != set(PANELS["shared"]):
            raise ValueError(f"Missing or duplicated PS task for {model}")
        deltas = {}
        for r in rows:
            task = r["dataset"]
            expected = "answer_f1" if task == "drop" else "accuracy"
            if (r["metric"], r["procedure"], int(r["questions"])) != (expected, "plan_and_solve", 200):
                raise ValueError(f"Unexpected PS settings for {model} on {task}")
            delta = float(r["lotr_pct"]) - float(r["identity_pct"])
            if abs(delta - float(r["delta_pp"])) > 1e-8:
                raise ValueError(f"Inconsistent PS gains for {model} on {task}")
            deltas[task] = delta
        scores[model] += (fmean(v for k, v in deltas.items() if k != "drop"),
                          deltas["drop"], fmean(deltas.values()))
    scores["transfer"] = tuple(fmean(scores[k][j] for k in MODELS if k != "llama")
                               for j in range(9))
    return scores


def figure_summary(entries):
    """Return the five-model means and the counts of improved model-strategy pairs."""
    all_five = tuple(fmean(entries[m][j] for m in MODELS) for j in range(9))
    counts = {}
    for label, names in (("all_five", MODELS), ("transfer", [m for m in MODELS if m != "llama"])):
        wins = sum(entries[m][j] > 0 for m in names for j in (5, 8, 2))
        counts[label] = (wins, 3 * len(names))
    return all_five, counts


def relative_change(rows, quantity="pct"):
    """Percent change of the mean, with one equal weight per row."""
    identity, lotr = (fmean(float(r[f"{arm}_{quantity}"]) for r in rows)
                      for arm in ("identity", "lotr"))
    if identity <= 0:
        raise ValueError("Relative gain requires a positive Identity mean.")
    return 100 * (lotr - identity) / identity


def figure_gains():
    """Return Figure 1 task gains, token changes and within-model relative gains."""
    def read_rows(path):
        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    root = RESULTS.parents[1]
    main = read_rows(root / "results/llama/main.csv")
    tasks = {}
    procedures = {row["paradigm"] for row in main}
    if len(main) != 64 or len(procedures) != 8:
        raise ValueError("Expected eight tasks and eight procedures for Llama 8B.")
    for task in dict.fromkeys(row["dataset"] for row in main):
        group = [r for r in main if r["dataset"] == task]
        if len(group) != 8 or {r["paradigm"] for r in group} != procedures:
            raise ValueError(f"Missing or duplicate procedure for {task}")
        tasks[task] = relative_change(group), relative_change(group, "completion_tokens")

    # Equal numbers of questions per task and equal weights for the two CoT sets.
    shared = read_rows(RESULTS / "shared.csv")
    second = read_rows(RESULTS / "replication.csv")
    plans = read_rows(root / "plan_transfer/shared_ps.csv")
    sources = {"chain_of_thought": (shared, second),
               "plan_and_solve": (plans,), "self_consistency": (shared,)}
    gains = {}
    for model in MODELS:
        values = []
        for procedure, sets in sources.items():
            group = []
            for panel in sets:
                cells = [r for r in panel if r["model"] == model and r["procedure"] == procedure]
                if len(cells) != 4 or {r["dataset"]: int(r["questions"]) for r in cells} != PANELS["shared"]:
                    raise ValueError(f"Missing or duplicate task for {model} on {procedure}")
                group.extend(cells)
            values.append(relative_change(group))
        gains[model] = tuple(values)
    for label, models in (("all_five", MODELS), ("transfer", MODELS[1:])):
        gains[label] = tuple(fmean(gains[m][j] for m in models) for j in range(3))
    return tasks, gains


def controller_mib(model):
    bundle, key = {
        "llama": ("paper-v1", "llama_3_1_8b"), "qwen": ("paper-v1", "qwen_2_5_14b"),
        "mixtral": ("paper-v1", "mixtral_8x7b"), "qwen32": ("scale", "qwen32"),
        "llama70": ("scale", "llama70"),
    }[model]
    folder = RESULTS.parents[1] / "artifacts" / bundle
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    files = manifest["artifacts"][key]["files"]
    return sum((folder / key / name).stat().st_size for name in files) / 2**20


if __name__ == "__main__":
    for name in PANELS:
        print(f"\n{name.upper()}")
        print("Procedure          Model     Accuracy      F1   Overall    Tokens")
        for proc, key, groups, total, change in scores(name):
            print(f"{proc:<19}{key:<10}{show(groups['accuracy']):>8}"
                  f"{show(groups['answer_f1']):>8}{total:>+10.2f}{change:>+9.2f}%")
    print("\nTable 4. Gains over Identity in points. CoT averages two sets, PS uses the first, SC averages three seeds.")
    entries = paper_comparison()
    overall, counts = figure_summary(entries)
    print("Model      CoT Acc     F1   Mean  PS Acc     F1   Mean  SC Acc     F1   Mean     MiB")
    for name in (*MODELS, "all_five", "transfer"):
        values = overall if name == "all_five" else entries[name]
        size = f"{controller_mib(name):8.2f}" if name in MODELS else ""
        blocks = [f"{a:+8.2f}{f:+7.2f}{m:+7.2f}" for a, f, m in
                  (values[3:6], values[6:9], values[0:3])]
        print(f"{name:<10}" + "".join(blocks) + size)

    for label, (wins, total) in counts.items():
        print(f"{label}: {wins} of {total} model-strategy pairs improve.")

    tasks, gains = figure_gains()
    print("\nFigure 1 (center). Relative changes across eight procedures on Llama 8B.")
    print("Task                  Score      Tokens")
    for task, (gain, tokens) in tasks.items():
        print(f"{task:<17}{gain:>+9.2f}%{tokens:>+11.2f}%")
    print("\nFigure 1 (right). Relative gains over Identity, averaged after normalization within each model.")
    print("Model            CoT        PS        SC")
    for name, values in gains.items():
        print(f"{name:<11}" + "".join(f"{v:>+9.2f}%" for v in values))
