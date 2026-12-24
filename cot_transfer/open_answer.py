"""Offline sensitivity of open-answer F1 to a repeated final-answer label."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from lotr.scoring import normalize_open_answer, score_prediction

def metrics(text, reference):
    """Score one selected completion with both treatments of the second label."""
    args = {"task_type": "multihop_qa", "gold": reference}
    new = score_prediction(text.strip(), **args)
    old = score_prediction(text.strip(), legacy_open=True, **args)
    return (
        new.value * 100,
        old.value * 100,
        int(old.parsed != new.parsed) * 100,
        int(normalize_open_answer(new.parsed) == normalize_open_answer(reference)),
    )


def summarize(paths):
    groups = defaultdict(dict)
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                r = json.loads(line)
                if r["task_type"] != "multihop_qa":
                    raise ValueError("Pass only open-answer prediction files.")
                key = tuple(r[k] for k in ("model_key", "dataset", "paradigm", "arm"))
                uid = r["id"], r["seed"]
                if uid in groups[key]:
                    raise ValueError(f"Duplicate item and seed for {key}")
                groups[key][uid] = metrics(r["prediction"], r["gold"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "model",
            "dataset",
            "paradigm",
            "arm",
            "n",
            "f1",
            "keep_label_f1",
            "repeated_label_pct",
            "exact_fraction",
        ]
    )
    for key, group in sorted(groups.items()):
        means = map(fmean, zip(*group.values()))
        writer.writerow([*key, len(group), *(f"{x:.9f}" for x in means)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    summarize(parser.parse_args().files)
