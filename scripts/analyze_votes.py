"""Count paired Self-Consistency corrections and losses on the accuracy tasks."""

import argparse
from pathlib import Path

from lotr.scoring import score_prediction, vote_key
from run_panel import MODELS
from summarize_shared import collect


def decision(a, b):
    def correct(row):
        return score_prediction(
            row["prediction"],
            task_type=row["task_type"],
            gold=row["gold"],
            choice_count=row["choice_count"],
        ).correct

    unanimous = None
    if "details" in a:
        votes = [
            vote_key(
                text,
                a["task_type"],
                a["settings"]["vote_choice_parser"],
                choice_count=a["choice_count"],
            )
            for text in a["details"]["candidates"]
        ]
        if len(votes) != 3 or votes != a["details"]["vote_keys"]:
            raise ValueError("unexpected Identity votes")
        unanimous = len(set(votes)) == 1
    return {
        "active": b["routing_updates"] > 0,
        "unanimous": unanimous,
        "before": bool(correct(a)),
        "after": bool(correct(b)),
        "input": (a["input_digest"], a["gold"]),
    }


def counts(items):
    up = sum(not x["before"] and x["after"] for x in items)
    lost = sum(x["before"] and not x["after"] for x in items)
    return {
        "pairs": len(items),
        "active": sum(x["active"] for x in items),
        "identity_correct": sum(x["before"] for x in items),
        "corrected": up,
        "lost": lost,
        "net": up - lost,
        "lotr_correct": sum(x["after"] for x in items),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument(
        "--qwen-extra", action="store_true",
        help="count final-answer changes on the two Qwen2.5 14B appendix tasks",
    )
    args = parser.parse_args()
    if args.qwen_extra and args.models != ["qwen"]:
        parser.error("--qwen-extra requires --models qwen")
    panels = {}
    for name in args.models:
        panel = {}

        def save(key, a, b):
            panel[key] = decision(a, b)

        list(collect(args.runs / name, MODELS[name], on_accuracy_pair=save,
                     qwen_extra=args.qwen_extra))
        if args.qwen_extra:
            for task in ("mmlu", "codah"):
                print(task, counts([v for (_, d, _), v in panel.items() if d == task]))
        panels[name] = panel
        print(name, counts(panel.values()))
        if any(v["unanimous"] is None for v in panel.values()):
            print("  Agreement breakdown requires candidate records for every vote.")
            continue
        for unanimous in (True, False):
            group = [v for v in panel.values() if v["unanimous"] == unanimous]
            print("  unanimous" if unanimous else "  split", counts(group))

    if len(panels) > 1:
        rows = list(panels.values())
        shared = []
        if any(p.keys() != rows[0].keys() for p in rows[1:]):
            raise ValueError("model panels have different questions")
        for key, item in rows[0].items():
            if any(p[key]["input"] != item["input"] for p in rows[1:]):
                raise ValueError("model panels have different inputs")
            if all(p[key]["active"] for p in rows):
                shared.append(key)
        for name, panel in panels.items():
            print(name, "active on all selected models", counts([panel[k] for k in shared]))


if __name__ == "__main__":
    main()
