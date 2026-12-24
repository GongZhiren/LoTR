"""Paired DROP evaluation with a shared answer-format instruction."""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from cot_transfer import MODELS, prepare_data
from open_answer import metrics

HERE = Path(__file__).resolve().parent
CONDITIONS = ("standard", "concise")
ARMS = ("identity", "lotr")


def prepare(folder, source):
    spec = json.loads((HERE / "span_questions.json").read_text())
    instruction = (HERE / "instruction.txt").read_text().strip()
    default = folder / "standard.jsonl"
    if not source and default.exists():
        source = default
    dataset = (
        prepare_data.local_rows(source)
        if source
        else prepare_data.source_rows("drop", spec["split"])
    )
    rows = prepare_data.select(spec, dataset)
    panels = {
        "standard": rows,
        "concise": [
            dict(r, question=r["question"] + "\n\n" + instruction) for r in rows
        ],
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, items in panels.items():
        path = folder / (name + ".jsonl")
        if path.exists():
            if [json.loads(s) for s in path.read_text().splitlines()] != items:
                raise ValueError(f"Input changed in {path}")
        else:
            with path.open("x", encoding="utf-8") as out:
                for r in items:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
    return panels


def commands(args, model):
    for name in CONDITIONS:
        dest = args.output_dir / model / name
        paths = []
        for arm in ARMS:
            filename = dest / (arm + ".jsonl")
            paths.append(str(filename))
            cmd = [
                sys.executable,
                "scripts/run_paradigm.py",
                "--data",
                str(args.data_dir / (name + ".jsonl")),
                "--dataset",
                "drop",
                "--model-key",
                MODELS[model],
                "--paradigm",
                "chain_of_thought",
                "--output",
                str(filename),
            ]
            if arm == "identity":
                cmd.append("--identity")
            if args.checkpoint:
                cmd += ["--checkpoint", str(args.checkpoint)]
            yield cmd
        yield [
            sys.executable,
            "scripts/score_predictions.py",
            *paths,
            "--json-out",
            str(dest / "scores.json"),
        ]


def scores(folder, panels, model):
    from lotr.generation import sample_seed

    values = np.empty((2, 2, 400, 4))
    for i, name in enumerate(CONDITIONS):
        for j, arm in enumerate(ARMS):
            path = folder / model / name / (arm + ".jsonl")
            with path.open(encoding="utf-8") as stream:
                for k, (line, row) in enumerate(zip(stream, panels[name], strict=True)):
                    r = json.loads(line)
                    digest = hashlib.sha256(
                        json.dumps(
                            [row["question"], None, None, None], ensure_ascii=False
                        ).encode()
                    ).hexdigest()
                    expected = {
                        "id": row["id"],
                        "input_digest": digest,
                        "gold": row["answer"],
                        "model_key": MODELS[model],
                        "dataset": "drop",
                        "arm": arm,
                        "task_type": "multihop_qa",
                        "paradigm": "chain_of_thought",
                        "settings": {"temperature": 0, "max_new_tokens": 768},
                        "seed": sample_seed(row["id"], 42),
                    }
                    for field, value in expected.items():
                        if r[field] != value:
                            raise ValueError(f"{path}, row {k + 1}, unexpected {field}")
                    values[i, j, k] = metrics(r["prediction"], row["answer"])
    return values


def intervals(panels, effects):
    groups = defaultdict(list)
    for i, r in enumerate(panels["standard"]):
        passage = r["question"].rsplit("Question:", 1)[0]
        groups[" ".join(passage.lower().split())].append(i)
    idx = list(groups.values())
    if len(idx) != 157:
        raise ValueError("Unexpected passage count")
    sums = np.array([effects[ids].sum(axis=0) for ids in idx])
    size = np.array(list(map(len, idx)))
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(idx), size=(20000, len(idx)))
    weights = np.array([np.bincount(x, minlength=len(idx)) for x in draws], float)
    samples = (weights @ sums) / (weights @ size)[:, None]
    return np.percentile(samples, [2.5, 97.5], axis=0)


def report(panels, runs):
    changes = {}
    results = {}
    for model, v in runs.items():
        record = results[model] = {}
        for i, name in enumerate(CONDITIONS):
            record[name] = {
                arm: dict(
                    zip(
                        ("f1", "keep_label_f1", "repeated_label_pct"),
                        v[i, j, :, :3].mean(axis=0).tolist(),
                    )
                )
                for j, arm in enumerate(ARMS)
            }
            first, second = v[i]
            both = (first[:, 3] == 1) & (second[:, 3] == 1)
            record[name]["exact_counts"] = {
                "identity": int(first[:, 3].sum()),
                "lotr": int(second[:, 3].sum()),
                "both": int(both.sum()),
                "keep_favors_identity": int(
                    (both & (first[:, 1] > second[:, 1])).sum()
                ),
                "keep_favors_lotr": int((both & (first[:, 1] < second[:, 1])).sum()),
            }
        diff = v[:, 1] - v[:, 0]
        changes[model] = np.column_stack(
            [
                diff[0, :, 0],
                diff[1, :, 0],
                diff[1, :, 0] - diff[0, :, 0],
                diff[0, :, 1],
                diff[1, :, 1],
                diff[1, :, 1] - diff[0, :, 1],
            ]
        )
    if {"qwen32", "llama70"} <= changes.keys():
        changes["larger"] = (changes["qwen32"] + changes["llama70"]) / 2
    if set(runs) == set(MODELS):
        changes["transfer"] = np.mean(
            [changes[m] for m in MODELS if m != "llama"], axis=0
        )
    keys = ("standard", "concise", "interaction", "standard_keep", "concise_keep", "interaction_keep")
    for model, v in changes.items():
        bounds = intervals(panels, v)
        results.setdefault(model, {})["effects"] = {
            k: {"estimate": float(v[:, i].mean()), "interval": bounds[:, i].tolist()}
            for i, k in enumerate(keys)
        }
    print(json.dumps(results, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=[*MODELS, "all"], required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data/cot_transfer/format"))
    p.add_argument("--output-dir", type=Path, default=Path("runs/cot_transfer/format"))
    p.add_argument("--source", type=Path, help="Local normalized DROP validation JSONL")
    p.add_argument("--checkpoint", type=Path, help="Local folder for a single backbone")
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--plan", action="store_true", help="Prepare data and print commands"
    )
    group.add_argument(
        "--score-only", action="store_true", help="Read completed predictions"
    )
    args = p.parse_args()
    if args.model == "all" and args.checkpoint:
        p.error("Select one model when supplying a local checkpoint.")
    panels = prepare(args.data_dir, args.source)
    models = list(MODELS) if args.model == "all" else [args.model]
    if not args.score_only:
        for m in models:
            if not args.plan and (args.output_dir / m).exists():
                raise FileExistsError(
                    f"Set a fresh --output-dir for {m} or pass --score-only"
                )
        for m in models:
            for cmd in commands(args, m):
                print(shlex.join(cmd), flush=True)
                if not args.plan:
                    subprocess.run(cmd, check=True)
    if not args.plan:
        report(panels, {m: scores(args.output_dir, panels, m) for m in models})


if __name__ == "__main__":
    main()
