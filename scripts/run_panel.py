"""Plan or execute a matched evaluation, or collect an Identity trajectory bank."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml
from prepare_data import digest, item

MODELS = {
    "llama": "llama_3_1_8b",
    "qwen": "qwen_2_5_14b",
    "mixtral": "mixtral_8x7b",
    "qwen32": "qwen32",
    "llama70": "llama70",
}


def merge_bank(outputs, target, order):
    """Write the original problem order once per strategy, independent of job order."""
    programs = {}
    for path in outputs:
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                program = row["paradigm"]
                key = f"{row['dataset']}/{row['id']}"
                group = programs.setdefault(program, {})
                if key in group:
                    raise ValueError(f"duplicate trajectory {program}/{key}")
                group[key] = line.rstrip("\n")
    if not programs or len(set(order)) != len(order):
        raise ValueError("invalid compilation order")
    if any(set(records) != set(order) for records in programs.values()):
        raise ValueError("incomplete compilation bank")
    with target.open("x", encoding="utf-8") as sink:
        tags = {"chain_of_thought": "cot", "plan_and_solve": "plan_solve"}
        for program in sorted(programs, key=lambda p: tags.get(p, p)):
            for key in order:
                sink.write(programs[program][key] + "\n")


def plan(name, model, config):
    scale = config["scale_panel"]
    if name == "shared":
        panel = config["shared_panel"]
        if model not in panel["models"]:
            raise ValueError("the shared suite covers the five paper backbones")
        return [
            (d, panel["paradigm"], arm)
            for d in panel["datasets"]
            for arm in ("identity", "lotr")
        ]
    if name == "consistency":
        if model != "mixtral":
            raise ValueError("the consistency suite uses Mixtral on the four transfer tasks")
        panel = config["mixtral_transfer_panel"]
        return [
            (dataset, panel["sampling_paradigm"], arm)
            for dataset in panel["datasets"]
            for arm in ("identity", "lotr")
        ]
    if name == "layout":
        if model != "llama":
            raise ValueError("the head layout panel uses Llama 8B")
        return [
            (d, p, a)
            for d in scale["datasets"]
            for p in ("chain_of_thought", "self_refine", "self_consistency")
            for a in ("matched", "shuffle")
        ]
    if name == "matching":
        if model != "llama":
            raise ValueError("the assignment panel uses Llama 8B")
        return [
            (d, "self_refine", a)
            for d in scale["datasets"]
            for a in ("identity", "matched", "mismatch", "shuffle")
        ]
    if name == "scale" or model in scale["models"]:
        if name != "scale" or model not in scale["models"]:
            raise ValueError("Qwen3 32B and Llama 70B use --suite scale or shared")
        return [
            (d, scale["paradigm"], a)
            for d in scale["datasets"]
            for a in ("identity", "lotr")
        ]
    if name == "compile":
        c = config["compilation"]
        return [(d, p, "identity") for d in c["datasets"] for p in c["paradigms"]]
    if name == "states":
        if model != "llama":
            raise ValueError("the state-count comparison uses Llama")
        return [
            (d, p, a)
            for d in ("boolq", "drop", "scienceqa_text")
            for p in ("vanilla", "chain_of_thought", "self_consistency", "best_of_n")
            for a in ("identity", "k1", "lotr")
        ]
    if name != "main":
        raise ValueError(f"Unknown suite: {name}")
    c = config[
        {
            "llama": "primary_llama_panel",
            "qwen": "qwen_transfer_panel",
            "mixtral": "mixtral_transfer_panel",
        }[model]
    ]
    tasks = list(c["datasets"])
    programs = c["paradigms"] if model == "llama" else [c["paradigm"]]
    arms = ["identity", "lotr"]
    return [(d, p, a) for d in tasks for p in programs for a in arms]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--suite",
        choices=[
            "main",
            "consistency",
            "compile",
            "states",
            "scale",
            "shared",
            "matching",
            "layout",
        ],
        required=True,
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-code-execution", action="store_true")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="list the cells without loading data or models",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        help="override the sampling seed base for shared or scale evaluations (default 42)",
    )
    args = parser.parse_args()
    seeded = args.suite in ("shared", "scale")
    if args.sampling_seed is not None and (not seeded or args.sampling_seed < 0):
        parser.error("--sampling-seed requires --suite shared or scale and a nonnegative integer")
    cells = plan(
        args.suite,
        args.model,
        yaml.safe_load(Path("configs/paper_panels.yaml").read_text()),
    )
    if args.plan:
        for cell in cells:
            print(*cell)
        return
    datasets = sorted({d for d, _, _ in cells})
    if "humaneval" in datasets and not args.allow_code_execution:
        parser.error("run this suite in isolation with --allow-code-execution")
    db = json.loads(Path("configs/splits.json").read_text())
    panel = "compilation" if args.suite == "compile" else args.model
    if args.suite in ("scale", "matching", "layout"):
        panel = "scale"
    elif args.suite == "shared":
        panel = "shared"
    inputs = {d: args.data_dir / (d + ".jsonl") for d in datasets}
    for d, path in inputs.items():
        expected = db["selections"][db["panels"][panel][d]]["items"]
        actual = []
        for row in map(json.loads, path.read_text().splitlines()):
            normalized = item(
                row["question"], row["answer"], row.get("choices"), row.get("tests")
            )
            actual.append([str(row["id"]), digest(normalized)])
        if actual != expected:
            raise ValueError(f"{path} does not match the ordered {panel} panel")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    outputs = []
    for d, p, a in cells:
        f = out / f"{d}-{p}-{a}.jsonl"
        command = [
            sys.executable,
            "scripts/run_paradigm.py",
            "--data",
            inputs[d],
            "--dataset",
            d,
            "--model-key",
            MODELS[args.model],
            "--paradigm",
            p,
            "--device",
            args.device,
            "--output",
            f,
        ]
        if seeded:
            command.append("--shared-sc")
            if args.sampling_seed is not None:
                command += ["--sampling-seed", str(args.sampling_seed)]
        if args.checkpoint:
            command += ["--checkpoint", args.checkpoint]
        if d == "humaneval":
            command.append("--allow-code-execution")
        if a == "identity":
            command.append("--identity")
        elif a == "k1":
            command += ["--artifact", "artifacts/llama-k1"]
        elif a in ("matched", "mismatch", "shuffle"):
            command += ["--assignment", a]
        elif a != "lotr":
            raise ValueError(f"Unknown evaluation arm: {a}")
        subprocess.run(command, check=True)
        outputs.append(f)
    if args.suite == "compile":
        merge_bank(outputs, out / "bank.jsonl", db["compilation_order"])
    else:
        command = [
            sys.executable,
            "scripts/score_predictions.py",
            *outputs,
            "--json-out",
            out / "summary.json",
        ]
        if args.suite == "layout":
            command += ["--reference", "shuffle"]
        if "humaneval" in datasets:
            command += ["--allow-code-execution", "--data", inputs["humaneval"]]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
