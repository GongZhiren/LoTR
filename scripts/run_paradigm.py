#!/usr/bin/env python3
"""Run one outer reasoning paradigm on a benchmark JSONL, with or without LoTR.

Input rows need ``question`` and ``answer``; ``id``, ``choices`` (list),
``dataset``, ``task_type`` and, for HumanEval, ``tests``/``entry_point`` are
optional. The task type defaults to the benchmark registry in
``configs/paper_panels.yaml``.

Examples::

    # LoTR arm with the paper's compiled Llama artifact
    python scripts/run_paradigm.py --data data/qasc.jsonl --dataset qasc \\
        --paradigm chain_of_thought --model-key llama_3_1_8b \\
        --output runs/qasc_cot_lotr.jsonl

    # Add --identity and select another output file for the matched control.

Each output line holds the prediction, its benchmark-native score, token
counts, routing telemetry, and the trajectory ``segments`` and
``trajectory_correct`` label consumed by ``extract_readouts.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from lotr.artifact import load_artifact
from lotr.generation import (
    Generator,
    RoutingSchedule,
    sample_seed,
    seed_everything,
)
from lotr.model import load_model
from lotr.paradigms import PARADIGMS, Sample, build_paradigm
from lotr.scoring import generation_answer, generation_correct, score_prediction


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def row_id(dataset: str, row: dict[str, Any], line_index: int) -> str:
    """The row's ``id``, or a stable hash of dataset, line index and question."""
    explicit = str(row["id"] if row.get("id") is not None else "").strip()
    if explicit:
        return explicit
    question = str(row.get("question") or "")
    digest = hashlib.sha256(f"{dataset}:{line_index}:{question}".encode())
    return f"{dataset}-{digest.hexdigest()[:16]}"


def read_rows(path: Path, dataset: str, task_type: str) -> list[tuple[Sample, dict]]:
    """Samples paired with their raw rows; validate IDs and labels before model loading."""
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            if not line.strip():
                continue
            row = json.loads(line)
            question = str(row.get("question") or "").strip()
            if not question or row.get("answer") is None:
                raise ValueError(f"missing question or answer on line {index + 1}")
            key = row_id(dataset, row, index)
            if key in seen:
                raise ValueError(f"duplicate ID {key}")
            seen.add(key)
            if dataset == "qasc" and (
                not isinstance(row.get("choices"), list)
                or len(row["choices"]) != 8
                or row["answer"] not in tuple("ABCDEFGH")
            ):
                raise ValueError(f"expected eight choices and A-H label for {key}")
            choices = row.get("choices")
            sample = Sample(
                id=key,
                question=question,
                answer=str(row["answer"]),
                task_type=str(row.get("task_type") or task_type),
                choices=tuple(choices) if isinstance(choices, list) else None,
            )
            rows.append((sample, row))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True, type=Path, help="benchmark JSONL")
    parser.add_argument("--dataset", required=True, help="benchmark key, e.g. qasc")
    parser.add_argument("--paradigm", required=True, choices=sorted(PARADIGMS))
    parser.add_argument("--model-key", required=True, help="key in configs/models.yaml")
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument(
        "--artifact",
        type=Path,
        help="compiled LoTR artifact (default: bundled controller for --model-key)",
    )
    arm.add_argument(
        "--identity",
        action="store_true",
        help="Identity arm: all head gates fixed to 1",
    )
    arm.add_argument(
        "--assignment",
        choices=["matched", "mismatch", "shuffle"],
        help="gate assignment with the bundled controller",
    )
    parser.add_argument("--output", required=True, type=Path, help="records JSONL")
    parser.add_argument("--task-type", help="override the registry task type")
    parser.add_argument(
        "--checkpoint", help="local path overriding the model checkpoint"
    )
    parser.add_argument("--limit", type=int, help="evaluate only the first N samples")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--configs", default=Path("configs"), type=Path)
    parser.add_argument(
        "--allow-code-execution",
        action="store_true",
        help="execute HumanEval in an externally isolated environment only",
    )
    parser.add_argument(
        "--probe-scale",
        type=float,
        help="override the controller scale for a development sweep",
    )
    parser.add_argument(
        "--shared-sc",
        action="store_true",
        help="use the shared Self-Consistency vote rule, including for Llama 8B",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        help="override the sampling seed base for a shared evaluation (default 42)",
    )
    args = parser.parse_args()
    if args.sampling_seed is not None and (not args.shared_sc or args.sampling_seed < 0):
        parser.error("--sampling-seed requires --shared-sc and a nonnegative integer")
    if args.shared_sc and (args.paradigm != "self_consistency" or args.assignment):
        parser.error("--shared-sc requires standard Self-Consistency or its Identity arm")
    if args.probe_scale is not None:
        if args.identity:
            parser.error("--identity does not use --probe-scale")
        if not 0 < args.probe_scale < float("inf"):
            parser.error("--probe-scale must be positive and finite")
    return args


def vote_parser(model_key, dataset, assignment=None, default="tail_first", *, shared=False):
    """Use the vote rule for the selected panel, independently of final scoring."""
    if shared:
        return "first_mention" if dataset in ("boolq", "scienceqa_text") else default
    if (
        model_key == "llama_3_1_8b"
        and assignment is None
        and dataset in ("boolq", "mmlu", "folio")
    ):
        return "first_mention"
    if model_key in ("qwen_2_5_14b", "mixtral_8x7b", "qwen32", "llama70") and dataset in (
        "boolq",
        "scienceqa_text",
    ):
        return "first_mention"
    return default


def main() -> None:
    args = parse_args()
    models = load_yaml(args.configs / "models.yaml")["models"]
    runtime = load_yaml(args.configs / "method.yaml")["runtime"]
    paradigms = load_yaml(args.configs / "paradigms.yaml")
    benchmarks = load_yaml(args.configs / "paper_panels.yaml")["benchmarks"]

    spec = models[args.model_key]
    task_type = args.task_type or benchmarks[args.dataset]["task_type"]
    samples = read_rows(args.data, args.dataset, task_type)[: args.limit]

    if not samples or (args.limit is not None and args.limit < 1):
        raise ValueError("select at least one example")
    if (
        any(s.task_type == "code_generation" for s, _ in samples)
        and not args.allow_code_execution
    ):
        raise ValueError(
            "HumanEval runs generated code. Use --allow-code-execution only inside an isolated environment."
        )
    if args.output.exists():
        raise FileExistsError(args.output)
    bundle = load_model(
        args.checkpoint or spec["checkpoint"],
        revision=None if args.checkpoint else spec["revision"],
        dtype=spec["dtype"],
        device=args.device,
        load_in_4bit=bool(spec["load_in_4bit"]),
    )
    if spec.get("chat_options"):
        bundle.tokenizer.lotr_chat_options = spec["chat_options"]
    artifact = None
    if not args.identity:
        collection = "scale" if args.model_key in ("qwen32", "llama70") else "paper-v1"
        artifact = load_artifact(
            args.artifact or Path("artifacts") / collection / args.model_key
        )
        if artifact.metadata["model_key"] != args.model_key:
            raise ValueError("controller and --model-key disagree")
        if artifact.metadata.get("checkpoint") != spec["checkpoint"]:
            raise ValueError("artifact and configured backbone disagree")
    generator = Generator(
        bundle,
        artifact,
        probe_scale=(
            args.probe_scale
            if args.probe_scale is not None
            else float((artifact.metadata if artifact else spec)["probe_scale"])
        ),
        assignment=args.assignment,
        schedule=RoutingSchedule(
            minimum_sentence_tokens=int(runtime["minimum_sentence_tokens"]),
            boundary_cooldown_tokens=int(runtime["boundary_cooldown_tokens"]),
            max_routing_updates=int(runtime["max_routing_updates"]),
        ),
    )
    if args.paradigm == "self_consistency":
        paradigms["paradigms"][args.paradigm]["vote_choice_parser"] = vote_parser(
            args.model_key,
            args.dataset,
            args.assignment,
            paradigms["paradigms"][args.paradigm].get(
                "vote_choice_parser", "tail_first"
            ),
            shared=args.shared_sc,
        )
    settings = paradigms["paradigms"][args.paradigm]
    paradigm = build_paradigm(
        args.paradigm,
        generator,
        bundle.tokenizer,
        paradigms["paradigms"][args.paradigm],
    )
    arm = args.assignment or ("identity" if args.identity else "lotr")
    if artifact and artifact.metadata["num_states"] == 1:
        arm = "k1"
    seed_base = int(paradigms["sampling_seed_base"])
    if args.sampling_seed is not None:
        seed_base = args.sampling_seed

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0.0
    with args.output.open("x", encoding="utf-8") as sink:
        for count, (sample, row) in enumerate(samples, start=1):
            seed = sample_seed(sample.id, seed_base)
            seed_everything(seed)
            result = paradigm.run(sample)
            score = score_prediction(
                result.answer,
                task_type=sample.task_type,
                gold=sample.answer,
                choice_count=len(sample.choices or ()),
                tests=row.get("tests"),
                entry_point=row.get("entry_point"),
            )
            total += score.value
            # Label used for LoTR compilation pools: the generation-time harness's
            # first-mention parser, as for the paper's compilation trajectories.
            trajectory_correct = (
                score.correct
                if sample.task_type == "code_generation"
                else generation_correct(
                    generation_answer(
                        result.answer,
                        sample.task_type,
                        choices=sample.choices,
                        question=sample.question,
                        choice_parser="first_mention",
                    ),
                    sample.answer,
                    sample.task_type,
                    choices=sample.choices,
                    tests=row.get("tests"),
                    entry_point=row.get("entry_point"),
                    choice_parser="first_mention",
                )
            )
            record = {
                "id": sample.id,
                "dataset": args.dataset,
                "paradigm": args.paradigm,
                "arm": arm,
                "model_key": args.model_key,
                "controller_states": artifact.metadata["num_states"]
                if artifact
                else None,
                "controller_scale": generator.probe_scale if artifact else None,
                "task_type": sample.task_type,
                "seed": seed,
                "choice_count": len(sample.choices or ()),
                "settings": settings,
                "protocol": "extended-options"
                if len(sample.choices or ()) > 5
                else "standard",
                "input_digest": hashlib.sha256(
                    json.dumps(
                        [
                            sample.question,
                            sample.choices,
                            row.get("tests"),
                            row.get("entry_point"),
                        ],
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest(),
                "prediction": result.answer,
                "gold": sample.answer,
                "parsed": score.parsed,
                "score": score.value,
                "correct": score.correct,
                "trajectory_correct": trajectory_correct,
                "completion_tokens": result.completion_tokens,
                "final_completion_tokens": result.final_completion_tokens,
                "generation_calls": len(result.calls),
                "routing_updates": result.routing_updates,
                "details": result.details,
                "segments": result.segments(),
            }
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            print(
                f"[{count}/{len(samples)}] {sample.id} score={score.value:.3f} "
                f"running_mean={total / count:.4f}",
                flush=True,
            )
    if samples:
        print(
            f"{args.dataset} {args.paradigm} {arm}: "
            f"mean score {total / len(samples):.4f}"
        )


if __name__ == "__main__":
    main()
