#!/usr/bin/env python3
"""Compile one reusable LoTR artifact for a backbone.

Stages (all constants come from ``configs/method.yaml``):

1. **Logic-state basis** -- standardize the final-layer readouts of correct
   trajectories, project to PCA-3, row-normalize, and cluster into K states.
2. **State probes** -- fit one sigmoid probe per routed layer on soft targets
   (85% distance softmax + 15% assigned one-hot).
3. **Pathway templates** -- assign every sentence to a state with the final-layer
   probe, build balanced correct/incorrect pools, and gradient-fit one head-gate
   template per state with the backbone, basis, and probes frozen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from lotr.artifact import LoTRArtifact, save_artifact
from lotr.model import load_model
from lotr.probes import fit_layer_probes
from lotr.states import fit_state_basis
from lotr.templates import build_template_pools, fit_pathway_templates


def shuffled_trajectory_order(
    records: list[dict], seed: int, trajectory_count: int | None = None
) -> np.ndarray:
    """Visit whole trajectories in a seeded order, keeping sentence order inside each."""

    if trajectory_count is not None:
        # Keep trajectories without a complete sentence in the permutation.
        groups = [[] for _ in range(trajectory_count)]
        for index, row in enumerate(records):
            group = row["trajectory_index"]
            if not 0 <= group < trajectory_count:
                raise ValueError("invalid trajectory index")
            groups[group].append(index)
        perm = np.random.default_rng(seed).permutation(trajectory_count)
        return np.asarray([i for k in perm for i in groups[k]], dtype=np.int64)

    def key(row: dict) -> tuple[str, str, str]:
        return (str(row["dataset"]), str(row["paradigm"]), str(row["trajectory_id"]))

    keys = list(dict.fromkeys(key(row) for row in records))
    members: dict[tuple[str, str, str], list[int]] = {k: [] for k in keys}
    for index, row in enumerate(records):
        members[key(row)].append(index)
    order = np.random.default_rng(seed).permutation(len(keys))
    return np.asarray(
        [index for k in order for index in members[keys[int(k)]]], dtype=np.int64
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--readouts",
        required=True,
        type=Path,
        help="prefix written by extract_readouts.py",
    )
    parser.add_argument("--model-key", required=True, help="key in configs/models.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml", type=Path)
    parser.add_argument("--config", default="configs/method.yaml", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", help="local backbone directory")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    method, template = config["method"], config["template_fitting"]
    spec = yaml.safe_load(args.models_config.read_text(encoding="utf-8"))["models"][
        args.model_key
    ]
    meta = json.loads(args.readouts.with_suffix(".model.json").read_text())
    if meta["model_key"] != args.model_key or meta["checkpoint"] != spec["checkpoint"]:
        raise ValueError("readout bank and backbone do not match")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("use an empty directory for the new controller")
    layer_readouts = np.load(args.readouts.with_suffix(".layers.npy"), mmap_mode="r")
    if layer_readouts.shape[1:] != (meta["layers"], meta["hidden"]):
        raise ValueError("readout dimensions do not match the bank")
    final_readouts = np.load(args.readouts.with_suffix(".final.npy"))
    with args.readouts.with_suffix(".jsonl").open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    if not len(records) == len(layer_readouts) == len(final_readouts):
        raise ValueError(
            "sentence records and readout arrays have different row counts"
        )
    num_states = int(method["num_states"])
    foundation = int(method["foundation_layers"])

    # 1-2. State basis and layer probes on correct trajectories.
    fit_rows = np.arange(len(records))
    if method["cluster_and_probe_on_correct_trajectories"]:
        fit_rows = np.flatnonzero([bool(row["correct"]) for row in records])
    basis = fit_state_basis(
        final_readouts[fit_rows],
        num_states=num_states,
        pca_dim=int(method["cluster_pca_dim"]),
        temperature=float(method["soft_target_temperature"]),
        assigned_weight=float(method["soft_target_assigned_weight"]),
        seed=int(method["cluster_seed"]),
    )
    grouped = args.model_key == "llama_3_1_8b" and num_states > 1
    probes, probe_metrics = fit_layer_probes(
        layer_readouts,
        basis.targets,
        rows=fit_rows,
        trajectory_rows=(records[i] for i in fit_rows) if grouped else None,
        foundation_layers=foundation,
        epochs=int(method["probe_epochs"]),
        learning_rate=float(method["probe_learning_rate"]),
        weight_decay=float(method["probe_weight_decay"]),
        batch_size=int(method["probe_batch_size"]),
        validation_fraction=float(method["probe_validation_fraction"]),
        seed=int(method["cluster_seed"]),
        device=args.device,
    )
    probe_state = probes.portable_state_dict()

    # 3. State-assigned sentence pools, then template fitting.
    last = layer_readouts.shape[1] - 1
    assignments = (
        torch.nn.functional.linear(
            torch.from_numpy(final_readouts),
            probe_state[f"layers.{last}.weight"],
            probe_state[f"layers.{last}.bias"],
        )
        .argmax(dim=-1)
        .numpy()
    )
    order = shuffled_trajectory_order(
        records, int(template["record_shuffle_seed"]), meta.get("trajectories")
    )
    correct_pools, incorrect_pools = build_template_pools(
        (
            (records[i]["input_ids"], int(assignments[i]), bool(records[i]["correct"]))
            for i in order
        ),
        num_states=num_states,
        per_class=int(template["sentences_per_class"]),
        max_tokens=int(template["max_tokens"]),
        min_tokens=int(template["min_tokens"]),
    )
    bundle = load_model(
        args.checkpoint or spec["checkpoint"],
        revision=None if args.checkpoint else spec["revision"],
        dtype=spec["dtype"],
        device=args.device,
        load_in_4bit=bool(spec["load_in_4bit"]),
    )
    expected = (
        int(bundle.model.config.num_hidden_layers),
        int(bundle.model.config.hidden_size),
    )
    if tuple(layer_readouts.shape[1:]) != expected:
        raise ValueError(
            f"readouts {tuple(layer_readouts.shape[1:])} do not match backbone {expected}"
        )
    templates = fit_pathway_templates(
        bundle,
        correct_pools,
        incorrect_pools,
        num_states=num_states,
        foundation_layers=foundation,
        steps=int(template["steps"]),
        learning_rate=float(template["learning_rate"]),
        contrast_weight=float(template["contrast_weight"]),
        identity_weight=float(template["identity_weight"]),
        sentences_per_update=int(template["sentences_per_update_per_class"]),
        batch_size=int(template["batch_size"]),
        initial_logit=float(template["initial_logit"]),
        seed=int(template["optimization_seed"]),
    )

    metadata = {
        "schema_version": 1,
        "model_key": args.model_key,
        "checkpoint": spec["checkpoint"],
        "num_states": num_states,
        "num_layers": int(layer_readouts.shape[1]),
        "num_heads": int(bundle.model.config.num_attention_heads),
        "hidden_size": int(layer_readouts.shape[2]),
        "cluster_dim": int(method["cluster_pca_dim"]),
        "foundation_layers": foundation,
        "probe_scale": float(spec["probe_scale"]),
        "cluster_silhouette": basis.silhouette,
        "cluster_and_probe_rows": len(fit_rows),
        "probe_validation_bce": probe_metrics,
        "probe_split": "stratified_trajectory" if grouped else "sentence",
        "template_estimator": "gradient_learned",
    }
    save_artifact(
        args.output,
        LoTRArtifact(
            metadata=metadata,
            probe_state=probe_state,
            templates=templates,
            centroids=basis.centroids,
            preprocessing=basis.preprocessing,
        ),
    )
    print(f"saved artifact to {args.output}")


if __name__ == "__main__":
    main()
