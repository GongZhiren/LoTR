"""Trajectory ordering and within-bank probe validation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from lotr.probes import fit_layer_probes, trajectory_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compile_artifact import shuffled_trajectory_order
from run_panel import merge_bank


def test_compilation_manifest():
    db = json.loads((ROOT / "configs/splits.json").read_text())
    order = db["compilation_order"]
    expected = {
        f"{d}/{uid}"
        for d, name in db["panels"]["compilation"].items()
        for uid, _ in db["selections"][name]["items"]
    }
    assert set(order) == expected
    assert len(order) == len(expected) == 800


def test_bank_order_is_independent_of_input_file_order(tmp_path):
    paths = []
    for p in ("chain_of_thought", "constrained_beam"):
        f = tmp_path / f"{p}.jsonl"
        rows = [dict(dataset="x", paradigm=p, id=i) for i in ("a", "b")]
        f.write_text("".join(json.dumps(row) + "\n" for row in rows))
        paths.append(f)
    out = tmp_path / "bank.jsonl"
    merge_bank(paths, out, ["x/b", "x/a"])
    records = list(map(json.loads, out.read_text().splitlines()))
    assert [r["id"] for r in records] == ["b", "a"] * 2
    assert records[0]["paradigm"] == "constrained_beam"
    with pytest.raises(ValueError, match="incomplete"):
        merge_bank(paths, tmp_path / "bad.jsonl", ["x/a"])


def test_permutation_keeps_empty_trajectories_in_the_bank():
    rows = [{"trajectory_index": i} for i in (0, 0, 2, 4, 4)]
    result = shuffled_trajectory_order(rows, 42, 5)
    assert result.tolist() == [3, 4, 2, 0, 1]


def test_trajectory_partition_is_seeded_and_stratified():
    rows = [
        dict(dataset="x", paradigm=p, trajectory_id=str(i))
        for p in ("vanilla", "chain_of_thought")
        for i in range(20)
        for _ in range(2)
    ]
    train, valid = trajectory_split(rows)
    assert (len(train), len(valid)) == (72, 8)
    assert sum(i < 40 for i in valid.tolist()) == 4
    assert {i // 2 for i in train.tolist()}.isdisjoint(i // 2 for i in valid.tolist())
    assert torch.equal(trajectory_split(rows)[1], valid)
    assert not torch.equal(trajectory_split(rows, seed=43)[1], valid)
    inputs = np.random.default_rng(42).normal(size=(80, 2, 3)).astype("float32")
    targets = torch.full((80, 2), 0.5)
    _, losses = fit_layer_probes(
        inputs, targets, trajectory_rows=rows, foundation_layers=1, epochs=1, device="cpu"
    )
    assert np.isfinite(losses["layer_1_validation_bce"])


def test_singleton_strata_use_a_whole_trajectory():
    item = dict(dataset="x", paradigm="vanilla", trajectory_id="one")
    with pytest.raises(ValueError, match="two eligible trajectories"):
        trajectory_split([item, item])
    others = [dict(dataset="y", paradigm="vanilla", trajectory_id=str(i)) for i in range(4)]
    train, valid = trajectory_split([item, item] + others)
    assert set(valid.tolist()) >= {0, 1}
    assert len(train) == 3
