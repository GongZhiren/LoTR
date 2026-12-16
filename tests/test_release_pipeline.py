import csv
import sys
from pathlib import Path
from statistics import fmean

import pytest
import torch
import yaml

from lotr.artifact import load_artifact
from lotr.prompts import cued_user_root, vanilla_user_text
from lotr.routing import route_from_readouts
from lotr.scoring import generation_answer, score_prediction, vote_key

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_data import digest, item, select
from run_panel import plan
from score_predictions import aggregate


@pytest.mark.parametrize("letter", list("ABCDEFGH"))
def test_qasc_labels(letter):
    options = list("12345678")
    for fn in [cued_user_root, vanilla_user_text]:
        prompt = fn("Choose", "multiple_choice", options)
        assert "A-E" not in prompt and "A-H" in prompt and "H. 8" in prompt
    prediction = f"Option B seems possible.\nFinal answer: **({letter})**"
    assert score_prediction(
        prediction, task_type="multiple_choice", gold=letter, choice_count=8
    ).correct
    assert vote_key(prediction, "multiple_choice", choice_count=8) == vote_key(
        letter, "multiple_choice", choice_count=8
    )
    assert generation_answer(prediction, "multiple_choice", choices=options) == letter
    assert not score_prediction(
        "Answer: Because", task_type="multiple_choice", gold="B", choice_count=8
    ).correct


def test_pairing():
    row = dict(
        model_key="test",
        paradigm="vanilla",
        dataset="qasc",
        id="1",
        arm="identity",
        choice_count=8,
        protocol="extended-options",
        task_type="multiple_choice",
        seed=42,
        settings={},
        gold="H",
        prediction="B",
        input_digest="a",
        completion_tokens=2,
    )
    other = dict(row, arm="lotr", prediction="Final answer: H")
    assert aggregate([row, other])["summary"][1]["delta_pp"] == 100
    for changed in [
        dict(seed=43),
        dict(gold="G"),
        dict(input_digest="b"),
        dict(id="2"),
        dict(settings={"budget": 4}),
        dict(protocol="other"),
    ]:
        with pytest.raises(ValueError):
            aggregate([row, dict(other, **changed)])
    with pytest.raises(ValueError):
        aggregate([row, other, other])


def test_panels_and_state_count():
    cfg = yaml.safe_load((ROOT / "configs/paper_panels.yaml").read_text())
    assert [len(plan("main", m, cfg)) for m in ["llama", "qwen", "mixtral"]] == [
        128,
        12,
        8,
    ]
    with pytest.raises(ValueError, match="Unknown suite"):
        plan("unknown", "llama", cfg)
    assert len(plan("compile", "llama", cfg)) == 32
    with (ROOT / "results/llama/state_count.csv").open() as source:
        cells = list(csv.DictReader(source))
    assert len(cells) == 12 and {
        (r["dataset"], r["paradigm"], a)
        for r in cells
        for a in ["identity", "k1", "lotr"]
    } == set(plan("states", "llama", cfg))
    assert [
        round(fmean(float(r[k + "_pct"]) for r in cells), 3)
        for k in ["identity", "k1", "k6"]
    ] == [53.612, 53.731, 56.568]
    ctrl = load_artifact(ROOT / "artifacts/llama-k1")
    gates, weights = route_from_readouts(
        torch.zeros(32, 4096),
        ctrl.probe_state,
        ctrl.templates,
        foundation_layers=3,
        probe_scale=0.5,
    )
    assert gates.shape == (32, 32) and weights.shape == (32, 1)


def test_select_requires_exact_content():
    a, b = item("First", "A", ["x", "y"]), item("Second", "B", ["y", "x"])
    m = {"items": [["1", digest(a)], ["2", digest(b)]]}
    assert [r["id"] for r in select(m, [b, a])] == ["1", "2"]
    with pytest.raises(ValueError):
        select(m, [a, dict(b, answer="A")])


def test_mixtral_consistency_uses_the_same_tasks():
    cfg = yaml.safe_load((ROOT / "configs/paper_panels.yaml").read_text())
    cells = plan("consistency", "mixtral", cfg)
    assert cells == [
        (d, "self_consistency", a) for d, _, a in plan("main", "mixtral", cfg)
    ]
    assert len(cells) == 8
    with pytest.raises(ValueError, match="Mixtral"):
        plan("consistency", "qwen", cfg)
    folder = ROOT / "results" / "mixtral"
    with (folder / "consistency.csv").open() as f:
        sc = list(csv.DictReader(f))
    with (folder / "main.csv").open() as f:
        cot = list(csv.DictReader(f))
    assert [(r["dataset"], r["questions"]) for r in sc] == [
        (r["dataset"], r["questions"]) for r in cot
    ]
    assert all(row["paradigm"] == "self_consistency" for row in sc)
    assert sum(int(row["questions"]) for row in sc) == 800
    gain = fmean(float(r["lotr_pct"]) - float(r["identity_pct"]) for r in sc)
    assert round(gain, 3) == 1.543
