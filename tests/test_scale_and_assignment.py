import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from lotr.artifact import load_artifact
from lotr.assignment import assign_gates, derangement
from lotr.prompts import chat_prompt_ids
from lotr.routing import route_from_readouts

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_panel import plan


@pytest.mark.parametrize(
    "model,k,layers,width", [("llama70", 5, 80, 8192), ("qwen32", 6, 64, 5120)]
)
def test_large_controller(model, k, layers, width):
    artifact = load_artifact(ROOT / "artifacts" / "scale" / model)
    spec = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"][model]
    assert artifact.metadata["checkpoint"] == spec["checkpoint"]
    assert artifact.metadata["probe_scale"] == spec["probe_scale"] == 0.5
    assert artifact.metadata["model_key"] == model
    assert tuple(artifact.templates.shape) == (k, layers, 64)
    gates, scores = route_from_readouts(
        torch.zeros(layers, width),
        artifact.probe_state,
        artifact.templates,
        foundation_layers=3,
        probe_scale=spec["probe_scale"],
    )
    assert gates.shape == (layers, 64) and scores.shape == (layers, k)
    assert (gates[:3] == 1).all() and torch.isfinite(gates).all()


def test_scale_and_matching_plans():
    config = yaml.safe_load((ROOT / "configs/paper_panels.yaml").read_text())
    data = json.loads((ROOT / "configs/splits.json").read_text())
    for d, n in [("qasc", 300), ("scienceqa_text", 300), ("drop", 200), ("boolq", 200)]:
        rows = data["selections"][data["panels"]["scale"][d]]["items"]
        assert len(rows) == len(set(r[0] for r in rows)) == n
    for m in ("qwen32", "llama70"):
        assert len(plan("scale", m, config)) == 8
        with pytest.raises(ValueError):
            plan("main", m, config)
    runs = plan("matching", "llama", config)
    assert len(runs) == 16 and {arm for _, _, arm in runs} == {
        "identity",
        "matched",
        "mismatch",
        "shuffle",
    }
    assert {p for _, p, _ in runs} == {"self_refine"}


def test_qwen_chat_setting():
    class Template:
        lotr_chat_options = {"enable_thinking": False}

        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking
        ):
            assert not tokenize and add_generation_prompt and enable_thinking is False
            return messages[0]["content"]

        def __call__(self, text, add_special_tokens):
            return dict(input_ids=[len(text)])

    assert chat_prompt_ids(Template(), "test") == [4]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fixed_gates(dtype):
    rng = torch.Generator().manual_seed(23)
    q = torch.rand((8, 6), generator=rng)
    bank = torch.rand((6, 8, 16), generator=rng) * 0.6

    def run(mode):
        return assign_gates(q, bank, mode=mode, dtype=dtype, foundation_layers=3)

    ref = run("matched")
    for mode in ("mismatch", "shuffle"):
        gates = run(mode)
        assert (gates[:3] == 1).all()
        assert torch.equal(gates, run(mode)) and not torch.equal(ref, gates)
        assert torch.equal(gates.sort().values, ref.sort().values)
    assert (derangement(6, 17) != torch.arange(6)).all()


def test_layout_plan_and_vote_rule():
    from run_paradigm import vote_parser

    cfg = yaml.safe_load((ROOT / "configs/paper_panels.yaml").read_text())
    runs = plan("layout", "llama", cfg)
    assert len(runs) == len(set(runs)) == 24
    assert {(p, a) for _, p, a in runs} == {
        (p, a)
        for p in ("chain_of_thought", "self_consistency", "self_refine")
        for a in ("matched", "shuffle")
    }
    with pytest.raises(ValueError):
        plan("layout", "qwen", cfg)
    assert vote_parser("llama_3_1_8b", "boolq") == "first_mention"
    for arm in ("matched", "shuffle"):
        assert vote_parser("llama_3_1_8b", "boolq", arm) == "tail_first"
        assert vote_parser("llama_3_1_8b", "scienceqa_text", arm) == "tail_first"
    assert vote_parser("qwen32", "scienceqa_text") == "first_mention"
    assert vote_parser("llama70", "boolq") == "first_mention"


def test_layout_scoring_uses_shuffled_reference():
    from score_predictions import aggregate

    record = dict(
        model_key="llama_3_1_8b",
        paradigm="chain_of_thought",
        dataset="qasc",
        protocol="extended-options",
        task_type="multiple_choice",
        choice_count=8,
        seed=42,
        settings={},
        input_digest="q1",
        id="1",
        completion_tokens=5,
        gold="F",
        prediction="F",
        arm="matched",
    )
    control = dict(record, prediction="A", arm="shuffle")
    rows = [record, control]
    with pytest.raises(ValueError):
        aggregate(rows)
    stats = aggregate(rows, reference_arm="shuffle")["summary"]
    assert stats[0]["reference_arm"] == "shuffle" and stats[0]["delta_pp"] == 100
    with pytest.raises(ValueError):
        aggregate([record, dict(control, id="2")], reference_arm="shuffle")


def test_shared_questions_and_votes():
    from run_panel import MODELS
    from run_paradigm import vote_parser

    cfg = yaml.safe_load((ROOT / "configs/paper_panels.yaml").read_text())
    panel = cfg["shared_panel"]
    data = json.loads((ROOT / "configs/splits.json").read_text())
    assert set(panel["models"]) == {"llama", "qwen", "mixtral", "qwen32", "llama70"}
    assert panel["questions_per_task"] == 200
    assert set(panel["datasets"]) == {"qasc", "scienceqa_text", "boolq", "drop"}
    for d in panel["datasets"]:
        shared = data["selections"][data["panels"]["shared"][d]]
        scale = data["selections"][data["panels"]["scale"][d]]
        assert shared["items"] == scale["items"][:200]
        assert shared["split"] == scale["split"]
        assert len({uid for uid, _ in shared["items"]}) == 200
        if d == "boolq":
            import hashlib

            ordered = json.dumps(shared["items"], separators=(",", ":")).encode()
            assert hashlib.sha256(ordered).hexdigest() == (
                "6a6b6c139d97562745aa38eeed1e2f737e874e1ab4e09d1de752714139d99a8f"
            )
        for m in panel["models"]:
            expected = "first_mention" if d in {"boolq", "scienceqa_text"} else "tail_first"
            assert vote_parser(MODELS[m], d, shared=True) == expected
    for m in panel["models"]:
        assert plan("shared", m, cfg) == [
            (d, "self_consistency", a)
            for d in panel["datasets"]
            for a in ("identity", "lotr")
        ]
    # The eight-procedure Llama panel uses its own defaults.
    assert vote_parser(MODELS["llama"], "scienceqa_text") == "tail_first"
    assert vote_parser(MODELS["llama"], "mmlu") == "first_mention"
