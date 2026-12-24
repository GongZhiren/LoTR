import sys
from pathlib import Path

import pytest

from lotr.generation import sample_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_shared import check_record, summarize
import run_panel


def test_paired_sampling():
    settings = {"num_samples": 3}
    row = dict(
        model_key="llama70", dataset="drop", arm="lotr", id="id1",
        paradigm="self_consistency", seed=sample_seed("id1", 43),
        generation_calls=3, settings=settings,
    )
    args = ("llama70", "drop", "lotr", "id1", 43, settings)
    check_record(row, *args)
    for change in ({"seed": sample_seed("id1", 42)}, {"generation_calls": 1},
                   {"arm": "identity"}, {"id": "id2"}, {"settings": {}}):
        with pytest.raises(ValueError):
            check_record(dict(row, **change), *args)


def test_percent_of_total_tokens():
    rows = [
        dict(identity_pct=50, lotr_pct=48, identity_completion_tokens=100,
             lotr_completion_tokens=120),
        dict(identity_pct=74, lotr_pct=80, identity_completion_tokens=300,
             lotr_completion_tokens=280),
    ]
    assert summarize(rows) == dict(identity=62, lotr=64, delta_pp=2, token_pct=0)


@pytest.mark.parametrize("suite,seed,code", [("main", "43", 2), ("shared", "-1", 2),
                                             ("shared", "44", 0)])
def test_seed_override(monkeypatch, suite, seed, code):
    monkeypatch.setattr(sys, "argv", [
        "run_panel.py", "--model", "llama", "--suite", suite,
        "--sampling-seed", seed, "--data-dir", "data", "--output-dir", "out", "--plan",
    ])
    if code:
        with pytest.raises(SystemExit) as raised:
            run_panel.main()
        assert raised.value.code == code
    else:
        run_panel.main()


def test_vote_transitions():
    from analyze_votes import counts, decision

    example = dict(
        task_type="multiple_choice",
        gold="A",
        prediction="B",
        choice_count=4,
        input_digest="question",
        settings={"vote_choice_parser": "tail_first"},
        details={"candidates": ["B", "A", "B"], "vote_keys": ["TXT::b", "TXT::a", "TXT::b"]},
    )
    better = dict(example, prediction="A", routing_updates=2)
    item = decision(example, better)
    assert not item["unanimous"] and item["active"]
    assert counts([item])["net"] == 1
    assert counts([decision(better, dict(example, routing_updates=2))])["lost"] == 1
    with pytest.raises(ValueError):
        decision(dict(example, details={"candidates": [], "vote_keys": []}), better)


def test_label_comparison_keeps_candidates_fixed():
    from summarize_shared import label_comparison

    identity = dict(seed=42, id="a", arm="identity", task_type="multihop_qa",
                    prediction="Final answer: 19.", gold="19")
    routed = dict(identity, arm="lotr", prediction="Final answer: The final answer is 19.")
    row = dict(dataset="drop", identity_pct=100, lotr_pct=100, questions=1,
               identity_completion_tokens=2, lotr_completion_tokens=6)
    rows = [row, *[dict(row, dataset=d) for d in ["boolq", "qasc", "scienceqa_text"]]]
    result = label_comparison(rows, [identity, routed])
    assert result["both_exact"] == result["keep_favors_identity"] == 1
    assert result["lotr"]["repetitions"] == 1
    assert result["keep_pp"] == -15
    assert result["remove_pp"] == 0
    with pytest.raises(ValueError, match="Unpaired"):
        label_comparison(rows, [identity])
