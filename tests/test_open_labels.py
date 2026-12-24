"""Only the explicit duplicate cue can change an open-answer payload."""

import pytest

from lotr.scoring import extract_answer, score_prediction


@pytest.mark.parametrize(
    "payload",
    ["19.", "May 12, 1993", "red and blue", "no", "−3.4 kg", "19 because 7+12=19"],
)
@pytest.mark.parametrize(
    "cue", ["The final answer is ", "FINAL ANSWER: ", "**Final answer:** "]
)
def test_repeated_label(payload, cue):
    task = "multihop_qa"
    text = "First step.\nFinal answer: " + cue + payload
    assert extract_answer(text, task) == payload
    assert extract_answer(text, task, legacy_open=True) == cue + payload
    for gold in ["19", "no", "green", "42"]:
        s = score_prediction(text, task_type=task, gold=gold)
        assert s == score_prediction(
            "Final answer: " + payload, task_type=task, gold=gold
        )


@pytest.mark.parametrize(
    "text",
    [
        "Final answer: 19.",
        "The final answer is 19.",
        "Final answer: the final answer sheet",
        "Final answer: The final answer is",
        "Answer: The final answer is 19.",
        "Final answer: 8.\nAnswer: The final answer is 19.",
        "Final answer: The final answer is 8.\nFinal answer: 19.",
        "Final answer: final answer island",
        "Final answer: John says the final answer is 19.",
    ],
)
def test_other_answers_unchanged(text):
    task = "multihop_qa"
    assert extract_answer(text, task) == extract_answer(text, task, legacy_open=True)


def test_one_level_only():
    text = "Final answer: The final answer is The final answer is 19."
    assert extract_answer(text, "multihop_qa") == "The final answer is 19."


def test_legacy_score():
    text = "Final answer: The final answer is 19."
    for old, expected in ((True, 0.4), (False, 1.0)):
        assert (
            score_prediction(
                text, task_type="multihop_qa", gold="19", legacy_open=old
            ).value
            == expected
        )
        assert (
            score_prediction(
                text, task_type="multihop_qa", gold="91", legacy_open=old
            ).value
            == 0
        )
