"""Scoring: expected values were produced by the original evaluation scorers."""

import pytest

from lotr.scoring import (
    answer_f1,
    dataset_macro,
    generation_answer,
    passes_tests,
    score_prediction,
    vote_key,
)

# (task_type, gold, prediction, parsed, value, correct, tail_first, first_mention)
CASES = [
    (
        "binary_qa",
        "no",
        "The passage says A is true. Therefore, the answer is yes.\n\nFinal answer: no",
        "no",
        1.0,
        True,
        "no",
        "A",
    ),
    ("binary_qa", "yes", "Let me think. So yes", "yes", 1.0, True, "yes", "yes"),
    (
        "multiple_choice",
        "C",
        "Option A is wrong, option B too. The correct answer is C.",
        "C",
        1.0,
        True,
        "C",
        "A",
    ),
    ("multiple_choice", "B", "A. foo\nB. bar\nC. baz", "", 0.0, False, "A", "A"),
    (
        "logical_label",
        "Unknown",
        "The conclusion cannot be determined from the premises.",
        "Unknown",
        1.0,
        True,
        "The conclusion cannot be determined from the premises.",
        "The conclusion cannot be determined from the premises.",
    ),
    (
        "logical_label",
        "False",
        "Step 1 ... \n**False**",
        "False",
        1.0,
        True,
        "False",
        "False",
    ),
    (
        "multihop_qa",
        "the Eiffel Tower",
        "Reasoning...\nFinal answer: Eiffel Tower.",
        "Eiffel Tower.",
        1.0,
        True,
        "Eiffel Tower",
        "Eiffel Tower",
    ),
    (
        "multihop_qa",
        "1945",
        "The war ended in 1945 according to the text.",
        "The war ended in 1945 according to the text.",
        0.25,
        False,
        "The war ended in 1945 according to the text.",
        "The war ended in 1945 according to the text.",
    ),
    (
        "math_qa",
        "1,234",
        "So the total is 1,234 dollars.\nFinal answer: 1234",
        "1234",
        1.0,
        True,
        "1234",
        "1234",
    ),
    (
        "math_competition",
        "\\boxed{\\frac{1}{2}}",
        "Thus the answer is $\\boxed{\\frac12}$.",
        "\\frac12",
        1.0,
        True,
        "12",
        "12",
    ),
]


@pytest.mark.parametrize(
    "task_type,gold,prediction,parsed,value,correct,tail,first", CASES
)
def test_final_scorer_matches_reference(
    task_type, gold, prediction, parsed, value, correct, tail, first
):
    score = score_prediction(prediction, task_type=task_type, gold=gold)
    assert (score.parsed, score.value, score.correct) == (parsed, value, correct)


@pytest.mark.parametrize(
    "task_type,gold,prediction,parsed,value,correct,tail,first", CASES
)
def test_generation_time_parsers_match_reference(
    task_type, gold, prediction, parsed, value, correct, tail, first
):
    assert generation_answer(prediction, task_type) == tail
    assert (
        generation_answer(prediction, task_type, choice_parser="first_mention") == first
    )


def test_vote_key_prefers_numbers_then_normalised_text():
    assert vote_key("so the answer is 42.", "math_qa") == "NUM::42"
    assert vote_key("Final answer: C", "multiple_choice") == "TXT::c"
    assert (
        vote_key(
            "Option A looks right.\nFinal answer: C", "multiple_choice", "first_mention"
        )
        == "TXT::a"
    )


def test_answer_f1_official_normalisation():
    assert answer_f1("The Eiffel Tower!", "eiffel tower") == 1.0
    assert answer_f1("yes", "no") == 0.0
    assert answer_f1("Paris France", "Paris") == pytest.approx(2 / 3)


def test_humaneval_execution():
    tests = "def check(candidate):\n    assert candidate(2) == 4\n"
    good = "Here you go:\n```python\ndef double(x):\n    return 2 * x\n```"
    bad = "```python\ndef double(x):\n    return x + 1\n```"
    assert score_prediction(
        good, task_type="code_generation", gold="", tests=tests
    ).correct
    assert not score_prediction(
        bad, task_type="code_generation", gold="", tests=tests
    ).correct
    assert not passes_tests(
        "def f():\n    while True:\n        pass",
        "def check(c):\n    c()\n",
        timeout_seconds=1,
    )
    assert not passes_tests("", tests)


def test_dataset_macro_is_equal_weight():
    assert dataset_macro({"boolq": 0.8, "drop": 0.2, "qasc": 0.5}) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        dataset_macro({})


def test_unknown_task_type_is_rejected():
    with pytest.raises(ValueError):
        score_prediction("x", task_type="relation_extraction", gold="x")


@pytest.mark.parametrize("count", [2, 3, 4, 5, 8])
def test_choice_final_commitment(count):
    for i in range(count):
        letter = chr(ord("A") + i)
        for raw in [
            letter,
            f"Answer: B\n**({letter})**",
            f"Final answer format: output one option letter.\n\n{letter}",
            f"{letter}. option text",
            f"The correct answer is:\n\n**{letter}. option text**",
            f"Option B seems plausible. The final answer is {letter}.",
        ]:
            score = score_prediction(
                raw, task_type="multiple_choice", gold=letter, choice_count=count
            )
            assert score.correct and score.parsed == letter
    invalid = chr(ord("A") + count)
    score = score_prediction(
        f"Answer: A\n{invalid}",
        task_type="multiple_choice",
        gold="A",
        choice_count=count,
    )
    assert score.parsed == "" and not score.correct


def test_terminal_grading_leaves_vote_unchanged():
    raw = "Option B seems plausible.\nA"
    assert vote_key(raw, "multiple_choice", "first_mention", choice_count=4) == "TXT::b"
    assert score_prediction(
        raw, task_type="multiple_choice", gold="A", choice_count=4
    ).correct
