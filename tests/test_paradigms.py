from pathlib import Path

import pytest
import yaml
from fakes import CharTokenizer, ScriptedGenerator, tiny_bundle

from lotr.generation import Generator
from lotr.paradigms import PARADIGMS, Sample, build_paradigm
from lotr.prompts import cued_user_root, vanilla_user_text

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = yaml.safe_load((ROOT / "configs" / "paradigms.yaml").read_text())[
    "paradigms"
]

# Byte-exact prompts produced by the original evaluation harness.
GOLDEN = [
    (
        ("  Is the sky blue? ", "binary_qa", None),
        "Work through the problem carefully. Use clear intermediate reasoning, then give a "
        "concise final answer that matches the task format.\nTask type: binary_qa\nFinal "
        "answer format: output only yes or no.\nQuestion:\nIs the sky blue?\n\nLet's think "
        "step by step. End with exactly yes or no.",
        "Final answer format: output only yes or no.\nQuestion:\nIs the sky blue?",
    ),
    (
        (
            "Which gas do plants absorb?",
            "multiple_choice",
            ("oxygen", "carbon dioxide"),
        ),
        "Work through the problem carefully. Use clear intermediate reasoning, then give a "
        "concise final answer that matches the task format.\nOptions:\n  A. oxygen\n  B. "
        "carbon dioxide\nTask type: multiple_choice\nFinal answer format: output only one "
        "option letter (A-E).\nQuestion:\nWhich gas do plants absorb?\n\nLet's think step "
        "by step. End with exactly one letter A-E.",
        "Options:\n  A. oxygen\n  B. carbon dioxide\nFinal answer format: output only one "
        "option letter (A-E).\nQuestion:\nWhich gas do plants absorb?",
    ),
    (
        ("Context:\nA B.\nQuestion: Who?", "multihop_qa", None),
        "Work through the problem carefully. Use clear intermediate reasoning, then give a "
        "concise final answer that matches the task format.\nTask type: multihop_qa\n"
        "Question:\nContext:\nA B.\nQuestion: Who?\n\nLet's think step by step, then end "
        "with one concise final answer.",
        "Question:\nContext:\nA B.\nQuestion: Who?",
    ),
]

SAMPLE = Sample(
    id="s1",
    question="Pick one.",
    answer="B",
    task_type="multiple_choice",
    choices=("x", "y"),
)


@pytest.mark.parametrize("arguments,cued,vanilla", GOLDEN)
def test_prompts_match_original_harness(arguments, cued, vanilla):
    assert cued_user_root(*arguments) == cued
    assert vanilla_user_text(*arguments) == vanilla


def test_registry_covers_the_eight_paradigms():
    assert sorted(PARADIGMS) == sorted(SETTINGS)
    assert len(PARADIGMS) == 8


def run(name, completions, logprobs=None, sample=SAMPLE, **overrides):
    generator = ScriptedGenerator(CharTokenizer(), completions, logprobs)
    settings = dict(SETTINGS[name], **overrides)
    result = build_paradigm(name, generator, generator.tokenizer, settings).run(sample)
    return result, generator


def test_vanilla_and_cot_prompts_and_budgets():
    result, generator = run("vanilla", ["B"])
    assert (
        generator.prompt_text(0)
        == "U:" + vanilla_user_text("Pick one.", "multiple_choice", ("x", "y")) + "\nA:"
    )
    assert generator.calls[0][1:] == (512, 0.0) and result.answer == "B"
    result, generator = run("chain_of_thought", ["so B"])
    assert generator.calls[0][1:] == (768, 0.0)
    assert result.segments() == [
        {
            "prompt_ids": generator.calls[0][0],
            "completion_ids": generator.tokenizer.encode("so B"),
        }
    ]


def test_plan_and_solve_feeds_stripped_plan():
    result, generator = run("plan_and_solve", ["  1. read\n", " B \n"])
    assert [call[1:] for call in generator.calls] == [(96, 0.0), (384, 0.0)]
    assert "\n\nPlan:\n1. read\n\nNow solve the task" in generator.prompt_text(1)
    assert result.answer == "B" and len(result.segments()) == 2


def test_self_refine_three_stages():
    result, generator = run("self_refine", ["draft", "issue", " final B "])
    assert [call[1:] for call in generator.calls] == [(256, 0.0), (96, 0.0), (256, 0.0)]
    assert (
        "Draft answer:\ndraft\n\nCritique:\nissue\n\nNow provide"
        in generator.prompt_text(2)
    )
    assert result.answer == "final B" and result.completion_tokens == 5 + 5 + 9


def test_self_consistency_majority_vote_and_first_candidate_trace():
    result, generator = run(
        "self_consistency", ["Answer: A", "Final answer: B", "answer is B"]
    )
    assert all(call[1:] == (384, 0.7) for call in generator.calls)
    assert result.answer == "Final answer: B" and result.details["selected_index"] == 1
    assert result.segments()[0]["completion_ids"] == generator.tokenizer.encode(
        "Answer: A"
    )


def test_best_of_n_selects_highest_mean_logprob():
    result, _ = run("best_of_n", ["A", "B", "C"], logprobs=[-2.0, -0.5, -0.5])
    assert result.answer == "B" and result.details["selection_scores"] == [
        -2.0,
        -0.5,
        -0.5,
    ]


def test_constrained_beam_keeps_best_scored_reasoning():
    steps = []
    for depth in range(3):
        for branch in range(2 * min(3, 2**depth)):
            steps += [f"s{depth}{branch}", str(branch + 1)]
    result, generator = run("constrained_beam", steps + ["B"], max_tree_tokens=10**6)
    temperatures = [call[2] for call in generator.calls]
    assert (
        temperatures[:-1] == [0.4, 0.0] * (len(steps) // 2) and temperatures[-1] == 0.0
    )
    # Cumulative judge scores keep (s00, s13), (s01, s11), (s00, s12); s25 then wins.
    assert (
        "Reasoning draft:\ns00\ns12\ns25\n\nProvide the final answer only."
        in generator.prompt_text(-1)
    )
    assert len(result.segments()) == len(steps) // 2 + 1


def test_mini_mcts_answers_from_best_mean_value_node():
    completions = []
    for _ in range(6):
        completions += ["low", "2", "high", "9"]
    result, generator = run("mini_mcts", completions + ["B"], max_tree_tokens=10**6)
    assert generator.calls[0][1:] == (56, 0.5) and generator.calls[1][1:] == (12, 0.0)
    assert "Reasoning draft:\nhigh" in generator.prompt_text(-1)
    assert result.answer == "B"


def test_tree_budget_stops_expansion():
    sample = Sample(
        id="s", question="q" * 1500, answer="B", task_type="multiple_choice"
    )
    result, generator = run("mini_mcts", ["x", "5", "B"], sample=sample)
    # One expand/judge pair already exceeds the 3200-token budget.
    assert len(generator.calls) == 3 and result.answer == "B"


def test_paradigms_run_end_to_end_on_a_tiny_backbone():
    bundle = tiny_bundle()
    generator = Generator(bundle)
    settings = dict(
        SETTINGS["self_refine"],
        draft_max_new_tokens=4,
        critique_max_new_tokens=4,
        revise_max_new_tokens=4,
    )
    result = build_paradigm("self_refine", generator, bundle.tokenizer, settings).run(
        SAMPLE
    )
    assert len(result.calls) == 3 and all(
        call.completion_tokens <= 4 for call in result.calls
    )
