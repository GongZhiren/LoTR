"""Prompt text shared by every reasoning paradigm and both evaluation arms.

A paradigm prompt is a *user root* (instruction, options, task type, answer
format and question), optionally followed by a paradigm suffix, wrapped in the
backbone's chat template as a single user turn.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

ROOT_INSTRUCTION = (
    "Work through the problem carefully. Use clear intermediate reasoning, "
    "then give a concise final answer that matches the task format."
)

TASK_FORMAT_LINES: dict[str, str] = {
    "binary_qa": "Final answer format: output only yes or no.",
    "multiple_choice": "Final answer format: output only one option letter (A-E).",
    "logical_label": (
        "Final answer format: output only one valid label "
        "(True/False/Unknown or one option letter)."
    ),
    "math_qa": "Final answer format: output one final numeric answer.",
    "math_competition": "Final answer format: output one final numeric answer.",
    "symbolic_sequence": "Final answer format: output only the final sequence on one line.",
}

DEFAULT_REASONING_CUE = "Let's think step by step. End with a clear final answer."

# Task-specific reasoning cue appended after the user root by every paradigm
# except Vanilla. Task types without an entry use ``DEFAULT_REASONING_CUE``.
TASK_REASONING_CUES: dict[str, str] = {
    "math_qa": "Let's think step by step, then end with one clear final numeric answer.",
    "math_competition": (
        "Let's think step by step, then end with one clear final numeric answer."
    ),
    "binary_qa": "Let's think step by step. End with exactly yes or no.",
    "multiple_choice": "Let's think step by step. End with exactly one letter A-E.",
    "logical_label": "Let's think step by step. End with exactly one valid label only.",
    "multihop_qa": "Let's think step by step, then end with one concise final answer.",
    "code_generation": (
        "Let's think step by step, then output one complete ```python``` solution."
    ),
    "symbolic_sequence": (
        "Let's think step by step. Put only the final sequence on the last line."
    ),
}


def _format_range(text: str, choices: Sequence[Any] | None) -> str:
    """Keep the five-letter convention for short lists and cover every longer list."""
    count = len(choices or ())
    if count > 26:
        raise ValueError("at most 26 lettered choices are supported")
    return text.replace("A-E", "A-" + chr(64 + count)) if count > 5 else text


def option_lines(choices: Sequence[Any] | None) -> list[str]:
    """``Options:`` followed by ``  A. <choice>`` lines; empty without choices."""
    if not choices:
        return []
    lines = ["Options:"]
    for index, choice in enumerate(choices):
        label = chr(ord("A") + index) if index < 26 else str(index)
        lines.append(f"  {label}. {choice}")
    return lines


def user_root(
    question: str, task_type: str, choices: Sequence[Any] | None = None
) -> str:
    """The shared user root used by every paradigm except Vanilla."""
    task_type = task_type.strip()
    lines = [ROOT_INSTRUCTION, *option_lines(choices), f"Task type: {task_type}"]
    format_line = TASK_FORMAT_LINES.get(task_type.lower())
    if format_line:
        lines.append(_format_range(format_line, choices))
    lines.append(f"Question:\n{question.strip()}")
    return "\n".join(lines).strip()


def vanilla_user_text(
    question: str, task_type: str, choices: Sequence[Any] | None = None
) -> str:
    """Vanilla's minimal prompt: options, answer format and question only.

    It omits the reasoning instruction and the ``Task type:`` line.
    """
    lines = option_lines(choices)
    format_line = TASK_FORMAT_LINES.get(task_type.strip().lower())
    if format_line:
        lines.append(_format_range(format_line, choices))
    lines.append(f"Question:\n{question.strip()}")
    return "\n".join(lines)


def reasoning_cue(task_type: str, choices: Sequence[Any] | None = None) -> str:
    return _format_range(
        TASK_REASONING_CUES.get(task_type.strip(), DEFAULT_REASONING_CUE), choices
    )


def with_suffix(text: str, suffix: str) -> str:
    """Append ``suffix`` after a blank line (no-op for an empty suffix)."""
    suffix = suffix.strip()
    return f"{text}\n\n{suffix}" if suffix else text


def cued_user_root(
    question: str, task_type: str, choices: Sequence[Any] | None = None
) -> str:
    """User root followed by the task's reasoning cue."""
    return with_suffix(
        user_root(question, task_type, choices), reasoning_cue(task_type, choices)
    )


def chat_prompt_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Token ids of ``user_text`` as a single chat-template user turn.

    The rendered template is tokenized again with ``add_special_tokens=True``.
    For Llama-3 this yields a duplicated ``<|begin_of_text|>`` token; the paper's
    runs used exactly this encoding, so it is reproduced rather than corrected.
    """
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        **getattr(tokenizer, "lotr_chat_options", {}),
    )
    return [
        int(token)
        for token in tokenizer(rendered, add_special_tokens=True)["input_ids"]
    ]


__all__ = [
    "DEFAULT_REASONING_CUE",
    "TASK_FORMAT_LINES",
    "TASK_REASONING_CUES",
    "chat_prompt_ids",
    "cued_user_root",
    "reasoning_cue",
    "user_root",
    "vanilla_user_text",
    "with_suffix",
]
