"""Common types for outer reasoning paradigms."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from ..generation import Generation
from ..prompts import chat_prompt_ids


class TokenGenerator(Protocol):
    """Anything that decodes a completion from prompt token ids."""

    def generate(
        self, prompt_ids: Sequence[int], *, max_new_tokens: int, temperature: float
    ) -> Generation: ...


@dataclass(frozen=True)
class Sample:
    """One benchmark item."""

    id: str
    question: str
    answer: str
    task_type: str
    choices: tuple[str, ...] | None = None


@dataclass
class Call:
    """One generation call issued by a paradigm."""

    role: str
    text: str
    generation: Generation

    @property
    def completion_tokens(self) -> int:
        return len(self.generation.completion_ids)

    def segment(self) -> dict[str, list[int]]:
        return {
            "prompt_ids": list(self.generation.prompt_ids),
            "completion_ids": list(self.generation.completion_ids),
        }


@dataclass
class ParadigmResult:
    """Final answer, every generation call, and the calls forming the reasoning trace.

    ``trajectory`` lists the calls whose token ids are pooled for offline
    compilation; ``details`` holds paradigm-specific diagnostics.
    """

    answer: str
    calls: list[Call]
    trajectory: list[Call]
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def completion_tokens(self) -> int:
        """Completion tokens summed over all calls (the decoding-work proxy)."""
        return sum(call.completion_tokens for call in self.calls)

    @property
    def final_completion_tokens(self) -> int:
        return self.calls[-1].completion_tokens if self.calls else 0

    @property
    def routing_updates(self) -> int:
        return sum(call.generation.routing_updates for call in self.calls)

    def segments(self) -> list[dict[str, list[int]]]:
        """Trajectory segments with a non-empty completion, in call order."""
        return [
            call.segment() for call in self.trajectory if call.generation.completion_ids
        ]


class Paradigm(ABC):
    """An outer reasoning program that schedules calls to a token generator.

    Every prompt is a single chat-template user turn; completions are decoded
    with special tokens removed.
    """

    name: ClassVar[str]

    def __init__(self, generator: TokenGenerator, tokenizer: Any) -> None:
        self.generator = generator
        self.tokenizer = tokenizer

    def complete(
        self, role: str, user_text: str, *, max_new_tokens: int, temperature: float
    ) -> Call:
        generation = self.generator.generate(
            chat_prompt_ids(self.tokenizer, user_text),
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
        )
        text = self.tokenizer.decode(
            generation.completion_ids, skip_special_tokens=True
        )
        return Call(role=role, text=text, generation=generation)

    @abstractmethod
    def run(self, sample: Sample) -> ParadigmResult:
        """Solve one sample."""


def last_score(text: str) -> float:
    """Last number in a judge completion, or 0 when there is none."""
    numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(text or ""))
    return float(numbers[-1]) if numbers else 0.0
