"""One-call paradigms: Vanilla and Chain-of-Thought."""

from __future__ import annotations

from ..prompts import cued_user_root, vanilla_user_text
from .base import Paradigm, ParadigmResult, Sample, TokenGenerator


class Vanilla(Paradigm):
    """Greedy completion of the minimal prompt (no reasoning instruction or cue)."""

    name = "vanilla"

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        super().__init__(generator, tokenizer)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def run(self, sample: Sample) -> ParadigmResult:
        call = self.complete(
            "answer",
            vanilla_user_text(sample.question, sample.task_type, sample.choices),
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return ParadigmResult(answer=call.text, calls=[call], trajectory=[call])


class ChainOfThought(Paradigm):
    """User root plus the task's step-by-step cue, decoded in one call."""

    name = "chain_of_thought"

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        super().__init__(generator, tokenizer)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def run(self, sample: Sample) -> ParadigmResult:
        call = self.complete(
            "answer",
            cued_user_root(sample.question, sample.task_type, sample.choices),
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return ParadigmResult(answer=call.text, calls=[call], trajectory=[call])
