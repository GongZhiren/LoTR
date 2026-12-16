"""Parallel-sampling paradigms: Self-Consistency and Best-of-N."""

from __future__ import annotations

from ..prompts import cued_user_root
from ..scoring import ChoiceParser, vote_key
from .base import Call, Paradigm, ParadigmResult, Sample, TokenGenerator


class _ParallelSampling(Paradigm):
    """Draw ``num_samples`` completions of the same cued prompt."""

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        num_samples: int,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        super().__init__(generator, tokenizer)
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def _candidates(self, sample: Sample) -> list[Call]:
        user_text = cued_user_root(sample.question, sample.task_type, sample.choices)
        return [
            self.complete(
                f"candidate_{index}",
                user_text,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
            for index in range(self.num_samples)
        ]

    @staticmethod
    def _result(candidates: list[Call], selected: int, **details) -> ParadigmResult:
        # The compilation trace of a sampling paradigm is its first candidate,
        # independent of which candidate is selected as the answer.
        return ParadigmResult(
            answer=candidates[selected].text,
            calls=candidates,
            trajectory=[candidates[0]],
            details={
                "candidates": [call.text for call in candidates],
                "selected_index": selected,
                **details,
            },
        )


class SelfConsistency(_ParallelSampling):
    """Majority vote over parsed final answers; ties go to the earliest key.

    Votes are keyed with the evaluation harness's generation-time parser;
    ``vote_choice_parser`` selects how it reads option letters and labels.
    """

    name = "self_consistency"

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        vote_choice_parser: ChoiceParser = "tail_first",
        **sampling,
    ) -> None:
        super().__init__(generator, tokenizer, **sampling)
        self.vote_choice_parser = vote_choice_parser

    def run(self, sample: Sample) -> ParadigmResult:
        candidates = self._candidates(sample)
        keys = [
            vote_key(
                call.text,
                sample.task_type,
                self.vote_choice_parser,
                choice_count=len(sample.choices or ()),
            )
            for call in candidates
        ]
        counts: dict[str, int] = {}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
        winner = max(counts.items(), key=lambda item: item[1])[0]
        return self._result(candidates, keys.index(winner), vote_keys=keys)


class BestOfN(_ParallelSampling):
    """Select the candidate with the highest mean sampling log-probability.

    The score is label-free: it is the length-normalised log-probability of each
    candidate under the tempered distribution that produced it.
    """

    name = "best_of_n"

    def run(self, sample: Sample) -> ParadigmResult:
        candidates = self._candidates(sample)
        scores = [call.generation.mean_logprob for call in candidates]
        selected = max(range(len(candidates)), key=lambda index: scores[index])
        return self._result(candidates, selected, selection_scores=scores)
