"""Scripted multi-stage paradigms: Plan-and-Solve and Self-Refine."""

from __future__ import annotations

from ..prompts import cued_user_root
from .base import Paradigm, ParadigmResult, Sample, TokenGenerator


class PlanAndSolve(Paradigm):
    """Write a numbered plan, then solve the task by following it."""

    name = "plan_and_solve"

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        plan_max_new_tokens: int,
        solve_max_new_tokens: int,
        temperature: float,
    ) -> None:
        super().__init__(generator, tokenizer)
        self.plan_max_new_tokens = plan_max_new_tokens
        self.solve_max_new_tokens = solve_max_new_tokens
        self.temperature = temperature

    def run(self, sample: Sample) -> ParadigmResult:
        root = cued_user_root(sample.question, sample.task_type, sample.choices)
        plan = self.complete(
            "plan",
            f"{root}\n\nFirst, write a concise plan with numbered steps only. Do not solve yet.",
            max_new_tokens=self.plan_max_new_tokens,
            temperature=self.temperature,
        )
        solve = self.complete(
            "solve",
            f"{root}\n\nPlan:\n{plan.text.strip()}\n\n"
            "Now solve the task by following the plan, and end with one clear final answer.",
            max_new_tokens=self.solve_max_new_tokens,
            temperature=self.temperature,
        )
        calls = [plan, solve]
        return ParadigmResult(answer=solve.text.strip(), calls=calls, trajectory=calls)


class SelfRefine(Paradigm):
    """Draft, critique the draft, then revise into a final answer."""

    name = "self_refine"

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        draft_max_new_tokens: int,
        critique_max_new_tokens: int,
        revise_max_new_tokens: int,
        temperature: float,
    ) -> None:
        super().__init__(generator, tokenizer)
        self.draft_max_new_tokens = draft_max_new_tokens
        self.critique_max_new_tokens = critique_max_new_tokens
        self.revise_max_new_tokens = revise_max_new_tokens
        self.temperature = temperature

    def run(self, sample: Sample) -> ParadigmResult:
        root = cued_user_root(sample.question, sample.task_type, sample.choices)
        draft = self.complete(
            "draft",
            f"{root}\n\nProvide your best initial solution.",
            max_new_tokens=self.draft_max_new_tokens,
            temperature=self.temperature,
        )
        draft_text = draft.text.strip()
        critique = self.complete(
            "critique",
            f"{root}\n\nDraft answer:\n{draft_text}\n\n"
            "List brief issues or uncertainty points in this draft.",
            max_new_tokens=self.critique_max_new_tokens,
            temperature=self.temperature,
        )
        revise = self.complete(
            "revise",
            f"{root}\n\nDraft answer:\n{draft_text}\n\nCritique:\n{critique.text.strip()}\n\n"
            "Now provide a corrected final answer only.",
            max_new_tokens=self.revise_max_new_tokens,
            temperature=self.temperature,
        )
        calls = [draft, critique, revise]
        return ParadigmResult(answer=revise.text.strip(), calls=calls, trajectory=calls)
