"""Search paradigms over short reasoning steps: Constrained Beam and mini-MCTS.

Both expand partial reasoning with sampled steps, score each expansion with a
greedy 1-10 self-judgement, and finish with a greedy answer call conditioned on
the best reasoning found. A tree token budget (prompt plus completion tokens of
every expansion and judge call) stops further expansion once exhausted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..prompts import cued_user_root
from .base import Call, Paradigm, ParadigmResult, Sample, TokenGenerator, last_score

# The tree budget is never allowed below this many tokens.
MINIMUM_TREE_TOKENS = 1024


class _ReasoningSearch(Paradigm):
    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        step_max_new_tokens: int,
        score_max_new_tokens: int,
        answer_max_new_tokens: int,
        expansion_temperature: float,
        max_tree_tokens: int,
    ) -> None:
        super().__init__(generator, tokenizer)
        self.step_max_new_tokens = step_max_new_tokens
        self.score_max_new_tokens = score_max_new_tokens
        self.answer_max_new_tokens = answer_max_new_tokens
        self.expansion_temperature = expansion_temperature
        self.tree_budget = max(MINIMUM_TREE_TOKENS, int(max_tree_tokens))

    def _expand(self, root: str, reasoning: str, instruction: str) -> Call:
        return self.complete(
            "expand",
            f"{root}\n\nCurrent reasoning:\n{reasoning}\n\n{instruction}",
            max_new_tokens=self.step_max_new_tokens,
            temperature=self.expansion_temperature,
        )

    def _judge(self, root: str, reasoning: str, instruction: str) -> Call:
        return self.complete(
            "judge",
            f"{root}\n\nCandidate reasoning:\n{reasoning}\n\n{instruction}",
            max_new_tokens=self.score_max_new_tokens,
            temperature=0.0,
        )

    def _answer(self, root: str, reasoning: str, instruction: str) -> Call:
        return self.complete(
            "answer",
            f"{root}\n\nReasoning draft:\n{reasoning}\n\n{instruction}",
            max_new_tokens=self.answer_max_new_tokens,
            temperature=0.0,
        )


class ConstrainedBeam(_ReasoningSearch):
    """Breadth-limited beam search over judged reasoning steps.

    Each beam proposes ``branch_per_beam`` next steps per depth; a candidate's
    score is its parent's score plus the judge's score, and the ``beam_width``
    best candidates survive to the next depth.
    """

    name = "constrained_beam"

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        max_depth: int,
        beam_width: int,
        branch_per_beam: int,
        **search_budget,
    ) -> None:
        super().__init__(generator, tokenizer, **search_budget)
        self.max_depth = max(1, max_depth)
        self.beam_width = max(1, beam_width)
        self.branch_per_beam = max(1, branch_per_beam)

    def run(self, sample: Sample) -> ParadigmResult:
        root = cued_user_root(sample.question, sample.task_type, sample.choices)
        beams: list[tuple[str, float]] = [("", 0.0)]
        calls: list[Call] = []
        expansions: list[Call] = []
        used = 0
        for _ in range(self.max_depth):
            candidates: list[tuple[str, float]] = []
            for reasoning, base_score in beams:
                for _ in range(self.branch_per_beam):
                    if used >= self.tree_budget:
                        break
                    step = self._expand(
                        root, reasoning, "Continue with one concise, useful next step."
                    )
                    used += step.generation.total_tokens
                    extended = (reasoning + "\n" + step.text).strip()
                    judge = self._judge(
                        root,
                        extended,
                        "Score this candidate from 1 to 10 for correctness potential. "
                        "Output one number only.",
                    )
                    used += judge.generation.total_tokens
                    calls += [step, judge]
                    expansions.append(step)
                    candidates.append((extended, base_score + last_score(judge.text)))
                if used >= self.tree_budget:
                    break
            if not candidates:
                break
            candidates.sort(key=lambda item: item[1], reverse=True)
            beams = candidates[: self.beam_width]
        answer = self._answer(root, beams[0][0], "Provide the final answer only.")
        calls.append(answer)
        return ParadigmResult(
            answer=answer.text.strip(),
            calls=calls,
            trajectory=[*expansions, answer],
            details={"final_beams": [list(beam) for beam in beams]},
        )


@dataclass
class _Node:
    reasoning: str
    visits: int
    value_sum: float
    children: list[int] = field(default_factory=list)

    @property
    def mean_value(self) -> float:
        return self.value_sum / max(1, self.visits)


class MiniMCTS(_ReasoningSearch):
    """A small UCT-style tree search over judged reasoning steps.

    Each iteration descends by PUCT (uniform prior, at most 8 nodes deep),
    expands the reached node with ``expand_branch`` children whose judge score
    is backed up along the selection path, and finally answers from the node
    with the highest mean value.
    """

    name = "mini_mcts"
    MAX_SELECTION_DEPTH = 8

    def __init__(
        self,
        generator: TokenGenerator,
        tokenizer,
        *,
        iterations: int,
        expand_branch: int,
        c_puct: float,
        **search_budget,
    ) -> None:
        super().__init__(generator, tokenizer, **search_budget)
        self.iterations = max(1, iterations)
        self.expand_branch = max(1, expand_branch)
        self.c_puct = float(c_puct)

    def _puct(self, node: _Node, parent_visits: int) -> float:
        exploitation = node.value_sum / node.visits if node.visits > 0 else 0.0
        exploration = self.c_puct * math.sqrt(max(1, parent_visits)) / (1 + node.visits)
        return exploitation + exploration

    def run(self, sample: Sample) -> ParadigmResult:
        root = cued_user_root(sample.question, sample.task_type, sample.choices)
        nodes = [_Node(reasoning="", visits=0, value_sum=0.0)]
        calls: list[Call] = []
        expansions: list[Call] = []
        used = 0
        for _ in range(self.iterations):
            if used >= self.tree_budget:
                break
            current, path = 0, [0]
            while nodes[current].children:
                parent_visits = max(1, nodes[current].visits)
                current = max(
                    nodes[current].children,
                    key=lambda child: self._puct(nodes[child], parent_visits),
                )
                path.append(current)
                if len(path) >= self.MAX_SELECTION_DEPTH:
                    break
            leaf = nodes[current].reasoning
            new_children: list[int] = []
            for _ in range(self.expand_branch):
                if used >= self.tree_budget:
                    break
                step = self._expand(root, leaf, "Propose one next reasoning step.")
                used += step.generation.total_tokens
                extended = (leaf + "\n" + step.text).strip()
                judge = self._judge(
                    root,
                    extended,
                    "Score this reasoning from 1 to 10 for solving potential. "
                    "Output one number only.",
                )
                used += judge.generation.total_tokens
                calls += [step, judge]
                expansions.append(step)
                score = last_score(judge.text)
                nodes.append(_Node(reasoning=extended, visits=1, value_sum=score))
                new_children.append(len(nodes) - 1)
                for index in path:
                    nodes[index].visits += 1
                    nodes[index].value_sum += score
            nodes[current].children.extend(new_children)
        if len(nodes) > 1:
            best = max(range(1, len(nodes)), key=lambda index: nodes[index].mean_value)
            best_reasoning = nodes[best].reasoning
        else:
            best_reasoning = ""
        answer = self._answer(
            root, best_reasoning, "Now provide the final answer only."
        )
        calls.append(answer)
        return ParadigmResult(
            answer=answer.text.strip(),
            calls=calls,
            trajectory=[*expansions, answer],
            details={"num_nodes": len(nodes)},
        )
