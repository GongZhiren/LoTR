"""Token-level decoding shared by the Identity and LoTR arms.

Both arms run the same uncached autoregressive loop: every step re-encodes the
full sequence and reads the next-token distribution from the last position.
The Identity arm keeps every head gate at one. The LoTR arm infers a route each
time a sentence delimiter closes a long-enough sentence and applies the
resulting head gates from the delimiter position onward, so earlier positions
keep the gates under which they were produced (causal-position preservation).

This mirrors the runtime that produced the paper's numbers, where the Identity
arm was the same loop with routing forced to identity rather than a separate
KV-cached ``model.generate`` fast path.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from .artifact import LoTRArtifact
from .assignment import assign_gates
from .model import ModelBundle
from .routing import route_from_readouts
from .segmentation import delimiter_token_ids


@dataclass(frozen=True)
class RoutingSchedule:
    """When a closed sentence is allowed to trigger a routing update."""

    minimum_sentence_tokens: int = 6
    boundary_cooldown_tokens: int = 2
    max_routing_updates: int = 8

    def __post_init__(self) -> None:
        if self.minimum_sentence_tokens < 2:
            # A sentence must contain at least one encoded token besides its delimiter.
            raise ValueError("minimum_sentence_tokens must be at least 2")


@dataclass
class Generation:
    """One decoding call: token ids, sampling log-probabilities, routing telemetry."""

    prompt_ids: list[int]
    completion_ids: list[int]
    token_logprobs: list[float]
    stopped_by_eos: bool
    routing_updates: int = 0
    state_activations: list[list[list[float]]] = field(default_factory=list)

    @property
    def mean_logprob(self) -> float:
        """Length-normalised log-probability under the sampling distribution."""
        if not self.token_logprobs:
            return float("-inf")
        return sum(self.token_logprobs) / len(self.token_logprobs)

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.completion_ids)


def sample_seed(sample_id: str, base: int = 42) -> int:
    """Per-sample seed: first 8 bytes of ``sha256(f"{base}\\0{id}")`` modulo 2**31."""
    digest = hashlib.sha256(f"{base}\0{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def seed_everything(seed: int) -> None:
    """Seed the global Python, NumPy and torch generators used during decoding.

    Stochastic paradigms draw from the global torch generator, so seeding it per
    sample makes every sample's random stream independent of earlier samples.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sanitised_logits(logits: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(logits.float().view(-1), nan=0.0, posinf=1e4, neginf=-1e4)


def sample_next_token(logits: torch.Tensor, temperature: float) -> int:
    """Greedy at ``temperature <= 0``; otherwise multinomial over tempered logits."""
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    values = _sanitised_logits(logits)
    scaled = torch.clamp(values / max(float(temperature), 1e-8), min=-80.0, max=80.0)
    probabilities = torch.softmax(scaled, dim=-1)
    probabilities = torch.nan_to_num(
        probabilities, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(min=0.0)
    total = probabilities.sum()
    if not torch.isfinite(total) or float(total) <= 0.0:
        return int(values.argmax(dim=-1).item())
    return int(torch.multinomial(probabilities / total, num_samples=1).item())


def sampling_logprob(logits: torch.Tensor, token_id: int, temperature: float) -> float:
    """Log-probability of ``token_id`` under the distribution it was drawn from."""
    values = _sanitised_logits(logits)
    if temperature > 0.0:
        values = torch.clamp(
            values / max(float(temperature), 1e-8), min=-80.0, max=80.0
        )
    return float(torch.log_softmax(values, dim=-1)[int(token_id)].item())


class Generator:
    """Decode with all gates fixed to one (``artifact=None``) or with LoTR routing."""

    def __init__(
        self,
        bundle: ModelBundle,
        artifact: LoTRArtifact | None = None,
        *,
        probe_scale: float = 1.0,
        schedule: RoutingSchedule | None = None,
        assignment: str | None = None,
    ) -> None:
        if assignment is not None and (
            artifact is None or assignment not in ("matched", "mismatch", "shuffle")
        ):
            raise ValueError("choose a valid assignment with a controller")
        self.assignment = assignment
        self.bundle = bundle
        self.artifact = artifact
        self.probe_scale = float(probe_scale)
        self.schedule = schedule or RoutingSchedule()
        self.delimiters = frozenset(delimiter_token_ids(bundle.tokenizer))
        self.eos_token_id = bundle.tokenizer.eos_token_id
        config = bundle.model.config
        self.num_layers = int(config.num_hidden_layers)
        self.num_heads = int(config.num_attention_heads)
        if artifact is not None:
            artifact.validate()
            expected = (
                self.num_layers,
                self.num_heads,
                int(config.hidden_size),
            )
            found = (
                int(artifact.metadata["num_layers"]),
                int(artifact.metadata["num_heads"]),
                int(artifact.metadata["hidden_size"]),
            )
            if found != expected:
                raise ValueError(
                    f"artifact/backbone mismatch: artifact={found}, model={expected}"
                )

    @property
    def routed(self) -> bool:
        return self.artifact is not None

    def generate(
        self, prompt_ids: Sequence[int], *, max_new_tokens: int, temperature: float
    ) -> Generation:
        """Decode at most ``max_new_tokens`` tokens after ``prompt_ids``."""
        sequence = [int(token) for token in prompt_ids]
        prompt_length = len(sequence)
        device = self.bundle.device
        position_gates = (
            torch.ones(
                self.num_layers,
                prompt_length + max_new_tokens,
                self.num_heads,
                device=device,
                dtype=torch.float32,
            )
            if self.routed
            else None
        )
        active_gates = torch.ones(
            self.num_layers, self.num_heads, device=device, dtype=torch.float32
        )
        sentence_start = prompt_length
        last_update_step = -(10**9)
        updates = 0
        activations_trace: list[list[list[float]]] = []
        logprobs: list[float] = []
        stopped_by_eos = False

        for step in range(max_new_tokens):
            ids = torch.tensor([sequence], dtype=torch.long, device=device)
            gates = (
                None if position_gates is None else position_gates[:, : len(sequence)]
            )
            output = self._forward(ids, gates)
            logits = output.logits[0, -1]
            next_token = sample_next_token(logits, temperature)
            logprobs.append(sampling_logprob(logits, next_token, temperature))
            sequence.append(next_token)

            if self.routed and next_token in self.delimiters:
                if (
                    len(sequence) - sentence_start
                    >= self.schedule.minimum_sentence_tokens
                    and step - last_update_step
                    >= self.schedule.boundary_cooldown_tokens
                    and updates < self.schedule.max_routing_updates
                ):
                    active_gates, activations = self._route(
                        output.hidden_states, sentence_start, len(sequence) - 1
                    )
                    activations_trace.append(activations.tolist())
                    updates += 1
                    last_update_step = step
                # Every delimiter closes the current sentence, including those whose
                # update was suppressed by the length, cooldown or budget rules.
                sentence_start = len(sequence)
            if position_gates is not None:
                # The appended token is the newest causal position; a route computed
                # at a delimiter therefore first affects the next sentence's tokens.
                position_gates[:, len(sequence) - 1] = active_gates
            if self.eos_token_id is not None and next_token == int(self.eos_token_id):
                stopped_by_eos = True
                break

        return Generation(
            prompt_ids=sequence[:prompt_length],
            completion_ids=sequence[prompt_length:],
            token_logprobs=logprobs,
            stopped_by_eos=stopped_by_eos,
            routing_updates=updates,
            state_activations=activations_trace,
        )

    def _forward(self, ids: torch.Tensor, gates: torch.Tensor | None):
        """Full-sequence forward under ``gates`` with logits and all hidden states."""
        return self.bundle.forward(ids, gates=gates, use_cache=True)

    def _route(
        self, hidden_states: Sequence[torch.Tensor], start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean-pool each layer over the closed sentence ``[start, end)`` and route.

        ``end`` excludes the delimiter just sampled: it has not been encoded yet.
        Readouts are pooled in the backbone dtype, then probed in float32 on CPU,
        exactly as in the reference runtime.
        """
        if len(hidden_states) < self.num_layers + 1:
            raise RuntimeError(
                "model did not return one hidden state per decoder layer"
            )
        readouts = torch.stack(
            [
                hidden_states[layer + 1][:, start:end].mean(dim=1)[0].float().cpu()
                for layer in range(self.num_layers)
            ]
        )
        gates, activations = route_from_readouts(
            readouts,
            self.artifact.probe_state,
            self.artifact.templates,
            foundation_layers=int(self.artifact.metadata["foundation_layers"]),
            probe_scale=self.probe_scale,
        )
        if self.assignment is not None:
            gates = assign_gates(
                activations,
                self.artifact.templates,
                mode=self.assignment,
                foundation_layers=int(self.artifact.metadata["foundation_layers"]),
                dtype=hidden_states[-1].dtype,
            )
        return gates.to(self.bundle.device, torch.float32), activations


__all__ = [
    "Generation",
    "Generator",
    "RoutingSchedule",
    "sample_next_token",
    "sample_seed",
    "sampling_logprob",
    "seed_everything",
]
