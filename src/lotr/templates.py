"""Gradient fitting of state-conditioned pathway templates."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch

from .model import ModelBundle


def build_template_pools(
    sentences: Iterable[tuple[Sequence[int], int, bool]],
    *,
    num_states: int,
    per_class: int,
    max_tokens: int,
    min_tokens: int,
) -> tuple[dict[int, list[list[int]]], dict[int, list[list[int]]]]:
    """Fill each state's correct/incorrect pools with the first eligible sentences.

    ``sentences`` yields ``(input_ids, state, correct)`` in the (already
    shuffled) visiting order. A sentence is eligible when its token prefix has
    at least ``min_tokens`` tokens; it enters the pool truncated to its first
    ``max_tokens`` tokens, which is the sequence scored by the template
    likelihood.
    """
    correct = {state: [] for state in range(num_states)}
    incorrect = {state: [] for state in range(num_states)}
    for input_ids, state, is_correct in sentences:
        if len(input_ids) < min_tokens:
            continue
        pool = (correct if is_correct else incorrect)[int(state)]
        if len(pool) < per_class:
            pool.append([int(token) for token in input_ids[:max_tokens]])
        if all(
            len(correct[k]) >= per_class and len(incorrect[k]) >= per_class
            for k in range(num_states)
        ):
            break
    return correct, incorrect


def token_weighted_log_likelihood(
    bundle: ModelBundle,
    sequences: Sequence[Sequence[int]],
    gates: torch.Tensor,
    *,
    batch_size: int = 4,
) -> torch.Tensor:
    total = torch.zeros((), device=bundle.device)
    token_count = 0
    pad = int(bundle.tokenizer.pad_token_id)
    for start in range(0, len(sequences), batch_size):
        rows = sequences[start : start + batch_size]
        width = max(len(row) for row in rows)
        ids = torch.full(
            (len(rows), width), pad, dtype=torch.long, device=bundle.device
        )
        mask = torch.zeros((len(rows), width), dtype=torch.bool, device=bundle.device)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = torch.as_tensor(row, device=bundle.device)
            mask[index, : len(row)] = True
        output = bundle.forward(
            ids,
            attention_mask=mask,
            gates=gates,
            gradient=True,
            use_cache=True,
            hidden_states=False,
        )
        log_probs = torch.log_softmax(output.logits[:, :-1].float(), dim=-1)
        selected = log_probs.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        valid = mask[:, 1:]
        total = total + (selected * valid).sum()
        token_count += int(valid.sum())
    return total / max(token_count, 1)


def fit_pathway_templates(
    bundle: ModelBundle,
    correct_pools: dict[int, list[list[int]]],
    incorrect_pools: dict[int, list[list[int]]],
    *,
    num_states: int,
    foundation_layers: int = 3,
    steps: int = 80,
    learning_rate: float = 0.05,
    contrast_weight: float = 0.3,
    identity_weight: float = 0.3,
    sentences_per_update: int = 12,
    batch_size: int = 4,
    initial_logit: float = 3.0,
    seed: int = 0,
) -> torch.Tensor:
    """Optimize Eq. (5) with the backbone and state assignments frozen."""
    layers = int(bundle.model.config.num_hidden_layers)
    heads = int(bundle.model.config.num_attention_heads)
    templates = torch.ones(num_states, layers, heads, dtype=torch.float32)
    rng = np.random.RandomState(seed)
    for state in range(num_states):
        positive = correct_pools[state]
        negative = incorrect_pools[state]
        if len(positive) < sentences_per_update or len(negative) < sentences_per_update:
            raise ValueError(
                f"state {state} does not have enough balanced template sentences"
            )
        theta = torch.full(
            (layers, heads),
            initial_logit,
            device=bundle.device,
            dtype=torch.float32,
            requires_grad=True,
        )
        optimizer = torch.optim.Adam([theta], lr=learning_rate)
        for _ in range(steps):
            pos_indices = rng.permutation(len(positive))[:sentences_per_update]
            neg_indices = rng.permutation(len(negative))[:sentences_per_update]
            positive_batch = [positive[int(index)] for index in pos_indices]
            negative_batch = [negative[int(index)] for index in neg_indices]
            gates = torch.sigmoid(theta)
            gates = torch.cat(
                [
                    torch.ones(foundation_layers, heads, device=bundle.device),
                    gates[foundation_layers:],
                ],
                dim=0,
            )
            positive_ll = token_weighted_log_likelihood(
                bundle, positive_batch, gates, batch_size=batch_size
            )
            negative_ll = token_weighted_log_likelihood(
                bundle, negative_batch, gates, batch_size=batch_size
            )
            identity_penalty = (1.0 - gates[foundation_layers:]).square().mean()
            loss = (
                -positive_ll
                + contrast_weight * negative_ll
                + identity_weight * identity_penalty
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            fitted = torch.sigmoid(theta).cpu()
            fitted[:foundation_layers] = 1.0
            templates[state] = fitted
        bundle.hooks.set(None)
    return templates
