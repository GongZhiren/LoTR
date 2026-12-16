"""Gate assignment controls for the fixed-strength comparison."""

from __future__ import annotations

import numpy as np
import torch


def derangement(size: int, seed: int) -> torch.Tensor:
    """Draw a permutation with no fixed points."""
    if size < 2:
        raise ValueError("a derangement requires at least two elements")
    rng = np.random.default_rng(seed)
    for _ in range(10000):
        order = rng.permutation(size)
        if (order != np.arange(size)).all():
            return torch.from_numpy(order).long()
    raise RuntimeError("failed to draw a derangement")


def assign_gates(
    activations: torch.Tensor,
    templates: torch.Tensor,
    *,
    mode: str,
    dtype: torch.dtype,
    foundation_layers: int,
    seed: int = 17,
) -> torch.Tensor:
    """Preserve each layer's post-clip gates on a given prefix.

    Sorting uses the backbone precision. Head indices break ties in the
    mismatched route. Each assignment is fixed across routing updates.
    """
    states, layers, heads = templates.shape
    if mode not in ("matched", "mismatch", "shuffle"):
        raise ValueError("unknown gate assignment")
    if activations.shape != (layers, states):
        raise ValueError("state activations do not match templates")
    weights = activations.detach().float().cpu()
    bank = templates.detach().float().cpu()
    gates = torch.ones(layers, heads, dtype=dtype)
    permutation = derangement(states, seed) if mode == "mismatch" else None
    for layer in range(foundation_layers, layers):
        mixture = weights[layer, :, None]
        reference = (mixture * bank[:, layer]).sum(0).clamp(0, 1).to(dtype)
        if mode == "mismatch":
            wrong = (mixture * bank[permutation, layer]).sum(0).clamp(0, 1).to(dtype)
            rank = wrong.argsort(stable=True)
            gates[layer, rank] = reference.sort().values
        elif mode == "shuffle":
            gates[layer] = reference[derangement(heads, seed + 1009 * layer)]
        else:
            gates[layer] = reference
    return gates
