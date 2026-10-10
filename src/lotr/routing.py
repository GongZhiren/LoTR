"""The paper's non-exclusive state mixture and pathway composition."""

from __future__ import annotations

import torch


def state_activations(logits: torch.Tensor, scale: float) -> torch.Tensor:
    """Equation (3): independent sigmoid activations rather than a softmax."""
    return torch.sigmoid(float(scale) * logits)


def compose_gates(
    activations: torch.Tensor,
    templates: torch.Tensor,
    *,
    foundation_layers: int = 3,
) -> torch.Tensor:
    """Mix state templates and clip each head coefficient to [0, 1]."""
    if activations.ndim != 2:
        raise ValueError("activations must be [L, K]")
    if templates.ndim != 3:
        raise ValueError("templates must be [K, L, H]")
    k, layers, _ = templates.shape
    if tuple(activations.shape) != (layers, k):
        raise ValueError("activations and templates have incompatible dimensions")
    gates = torch.einsum("lk,klh->lh", activations, templates.to(activations))
    gates = gates.clamp(0.0, 1.0)
    if foundation_layers:
        gates[:foundation_layers] = 1.0
    return gates


def route_from_readouts(
    layer_readouts: torch.Tensor,
    probe_state: dict[str, torch.Tensor],
    templates: torch.Tensor,
    *,
    foundation_layers: int,
    probe_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map one sentence's layer readouts [L,D] to next-sentence gates [L,H]."""
    layers = int(layer_readouts.shape[0])
    state_rows = []
    for layer in range(layers):
        if layer < foundation_layers:
            state_rows.append(
                torch.zeros(templates.shape[0], device=layer_readouts.device)
            )
            continue
        weight = probe_state[f"layers.{layer}.weight"].to(layer_readouts)
        bias = probe_state[f"layers.{layer}.bias"].to(layer_readouts)
        logits = torch.nn.functional.linear(layer_readouts[layer], weight, bias)
        state_rows.append(state_activations(logits, probe_scale))
    activations = torch.stack(state_rows)
    return compose_gates(
        activations, templates, foundation_layers=foundation_layers
    ), activations
