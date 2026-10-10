"""Pre-projection attention-head gating for supported decoder-only models."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(getattr(model, "base_model", None), "model", None),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        if hasattr(candidate, "layers"):
            return candidate.layers
        nested = getattr(candidate, "model", None)
        if nested is not None and hasattr(nested, "layers"):
            return nested.layers
    raise TypeError("unsupported decoder layout: expected a .layers module list")


class HeadGateHooks:
    """Scale concatenated head outputs immediately before each attention o_proj."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.gates: torch.Tensor | None = None
        self.num_heads = int(model.config.num_attention_heads)
        self.layers = decoder_layers(model)
        self.handles = []
        for layer_index, layer in enumerate(self.layers):
            attention = getattr(layer, "self_attn", None)
            projection = getattr(attention, "o_proj", None)
            if not isinstance(projection, nn.Module):
                raise TypeError(f"layer {layer_index} does not expose self_attn.o_proj")
            self.handles.append(
                projection.register_forward_pre_hook(self._make_hook(layer_index))
            )

    def set(self, gates: torch.Tensor | None) -> None:
        """Set [L,H] global gates or [L,T,H] causal-position gates."""
        self.gates = gates

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _make_hook(self, layer_index: int) -> Callable:
        def hook(_module: nn.Module, inputs: tuple):
            if self.gates is None or not inputs:
                return None
            hidden = inputs[0]
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                return None
            gate = self.gates[layer_index]
            if gate.ndim == 1:
                gate = gate.view(1, 1, self.num_heads, 1)
            elif gate.ndim == 2 and gate.shape == (hidden.shape[1], self.num_heads):
                gate = gate.view(1, hidden.shape[1], self.num_heads, 1)
            else:
                raise ValueError("gate row must be [H] or [T,H]")
            head_dim, remainder = divmod(hidden.shape[-1], self.num_heads)
            if remainder:
                raise ValueError(
                    "attention projection input is not divisible into heads"
                )
            gated = hidden.view(
                hidden.shape[0], hidden.shape[1], self.num_heads, head_dim
            )
            gated = gated * gate.to(device=hidden.device, dtype=hidden.dtype)
            return (gated.reshape_as(hidden),) + inputs[1:]

        return hook
