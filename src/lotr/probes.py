"""Independent linear state probes for routed decoder layers."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class LayerProbes(nn.Module):
    def __init__(
        self, hidden_size: int, num_states: int, num_layers: int, foundation_layers: int
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleDict(
            {
                str(layer): nn.Linear(hidden_size, num_states)
                for layer in range(foundation_layers, num_layers)
            }
        )

    def portable_state_dict(self) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {}
        for layer, probe in self.layers.items():
            state[f"layers.{layer}.weight"] = probe.weight.detach().cpu()
            state[f"layers.{layer}.bias"] = probe.bias.detach().cpu()
        return state


def fit_layer_probes(
    layer_readouts: np.ndarray,
    targets: torch.Tensor,
    *,
    rows: np.ndarray | None = None,
    foundation_layers: int = 3,
    epochs: int = 30,
    learning_rate: float = 1e-2,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    validation_fraction: float = 0.1,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[LayerProbes, dict[str, float]]:
    """Fit one probe per routed layer; keep each layer's best held-out-BCE epoch.

    ``layer_readouts`` is ``[N, L, D]`` and may be a memory map: only one layer
    (restricted to ``rows``, if given) is materialized in float32 at a time.
    """
    if layer_readouts.ndim != 3:
        raise ValueError("layer_readouts must be [N, L, D]")
    rows = np.arange(layer_readouts.shape[0]) if rows is None else np.asarray(rows)
    n, num_layers, hidden_size = len(rows), *layer_readouts.shape[1:]
    if len(targets) != n:
        raise ValueError("targets must have one row per selected readout")
    num_states = int(targets.shape[1])
    split_generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=split_generator)
    n_val = max(1, min(int(n * validation_fraction), n - 2))
    val_indices, train_indices = order[:n_val], order[n_val:]
    model = LayerProbes(hidden_size, num_states, num_layers, foundation_layers)
    metrics: dict[str, float] = {}
    target_cpu = targets.float().cpu()

    for layer in range(foundation_layers, num_layers):
        x = torch.from_numpy(np.asarray(layer_readouts[rows, layer], dtype=np.float32))
        layer_seed = seed + layer * 10_000
        torch.manual_seed(layer_seed)
        layer_generator = torch.Generator().manual_seed(layer_seed)
        probe = nn.Linear(hidden_size, num_states).to(device)
        optimizer = torch.optim.AdamW(
            probe.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        best_loss, best_state = float("inf"), None
        for _ in range(epochs):
            probe.train()
            shuffled = train_indices[
                torch.randperm(len(train_indices), generator=layer_generator)
            ]
            for start in range(0, len(shuffled), batch_size):
                indices = shuffled[start : start + batch_size]
                logits = probe(x[indices].to(device))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, target_cpu[indices].to(device)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            probe.eval()
            with torch.no_grad():
                logits = probe(x[val_indices].to(device))
                val_loss = float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, target_cpu[val_indices].to(device)
                    ).cpu()
                )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(probe.state_dict())
        if best_state is None:
            raise RuntimeError("probe training did not produce a checkpoint")
        probe.load_state_dict(best_state)
        model.layers[str(layer)] = probe.cpu()
        metrics[f"layer_{layer}_validation_bce"] = best_loss
    return model, metrics
