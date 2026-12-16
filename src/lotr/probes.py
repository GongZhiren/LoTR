"""Independent linear state probes for routed decoder layers."""

from __future__ import annotations

import copy
import zlib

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


def trajectory_split(records, fraction=0.1, seed=42):
    """Hold out whole trajectories within each dataset and strategy.

    Indices refer to the supplied sequence of eligible sentence readouts.
    A problem can occur under multiple strategies.
    """
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between zero and one")
    aliases = {"chain_of_thought": "cot", "plan_and_solve": "plan_solve"}
    strata, keys = {}, []
    for row in records:
        name = row["paradigm"]
        group = (row["dataset"], aliases.get(name, name))
        uid = str(row["trajectory_id"])
        keys.append((group, uid))
        strata.setdefault(group, {})[uid] = None
    held_out = set()
    for group, ids in sorted(strata.items()):
        # Reserve at least one trajectory per stratum, including singletons.
        offset = zlib.crc32("\0".join(group).encode())
        generator = torch.Generator().manual_seed(seed + offset)
        order = torch.randperm(len(ids), generator=generator).tolist()
        count = max(1, min(round(len(ids) * fraction), len(ids) - 1))
        values = list(ids)
        held_out.update((group, values[i]) for i in order[:count])
    if not held_out or sum(map(len, strata.values())) == len(held_out):
        raise ValueError("need two eligible trajectories in at least one stratum")
    mask = torch.tensor([key in held_out for key in keys], dtype=torch.bool)
    return torch.where(~mask)[0], torch.where(mask)[0]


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
    trajectory_rows=None,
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
    if trajectory_rows is not None:
        train_indices, val_indices = trajectory_split(
            trajectory_rows, validation_fraction, seed
        )
        if len(train_indices) + len(val_indices) != n:
            raise ValueError("trajectory metadata must align with selected readouts")
    else:
        if n < 3:
            raise ValueError("need at least three readouts")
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
        probe = nn.Linear(hidden_size, num_states).to(device)
        # The first minibatch permutation follows linear-layer initialization.
        layer_generator = torch.Generator().set_state(torch.get_rng_state())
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
