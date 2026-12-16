"""Portable serialization for the compiled LoTR controller."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class LoTRArtifact:
    """All learned state needed at inference time; the backbone is not included.

    ``preprocessing`` (standardization and PCA statistics of the state basis) is
    only needed to place new readouts in the clustering space; online routing
    uses the probes and templates alone.
    """

    metadata: dict[str, Any]
    probe_state: dict[str, torch.Tensor]
    templates: torch.Tensor
    centroids: np.ndarray
    preprocessing: dict[str, np.ndarray] | None = None

    def validate(self) -> None:
        k = int(self.metadata["num_states"])
        layers = int(self.metadata["num_layers"])
        heads = int(self.metadata["num_heads"])
        hidden = int(self.metadata["hidden_size"])
        if (
            min(k, layers, heads, hidden) <= 0
            or not 0 <= int(self.metadata["foundation_layers"]) < layers
        ):
            raise ValueError("invalid controller dimensions")
        if not np.isfinite(self.centroids).all():
            raise ValueError("invalid centroids")
        if tuple(self.templates.shape) != (k, layers, heads):
            raise ValueError("templates must have shape [K, L, H]")
        if tuple(self.centroids.shape) != (k, int(self.metadata["cluster_dim"])):
            raise ValueError("centroids disagree with metadata")
        for layer in range(int(self.metadata["foundation_layers"]), layers):
            if f"layers.{layer}.weight" not in self.probe_state:
                raise ValueError(f"missing probe for routed layer {layer}")
            if tuple(self.probe_state[f"layers.{layer}.weight"].shape) != (k, hidden):
                raise ValueError(f"probe shape mismatch at layer {layer}")
            bias = self.probe_state.get(f"layers.{layer}.bias")
            if bias is None or tuple(bias.shape) != (k,):
                raise ValueError(f"invalid probe bias at layer {layer}")
        if any(not torch.isfinite(t).all() for t in self.probe_state.values()):
            raise ValueError("non-finite probe parameters")
        if not torch.allclose(
            self.templates[:, : int(self.metadata["foundation_layers"])],
            torch.ones_like(
                self.templates[:, : int(self.metadata["foundation_layers"])]
            ),
        ):
            raise ValueError("foundation-layer templates must be identity")
        if not bool(torch.isfinite(self.templates).all()):
            raise ValueError("templates contain non-finite values")
        if float(self.templates.min()) < 0.0 or float(self.templates.max()) > 1.0:
            raise ValueError("templates must lie in [0, 1]")


def save_artifact(path: str | Path, artifact: LoTRArtifact) -> None:
    artifact.validate()
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metadata.json").write_text(
        json.dumps(artifact.metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    torch.save(
        {key: value.detach().cpu() for key, value in artifact.probe_state.items()},
        destination / "probes.pt",
    )
    torch.save(artifact.templates.detach().cpu(), destination / "templates.pt")
    np.save(destination / "centroids.npy", artifact.centroids)
    if artifact.preprocessing is not None:
        np.savez(destination / "preprocessing.npz", **artifact.preprocessing)


def _safe_torch_load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_artifact(path: str | Path) -> LoTRArtifact:
    source = Path(path)
    preprocessing = None
    if (source / "preprocessing.npz").is_file():
        with np.load(source / "preprocessing.npz") as arrays:
            preprocessing = {key: arrays[key] for key in arrays.files}
    artifact = LoTRArtifact(
        metadata=json.loads((source / "metadata.json").read_text(encoding="utf-8")),
        probe_state=_safe_torch_load(source / "probes.pt"),
        templates=_safe_torch_load(source / "templates.pt").float(),
        centroids=np.load(source / "centroids.npy"),
        preprocessing=preprocessing,
    )
    artifact.validate()
    return artifact
