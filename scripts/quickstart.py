"""Run one routing update on CPU with the bundled Llama controller."""

from pathlib import Path

import torch

from lotr.artifact import load_artifact
from lotr.routing import route_from_readouts


def main():
    controller = load_artifact(
        Path(__file__).resolve().parents[1] / "artifacts/paper-v1/llama_3_1_8b"
    )
    cfg = controller.metadata
    # Substitute the pooled layer readouts of a completed sentence in a real model.
    readouts = torch.randn(
        cfg["num_layers"],
        cfg["hidden_size"],
        generator=torch.Generator().manual_seed(42),
    )
    gates, weights = route_from_readouts(
        readouts,
        controller.probe_state,
        controller.templates,
        foundation_layers=cfg["foundation_layers"],
        probe_scale=cfg["probe_scale"],
    )
    assert torch.all(gates[: cfg["foundation_layers"]] == 1)
    assert torch.all((gates >= 0) & (gates <= 1))
    print("State weights per layer:", tuple(weights.shape))
    print("Head gates per layer:", tuple(gates.shape))
    print("Gates below one:", int((gates < 1).sum()))


if __name__ == "__main__":
    main()
