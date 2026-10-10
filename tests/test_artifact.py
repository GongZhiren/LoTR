import numpy as np
import torch

from lotr.artifact import LoTRArtifact, load_artifact, save_artifact


def test_artifact_round_trip(tmp_path):
    probes = {}
    for layer in (1, 2):
        probes[f"layers.{layer}.weight"] = torch.zeros(2, 4)
        probes[f"layers.{layer}.bias"] = torch.zeros(2)
    artifact = LoTRArtifact(
        metadata={
            "num_states": 2,
            "num_layers": 3,
            "num_heads": 2,
            "hidden_size": 4,
            "cluster_dim": 2,
            "foundation_layers": 1,
        },
        probe_state=probes,
        templates=torch.ones(2, 3, 2),
        centroids=np.zeros((2, 2), dtype=np.float32),
        preprocessing={"mean": np.zeros(4, dtype=np.float32)},
    )
    save_artifact(tmp_path, artifact)
    loaded = load_artifact(tmp_path)
    assert torch.equal(loaded.templates, artifact.templates)
    assert loaded.metadata == artifact.metadata
