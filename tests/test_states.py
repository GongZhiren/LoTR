import numpy as np
import torch

from lotr.states import fit_state_basis, soft_cluster_targets, transform_readouts


def test_soft_targets_are_normalized_and_retain_assigned_mass():
    features = np.asarray([[0.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    centroids = features.copy()
    labels = np.asarray([0, 1])
    targets = soft_cluster_targets(features, centroids, labels)
    assert torch.allclose(targets.sum(dim=1), torch.ones(2))
    assert targets[0, 0] > targets[0, 1]
    assert targets[1, 1] > targets[1, 0]


def test_state_preprocessing_round_trip_shape():
    rng = np.random.default_rng(7)
    readouts = np.concatenate(
        [rng.normal(-2, 0.2, size=(12, 8)), rng.normal(2, 0.2, size=(12, 8))]
    ).astype(np.float32)
    basis = fit_state_basis(readouts, num_states=2, pca_dim=2)
    transformed = transform_readouts(readouts, basis.preprocessing)
    assert transformed.shape == (24, 2)
    assert np.allclose(np.linalg.norm(transformed, axis=1), 1.0, atol=1e-5)
