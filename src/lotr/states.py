"""State-basis construction and soft cluster targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


@dataclass
class StateBasis:
    labels: np.ndarray
    centroids: np.ndarray
    targets: torch.Tensor
    preprocessing: dict[str, np.ndarray]
    silhouette: float


def transform_readouts(
    readouts: np.ndarray, preprocessing: dict[str, np.ndarray]
) -> np.ndarray:
    x = np.asarray(readouts, dtype=np.float32)
    x = (x - preprocessing["mean"]) / preprocessing["std"]
    x = (x - preprocessing["pca_mean"]) @ preprocessing["pca_components"].T
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def soft_cluster_targets(
    features: np.ndarray,
    centroids: np.ndarray,
    labels: np.ndarray,
    *,
    temperature: float = 1.0,
    assigned_weight: float = 0.15,
) -> torch.Tensor:
    x = torch.as_tensor(features, dtype=torch.float32)
    c = torch.as_tensor(centroids, dtype=torch.float32)
    logits = -torch.cdist(x, c).square() / (2.0 * max(float(temperature), 1e-6) ** 2)
    geometric = torch.softmax(logits, dim=-1)
    assigned = torch.nn.functional.one_hot(
        torch.as_tensor(labels, dtype=torch.long), num_classes=c.shape[0]
    ).float()
    targets = (1.0 - assigned_weight) * geometric + assigned_weight * assigned
    return targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def fit_state_basis(
    final_readouts: np.ndarray,
    *,
    num_states: int = 6,
    pca_dim: int = 3,
    temperature: float = 1.0,
    assigned_weight: float = 0.15,
    seed: int = 42,
) -> StateBasis:
    """Cluster standardized, PCA-projected, row-normalized readouts into K states."""
    x = np.asarray(final_readouts, dtype=np.float32)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-4)
    standardized = (x - mean) / std
    # The paper artifacts use the same bounded-memory path even when the bank
    # fits in RAM: fit PCA on a deterministic (at most 32k-row) subset, then
    # refine initialized centers over twelve shuffled mini-batch passes.
    subset_size = min(32_000, len(standardized))
    rng = np.random.RandomState(seed)
    subset_indices = rng.choice(len(standardized), size=subset_size, replace=False)
    pca = PCA(n_components=pca_dim, random_state=seed, svd_solver="randomized")
    pca.fit(standardized[subset_indices])
    projected = pca.transform(standardized).astype(np.float32)
    projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-8)
    initializer = KMeans(n_clusters=num_states, random_state=seed, n_init="auto")
    initializer.fit(projected[subset_indices])
    batch_size = min(4096, max(256, len(projected)))
    batch_size = max(batch_size, num_states, 2)
    clusterer = MiniBatchKMeans(
        n_clusters=num_states,
        init=initializer.cluster_centers_,
        batch_size=batch_size,
        random_state=seed,
        n_init=1,
        max_iter=100,
    )
    refinement_rng = np.random.RandomState(seed)
    for _ in range(12):
        order = refinement_rng.permutation(len(projected))
        for start in range(0, len(projected), batch_size * 4):
            clusterer.partial_fit(projected[order[start : start + batch_size * 4]])
    labels = clusterer.predict(projected)
    centroids = clusterer.cluster_centers_.astype(np.float32)
    targets = soft_cluster_targets(
        projected,
        centroids,
        labels,
        temperature=temperature,
        assigned_weight=assigned_weight,
    )
    preprocessing = {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "pca_mean": pca.mean_.astype(np.float32),
        "pca_components": pca.components_.astype(np.float32),
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float32),
    }
    return StateBasis(
        labels=labels,
        centroids=centroids,
        targets=targets,
        preprocessing=preprocessing,
        silhouette=float(silhouette_score(projected, labels))
        if num_states > 1
        else 0.0,
    )
