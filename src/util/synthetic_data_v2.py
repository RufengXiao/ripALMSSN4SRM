"""Independent sparse-margin synthetic data for validation experiments."""

from __future__ import annotations

import math

import numpy as np
import torch


def generate_sparse_logistic_data(
    n_train: int,
    n_test: int,
    n_features: int,
    seed: int,
    *,
    sparsity: float = 0.7,
    signal_strength: float = 3.0,
    label_noise: float = 0.2,
    support_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Generate independent train/test samples with a sparse logistic signal.

    Covariates are zero-inflated standard normal with the requested exact-zero
    probability. They are variance-scaled without centering, so sparsity is
    preserved. Labels are sampled from a logistic model with a shared sparse
    coefficient vector and independent Bernoulli noise.
    """
    if n_train < 1 or n_test < 0 or n_features < 1:
        raise ValueError("n_train/n_features must be positive and n_test nonnegative")
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    if signal_strength <= 0:
        raise ValueError("signal_strength must be positive")
    if label_noise < 0:
        raise ValueError("label_noise must be nonnegative")

    if support_size is None:
        support_size = max(5, int(round(0.25 * math.sqrt(n_train))))
    support_size = min(int(support_size), n_features)
    if support_size < 1:
        raise ValueError("support_size must be positive")

    child_sequences = np.random.SeedSequence(seed).spawn(3)
    support_rng, train_rng, test_rng = (
        np.random.default_rng(child) for child in child_sequences
    )
    support = support_rng.choice(n_features, size=support_size, replace=False)
    signs = support_rng.choice(np.array([-1.0, 1.0]), size=support_size)
    beta = signs * (signal_strength * math.sqrt(n_features / support_size))

    observed_probability = 1.0 - sparsity
    standardizer = np.float32(1.0 / math.sqrt(observed_probability))

    def sample(rng: np.random.Generator, n_samples: int):
        features = rng.standard_normal((n_samples, n_features), dtype=np.float32)
        mask = rng.random((n_samples, n_features), dtype=np.float32) < observed_probability
        features *= mask
        features *= standardizer
        row_norms = np.linalg.norm(features, axis=1, keepdims=True)
        row_norms[row_norms == 0.0] = 1.0
        features /= row_norms

        scores = features[:, support] @ beta.astype(np.float32, copy=False)
        noisy_scores = scores + rng.normal(0.0, label_noise, size=n_samples).astype(np.float32)
        labels = np.where(noisy_scores >= 0.0, 1.0, -1.0).astype(np.float32)

        return (
            torch.from_numpy(features).to(dtype=torch.float64),
            torch.from_numpy(labels).to(dtype=torch.float64),
        )

    X_train, y_train = sample(train_rng, n_train)
    X_test, y_test = sample(test_rng, n_test)
    metadata = {
        "seed": int(seed),
        "sparsity": float(sparsity),
        "signal_strength": float(signal_strength),
        "label_noise": float(label_noise),
        "support_size": int(support_size),
        "support_indices": support.astype(int).tolist(),
        "true_coefficients": {
            str(int(index)): float(value)
            for index, value in zip(support, beta)
        },
    }
    return X_train, X_test, y_train, y_test, metadata
