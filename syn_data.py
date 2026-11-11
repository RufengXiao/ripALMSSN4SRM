"""Frozen synthetic data generation used by Test1 and Test3."""
from __future__ import annotations

import math

import numpy as np


ENERGY = 20.0
SPARSITY = 0.7
SUPPORT_RULE = "min(d,max(20,floor(n/10)))"
RISKS = (("superquantile", 0.85), ("esrm", 1.0), ("extremile", 2.0))
LOSSES = ("binary_cross_entropy", "smoothed_hinge", "hinge")
ETA_BY_LOSS = {"binary_cross_entropy": 0.03, "smoothed_hinge": 0.03, "hinge": 0.1}


def geometry(n, d):
    if type(n) is not int or n < 1 or type(d) is not int or d < 20:
        raise ValueError("positive integer n and integer d>=20 required")
    support = min(d, max(20, n // 10))
    return dict(n=n, d=d, support_size=support, signal_energy=ENERGY,
                sparsity=SPARSITY, support_size_rule=SUPPORT_RULE)


def generate_paired_data(n_train, n_validation, d, seed, *, support_size,
                         signal_energy=ENERGY, sparsity=SPARSITY):
    if (type(n_train) is not int or n_train < 1 or type(n_validation) is not int
            or n_validation < 0 or type(d) is not int or d < 20
            or type(support_size) is not int or not 20 <= support_size <= d
            or not math.isfinite(signal_energy) or signal_energy <= 0
            or not 0 <= sparsity < 1):
        raise ValueError("invalid synthetic data geometry")
    streams = np.random.SeedSequence(seed).spawn(4)
    support_rng, train_rng, validation_rng, extension_rng = [
        np.random.default_rng(s) for s in streams]
    base = support_rng.choice(d, 20, replace=False)
    base_signs = support_rng.choice(np.array([-1., 1.]), 20)
    remaining = np.setdiff1d(np.arange(d), base)
    extra = extension_rng.choice(remaining, support_size - 20, replace=False)
    extra_signs = extension_rng.choice(np.array([-1., 1.]), support_size - 20)
    support = np.concatenate((base, extra))
    signs = np.concatenate((base_signs, extra_signs))
    mu = math.sqrt(signal_energy / support_size)
    def sample(rng, size, split):
        labels = rng.choice(np.array([-1., 1.], dtype=np.float32), size)
        features = rng.standard_normal((size, d), dtype=np.float32)
        features[:, support] += labels[:, None] * (mu * signs.astype(np.float32))[None, :]
        mask = rng.random((size, d), dtype=np.float32) >= sparsity
        features *= mask
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms[norms == 0] = 1.
        features /= norms
        return features.astype(np.float64), labels.astype(np.float64)

    X, y = sample(train_rng, n_train, "train")
    V, v = sample(validation_rng, n_validation, "validation")
    direction = signs * math.sqrt(d / support_size)
    metadata = dict(n=n_train, d=d, seed=seed, n_validation=n_validation, mu=mu,
        support_size=support_size, sparsity=sparsity, signal_energy=signal_energy,
        expected_masked_mean_energy=(1 - sparsity) * signal_energy,
        energy_definition="s*mu**2 before dropout and row normalization",
        family="scaled_common_class_conditional_gaussian", support_indices=support.tolist(),
        true_coefficients={str(int(j)): float(b) for j, b in zip(support, direction)},
        true_coefficients_meaning="known direction stored with the generated design",
        common_random_numbers=True, nested_retained_20_feature_support=True,
        evaluation_split="validation", test_generated=False)
    return X, V, y, v, metadata


def generate(n, n_validation, d, seed):
    """Generate the formal size-scaled support design."""
    config = geometry(n, d)
    X, V, y, v, metadata = generate_paired_data(
        n, n_validation, d, seed, support_size=config["support_size"])
    metadata.update(config, generation_accepts_loss_risk_or_method=False,
        common_X_y_across_losses_and_weights=True,
        independent_validation_rng=True, validation_not_used_to_fit_normalization=True,
        post_normalization_signal_energy_is_not_exactly_E20=True,
        float32_Gaussian_and_mask_draws_then_float64_arrays=True,
        no_rejection_sampling_of_difficult_rows_or_seeds=True,
        no_known_direction_initialization_or_screening=True)
    return X, V, y, v, metadata
