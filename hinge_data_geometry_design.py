"""Paired data-design diagnostics, not a replacement production generator.

Separate support cardinality from pre-mask mean-shift energy s*mu**2.
The s=20, mu=1 arm is byte-identical to the retained location generator.
All arms share labels, Gaussian draws, dropout masks, and nested supports.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np


DESIGNS = (
    dict(name="s20_energy20", support_size=20, signal_energy=20.),
    dict(name="s40_energy20", support_size=40, signal_energy=20.),
    dict(name="s20_energy40", support_size=20, signal_energy=40.),
    dict(name="s40_energy40", support_size=40, signal_energy=40.),
)


def array_digest(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def generate_paired_data(n_train, n_validation, d, seed, *, support_size, signal_energy,
                         sparsity=.7):
    if (type(n_train) is not int or n_train < 1 or type(n_validation) is not int
            or n_validation < 0 or type(d) is not int or d < 20
            or type(support_size) is not int or not 20 <= support_size <= d
            or not math.isfinite(signal_energy) or signal_energy <= 0
            or not 0 <= sparsity < 1):
        raise ValueError("invalid paired data geometry")
    streams = np.random.SeedSequence(seed).spawn(4)
    support_rng, train_rng, validation_rng, extension_rng = [np.random.default_rng(s) for s in streams]
    base = support_rng.choice(d, 20, replace=False)
    base_signs = support_rng.choice(np.array([-1., 1.]), 20)
    remaining = np.setdiff1d(np.arange(d), base)
    extra = extension_rng.choice(remaining, support_size - 20, replace=False)
    extra_signs = extension_rng.choice(np.array([-1., 1.]), support_size - 20)
    support = np.concatenate((base, extra))
    signs = np.concatenate((base_signs, extra_signs))
    mu = math.sqrt(signal_energy / support_size)
    diagnostics = {}

    def sample(rng, n, split):
        labels = rng.choice(np.array([-1., 1.], dtype=np.float32), n)
        features = rng.standard_normal((n, d), dtype=np.float32)
        features[:, support] += labels[:, None] * (mu * signs.astype(np.float32))[None, :]
        mask = rng.random((n, d), dtype=np.float32) >= sparsity
        diagnostics[split + "_dropout_mask_sha256"] = array_digest(mask)
        diagnostics[split + "_unobserved_signal_rows"] = int((~mask[:, support]).all(axis=1).sum())
        features *= mask
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms[norms == 0] = 1.
        features /= norms
        return features.astype(np.float64), labels.astype(np.float64)

    X, y = sample(train_rng, n_train, "train")
    V, v = sample(validation_rng, n_validation, "validation")
    direction = signs * math.sqrt(d / support_size)
    meta = dict(n=n_train, d=d, seed=seed, n_validation=n_validation, mu=mu,
        support_size=support_size, sparsity=sparsity, signal_energy=signal_energy,
        expected_masked_mean_energy=(1 - sparsity) * signal_energy,
        energy_definition="s*mu**2 before dropout and row normalization; not an exact post-normalization SNR",
        family="paired_sparse_gaussian_location", support_indices=support.tolist(),
        true_coefficients={str(int(j)): float(b) for j, b in zip(support, direction)},
        true_coefficients_meaning="known discriminating direction, never an initialization",
        common_random_numbers=True, nested_retained_20_feature_support=True,
        evaluation_split="validation", test_generated=False, **diagnostics)
    return X, V, y, v, meta


def prepare_data(directory, case, seed, design):
    from pathlib import Path
    import torch
    from src.util.data_loader import calculate_l1_reg_max
    from run_synthetic_design_pilot import write_json

    directory = Path(directory)
    if directory.exists():
        raise ValueError("fresh data directory required; never overwrite cached evidence")
    X, V, y, v, meta = generate_paired_data(250 * case, 1000, 5000 * case, seed,
        support_size=design["support_size"], signal_energy=design["signal_energy"])
    T, labels = torch.from_numpy(X), torch.from_numpy(y)
    support = meta["support_indices"]
    beta = np.array([meta["true_coefficients"][str(j)] for j in support])
    meta.update(case=case, design_name=design["name"],
        lambda_ref_hinge=float((T.T @ labels).abs().max()),
        legacy_upper_hinge={"esrm": float(calculate_l1_reg_max(T, labels, "esrm", .1, "hinge"))},
        oracle_train_accuracy=float(np.mean((X[:, support] @ beta >= 0) == (y > 0))),
        oracle_validation_accuracy=float(np.mean((V[:, support] @ beta >= 0) == (v > 0))),
        zero_fraction_train=float(np.mean(X == 0)),
        label_positive_train=float(np.mean(y > 0)), label_positive_validation=float(np.mean(v > 0)))
    directory.mkdir(parents=True)
    for name, array in (("X", X), ("V", V), ("y", y), ("v", v)):
        np.save(str(directory / (name + ".npy")), array, allow_pickle=False)
        meta[name + "_sha256"] = array_digest(array)
    write_json(directory / "metadata.json", meta)
    return directory
