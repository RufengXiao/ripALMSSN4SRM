"""Explicit real-data protocol for SQ(.85), ESRM(1), EXT(2).

Preparation only: no optimizer runs, no changes to the original real loader,
AS strategy, previous validation protocols, regularization or source files.
Both algorithms must receive exactly the same computed lambda and input data.
"""
from __future__ import annotations

import math
from pathlib import Path

import real_alm_validation_protocol as original_protocol
import run_synthetic_design_pilot as pilot


WEIGHTS = (('superquantile', .85), ('esrm', 1.), ('extremile', 2.))
LOSSES = original_protocol.LOSSES
FACTORS = original_protocol.FACTORS
SPECS = original_protocol.SPECS


def source_hashes():
    return dict(original_protocol.source_hashes(), **{
        str(Path(__file__).resolve()): original_protocol.digest(__file__),
        str(Path(pilot.__file__).resolve()): original_protocol.digest(pilot.__file__)})


def task_grid():
    """Full original five-dataset, three-factor grid; never prune failures."""
    return [dict(dataset=dataset, loss=loss, weight_function=weight,
                 weight_arg=arg, factor=factor)
            for dataset in SPECS for loss in LOSSES for weight, arg in WEIGHTS
            for factor in FACTORS[loss]]


def load_preprocessed(name, root):
    """Original loader/preprocessing; canonicalize only the fingerprint copy.

    CSV preprocessing can return a Fortran-contiguous tensor. The older
    protocol's memoryview.cast fails for that legitimate layout. Never change
    actual tensor values, dtype or strides just to calculate a digest.
    """
    import hashlib
    import numpy as np
    import torch
    import legacy_Test2_RealData as original

    spec = original_protocol.spec_for(name, root)
    inputs = {spec[k]: original_protocol.digest(spec[k]) for k in ('path', 'label_path') if k in spec}
    if spec['kind'] == 'csv':
        raw, labels = original.load_csv_data(spec['path'])
    elif spec['kind'] == 'libsvm':
        raw, labels = original.load_libsvm_data(spec['path'], max_samples=None)
    else:
        raw, labels = original.load_uci_data(spec['path'], spec['label_path'], max_samples=None)
    if raw is None or labels is None:
        raise RuntimeError('original real loader failed; no substitute input')
    if tuple(raw.shape) != tuple(spec['shape']) or labels.shape != (raw.shape[0],):
        raise RuntimeError('original real shape mismatch')
    if not np.isfinite(raw).all() or not np.isfinite(labels).all():
        raise RuntimeError('nonfinite real input')
    X, y = original.preprocess_data(raw, labels)
    if X.dtype != torch.float64 or y.dtype != torch.float64 or not torch.isfinite(X).all():
        raise RuntimeError('invalid original preprocessing')
    if set(y.tolist()) != {-1., 1.}:
        raise RuntimeError('both original binary classes required')
    if any(original_protocol.digest(path) != sha for path, sha in inputs.items()):
        raise RuntimeError('real input changed during loading')
    meta = dict(dataset=name, shape=list(X.shape), original_input_sha256=inputs,
                X_sha256=hashlib.sha256(memoryview(np.ascontiguousarray(X.numpy())).cast('B')).hexdigest(),
                y_sha256=hashlib.sha256(memoryview(np.ascontiguousarray(y.numpy())).cast('B')).hexdigest(),
                preprocessing='original_Test2_StandardScaler_then_column_L2_preserve_original_input_dtype',
                evaluation_split='training_monitor_only_not_holdout', synthetic_eta_policy_used=False,
                fingerprint_layout='canonical_C_order_values_tensor_layout_unchanged')
    return X, y, meta


def lambda_and_kwargs(X, y, loss, weight, arg, factor, *, trace=True):
    from src.util.data_loader import calculate_l1_reg_max

    if loss not in LOSSES or (weight, arg) not in WEIGHTS or factor not in FACTORS[loss]:
        raise ValueError('undeclared target risk/loss or original real factor')
    upper = float(calculate_l1_reg_max(X, y, weight, arg, loss))
    if not math.isfinite(upper) or upper <= 0:
        raise RuntimeError('invalid original real spectral l1_max; no substitute lambda')
    lam = factor * upper
    # Same numerical overlay as the current synthetic pilot, REAL outer cap retained.
    settings = dict(pilot.alm_arguments(X.shape[0], X.shape[1], loss, lam, upper,
                                       dict(alm_max_iter=300, tol=1e-5, objtol=1e-7)),
                    trace=trace)
    return lam, upper, settings, dict(
        lambda_policy='original_real_factor_times_sorted_spectral_l1_max',
        l1_factor_nominal=factor, l1_factor_actual=lam / upper,
        l1_max=upper, l1_reg=lam, original_real_outer_budget=300,
        final_tol=1e-5, final_objtol=1e-7, target_risk_parameter=arg,
        no_new_parameter_candidate=True, no_fits_or_launches_by_protocol=True)
