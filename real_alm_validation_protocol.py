"""Faithful real-data protocol for later isolated ALM development workers.

Does not solve, launch jobs, cache a model, change data or choose a new
regularization rule. Loading delegates to the ORIGINAL Test2 functions.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import current_alm_profile_overlay as profile

LOSSES = ("binary_cross_entropy", "smoothed_hinge", "hinge")
WEIGHTS = {"extremile": 1.5, "superquantile": .85, "esrm": .1}
FACTORS = {"binary_cross_entropy": (.2, .07, .03),
           "smoothed_hinge": (.1, .05, .01), "hinge": (.1, .05, .01)}
SPECS = {
    "colon-cancer": dict(kind="libsvm", path="data/libsvm/colon-cancer.bz2", shape=(62, 2000)),
    "arcene": dict(kind="uci", path="data/uci/arcene_train.data",
        label_path="data/uci/arcene_train.labels", shape=(100, 10000)),
    "dexter": dict(kind="uci", path="data/uci/dexter_train.data",
        label_path="data/uci/dexter_train.labels", shape=(300, 20000)),
    "Liver_GSE50579": dict(kind="csv", path="data/Liver_GSE50579.csv", shape=(76, 36547)),
    "Breast_GSE45827": dict(kind="csv", path="data/Breast_GSE45827.csv", shape=(151, 54675)),
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def source_hashes():
    import DPALM_solver
    import legacy_Test2_RealData as original
    import src.util.data_loader as loading
    import src.optim.objective as objective
    hashes = {str(Path(module.__file__).resolve()): digest(module.__file__)
        for module in (original, loading, objective, DPALM_solver, profile)}
    hashes[str(Path(__file__).resolve())] = digest(__file__)
    return hashes


def spec_for(name, root):
    if name not in SPECS:
        raise ValueError("unknown original real-data dataset")
    # The launcher may point at a separate data checkout while the source
    # package remains self-contained and reproducible.
    data_root = Path(os.environ.get("RIPALMSSN_DATA_ROOT", root)).resolve()
    spec = dict(SPECS[name], name=name)
    for key in ("path", "label_path"):
        if key in spec:
            spec[key] = str((data_root / Path(spec[key]).relative_to("data")).resolve())
    return spec


def load_preprocessed(name, root):
    """Original dtype, label mapping, StandardScaler and COLUMN L2 order.

    Reject a missing/misidentified/nonfinite input rather than the original
    driver's broad exception/fallback. No subsampling and no preprocessing
    is fitted on any held-out split; original real experiments use training
    data as their monitor, not a separate generalization test.
    """
    import numpy as np
    import torch
    import legacy_Test2_RealData as original
    spec = spec_for(name, root)
    inputs = {spec[k]: digest(spec[k]) for k in ("path", "label_path") if k in spec}
    if spec["kind"] == "csv":
        raw, labels = original.load_csv_data(spec["path"])
    elif spec["kind"] == "libsvm":
        raw, labels = original.load_libsvm_data(spec["path"], max_samples=None)
    else:
        raw, labels = original.load_uci_data(spec["path"], spec["label_path"], max_samples=None)
    if raw is None or labels is None:
        raise RuntimeError("original real-data loader failed; no fake data or lambda fallback")
    if tuple(raw.shape) != tuple(spec["shape"]) or labels.shape != (raw.shape[0],):
        raise RuntimeError("actual original real-data shape mismatch")
    if not np.isfinite(raw).all() or not np.isfinite(labels).all():
        raise RuntimeError("nonfinite original real-data input")
    X, y = original.preprocess_data(raw, labels)
    if X.dtype != torch.float64 or y.dtype != torch.float64 or not torch.isfinite(X).all():
        raise RuntimeError("original preprocessing produced invalid tensors")
    if set(y.tolist()) != {-1., 1.}:
        raise RuntimeError("original binary labels are not both present")
    if any(digest(path) != sha for path, sha in inputs.items()):
        raise RuntimeError("original input changed during loading")
    metadata = dict(dataset=name, shape=list(X.shape), original_input_sha256=inputs,
        X_sha256=hashlib.sha256(memoryview(X.numpy()).cast("B")).hexdigest(),
        y_sha256=hashlib.sha256(memoryview(y.numpy()).cast("B")).hexdigest(),
        preprocessing="original_Test2_StandardScaler_then_column_L2_preserve_original_input_dtype",
        evaluation_split="training_monitor_only_not_holdout", synthetic_eta_policy_used=False)
    return X, y, metadata


def lambda_and_kwargs(X, y, loss, weight, arg, factor, *, trace=True):
    """Original REAL lambda rule plus the already-existing ALM overlay.

    Actual normalized lambda is retained, including floating boundary
    behavior of the frozen selector. Do not silently move lambda or apply
    a different factor threshold to force an adaptive branch.
    """
    import DPALM_solver
    from src.util.data_loader import calculate_l1_reg_max
    if loss not in LOSSES or weight not in WEIGHTS or arg != WEIGHTS[weight] or factor not in FACTORS[loss]:
        raise ValueError("undeclared original real-data factor/loss or approved risk parameter")
    upper = float(calculate_l1_reg_max(X, y, weight, arg, loss))
    if not math.isfinite(upper) or upper <= 0:
        raise RuntimeError("invalid original spectral l1_max; no substitute lambda")
    lam = factor * upper
    selected = DPALM_solver.select_alm_settings(X.shape[0], X.shape[1], loss, lam, upper)
    kwargs = dict(max_iter=300, max_subiter=selected.max_subiter, tol=1e-5, objtol=1e-7,
        rho0=selected.rho0, beta0=selected.beta0, rho_scale=selected.rho_scale,
        beta_scale=selected.beta_scale, scale_count=selected.scale_count, verbose=False,
        adaptive_beta_rho=selected.adaptive_beta_rho,
        adaptive_ratio_base=max(selected.beta0 / selected.rho0, .1),
        adaptive_ratio_min=.1, adaptive_ratio_max=3., adaptive_ratio_up=1.25,
        adaptive_ratio_down=1.1, trace=trace)
    actual = profile.apply_existing_profile(kwargs, loss)
    return lam, upper, actual, dict(lambda_policy="original_real_factor_times_sorted_spectral_l1_max",
        l1_factor_nominal=factor, l1_factor_actual=lam / upper,
        l1_max=upper, l1_reg=lam, original_real_outer_budget=300,
        final_tol=1e-5, final_objtol=1e-7, no_new_parameter_candidate=True)
