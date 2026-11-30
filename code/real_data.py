"""Load and preprocess the original binary real-data inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

from experiment_protocol import (
    LOSSES,
    REAL_FACTORS,
    RISKS,
    REAL_ALM_MAX_ITER,
    TOL,
    OBJ_TOL,
    lambda_scale,
)

WEIGHTS = RISKS
FACTORS = REAL_FACTORS
SPECS = {
    "dexter": dict(kind="uci", path="data/uci/dexter_train.data",
        label_path="data/uci/dexter_train.labels", shape=(300, 20000)),
    "Liver_GSE50579": dict(kind="csv", path="data/Liver_GSE50579.csv", shape=(76, 36547)),
    "Breast_GSE45827": dict(kind="csv", path="data/Breast_GSE45827.csv", shape=(151, 54675)),
}


def load_csv_data(data_path):
    print(f"Loading CSV data from {data_path}...")
    df = pd.read_csv(data_path)
    y_raw = df["type"].values
    X_raw = df.iloc[:, 2:].values
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    if "normal" in encoder.classes_:
        target = encoder.transform(["normal"])[0]
        y = np.where(y == target, 1.0, -1.0)
    else:
        y = np.where(y == 0, 1.0, -1.0)
    return X_raw.astype(np.float32), y.astype(np.float32)


def load_uci_data(data_path, label_path, num_features=20000, max_samples=None):
    print(f"Loading UCI data from {data_path}...")
    y = np.loadtxt(label_path)
    try:
        X = np.loadtxt(data_path)
    except ValueError:
        rows, cols, values = [], [], []
        with open(data_path, "r") as stream:
            lines = stream.readlines()
        for row, line in enumerate(lines):
            for field in line.split():
                if ":" in field:
                    index, value = field.split(":")
                    index, value = int(index), float(value)
                else:
                    index, value = int(field), 1.0
                if index < num_features:
                    rows.append(row)
                    cols.append(index)
                    values.append(value)
        X = csr_matrix((values, (rows, cols)), shape=(len(lines), num_features)).toarray()
    y[y != 1] = -1
    if max_samples and X.shape[0] > max_samples:
        indices = np.random.choice(X.shape[0], max_samples, replace=False)
        X, y = X[indices], y[indices]
    return X, y


def preprocess_data(X, y):
    X = StandardScaler().fit_transform(X)
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms
    return torch.from_numpy(X).double(), torch.from_numpy(y).double()


def spec_for(name, root):
    from pathlib import Path
    import os
    if name not in SPECS:
        raise ValueError("unknown real-data dataset")
    # Public launchers may provide the original data directory separately from
    # the source tree.  Keep the package-local root as the fallback.
    root = os.environ.get("RIPALMSSN_DATA_ROOT", root)
    spec = dict(SPECS[name], name=name)
    for key in ("path", "label_path"):
        if key in spec:
            spec[key] = str((Path(root) / spec[key]).resolve())
    return spec


def load_preprocessed(name, root):
    """Load the declared full dataset and apply the original Test2 preprocessing."""
    import numpy as np
    import torch
    spec = spec_for(name, root)
    if spec["kind"] == "csv":
        raw, labels = load_csv_data(spec["path"])
    else:
        raw, labels = load_uci_data(spec["path"], spec["label_path"], max_samples=None)
    if raw is None or labels is None or tuple(raw.shape) != tuple(spec["shape"]):
        raise RuntimeError("real-data input is missing or has an unexpected shape")
    if not np.isfinite(raw).all() or not np.isfinite(labels).all():
        raise RuntimeError("real-data input contains nonfinite values")
    X, y = preprocess_data(raw, labels)
    if (X.dtype != torch.float64 or y.dtype != torch.float64 or not torch.isfinite(X).all()
            or set(y.tolist()) != {-1., 1.}):
        raise RuntimeError("invalid preprocessed real-data tensors or labels")
    meta = dict(dataset=name, shape=list(X.shape),
        preprocessing="original_Test2_StandardScaler_then_column_L2_preserve_original_input_dtype",
        evaluation_split="training_monitor_only_not_holdout")
    return X, y, meta


def task_grid():
    return [dict(dataset=dataset, loss=loss, weight_function=risk, weight_arg=arg, factor=factor)
            for dataset in SPECS for loss in LOSSES for risk, arg in RISKS
            for factor in FACTORS[loss]]


def lambda_and_kwargs(X, y, loss, risk, risk_arg, factor, *, trace=True):
    from DPALM_solver import resolve_bce_newton_activation
    from scripts.common.experiment_runtime import alm_arguments
    if loss not in LOSSES or (risk, risk_arg) not in RISKS or factor not in FACTORS[loss]:
        raise ValueError("undeclared real loss, risk, or regularization factor")
    # The manuscript defines one correlation-based lambda_scale for every spectral
    # risk.  The risk changes sigma, not the regularization reference.
    upper = float(lambda_scale(X, y, loss))
    lam = factor * upper
    if not np.isfinite(upper) or upper <= 0:
        raise RuntimeError("invalid real-data l1 upper bound")
    kwargs = dict(alm_arguments(X.shape[0], X.shape[1], loss, lam, upper,
                               dict(alm_max_iter=REAL_ALM_MAX_ITER, tol=TOL, objtol=OBJ_TOL),
                               objective_multiplier=X.shape[0]), trace=trace)
    kwargs["bce_newton_activation"] = resolve_bce_newton_activation(loss, X.shape[1], None, risk)
    metadata = dict(lambda_policy="correlation_scale",
        lambda_basis="a_loss_max_abs_XTy_over_n",
        l1_factor_nominal=factor, l1_factor_actual=lam / upper, l1_max=upper,
        l1_reg=lam, objective_scale="normalized_mean",
        original_real_outer_budget=REAL_ALM_MAX_ITER, final_tol=TOL, final_objtol=OBJ_TOL,
        target_risk_parameter=risk_arg)
    return lam, upper, kwargs, metadata
