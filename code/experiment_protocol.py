"""Single source of truth for the reported numerical protocol.

The reported objective uses spectral weights summing to one. All three
stages optimize n*F internally with the established penalty policy, while
stopping and reporting use F and its normalized dual variables.
"""
from __future__ import annotations

import math


LOSSES = ("binary_cross_entropy", "smoothed_hinge", "hinge")
LOSS_SCALE_FACTOR = {
    "binary_cross_entropy": 0.5,
    "smoothed_hinge": 1.0,
    "hinge": 1.0,
}
FORMAL_ETA_BY_LOSS = {
    "binary_cross_entropy": 0.03,
    "smoothed_hinge": 0.03,
    "hinge": 0.10,
}

# Code uses q=.85 for the upper-tail superquantile.  The reported convention denotes
# the same tail by nu=.15, so q = 1 - nu.
RISKS = (
    ("superquantile", 0.85),
    ("esrm", 1.0),
    ("extremile", 2.0),
)

SYNTHETIC_CASES = tuple(range(1, 10))
SYNTHETIC_SEEDS = (217, 42, 2017, 2021, 2024)
SYNTHETIC_N_MULTIPLIER = 250
SYNTHETIC_D_MULTIPLIER = 5000
SYNTHETIC_SUPPORT_RULE = "min(d,max(20,floor(n/10)))"
SYNTHETIC_SIGNAL_ENERGY = 20.0
SYNTHETIC_EXACT_ZERO_RATE = 0.7

# The solution-path study uses the two explicitly reported
# sizes and three independent seeds per size.  It uses the same data law as
# Test1, but is a separate grid from the nine-scale comparison.
AS_SYNTHETIC_DATASETS = {
    "Syn1": (200, 25000),
    "Syn2": (500, 50000),
}
AS_SYNTHETIC_SEEDS = (217, 42, 2024)

REAL_FACTORS = {
    "binary_cross_entropy": (0.20, 0.07, 0.03),
    "smoothed_hinge": (0.10, 0.05, 0.01),
    "hinge": (0.10, 0.05, 0.01),
}

THREADS = 8
TOL = 1e-5
OBJ_TOL = 1e-7
SSN_ALPHA = 1.0
SSN_THETA = 0.7
# The article summarizes the penalty choices but does not prescribe every
# residual-triggered update.  Formal runs retain the established common ALM
# update/recovery policy, without case- or risk-specific overrides.
USE_FIXED_PENALTY_SCHEDULE = False
SYNTHETIC_ALM_MAX_ITER = 350
REAL_ALM_MAX_ITER = 300
ADMM_MAX_ITER = 30000
RUN_TIMEOUT_SECONDS = 1800.0
AS_SCREENING_TOL = 1e-6
AS_PATH_POINTS = 40
AS_ALM_MAX_ITER = 350
AS_MAX_EXPANSIONS = 100
SYNTHETIC_EXPECTED_FITS = (
    2 * len(SYNTHETIC_CASES) * len(SYNTHETIC_SEEDS) * len(LOSSES) * len(RISKS)
)

# This is the path used by the original AS comparison.  It is deliberately
# kept separate from the one-point formal comparison grid.
AS_SYNTHETIC_PATH_START = 0.10
AS_SYNTHETIC_PATH_STEP = 0.002
AS_REAL_PATH_START = {
    "binary_cross_entropy": 0.20,
    "smoothed_hinge": 0.20,
    "hinge": 0.10,
}
AS_REAL_PATH_STEP = {
    "binary_cross_entropy": 0.004,
    "smoothed_hinge": 0.004,
    "hinge": 0.002,
}

OBJECTIVE_SCALE = "normalized_mean"
LAMBDA_BASIS = "a_loss_max_abs_XTy_over_n"
SCALE_SETTINGS = dict(
    scale_protocol="internal_n_normalized_stopping_v1",
    internal_objective_scale="n_times_normalized_mean",
    objective_multiplier_rule="n",
    stopping_objective_scale=OBJECTIVE_SCALE,
    reporting_objective_scale=OBJECTIVE_SCALE,
    parameter_update_residual_scale="internal",
    objtol_denominator="1/n+abs(F_previous)",
    comparison_denominator="1+abs(F_ADMM)",
)


def loss_scale_factor(loss: str) -> float:
    try:
        return LOSS_SCALE_FACTOR[loss]
    except KeyError as exc:
        raise ValueError("unknown loss: " + str(loss)) from exc


def _max_abs_xTy(X, y) -> float:
    """Return ||X^T y||_infty for NumPy arrays or torch tensors."""
    value = X.T @ y
    try:
        value = value.detach().abs().max().item()
    except AttributeError:
        value = abs(value).max()
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("X^T y must have a positive finite infinity norm")
    return value


def lambda_scale(X, y, loss: str) -> float:
    """Return lambda_scale = a_l ||X^T y||_inf / n."""
    if getattr(X, "ndim", None) != 2 or getattr(y, "ndim", None) != 1:
        raise ValueError("X must be a matrix and y must be a vector")
    n = int(X.shape[0])
    if n < 1 or int(y.shape[0]) != n:
        raise ValueError("X and y have incompatible sample counts")
    return loss_scale_factor(loss) * _max_abs_xTy(X, y) / n


def synthetic_dimensions(case: int) -> tuple[int, int]:
    if case not in SYNTHETIC_CASES:
        raise ValueError("synthetic case must be in 1,...,9")
    return SYNTHETIC_N_MULTIPLIER * case, SYNTHETIC_D_MULTIPLIER * case


def risk_parameter(name: str) -> float:
    for risk, argument in RISKS:
        if risk == name:
            return argument
    raise ValueError("unknown spectral risk: " + str(name))


def objective_change_denominator(n: int, objective: float) -> float:
    """Denominator in the normalized objective-change criterion."""
    if n < 1:
        raise ValueError("n must be positive")
    return 1.0 / n + abs(float(objective))


def relative_objective_difference(f_admm: float, f_alm: float) -> float:
    """Equation (6.2), with both arguments on the normalized objective scale."""
    return (float(f_admm) - float(f_alm)) / (1.0 + abs(float(f_admm)))


def as_synthetic_factors() -> tuple[float, ...]:
    return tuple(AS_SYNTHETIC_PATH_START - AS_SYNTHETIC_PATH_STEP * i
                 for i in range(AS_PATH_POINTS))


def as_real_factors(loss: str) -> tuple[float, ...]:
    if loss not in AS_REAL_PATH_START:
        raise ValueError("unknown loss: " + str(loss))
    return tuple(AS_REAL_PATH_START[loss] - AS_REAL_PATH_STEP[loss] * i
                 for i in range(AS_PATH_POINTS))
