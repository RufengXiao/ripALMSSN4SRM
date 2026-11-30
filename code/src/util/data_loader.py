"""Regularization reference computation used by the experiment protocols."""
from __future__ import annotations

from experiment_protocol import lambda_scale


def calculate_l1_reg_max(X_train, y_train, weight_function, weight_function_arg, loss):
    """Compatibility wrapper for the manuscript's common lambda scale.

    The historical signature retained risk arguments, but the manuscript
    defines lambda_scale from X^T y and uses it for every spectral weight.
    """
    del weight_function, weight_function_arg
    return lambda_scale(X_train, y_train, loss)
