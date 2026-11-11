"""Regularization reference computation used by the experiment protocols."""
from __future__ import annotations

import numpy as np

from src.optim.objective import rankbasedObjective


def calculate_l1_reg_max(X_train, y_train, weight_function, weight_function_arg, loss):
    """Compute the spectral-loss-specific l1 path upper reference."""
    objective = rankbasedObjective(
        X_train, y_train, weight_function, weight_function_arg, loss, l1_reg=0)
    sigma = objective.sigmas.reshape(-1).detach().numpy()
    X = X_train.detach().numpy()
    y = y_train.detach().numpy()
    signed_features = -y.reshape(-1, 1) * X
    sigma_sorted = np.sort(sigma)
    signed_features_sorted = np.sort(signed_features, axis=0)
    aligned = signed_features_sorted.T @ sigma_sorted
    reversed_alignment = signed_features_sorted.T @ sigma_sorted[::-1]
    value = np.max(np.maximum(np.abs(aligned), np.abs(reversed_alignment)))
    if loss == "binary_cross_entropy":
        return .5 * value
    if loss in ("hinge", "smoothed_hinge"):
        return value
    raise ValueError("unknown loss function: " + str(loss))
