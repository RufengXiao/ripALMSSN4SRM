"""Pure reconstruction of the ALM overlay ALREADY used by current pilots.

This is not a new parameter candidate. It separates the existing half-rho
adaptive start and smoothed-hinge schedule from the old orchestration's
resume behavior and ZeroDivisionError/zero-vector fallback. It never calls
a solver, selects data/weights, injects stage budgets or changes warm-start vectors.
Not installed in current frozen scientific workers.
"""
from __future__ import annotations

import math


LOSSES = ("hinge", "binary_cross_entropy", "smoothed_hinge")


def apply_existing_profile(original, loss):
    """Return a shallow kwargs copy; retain stage stops, trace and x0 identity.

    The caller first uses the unchanged geometry/loss/lambda selector. This
    function only reconstructs the existing numerical overlay, without the
    old proxy's logging override, resume logic or exception handling.
    """
    if loss not in LOSSES:
        raise ValueError("unknown loss for the existing numerical profile")
    kwargs = dict(original)
    adaptive = kwargs.get("adaptive_beta_rho", False)
    if type(adaptive) is not bool:
        raise ValueError("explicit Boolean adaptive flag required")
    if adaptive:
        rho = kwargs.get("rho0")
        if rho is None or not math.isfinite(rho) or rho <= 0:
            raise ValueError("explicit positive finite rho0 required for the existing adaptive profile")
        kwargs.update(beta0=.5 * rho, adaptive_ratio_base=.5,
                      adaptive_ratio_min=.1, adaptive_ratio_down=1.1)
        if loss == "smoothed_hinge":
            kwargs.update(rho_scale=1.5, scale_count=3)
    return kwargs
