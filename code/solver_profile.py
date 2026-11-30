"""Apply the shared ALM parameter profile used by the experiment runners."""
from __future__ import annotations

import math


LOSSES = ("hinge", "binary_cross_entropy", "smoothed_hinge")


def apply_existing_profile(original, loss):
    """Apply the adaptive beta/rho start and smoothed-hinge schedule."""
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
