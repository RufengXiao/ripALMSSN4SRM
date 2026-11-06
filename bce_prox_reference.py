"""Small-sample reference checks for saved BCE/PAVA failures; no model fits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from run_bce_prox_audit_probe import isotonic_bce_defect


def scalar_bce_root(sigma, rho, mean):
    if not all(math.isfinite(x) for x in (sigma, rho, mean)) or sigma < 0 or rho <= 0:
        raise ValueError("invalid convex BCE scalar problem")
    if sigma == 0:
        return mean
    # Mathematical root bracket [m-sigma/rho,m], slightly expanded to avoid
    # a floating-point sign error at a saturated-sigmoid endpoint.
    padding = 1e-12 * max(1., abs(mean), sigma / rho)
    return float(brentq(lambda z: sigma * expit(z) + rho * (z - mean),
                        mean - sigma / rho - padding, mean + padding,
                        xtol=1e-12, maxiter=200))


def reference_bce_pava(sigma, means, rho):
    sigma, means = np.asarray(sigma, dtype=float), np.asarray(means, dtype=float)
    if sigma.shape != means.shape or sigma.ndim != 1 or not len(sigma):
        raise ValueError("invalid vector sizes")
    blocks = []
    for i in range(len(sigma)):
        blocks.append([i, i+1, sigma[i], means[i], scalar_bce_root(sigma[i], rho, means[i])])
        while len(blocks) > 1 and blocks[-2][4] > blocks[-1][4]:
            last, first = blocks.pop(), blocks.pop()
            count = last[1] - first[0]
            s, m = first[2] + last[2], first[3] + last[3]
            blocks.append([first[0], last[1], s, m, scalar_bce_root(s/count, rho, m/count)])
    result = np.empty(len(sigma))
    for block in blocks:
        result[block[0]:block[1]] = block[4]
    return result, blocks


def verify_saved(path):
    payload = json.loads(path.read_text())
    checks = []
    for example in payload["examples"]:
        sigma, mean, old = [np.asarray(example[key]) for key in ("sigma", "m", "z")]
        new, blocks = reference_bce_pava(sigma, mean, example["rho_prox"])
        checks.append(dict(call=example["call"], penalty=example["penalty"],
                           legacy_defect=example["normalized_defect"],
                           legacy_monotonicity_violation=example["monotonicity_violation"],
                           max_abs_output_difference=float(np.abs(new-old).max()),
                           reference_blocks=len(blocks),
                           reference_kkt=isotonic_bce_defect(sigma, mean, new, example["rho_prox"])))
    return dict(audited_input=str(path.resolve()),
                audited_input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                reference_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                actual_prox_calls=payload["calls"], actual_bad_prox_calls=payload["bad_calls"],
                checks=checks, model_fits_performed=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output exists; use a new path")
    report = verify_saved(args.input)
    if args.output:
        from run_synthetic_design_pilot import write_json
        write_json(args.output, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
