"""Audit actual BCE/PAVA inputs; compare AUTO/SMW with DIRECT, cold starts.

No prox is replaced. The returned prox values are checked against convex
isotonic first-order conditions. Only diagnostic overhead is added; times
are not benchmarks. Legacy sources and all existing results remain intact.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.special import expit

import run_synthetic_design_pilot as pilot
import run_bce_policy_trace_pilot as trace_driver
import run_findstep_bracket_probe as bracket_driver


def isotonic_bce_defect(sigma, m, z, rho):
    sigma, m, z = [np.asarray(a, dtype=float) for a in (sigma, m, z)]
    if not (sigma.shape == m.shape == z.shape) or sigma.ndim != 1 or len(z) == 0 or rho <= 0:
        raise ValueError("invalid prox audit inputs")
    if not all(np.isfinite(a).all() for a in (sigma, m, z)):
        return dict(finite=False, normalized_defect=None)
    gradient = sigma * expit(z) + rho * (z - m)
    prefix = np.cumsum(gradient)
    # For z_i<=z_{i+1}: prefix g <=0; at strict block boundaries it is 0.
    tolerance = 1e-10 * max(1., float(np.abs(z).max()))
    boundaries = np.r_[np.flatnonzero(np.diff(z) > tolerance), len(z)-1]
    scale = max(1., float(np.abs(sigma).sum()), rho * float(np.abs(m).sum()))
    stationarity = float(np.abs(prefix[boundaries]).max())
    prefix_violation = max(0., float(prefix.max()))
    monotonicity = max(0., float((-np.diff(z)).max())) if len(z) > 1 else 0.
    return dict(finite=True, normalized_defect=max(stationarity, prefix_violation) / scale,
                stationarity=stationarity, prefix_violation=prefix_violation,
                monotonicity_violation=monotonicity, normalization=scale,
                total_gradient=float(prefix[-1]), rho_prox=float(rho))


def worker(task_path):
    task = pilot.read_json(task_path)
    config = pilot.read_json(Path(task["out"]) / "config.json")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != config["prox_audit_driver_sha256"]:
        raise RuntimeError("prox audit source changed")
    if hashlib.sha256(Path(bracket_driver.__file__).read_bytes()).hexdigest() != config["bracket_driver_sha256"]:
        raise RuntimeError("bracket implementation changed")
    import DPALM_solver
    original_class, original_arguments = DPALM_solver.ripALMSSN, pilot.alm_arguments
    captured = {}

    class AuditedSolver(original_class):
        def __init__(self, *args, **kwargs):
            self.audit_calls = 0
            self.audit_bad = 0
            self.audit_max = 0.
            self.audit_examples = []
            captured["solver"] = self
            super().__init__(*args, **kwargs)

        def prox_f(self, x, rho=None, need_sort=False):
            result = super().prox_f(x, rho=rho, need_sort=need_sort)
            if need_sort:
                z, _, m = result[:3]
            else:
                indices = x.argsort()
                m, z = x[indices], result[indices]
            penalty = float(self.rho if rho is None else rho)
            sigma_array, mean_array, z_array = [a.detach().cpu().numpy() for a in (self.sigma_array_cpu, m, z)]
            check = isotonic_bce_defect(sigma_array, mean_array, z_array, 1. / penalty)
            self.audit_calls += 1
            defect = check["normalized_defect"]
            bad = defect is None or defect > 1e-7 or check.get("monotonicity_violation", 0.) > 1e-7
            self.audit_bad += int(bad)
            self.audit_max = max(self.audit_max, defect or 0.)
            if bad and len(self.audit_examples) < 4:
                self.audit_examples.append(dict(check, call=self.audit_calls,
                    sigma=sigma_array.tolist(), m=mean_array.tolist(), z=z_array.tolist(), penalty=penalty))
            return result

    if task["line_search_variant"] == "midpoint":
        AuditedSolver.findstep = bracket_driver.bracket_method(original_class.findstep, "midpoint")[0]

    def configured_arguments(*args, **kwargs):
        actual = original_arguments(*args, **kwargs)
        actual["linear_solver_mode"] = task["linear_solver_mode"]
        return actual

    DPALM_solver.ripALMSSN = AuditedSolver
    pilot.alm_arguments = configured_arguments
    try:
        trace_driver.worker(task_path)
    finally:
        DPALM_solver.ripALMSSN = original_class
        pilot.alm_arguments = original_arguments
    solver = captured["solver"]
    directory = Path(task_path).parent
    pilot.write_json(directory / "prox_audit.json", trace_driver.json_safe(dict(
        calls=solver.audit_calls, bad_calls=solver.audit_bad,
        max_normalized_defect=solver.audit_max, examples=solver.audit_examples)))
    row = pilot.read_json(directory / "result.json")
    row.update(prox_audit_calls=solver.audit_calls, prox_audit_bad_calls=solver.audit_bad,
               prox_audit_max_normalized_defect=solver.audit_max,
               timing_scope="prox_audit_overhead_not_formal_timing")
    pilot.write_json(directory / "result.json", row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.source or not args.out:
        parser.error("--source and --out required")
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error("output must be separate")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = pilot.read_json(source / "mu1_primary" / "config.json")
    config = dict(base, screen_timeout=240., timing_is_formal=False,
                  prox_audit_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  trace_driver_sha256=hashlib.sha256(Path(trace_driver.__file__).read_bytes()).hexdigest(),
                  bracket_driver_sha256=hashlib.sha256(Path(bracket_driver.__file__).read_bytes()).hexdigest())
    if config["source_hashes"] != pilot.source_hashes():
        raise RuntimeError("legacy solver changed")
    if (out / "config.json").exists():
        if pilot.read_json(out / "config.json") != config:
            raise RuntimeError("configuration mismatch")
    else:
        pilot.write_json(out / "config.json", config)
    for variant in ("legacy", "midpoint"):
        for mode in ("auto", "direct"):
            task = dict(id=f"mu1_case1_seed111_sq085_bce_eta03_{variant}_{mode}",
                        out=str(out), data_dir=str(source / "mu1_primary" / "data" / "case1_seed111"),
                        stage="prox_audit", case=1, seed=111, loss="binary_cross_entropy",
                        weight_function="superquantile", weight_arg=.85, eta=.3, method="ALM",
                        policy="native", line_search_variant=variant, linear_solver_mode=mode)
            print("PROX_AUDIT_RUN", task["id"], flush=True)
            original_file = trace_driver.__file__
            trace_driver.__file__ = str(Path(__file__).resolve())
            try:
                trace_driver.run_task(task, config)
            finally:
                trace_driver.__file__ = original_file
            pilot.aggregate(out)
    pilot.write_json(out / "completion.json", dict(finished=True,
                     time=time.strftime("%Y-%m-%d %H:%M:%S"), rows=len(pilot.aggregate(out))))


if __name__ == "__main__":
    main()
