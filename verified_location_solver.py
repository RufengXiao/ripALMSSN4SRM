"""Versioned isolated worker for subsequent synthetic comparisons.

Optional BCE regularized-Newton directions, one common safeguarded PAVA
backend, unchanged native outer algorithms/stopping rules. Independently
checks native ADMM iteration counts and residual-sampling/stop categories.
Historical files stay untouched; no ADMM update or count convention changes.
"""
from __future__ import annotations

import math
from pathlib import Path

import bce_newton_damping_probe as damping
import run_safeguarded_location_experiments as corrected
import run_synthetic_design_pilot as pilot
import safeguarded_pava_backend as backend


def source_hashes():
    return {str(Path(p).resolve()): backend.digest(p) for p in (__file__, damping.__file__)}


def admm_measurement(actual_iterations, cap, residuals, tol):
    if not 1 <= actual_iterations <= cap:
        raise ValueError("ADMM update count outside requested budget")
    sample_iteration = ((actual_iterations-1)//44)*44+1
    final_sample = sample_iteration == actual_iterations
    finite = all(math.isfinite(float(value)) and float(value) >= 0 for value in residuals.values())
    kkt = max(float(value) for value in residuals.values()) if finite else None
    strict = kkt is not None and kkt <= tol and final_sample
    stop = ("kkt_converged" if strict else "nonfinite" if kkt is None else
            "iteration_cap" if actual_iterations >= cap else "stopped_without_strict_kkt")
    if stop == "stopped_without_strict_kkt" and (not final_sample or kkt > 10*tol):
        raise RuntimeError("early ADMM return does not satisfy its native stopping conditions")
    return dict(iterations=actual_iterations, residuals_iteration=sample_iteration,
                residuals_are_final_iteration=final_sample, final_kkt=kkt,
                strict_converged=strict, stop_reason=stop)


def worker(task_path):
    task = pilot.read_json(task_path)
    config = pilot.read_json(Path(task["out"]) / "config.json")
    if config["verified_solver_hashes"] != source_hashes():
        raise RuntimeError("verified worker/damping source changed")
    if task["method"] not in ("ALM", "ADMM"):
        raise ValueError("unknown solver")
    import DPALM_solver
    original = DPALM_solver.ripALMSSN
    captured, damping_history = {}, []
    activation = config["bce_newton_activation"]
    use_damping = activation is not None and task["loss"] == "binary_cross_entropy" and task["method"] == "ALM"
    if use_damping:
        method, metadata = damping.damped_method(original.semismooth_newton, float(activation),
                                    damping_history.append if task.get("trace", False) else None)
    else:
        method, metadata = original.semismooth_newton, dict(policy="native_unregularized_newton")

    class VerifiedSolver(original):
        semismooth_newton = method

        def ADMM_loop(self, *args, **kwargs):
            result = super().ADMM_loop(*args, **kwargs)
            # ADMM initializes a history, then explicitly clears it before
            # the loop. Each update, including the terminal one, appends once.
            captured["admm_actual_updates"] = len(result[3])
            return result

    DPALM_solver.ripALMSSN = VerifiedSolver
    try:
        corrected.worker(task_path)
    finally:
        DPALM_solver.ripALMSSN = original
    directory = Path(task_path).parent
    row = pilot.read_json(directory / "result.json")
    if task["method"] == "ADMM":
        fields = ("iterations", "residuals_iteration", "residuals_are_final_iteration", "final_kkt",
                  "strict_converged", "stop_reason")
        measured = admm_measurement(captured["admm_actual_updates"], config["admm_max_iter"],
                                   {name: row[name] for name in pilot.RESIDUALS}, config["tol"])
        if any(row[name] != measured[name] for name in fields):
            raise RuntimeError("independent ADMM count/residual audit disagrees with native reporter")
        row["admm_count_and_residual_sampling_audited"] = True
    if damping_history:
        pilot.write_json(directory / "newton_damping_history.json", damping_history)
    row.update(verified_solver_hashes=config["verified_solver_hashes"],
               bce_newton_activation=activation, newton_regularization_applied=use_damping,
               newton_policy=metadata, measurement_schema="audited_native_solver_updates_v2",
               outer_updates_or_stopping_rules_changed=False,
               timing_scope="verified_location_pilot_not_formal")
    pilot.write_json(directory / "result.json", row)
