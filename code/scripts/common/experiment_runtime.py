"""Shared numerical worker and result helpers for the three public tests."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time

from experiment_protocol import SCALE_SETTINGS, USE_FIXED_PENALTY_SCHEDULE


RESIDUALS = ("primal_fea1", "primal_fea2", "dual_fea1", "dual_fea2", "dual_fea3")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def configure_numeric(threads):
    import torch
    # Older ROCm builds may abort rather than raise when set twice, even to
    # the same value.  Worker integration tests can invoke this repeatedly.
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.set_num_threads(threads)


def alm_arguments(n, d, loss, lam, lambda_scale_reference, config, *, objective_multiplier=1.0):
    from DPALM_solver import select_alm_settings
    settings = select_alm_settings(n, d, loss, lam * objective_multiplier,
                                   lambda_scale_reference * objective_multiplier)
    rho, beta = float(settings.rho0), float(settings.beta0)
    base = max(beta / rho, 0.1)
    scale, count = float(settings.rho_scale), int(settings.scale_count)
    if settings.adaptive_beta_rho:
        beta, base = 0.5 * rho, 0.5
        if loss == "smoothed_hinge":
            scale, count = 1.5, 3
    return dict(
        max_iter=config["alm_max_iter"], max_subiter=settings.max_subiter,
        tol=config["tol"], objtol=config["objtol"], verbose=False,
        rho0=rho, beta0=beta, rho_scale=scale, beta_scale=settings.beta_scale,
        scale_count=count, adaptive_beta_rho=settings.adaptive_beta_rho,
        adaptive_ratio_base=base, adaptive_ratio_min=0.1, adaptive_ratio_max=3.0,
        adaptive_ratio_up=1.25, adaptive_ratio_down=1.1,
        fixed_penalty_schedule=USE_FIXED_PENALTY_SCHEDULE,
    )


def solver_measurements(solver, iterations, tol):
    """Report F and KKT at the returned model, separate from internal tuning."""
    started = time.perf_counter()
    residuals = dict(zip(RESIDUALS, solver.final_residuals()))
    native = dict(zip(RESIDUALS, solver.final_residuals(normalized=False)))
    if not all(math.isfinite(v) and v >= 0 for v in (*residuals.values(), *native.values())):
        raise RuntimeError("nonfinite residuals at returned model")
    objective = float(solver.objective.get_arrogate_loss(solver.w))
    internal = float(solver.f(solver.D @ solver.w) + solver.g(solver.w))
    if not math.isfinite(objective) or not math.isclose(
            internal / solver.objective_multiplier, objective, rel_tol=1e-10, abs_tol=1e-12):
        raise RuntimeError("reported and internal objectives disagree")
    check_iteration = (solver.convergence_monitor_history[-1]["iteration"]
                       if solver.convergence_monitor_history else iterations)
    return dict(**SCALE_SETTINGS, **residuals,
        objective_multiplier=solver.objective_multiplier,
        internal_l1_reg=solver.reg, final_objective=objective, internal_objective=internal,
        final_kkt=max(residuals.values()), native_kkt=max(native.values()),
        native_residuals=native, normalized_residuals=residuals,
        strict_converged=max(residuals.values()) < tol, stop_reason=solver.stop_reason,
        residuals_iteration=iterations, residuals_are_final_iteration=True,
        last_stopping_check_iteration=check_iteration,
        monitoring_seconds=solver.normalized_monitor_seconds,
        final_validation_seconds=time.perf_counter() - started)


def save_solver_history(directory, solver, result=None):
    directory = Path(directory)
    write_json(directory / "stopping_history.json", solver.convergence_monitor_history)
    if result is None:
        values = dict(objective=solver.train_losses, train_accuracy=solver.train_acc_array,
                      seconds=solver.time_array, ssn_iterations=solver.ssn_num_history,
                      line_search_count=solver.line_search_history)
        if solver.alm_iteration_trace is not None:
            write_json(directory / "iteration_trace.json", solver.alm_iteration_trace)
    else:
        values = dict(objective=result[3], train_accuracy=result[4], seconds=result[5])
    write_json(directory / "history.json", values)


def worker(task_path):
    task = read_json(task_path)
    out = Path(task["out"])
    config = read_json(out / "config.json")
    configure_numeric(config["threads"])
    import numpy as np
    import torch
    from DPALM_solver import ripALMSSN
    from experiment_protocol import lambda_scale

    directory = Path(task["data_dir"])
    meta = read_json(directory / "metadata.json")
    # Copy-on-write mmap keeps cached data immutable without full RAM copies.
    arrays = {name: np.load(str(directory / (name + ".npy")), mmap_mode="c", allow_pickle=False)
              for name in ("X", "y")}
    X, y = torch.from_numpy(arrays["X"]), torch.from_numpy(arrays["y"])
    reference = float(lambda_scale(X, y, task["loss"]))
    lam = task["eta"] * reference
    upper = reference
    # The solver's monitor uses training data only; validation is evaluation-only.
    setup_started = time.perf_counter()
    solver = ripALMSSN(X, y, task["weight_function"], task["weight_arg"],
                      loss=task["loss"], l1_reg=lam, X_test=X, y_test=y,
                      objective_multiplier=meta["n"])
    setup_seconds = time.perf_counter() - setup_started
    started = time.perf_counter()
    if task["method"] == "ALM":
        kwargs = alm_arguments(meta["n"], meta["d"], task["loss"], lam, upper, config,
                               objective_multiplier=meta["n"])
        kwargs["trace"] = True
        from DPALM_solver import resolve_bce_newton_activation
        kwargs["bce_newton_activation"] = resolve_bce_newton_activation(
            task["loss"], meta["d"], None, task["weight_function"])
        solver.ripALM(**kwargs)
        elapsed = time.perf_counter() - started
        w = solver.w.detach()
        iterations = int(solver.ALM_iter) + 1
        details = {
            "alm_settings": kwargs,
            "ssn_iterations": int(sum(solver.ssn_num_history)),
            "pava_seconds": float(solver.PAVA_total_time),
            "equation_seconds": float(solver.equation_total_time),
            "findstep_seconds": float(solver.findstep_total_time),
            "rho_final": float(solver.rho), "beta_final": float(solver.beta),
        }
    else:
        result = solver.ADMM_loop(max_iter=config["admm_max_iter"], tol=config["tol"],
                                  objtol=config["objtol"], rho=1.0, verbose=False)
        elapsed = time.perf_counter() - started
        w = result[2].detach()
        # ADMM stores the initial point as well as one time entry per update.
        # The loss history is not a reliable update counter at termination.
        iterations = len(result[5]) - 1
        details = {"admm_rho_initial": 1.0}
    nnz = int(torch.count_nonzero(w).item())
    row = {
        **task, "status": "finished",
        "n": meta["n"], "d": meta["d"], "support_size": task.get("support_size", meta.get("support_size")),
        "lambda_scale": reference, "lambda_basis": "a_loss_max_abs_XTy_over_n",
        "objective_scale": "normalized_mean", "l1_reg": lam,
        "l1_factor": lam / upper,
        "iterations": iterations,
        "outer_iterations": iterations if task["method"] == "ALM" else None,
        "total_inner_iterations": int(sum(solver.ssn_num_history)) if task["method"] == "ALM" else None,
        "nnz": nnz, "nnz_fraction": nnz / float(w.numel()),
        "elapsed_seconds": elapsed, "setup_seconds": setup_seconds,
        "timing_scope": "solver_wall_time_setup_separate",
        **details,
    }
    row.update(solver_measurements(solver, iterations, config["tol"]))
    save_solver_history(Path(task_path).parent, solver, None if task["method"] == "ALM" else result)
    np.savez_compressed(Path(task_path).parent / "solution.npz", w=w.numpy(),
                        u=(solver.u / solver.objective_multiplier).numpy(), z=solver.z.numpy())
    write_json(Path(task_path).parent / "result.json", row)
    print("RESULT", task["id"], row["stop_reason"], "objective", row["final_objective"], flush=True)


def aggregate(out):
    rows = [read_json(path) for path in sorted((out / "runs").glob("*/result.json"))]
    if not rows:
        return rows
    keys = list(dict.fromkeys(key for row in rows for key, value in row.items()
                              if not isinstance(value, (dict, list))))
    temporary = out / "results.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out / "results.csv")
    return rows
