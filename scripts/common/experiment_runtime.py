"""Shared numerical worker and result helpers for the three public tests."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time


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


def alm_arguments(n, d, loss, lam, legacy_upper, config):
    from DPALM_solver import select_alm_settings
    settings = select_alm_settings(n, d, loss, lam, legacy_upper)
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
    )


def worker(task_path):
    task = read_json(task_path)
    out = Path(task["out"])
    config = read_json(out / "config.json")
    configure_numeric(config["threads"])
    import numpy as np
    import torch
    from DPALM_solver import ripALMSSN

    directory = Path(task["data_dir"])
    meta = read_json(directory / "metadata.json")
    # Copy-on-write mmap keeps cached data immutable without full RAM copies.
    arrays = {name: np.load(str(directory / (name + ".npy")), mmap_mode="c", allow_pickle=False)
              for name in ("X", "y")}
    X, y = torch.from_numpy(arrays["X"]), torch.from_numpy(arrays["y"])
    c = 0.5 if task["loss"] == "binary_cross_entropy" else 1.0
    reference = c * meta["lambda_ref_hinge"]
    lam = task["eta"] * reference
    upper = c * meta["legacy_upper_hinge"][task["weight_function"]]
    # The solver's monitor uses training data only; validation is evaluation-only.
    setup_started = time.perf_counter()
    solver = ripALMSSN(X, y, task["weight_function"], task["weight_arg"],
                      loss=task["loss"], l1_reg=lam, X_test=X, y_test=y)
    setup_seconds = time.perf_counter() - setup_started
    started = time.perf_counter()
    if task["method"] == "ALM":
        kwargs = alm_arguments(meta["n"], meta["d"], task["loss"], lam, upper, config)
        solver.ripALM(**kwargs)
        elapsed = time.perf_counter() - started
        w = solver.w.detach()
        histories = {name: getattr(solver, name + "_history") for name in RESIDUALS}
        iterations = int(solver.ALM_iter) + 1
        objective_recorded = float(solver.train_losses[-1])
        cap = config["alm_max_iter"]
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
        histories = {name: result[8 + i] for i, name in enumerate(RESIDUALS)}
        iterations, objective_recorded, cap = len(result[3]), float(result[3][-1]), config["admm_max_iter"]
        details = {"admm_rho_initial": 1.0}
    residuals = {name: float(values[-1]) for name, values in histories.items()}
    kkt = max(residuals.values()) if all(math.isfinite(x) for x in residuals.values()) else None
    residuals_iteration = iterations if task["method"] == "ALM" else ((iterations - 1) // 44) * 44 + 1
    final_check = residuals_iteration == iterations
    strict = kkt is not None and kkt <= config["tol"] and final_check
    if strict:
        stop = "kkt_converged"
    elif iterations >= cap:
        stop = "iteration_cap"
    elif kkt is not None:
        stop = "stopped_without_strict_kkt"
    else:
        stop = "nonfinite"
    row = {
        **task, "status": "finished", "stop_reason": stop,
        "strict_converged": strict,
        "residuals_iteration": residuals_iteration,
        "residuals_are_final_iteration": final_check,
        "n": meta["n"], "d": meta["d"], "support_size": task.get("support_size", meta.get("support_size")),
        "lambda_ref": reference, "l1_reg": lam, "legacy_l1_upper": upper,
        "legacy_l1_factor_equivalent": lam / upper,
        "iterations": iterations, "final_kkt": kkt, **residuals,
        "elapsed_seconds": elapsed, "setup_seconds": setup_seconds,
        "timing_scope": "solver_wall_time_setup_separate",
        "final_objective": objective_recorded, **details,
    }
    write_json(Path(task_path).parent / "result.json", row)
    print("RESULT", task["id"], stop, "objective", row["final_objective"], flush=True)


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
