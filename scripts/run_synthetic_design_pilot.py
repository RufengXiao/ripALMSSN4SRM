"""Isolated support-20/ERM-reference regularization pilot.

No solver, legacy generator, old result, or AS strategy is modified.  The
second sample returned by synthetic_data_v2 is a VALIDATION set here, not a
test set.  Final test data are deliberately not generated in this pilot.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parent.parent
LOSSES = ("binary_cross_entropy", "smoothed_hinge", "hinge")
WEIGHTS = (("superquantile", 0.85), ("extremile", 1.5), ("esrm", 0.1))
RESIDUALS = ("primal_fea1", "primal_fea2", "dual_fea1", "dual_fea2", "dual_fea3")
SOURCE_FILES = (
    "scripts/run_synthetic_design_pilot.py", "DPALM_solver.py",
    "src/util/synthetic_data_v2.py", "src/util/data_loader.py",
    "src/util/linear_algebra.cpp", "src/util/PSQMR_solver.py",
    "src/util/PAVA.cpp", "src/optim/objective.py",
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hashes():
    names = list(SOURCE_FILES)
    for stem in ("PAVA", "linear_algebra"):
        names.extend(str(path.relative_to(ROOT)) for path in sorted((ROOT / "src/util").glob(stem + ".*.so")))
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def configure_numeric(threads):
    import torch
    # Older ROCm builds may abort rather than raise when set twice, even to
    # the same value.  Worker integration tests can invoke this repeatedly.
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.set_num_threads(threads)


def scores_metrics(scores, labels, loss, weights):
    """Mean (not sum) unregularized risk; caller supplies normalized weights."""
    import numpy as np
    margins = labels * scores
    if loss == "binary_cross_entropy":
        values = np.logaddexp(0.0, -margins)
        zero_risk = math.log(2.0)
    elif loss == "hinge":
        values = np.maximum(1.0 - margins, 0.0)
        zero_risk = 1.0
    elif loss == "smoothed_hinge":
        a = 1.0 - margins
        values = np.where(a <= 0.0, 0.0, np.where(a < 1.0, 0.5 * a * a, a - 0.5))
        zero_risk = 0.5
    else:
        raise ValueError(loss)
    return {
        "risk": float(np.dot(weights, np.sort(values))),
        "mean_loss": float(values.mean()),
        "zero_risk": zero_risk,
        "accuracy": float(np.mean((scores >= 0.0) == (labels > 0.0))),
        "score_rms": float(np.sqrt(np.mean(scores * scores))),
        "negative_margin_fraction": float(np.mean(margins < 0.0)),
    }


def prepare_data(out, case, seed, config):
    import numpy as np
    import torch
    from src.util.synthetic_data_v2 import generate_sparse_logistic_data
    from src.util.data_loader import calculate_l1_reg_max
    from src.optim.objective import get_weights

    directory = out / "data" / f"case{case}_seed{seed}"
    meta_path = directory / "metadata.json"
    if meta_path.exists():
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    n, d = 250 * case, 5000 * case
    X, V, y, v, meta = generate_sparse_logistic_data(
        n, config["n_validation"], d, seed,
        support_size=config["support_size"], sparsity=0.7,
        signal_strength=3.0, label_noise=0.2,
    )
    reference = float(torch.max(torch.abs(X.T @ y)))
    upper = {
        weight: float(calculate_l1_reg_max(X, y, weight, arg, "hinge"))
        for weight, arg in WEIGHTS
    }
    support = meta["support_indices"]
    beta = torch.tensor([meta["true_coefficients"][str(i)] for i in support], dtype=X.dtype)
    meta.update({
        "case": case, "n": n, "d": d,
        "evaluation_split": "validation", "n_validation": len(v),
        "test_generated": False,
        "lambda_ref_hinge": reference, "legacy_upper_hinge": upper,
        "no_signal_train_rows": int((X[:, support] == 0).all(dim=1).sum()),
        "no_signal_validation_rows": int((V[:, support] == 0).all(dim=1).sum()),
        "oracle_train_accuracy": float(((X[:, support] @ beta >= 0) == (y > 0)).double().mean()),
        "oracle_validation_accuracy": float(((V[:, support] @ beta >= 0) == (v > 0)).double().mean()),
        "zero_fraction_train": float((X == 0).double().mean()),
        "label_positive_train": float((y > 0).double().mean()),
        "label_positive_validation": float((v > 0).double().mean()),
    })
    for name, tensor in (("X", X), ("y", y), ("V", V), ("v", v)):
        array = tensor.numpy()
        np.save(str(directory / (name + ".npy")), array, allow_pickle=False)
        meta[name + "_sha256"] = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    for weight, arg in WEIGHTS:
        for size in (n, len(v)):
            alpha = get_weights(weight, arg)(size)
            if not bool((alpha >= 0).all() and (alpha[1:] >= alpha[:-1] - 1e-12).all()):
                raise ValueError("invalid/nonconvex spectral weights")
            if not math.isclose(float(alpha.sum()), 1.0, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("spectral weights are not normalized")
    write_json(meta_path, meta)
    print("DATA_READY", case, seed, "no_signal", meta["no_signal_train_rows"],
          "oracle_validation", round(meta["oracle_validation_accuracy"], 4), flush=True)
    return directory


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
    if source_hashes() != config["source_hashes"]:
        raise RuntimeError("source code changed after pilot configuration was frozen")
    configure_numeric(config["threads"])
    import numpy as np
    import torch
    from DPALM_solver import ripALMSSN
    from src.optim.objective import get_weights

    directory = Path(task["data_dir"])
    meta = read_json(directory / "metadata.json")
    # Copy-on-write mmap keeps cached data immutable without full RAM copies.
    arrays = {name: np.load(str(directory / (name + ".npy")), mmap_mode="c", allow_pickle=False)
              for name in ("X", "y", "V", "v")}
    X, y = torch.from_numpy(arrays["X"]), torch.from_numpy(arrays["y"])
    c = 0.5 if task["loss"] == "binary_cross_entropy" else 1.0
    reference = c * meta["lambda_ref_hinge"]
    lam = task["eta"] * reference
    upper = c * meta["legacy_upper_hinge"][task["weight_function"]]
    # Legacy solver requires a test monitor.  It sees TRAINING data only;
    # no validation/test data are used in iterations or stopping decisions.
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
    evaluation_started = time.perf_counter()
    coefficients = w.cpu().numpy()
    selected = np.abs(coefficients) > 1e-6
    support = np.zeros(len(coefficients), dtype=bool)
    support[meta["support_indices"]] = True
    true_positive = int(np.sum(selected & support))
    scores = {"train": X.mv(w).numpy(), "validation": torch.from_numpy(arrays["V"]).mv(w).numpy()}
    metrics = {}
    for split, label_name in (("train", "y"), ("validation", "v")):
        alpha = get_weights(task["weight_function"], task["weight_arg"])(len(scores[split])).numpy()
        metrics[split] = scores_metrics(scores[split], arrays[label_name], task["loss"], alpha)
    norm1 = float(np.abs(coefficients).sum())
    objective_recomputed = meta["n"] * metrics["train"]["risk"] + lam * norm1
    if not math.isclose(objective_recorded, objective_recomputed, rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("recorded and recomputed objective disagree")
    row = {
        **task, "status": "finished", "stop_reason": stop,
        "strict_converged": strict,
        "residuals_iteration": residuals_iteration,
        "residuals_are_final_iteration": final_check,
        "n": meta["n"], "d": meta["d"], "support_size": config["support_size"],
        "evaluation_split": "validation", "test_generated": False,
        "lambda_ref": reference, "l1_reg": lam, "legacy_l1_upper": upper,
        "legacy_l1_factor_equivalent": lam / upper,
        "iterations": iterations, "final_kkt": kkt, **residuals,
        "elapsed_seconds": elapsed, "setup_seconds": setup_seconds,
        "timing_scope": "pilot_solver_with_training_monitor_not_formal_timing",
        "nnz": int(selected.sum()), "coef_l1": norm1,
        "coef_max_abs": float(np.abs(coefficients).max()),
        "support_recall": true_positive / config["support_size"],
        "support_precision": true_positive / max(int(selected.sum()), 1),
        "final_objective": objective_recomputed,
        "zero_objective": meta["n"] * metrics["train"]["zero_risk"],
        "train_risk": metrics["train"]["risk"],
        "validation_risk": metrics["validation"]["risk"],
        "validation_risk_relative_to_zero": metrics["validation"]["risk"] / metrics["validation"]["zero_risk"],
        "validation_accuracy": metrics["validation"]["accuracy"],
        "train_accuracy": metrics["train"]["accuracy"],
        "train_score_rms": metrics["train"]["score_rms"],
        "validation_score_rms": metrics["validation"]["score_rms"],
        "metrics": metrics, **details,
        "evaluation_seconds": time.perf_counter() - evaluation_started,
    }
    # Save full coefficients, including small numerical values, for later audits.
    np.savez_compressed(str(Path(task_path).parent / "model.npz"), w=coefficients)
    write_json(Path(task_path).parent / "result.json", row)
    print("RESULT", task["id"], stop, "risk", row["validation_risk"], "nnz", row["nnz"], flush=True)


def make_task(out, config, stage, case, seed, loss, weight, arg, eta, method):
    identity = f"{stage}_case{case}_seed{seed}_{weight}_{loss}_{method}_eta{eta:g}"
    directory = prepare_data(out, case, seed, config)
    return dict(id=identity, out=str(out), stage=stage, case=case, seed=seed,
                loss=loss, weight_function=weight, weight_arg=arg, eta=eta,
                method=method, data_dir=str(directory))


def run_task(task, config):
    if source_hashes() != config["source_hashes"]:
        raise RuntimeError("source code changed during pilot; refusing to mix results")
    directory = Path(task["out"]) / "runs" / task["id"]
    result_path = directory / "result.json"
    if result_path.exists():
        return read_json(result_path)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "task.json", task)
    limit = config["paired_timeout"] if task["method"] == "ADMM" else config["screen_timeout"]
    environment = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[key] = str(config["threads"])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    print("RUN", task["id"], "process_limit", limit, flush=True)
    started = time.monotonic()
    with (directory / "solver.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                    "--worker", str(directory / "task.json")],
                                   cwd=str(ROOT), env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=limit)
            status = "error" if returncode else "missing_result"
        except subprocess.TimeoutExpired:
            # This process group was created by this task and contains no other experiment.
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            returncode, status = process.returncode, "timeout"
    if result_path.exists():
        row = read_json(result_path)
    else:
        row = {**task, "status": status, "strict_converged": False,
               "stop_reason": status, "final_kkt": None,
               "process_seconds": time.monotonic() - started, "returncode": returncode}
        write_json(result_path, row)
    print("DONE", task["id"], row["stop_reason"],
          "risk", row.get("validation_risk"), "nnz", row.get("nnz"), flush=True)
    return row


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


def choose_candidates(rows, config):
    """Validation risk only; optimizer failures are unresolved, never successes."""
    recommendations = []
    for loss in config["losses"]:
        for weight, arg in WEIGHTS:
            candidates = []
            for eta in config["etas"]:
                group = [row for row in rows if row["stage"] == "screen" and row["loss"] == loss
                         and row["weight_function"] == weight and row["eta"] == eta]
                valid = (len(group) == len(config["cases"]) and all(
                    row.get("strict_converged", False) and math.isfinite(row.get("validation_risk", math.inf))
                    for row in group))
                candidates.append({"eta": eta, "resolved": valid,
                                   "mean_validation_risk": (sum(row["validation_risk"] for row in group) / len(group))
                                   if valid else None})
            valid = [candidate for candidate in candidates if candidate["resolved"]]
            # Exact ties choose the stronger regularizer; timing/nnz/support are never used.
            selected = min(valid, key=lambda item: (item["mean_validation_risk"], -item["eta"])) if valid else None
            baseline = math.log(2.0) if loss == "binary_cross_entropy" else (1.0 if loss == "hinge" else 0.5)
            zero_preferred = selected is not None and baseline < selected["mean_validation_risk"]
            recommendations.append({"loss": loss, "weight_function": weight, "weight_arg": arg,
                                    "eta": selected["eta"] if selected and not zero_preferred else None,
                                    "status": ("zero_baseline_preferred" if zero_preferred else
                                               ("provisional" if selected else "insufficient_accurate_results")),
                                    "zero_baseline_risk": baseline,
                                    "unresolved_candidates": sum(not item["resolved"] for item in candidates),
                                    "candidates": candidates,
                                    "selection_metric": "mean independent-validation unregularized risk across cases"})
    return recommendations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=[1, 4, 9])
    parser.add_argument("--losses", nargs="+", choices=LOSSES, default=list(LOSSES))
    parser.add_argument("--etas", type=float, nargs="+", default=[0.3, 0.1, 0.03, 0.01, 0.003])
    parser.add_argument("--screen-seed", type=int, default=111)
    parser.add_argument("--confirmation-seed", type=int, default=222)
    parser.add_argument("--support-size", type=int, default=20)
    parser.add_argument("--n-validation", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--screen-timeout", type=float, default=240.0)
    parser.add_argument("--paired-timeout", type=float, default=600.0)
    parser.add_argument("--alm-max-iter", type=int, default=350)
    parser.add_argument("--admm-max-iter", type=int, default=30000)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.out is None:
        parser.error("--out is required")
    if any(case not in range(1, 10) for case in args.cases):
        parser.error("cases must be 1--9")
    if (len(set(args.etas)) != len(args.etas) or not all(math.isfinite(eta) and eta > 0 for eta in args.etas)
            or len(set(args.cases)) != len(args.cases) or len(set(args.losses)) != len(args.losses)):
        parser.error("eta/case/loss values must be valid and unique")
    if args.screen_seed == args.confirmation_seed or {args.screen_seed, args.confirmation_seed} & {217, 42, 2017, 2021, 2024}:
        parser.error("pilot seeds must be distinct from each other and formal seeds")
    if (args.threads < 1 or args.n_validation < 1 or args.support_size < 1
            or args.support_size > min(5000 * case for case in args.cases)
            or args.alm_max_iter < 1 or args.admm_max_iter < 1
            or args.screen_timeout <= 0 or args.paired_timeout <= 0):
        parser.error("counts/time limits must be positive and support size must fit every case")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock_handle = (out / "run.lock").open("a")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("another pilot orchestrator already owns this output directory")
    config = {key: value for key, value in vars(args).items() if key not in {"out", "worker"}}
    config.update(tol=1e-5, objtol=1e-7, source_hashes=source_hashes(),
                  seed_policy="111 screen; 222 independent confirmation; formal seeds excluded",
                  data_family="synthetic_data_v2 with fixed support; sparse Gaussian margin labels",
                  lambda_policy="eta * c_loss * norm_inf(X.T @ y); NOT legacy l1_max",
                  solver_policy="unchanged select_alm_settings + existing tuned adaptive ratio policy",
                  test_generated=False, timing_is_formal=False)
    if (out / "config.json").exists():
        if read_json(out / "config.json") != config:
            raise RuntimeError("refusing to mix configurations/sources in an existing output directory")
    else:
        write_json(out / "config.json", config)
    configure_numeric(args.threads)
    total = len(args.cases) * len(args.losses) * len(WEIGHTS) * len(args.etas)
    print("PILOT_START", time.strftime("%Y-%m-%d %H:%M:%S"), "screen_runs", total, flush=True)
    # All data-dependent values are train-only; use the identical data at every grid point.
    for case in args.cases:
        for weight, arg in WEIGHTS:
            for loss in args.losses:
                for eta in args.etas:
                    task = make_task(out, config, "screen", case, args.screen_seed, loss, weight, arg, eta, "ALM")
                    run_task(task, config)
                    aggregate(out)
    recommendations = choose_candidates(aggregate(out), config)
    write_json(out / "recommendations.json", recommendations)
    print("SCREEN_DONE", flush=True)
    if not args.screen_only:
        for item in recommendations:
            if item["eta"] is None:
                continue
            for case in args.cases:
                task = make_task(out, config, "confirmation", case, args.confirmation_seed,
                                 item["loss"], item["weight_function"], item["weight_arg"], item["eta"], "ALM")
                run_task(task, config)
                aggregate(out)
            # Both solvers are cold-started on the same confirmation case4.
            if 4 in args.cases:
                for method in ("ALM", "ADMM"):
                    task = make_task(out, config, "paired", 4, args.confirmation_seed,
                                     item["loss"], item["weight_function"], item["weight_arg"], item["eta"], method)
                    run_task(task, config)
                    aggregate(out)
    write_json(out / "completion.json", {"finished": True, "test_generated": False,
                                         "rows": len(aggregate(out)), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    print("PILOT_DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
