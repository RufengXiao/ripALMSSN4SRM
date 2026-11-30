"""Portable Test3 controller for the manuscript-protocol AS configuration.

Generates its own synthetic data; an optional Test1 reference can be audited.
The numerical path adapter preserves the manuscript's AS/Cold/Warm rules.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.as_path import as_unified_solver_adapter as adapter
from scripts.as_path import as_synthetic_runner as aligned
from scripts.common import experiment_runtime as runtime
from src.util.safeguarded_pava import load as load_pava
from experiment_protocol import (
    AS_ALM_MAX_ITER,
    AS_MAX_EXPANSIONS,
    AS_PATH_POINTS,
    AS_SCREENING_TOL,
    AS_SYNTHETIC_PATH_STEP,
    AS_SYNTHETIC_PATH_START,
    OBJ_TOL,
    THREADS,
    TOL,
    USE_FIXED_PENALTY_SCHEDULE,
    SCALE_SETTINGS,
    lambda_scale,
)

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("AS", "Cold", "Warm")


def execute_path(X, y, task, target, extension, directory):
    """Run one complete AS/Cold/Warm path and retain objective/time output."""
    import numpy as np
    started = time.perf_counter()
    details = adapter.run_path(X, y, task, target, extension, directory)
    count = task["prefix_points"]
    if len(details["points"]) != count:
        raise RuntimeError("incomplete path")
    details["method_path_seconds"] = details.pop("method_prefix_seconds")
    details.update(full_40_point_path=count == AS_PATH_POINTS,
        timing_scope="solver_wall_time")
    summary = dict(task, status="finished", path_points=count,
        process_seconds=time.perf_counter() - started, path_wall_seconds=details["path_wall_seconds"],
        full_40_point_path=count == AS_PATH_POINTS,
        lambda_basis="a_loss_max_abs_XTy_over_n", objective_scale="normalized_mean", **SCALE_SETTINGS)
    for method in METHODS:
        values = [p[method + "_seconds"] for p in details["points"]]
        if len(values) != count or not np.isfinite(values).all():
            raise RuntimeError("nonfinite/incomplete timing")
        summary[method + "_seconds"] = sum(values)
        summary[method + "_mean_seconds"] = sum(values) / count
        for stop in ("kkt_converged", "objtol_converged", "iteration_cap"):
            summary[method + "_points_" + stop] = sum(
                p[method + "_stop_reason"] == stop for p in details["points"])
        summary[method + "_max_kkt"] = max(p[method + "_final_kkt"] for p in details["points"])
    for method in ("AS", "Warm"):
        summary[method + "_max_abs_vs_Cold_gap"] = max(abs(p[method + "_vs_Cold_signed_gap"]) for p in details["points"])
    runtime.write_json(directory / "path_audit.json", details)
    return summary


def worker(path):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    task = runtime.read_json(path)
    directory, out = Path(path).parent, Path(task["out"])
    config = runtime.read_json(out / "config.json")
    runtime.configure_numeric(THREADS)
    torch.manual_seed(task["seed"])
    np.random.seed(task["seed"])
    data = Path(task["data_dir"])
    arrays = {k: np.load(data / (k + ".npy"), mmap_mode="c", allow_pickle=False) for k in ("X", "y")}
    X, y = torch.from_numpy(arrays["X"]), torch.from_numpy(arrays["y"])
    extension = load_pava()
    with threadpool_limits(limits=THREADS):
        upper = float(lambda_scale(X, y, task["loss"]))
    target = dict(
        task,
        l1_max=upper,
        l1_regs=[(AS_SYNTHETIC_PATH_START - AS_SYNTHETIC_PATH_STEP * i) * upper
                 for i in range(AS_PATH_POINTS)],
        path_changed=False,
    )
    runtime.write_json(directory / "target.json", target)
    summary = execute_path(X, y, task, target, extension, directory)
    runtime.write_json(directory / "result.json", summary)
    runtime.write_json(directory / "progress.json", dict(status="finished", lambda_count=AS_PATH_POINTS))


def aggregate(out, planned):
    completed, combinations = aligned.aggregate(out, planned)
    points = []
    for task in planned:
        directory = out / "runs" / task["id"]
        if not (directory / "result.json").exists():
            continue
        for point in runtime.read_json(directory / "path_audit.json")["points"]:
            points.append(dict(id=task["id"], dataset=task["dataset"], loss=task["loss"],
                               weight_function=task["weight_function"], seed=task["seed"], **point))
    if points:
        temp = out / "path_points.csv.tmp"
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(points[0]))
            writer.writeheader()
            writer.writerows(points)
        temp.replace(out / "path_points.csv")
    return completed, combinations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--synthetic-reference", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(aligned.SEEDS))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.out:
        parser.error("output required")
    out = args.out.resolve()
    reference = args.synthetic_reference.resolve() if args.synthetic_reference else None
    if out.exists() and not args.resume:
        parser.error("fresh output directory required")
    alignment = aligned.check_formal_alignment(reference)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        seeds = tuple(args.seeds)
        if not seeds or len(set(seeds)) != len(seeds) or not set(seeds).issubset(aligned.SEEDS):
            parser.error("--seeds must be a nonempty, duplicate-free subset of the registered AS seeds")
        planned = [dict(t, arm="shared350", prefix_points=AS_PATH_POINTS) for t in aligned.tasks(out, seeds)]
        if args.resume:
            config = runtime.read_json(out / "config.json")
            if planned != runtime.read_json(out / "predeclared_tasks.json"):
                raise RuntimeError("task grid changed")
            if config.get("synthetic_reference") != (str(reference) if reference else None):
                raise RuntimeError("synthetic reference changed on resume")
            if config.get("synthetic_alignment") != alignment:
                raise RuntimeError("synthetic reference alignment changed on resume")
        else:
            config = dict(schema="as_unified_synthetic_protocol_v1",
                created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                synthetic_reference=str(reference) if reference else None,
                synthetic_alignment=alignment,
                threads=THREADS, serial=True, inner_alm_max_iter=AS_ALM_MAX_ITER,
                seeds=list(seeds), **SCALE_SETTINGS,
                tol=TOL, objtol=OBJ_TOL,
                path_points=AS_PATH_POINTS,
                path_start_scale=AS_SYNTHETIC_PATH_START,
                path_step_scale=AS_SYNTHETIC_PATH_STEP,
                path_last_scale=AS_SYNTHETIC_PATH_START - AS_SYNTHETIC_PATH_STEP * (AS_PATH_POINTS - 1),
                screening_tol=AS_SCREENING_TOL, as_max_expansions=AS_MAX_EXPANSIONS,
                shared_pava=True, line_search="midpoint_recompute", full_dimension_profile=True,
                expected_seed_tasks=len(planned),
                expected_complete_combinations=(len(aligned.DATASETS) * len(aligned.LOSSES)
                                                * len(aligned.RISKS)),
                AS_rules_and_initialization_unchanged=True, superquantile_BCE_newton_damping=False,
                prior_completed_results_reused=False, no_ADMM_or_reference_warm_start=True,
                lambda_basis="a_loss_max_abs_XTy_over_n", objective_scale="normalized_mean",
                fixed_penalty_schedule=USE_FIXED_PENALTY_SCHEDULE)
            runtime.write_json(out / "config.json", config)
            runtime.write_json(out / "predeclared_tasks.json", planned)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = str(THREADS)
        completed, combinations = aggregate(out, planned)
        for task in planned:
            directory = out / "runs" / task["id"]
            if (directory / "result.json").exists():
                continue
            if directory.exists():
                process_file = directory / "process.json"
                if process_file.exists():
                    try:
                        os.kill(runtime.read_json(process_file)["pid"], 0)
                    except ProcessLookupError:
                        pass
                    else:
                        raise RuntimeError("recorded worker still exists; inspect before resume")
                archived = out / "failed_attempts" / (task["id"] + "_" + time.strftime("%Y%m%d_%H%M%S"))
                archived.parent.mkdir(parents=True, exist_ok=True)
                directory.rename(archived)
            aligned.prepare_data(out, task["dataset"], task["seed"])
            directory.mkdir(parents=True)
            runtime.write_json(directory / "task.json", task)
            runtime.write_json(out / "controller_status.json", dict(status="running", current_task=task["id"],
                completed_seed_tasks=completed, expected_seed_tasks=len(planned),
                completed_combinations=combinations,
                expected_combinations=(len(aligned.DATASETS) * len(aligned.LOSSES)
                                       * len(aligned.RISKS))))
            with (directory / "solver.log").open("w") as log:
                process = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                    "--worker", str(directory / "task.json")], cwd=ROOT, env=env,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                runtime.write_json(directory / "process.json", dict(pid=process.pid, started_at=time.time()))
                code = process.wait()
            if code:
                runtime.write_json(out / "controller_status.json", dict(status="worker_error", task=task["id"], returncode=code))
                raise RuntimeError("worker failed; inspect " + str(directory / "solver.log"))
            completed, combinations = aggregate(out, planned)
            print("AS_UNIFIED_DONE", task["id"], f"{completed}/{len(planned)}", flush=True)
        expected_combinations = len(aligned.DATASETS) * len(aligned.LOSSES) * len(aligned.RISKS)
        if completed != len(planned) or combinations != expected_combinations:
            raise RuntimeError("incomplete AS grid")
        finish = dict(status="finished", completed_seed_tasks=completed,
                      completed_combinations=combinations, expected_seed_tasks=len(planned),
                      expected_combinations=expected_combinations,
                      finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        runtime.write_json(out / "completion.json", finish)
        runtime.write_json(out / "controller_status.json", finish)


if __name__ == "__main__":
    main()
