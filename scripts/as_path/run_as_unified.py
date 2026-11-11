"""Portable Test3 controller for the 2026-11-08 unified AS configuration.

Generates its own synthetic data and checks the completed Test1 reference.
The numerical path adapter is the same one used by the archived full run.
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
    details.update(full_40_point_path=count == 40,
        timing_scope="solver_wall_time")
    summary = dict(task, status="finished", path_points=count,
        process_seconds=time.perf_counter() - started, path_wall_seconds=details["path_wall_seconds"],
        full_40_point_path=count == 40)
    for method in METHODS:
        values = [p[method + "_seconds"] for p in details["points"]]
        if len(values) != count or not np.isfinite(values).all():
            raise RuntimeError("nonfinite/incomplete timing")
        summary[method + "_seconds"] = sum(values)
        summary[method + "_mean_seconds"] = sum(values) / count
        for stop in ("kkt_converged", "native_objtol_stop", "iteration_cap"):
            summary[method + "_points_" + stop] = sum(
                p[method + "_last_native_stop"] == stop for p in details["points"])
        summary[method + "_max_last_native_kkt"] = max(p[method + "_last_native_kkt"] for p in details["points"])
    for method in ("AS", "Warm"):
        summary[method + "_max_abs_vs_Cold_gap"] = max(abs(p[method + "_vs_Cold_signed_gap"]) for p in details["points"])
    runtime.write_json(directory / "path_audit.json", details)
    return summary


def worker(path):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from src.util.data_loader import calculate_l1_reg_max
    task = runtime.read_json(path)
    directory, out = Path(path).parent, Path(task["out"])
    config = runtime.read_json(out / "config.json")
    runtime.configure_numeric(8)
    torch.manual_seed(task["seed"])
    np.random.seed(task["seed"])
    data = Path(task["data_dir"])
    arrays = {k: np.load(data / (k + ".npy"), mmap_mode="c", allow_pickle=False) for k in ("X", "y")}
    X, y = torch.from_numpy(arrays["X"]), torch.from_numpy(arrays["y"])
    extension = load_pava()
    with threadpool_limits(limits=8):
        upper = float(calculate_l1_reg_max(X, y, task["weight_function"], task["weight_arg"], task["loss"]))
        target = dict(task, l1_max=upper, l1_regs=[(.1 - .002 * i) * upper for i in range(40)],
                      path_changed=False)
        runtime.write_json(directory / "target.json", target)
        summary = execute_path(X, y, task, target, extension, directory)
    runtime.write_json(directory / "result.json", summary)
    runtime.write_json(directory / "progress.json", dict(status="finished", lambda_count=40))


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
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not all((args.out, args.synthetic_reference)):
        parser.error("output and Synthetic reference required")
    out = args.out.resolve()
    if out.exists() and not args.resume:
        parser.error("fresh output directory required")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        planned = [dict(t, arm="shared350", prefix_points=40) for t in aligned.tasks(out)]
        if args.resume:
            config = runtime.read_json(out / "config.json")
            if planned != runtime.read_json(out / "predeclared_tasks.json"):
                raise RuntimeError("task grid changed")
        else:
            config = dict(schema="as_unified_synthetic_release_v1",
                created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                threads=8, serial=True, inner_alm_max_iter=350, tol=1e-5, objtol=1e-7,
                screening_tol=1e-6, as_max_expansions=100, path_points=40,
                shared_pava=True, line_search="midpoint_recompute", full_dimension_profile=True,
                expected_seed_tasks=54, expected_complete_combinations=18,
                AS_rules_and_initialization_unchanged=True, superquantile_BCE_newton_damping=False,
                prior_completed_results_reused=False, no_ADMM_or_reference_warm_start=True)
            runtime.write_json(out / "config.json", config)
            runtime.write_json(out / "predeclared_tasks.json", planned)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "8"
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
                completed_seed_tasks=completed, expected_seed_tasks=54, completed_combinations=combinations))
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
            print("AS_UNIFIED_DONE", task["id"], f"{completed}/54", flush=True)
        if completed != 54 or combinations != 18:
            raise RuntimeError("incomplete AS grid")
        finish = dict(status="finished", completed_seed_tasks=completed, completed_combinations=combinations,
                      finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        runtime.write_json(out / "completion.json", finish)
        runtime.write_json(out / "controller_status.json", finish)


if __name__ == "__main__":
    main()
