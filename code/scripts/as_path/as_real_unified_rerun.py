"""Run the LiverC/BreastC AS/Cold/Warm comparisons.

Use the original real-data path and the same prepared ALM as Syn1/Syn2.
Read immutable completed-Test2 data; retain all results in a new directory.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

from scripts.as_path import as_real_unified_adapter as adapter
from scripts.as_path import as_synthetic_runner as aligned
from scripts.common import experiment_runtime as runtime
from src.util.safeguarded_pava import load as load_pava
from experiment_protocol import (
    AS_ALM_MAX_ITER,
    AS_MAX_EXPANSIONS,
    AS_PATH_POINTS,
    AS_SCREENING_TOL,
    LOSSES as DECLARED_LOSSES,
    OBJ_TOL,
    RISKS as DECLARED_RISKS,
    THREADS,
    TOL,
    USE_FIXED_PENALTY_SCHEDULE,
    SCALE_SETTINGS,
    lambda_scale,
)

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {"Liver_GSE50579": (76, 36547), "Breast_GSE45827": (151, 54675)}
LOSSES = DECLARED_LOSSES
RISKS = DECLARED_RISKS
METHODS = ("AS", "Cold", "Warm")


def task_grid(out, reference):
    return [dict(id=f"{dataset}_{loss}_{risk}", dataset=dataset, n=n, d=d,
                 loss=loss, weight_function=risk, weight_arg=arg,
                 seed=0, seed_is_only_reproducibility_setting_not_a_data_repeat=True,
                 real_data_repeats=1, arm="shared350", prefix_points=AS_PATH_POINTS,
                 out=str(out), data_dir=str(reference / "data" / dataset))
            for dataset, (n, d) in DATASETS.items() for loss in LOSSES for risk, arg in RISKS]


def make_config(reference):
    import numpy as np
    from reporting.validate_outputs import validate
    validate("real", reference)
    real_config = runtime.read_json(reference / "config.json")
    required = {
        "objective_scale": "normalized_mean",
        "lambda_basis": "a_loss_max_abs_XTy_over_n",
        "threads": THREADS,
        "tol": TOL,
        "objtol": OBJ_TOL,
        "fixed_penalty_schedule": USE_FIXED_PENALTY_SCHEDULE,
        **SCALE_SETTINGS,
    }
    if any(real_config.get(key) != value for key, value in required.items()):
        raise RuntimeError("Test2 reference does not use the frozen manuscript protocol")
    completion_path = reference / "completion.json"
    results_path = reference / "results.csv"
    if not completion_path.is_file() or not results_path.is_file():
        raise FileNotFoundError("Test2 reference must contain completion.json and results.csv")
    completion = runtime.read_json(completion_path)
    expected_solves = 2 * len(REAL_DATASETS) * len(LOSSES) * len(RISKS) * 3
    if completion.get("finished") is not True or completion.get("completed_targets") != expected_solves:
        raise RuntimeError("Test2 reference is not a complete 162-fit real-data run")
    with results_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_solves:
        raise RuntimeError(f"Test2 reference has {len(rows)} rows; expected {expected_solves}")
    inputs = {}
    for dataset, (n, d) in DATASETS.items():
        directory = reference / "data" / dataset
        meta_path = directory / "metadata.json"
        meta = runtime.read_json(meta_path)
        if tuple(meta["shape"]) != (n, d):
            raise RuntimeError("real data shape differs")
        for name, shape in (("X", (n, d)), ("y", (n,))):
            array = np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
            if array.shape != shape or array.dtype != np.float64:
                raise RuntimeError("invalid real training array")
        inputs[dataset] = meta
    return dict(schema="real_AS_protocol_v1",
        created_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"), real_reference=str(reference),
        data_manifest=inputs,
        expected_tasks=len(DATASETS) * len(LOSSES) * len(RISKS),
        expected_combinations=len(DATASETS) * len(LOSSES) * len(RISKS),
        datasets=DATASETS, losses=LOSSES, risks=RISKS,
        real_data_repeats=1, strategies=METHODS, threads=THREADS, serial=True, path_points=AS_PATH_POINTS,
        path_factors_by_loss={loss: adapter.original_path_factors(loss) for loss in LOSSES},
        lambda_basis="a_loss_max_abs_XTy_over_n", objective_scale="normalized_mean",
        **SCALE_SETTINGS,
        max_iter=AS_ALM_MAX_ITER, tol=TOL, objtol=OBJ_TOL,
        screening_tol=AS_SCREENING_TOL, as_max_expansions=AS_MAX_EXPANSIONS, per_worker_timeout=None,
        pava="checked", line_search="midpoint_recompute", profile="existing_half_rho_overlay",
        parameter_geometry="original_full_dimension", superquantile_BCE_newton_damping=False,
        original_AS_strategy_and_initialization_unchanged=True, no_ADMM_or_reference_warm_start=True,
        old_result_reuse=False, stop_categories_preserved=True,
        timing="original_strategy_clocks_include_observer_and_final_lambda_trace; independent_audit_excluded")


def worker(path):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    task = runtime.read_json(path)
    out, directory = Path(task["out"]), Path(path).parent
    config = runtime.read_json(out / "config.json")
    runtime.configure_numeric(THREADS)
    torch.manual_seed(0)
    np.random.seed(0)
    data = Path(task["data_dir"])
    meta = config["data_manifest"][task["dataset"]]
    arrays = {name: np.load(data / (name + ".npy"), mmap_mode="c", allow_pickle=False)
              for name in ("X", "y")}
    X, y = torch.from_numpy(arrays["X"]), torch.from_numpy(arrays["y"])
    extension = load_pava()
    started = time.perf_counter()
    with threadpool_limits(limits=THREADS):
        upper = float(lambda_scale(X, y, task["loss"]))
        if not math.isfinite(upper) or upper <= 0:
            raise RuntimeError("invalid original real path bound")
        target = dict(task, l1_max=upper,
            l1_regs=[f * upper for f in adapter.original_path_factors(task["loss"])],
            original_path_preserved=True, lambda_basis="a_loss_max_abs_XTy_over_n",
            objective_scale="normalized_mean")
        runtime.write_json(directory / "target.json", target)
        details = adapter.run_path(X, y, task, target, extension, directory)
    if len(details["points"]) != AS_PATH_POINTS:
        raise RuntimeError("incomplete real path")
    details["method_path_seconds"] = details.pop("method_prefix_seconds")
    details.update(full_40_point_path=True,
                   timing_scope=config["timing"], independent_audit_outside_strategy_timing=True)
    summary = adapter.summarize(task, details, directory, target, time.perf_counter() - started)
    runtime.write_json(directory / "path_audit.json", details)
    runtime.write_json(directory / "result.json", summary)
    runtime.write_json(directory / "progress.json", dict(status="finished", lambda_count=AS_PATH_POINTS,
                     finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def aggregate(out, planned):
    completed, points = [], []
    for task in planned:
        directory = out / "runs" / task["id"]
        result = directory / "result.json"
        if not result.exists():
            continue
        row = runtime.read_json(result)
        if row["status"] != "finished":
            raise RuntimeError("unexpected completion marker")
        completed.append(row)
        for point in runtime.read_json(directory / "path_audit.json")["points"]:
            points.append(dict(id=task["id"], dataset=task["dataset"], loss=task["loss"],
                               weight_function=task["weight_function"], **point))
        with (directory / "result.pkl").open("rb") as stream:
            raw = pickle.load(stream)
        aligned.save_pickle(out / ("res_" + task["id"] + ".pkl"), {m: [raw[m]] for m in METHODS})
    write_csv(out / "results.csv", completed)
    write_csv(out / "path_points.csv", points)
    return len(completed)


def archive_incomplete(out, directory):
    path = directory / "process.json"
    if path.exists():
        pid = runtime.read_json(path)["pid"]
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError(f"recorded worker {pid} still exists; inspect before resume")
    target = out / "failed_attempts" / (directory.name + "_" + time.strftime("%Y%m%d_%H%M%S"))
    target.parent.mkdir(parents=True, exist_ok=True)
    directory.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--real-reference", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not all((args.out, args.real_reference)):
        parser.error("fresh output and completed Test2 reference required")
    out, reference = args.out.resolve(), args.real_reference.resolve()
    if out.exists() and not args.resume:
        parser.error("fresh output required; do not overwrite archived runs")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        planned = task_grid(out, reference)
        if args.resume:
            config = runtime.read_json(out / "config.json")
            if config["real_reference"] != str(reference) or runtime.read_json(out / "predeclared_tasks.json") != planned:
                raise RuntimeError("resume reference or tasks changed")
        else:
            config = make_config(reference)
            runtime.write_json(out / "config.json", config)
            runtime.write_json(out / "predeclared_tasks.json", planned)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = str(THREADS)
        completed = aggregate(out, planned)
        for task in planned:
            directory = out / "runs" / task["id"]
            if (directory / "result.json").exists():
                continue
            if directory.exists():
                archive_incomplete(out, directory)
            directory.mkdir(parents=True)
            runtime.write_json(directory / "task.json", task)
            status = dict(status="running", current_task=task["id"], completed_tasks=completed,
                          expected_tasks=len(planned), updated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            runtime.write_json(out / "controller_status.json", status)
            with (directory / "solver.log").open("w") as stream:
                process = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                    "--worker", str(directory / "task.json")], cwd=ROOT, env=env,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                runtime.write_json(directory / "process.json", dict(pid=process.pid, started_at=time.time()))
                code = process.wait()
            if code:
                runtime.write_json(out / "controller_status.json", dict(status, status="worker_error", returncode=code))
                raise RuntimeError("real AS worker failed; inspect " + str(directory / "solver.log"))
            completed = aggregate(out, planned)
            print("REAL_AS_UNIFIED_DONE", task["id"], f"{completed}/{len(planned)}", flush=True)
        if completed != len(planned):
            raise RuntimeError("real AS grid incomplete")
        finish = dict(status="finished", completed_tasks=completed,
                      expected_tasks=len(planned), completed_combinations=len(planned),
                      finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        runtime.write_json(out / "completion.json", finish)
        runtime.write_json(out / "controller_status.json", finish)


if __name__ == "__main__":
    main()
