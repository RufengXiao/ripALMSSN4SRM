"""Formal paired ALM/ADMM grid for the frozen synthetic design."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from scripts.common import experiment_runtime as runtime
from src.util.safeguarded_pava import load as load_pava
from experiment_protocol import SCALE_SETTINGS, USE_FIXED_PENALTY_SCHEDULE, lambda_scale
from Test1_SynData import FORMAL_PROTOCOL


ROOT = Path(__file__).resolve().parents[2]
RISKS = tuple(FORMAL_PROTOCOL["risks"].items())
SEEDS = tuple(FORMAL_PROTOCOL["seeds"])
CASES = tuple(FORMAL_PROTOCOL["cases"])
LOSSES = tuple(FORMAL_PROTOCOL["losses"])
ETAS = dict(FORMAL_PROTOCOL["eta_by_loss"])
THREADS = FORMAL_PROTOCOL["threads"]
PROCESS_TIMEOUT = FORMAL_PROTOCOL["timeout_seconds"]


def scaled_dimension(rule, case):
    factor, variable = rule.split("*", 1)
    if variable != "case":
        raise ValueError("unsupported frozen dimension rule")
    return int(factor) * case


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare_data(out, case, seed):
    import torch
    from syn_data import generate_paired_data

    n = scaled_dimension(FORMAL_PROTOCOL["n_rule"], case)
    d = scaled_dimension(FORMAL_PROTOCOL["d_rule"], case)
    support_size = min(d, max(20, n // 10))
    X, _, y, _, meta = generate_paired_data(
        n, 0, d, seed,
        support_size=support_size, signal_energy=FORMAL_PROTOCOL["signal_energy"],
        sparsity=FORMAL_PROTOCOL["sparsity"])
    tx, ty = torch.from_numpy(X), torch.from_numpy(y)
    metadata = dict(meta, case=case, n=n, d=d, support_size=support_size,
        support_size_rule=FORMAL_PROTOCOL["support_size_rule"],
        signal_energy=FORMAL_PROTOCOL["signal_energy"],
        sparsity=FORMAL_PROTOCOL["sparsity"],
        lambda_scale={loss: lambda_scale(tx, ty, loss) for loss in LOSSES},
        lambda_basis="a_loss_max_abs_XTy_over_n",
        objective_scale="normalized_mean")
    data = Path(out) / "data" / f"case{case}_seed{seed}"
    if data.exists():
        old = read_json(data / "metadata.json")
        if old != metadata:
            raise RuntimeError("existing formal data metadata mismatch; refusing reuse")
        return data
    data.mkdir(parents=True)
    for name, array in (("X", X), ("y", y)):
        np.save(data / (name + ".npy"), array, allow_pickle=False)
    write_json(data / "metadata.json", metadata)
    return data


def worker(task_path):
    import torch
    task_path = Path(task_path)
    task = read_json(task_path)
    extension = load_pava()
    import DPALM_solver
    original_pava = DPALM_solver.run_PAVA
    DPALM_solver.run_PAVA = extension.run_PAVA
    try:
        runtime.worker(task_path)
    finally:
        DPALM_solver.run_PAVA = original_pava


def run_task(task):
    directory = Path(task["out"]) / "runs" / task["id"]
    directory.mkdir(parents=True, exist_ok=False)
    task_path = directory / "task.json"
    write_json(task_path, task)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(THREADS)
    started = time.monotonic()
    with (directory / "solver.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
            "--worker", str(task_path)], cwd=str(ROOT), env=env, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
        write_json(directory / "process.json", dict(pid=proc.pid, started_at=time.time()))
        try:
            code = proc.wait(timeout=PROCESS_TIMEOUT)
            status = "worker_error" if code else "missing_result"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            code, status = proc.returncode, "timeout"
    result_path = directory / "result.json"
    if not result_path.exists() or code:
        if result_path.exists():
            result_path.rename(directory / "unverified_result.json")
        write_json(result_path, dict(task, status=status, stop_reason=status,
            strict_converged=False, final_kkt=None, final_objective=None,
            outer_iterations=None, total_inner_iterations=None,
            nnz=None, nnz_fraction=None,
            elapsed_seconds=None, residuals_are_final_iteration=False,
            returncode=code, process_seconds=time.monotonic() - started))
        if status != "timeout":
            raise RuntimeError("formal worker failed; queue stopped at " + task["id"])
    return read_json(result_path)


def aggregate(out, expected_fits):
    rows = [read_json(p) for p in sorted((Path(out) / "runs").glob("*/result.json"))]
    if not rows:
        return rows
    keys = list(dict.fromkeys(k for row in rows for k, v in row.items()
                              if not isinstance(v, (dict, list))))
    tmp = Path(out) / "results.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(Path(out) / "results.csv")
    write_json(Path(out) / "status.json", dict(expected=expected_fits, recorded=len(rows),
        stop_counts={s: sum(r.get("stop_reason") == s for r in rows) for s in
            ("kkt_converged", "objtol_converged", "iteration_cap", "timeout", "worker_error")}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.out:
        parser.error("--out is required")
    out = args.out.resolve()
    existing = list(out.iterdir()) if out.exists() else []
    if any(not (path.is_file() and path.name.startswith("controller") and path.suffix == ".log")
           for path in existing):
        parser.error("formal output must be new or empty; resume is not supported")
    out.mkdir(parents=True, exist_ok=True)
    seeds = tuple(args.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds).issubset(SEEDS):
        parser.error("--seeds must be a nonempty, duplicate-free subset of registered seeds")
    lock = (out / "run.lock").open("x")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    expected_fits = len(CASES) * len(seeds) * len(LOSSES) * len(RISKS) * 2
    write_json(out / "config.json", dict(threads=THREADS, tol=FORMAL_PROTOCOL["tol"], objtol=FORMAL_PROTOCOL["objtol"],
        alm_max_iter=FORMAL_PROTOCOL["alm_max_iter"], admm_max_iter=FORMAL_PROTOCOL["admm_max_iter"],
        timeout_seconds=PROCESS_TIMEOUT, fixed_penalty_schedule=USE_FIXED_PENALTY_SCHEDULE,
        **SCALE_SETTINGS,
        seeds=list(seeds), expected_fits=expected_fits,
        objective_scale=FORMAL_PROTOCOL["objective_scale"],
        lambda_basis=FORMAL_PROTOCOL["lambda_basis"],
        formal_protocol=FORMAL_PROTOCOL))
    write_json(out / "predeclared_grid.json", [dict(case=c, seed=s, loss=l,
        weight_function=w, weight_arg=a, eta=ETAS[l], methods=["ALM", "ADMM"])
        for c in CASES for s in seeds for l in LOSSES for w, a in RISKS])
    runtime.configure_numeric(THREADS)
    total, order = expected_fits, 0
    write_json(out / "controller_status.json", dict(status="running", completed=0, expected=total))
    for case in CASES:
        for seed_index, seed in enumerate(seeds):
            data = prepare_data(out, case, seed)
            meta = read_json(data / "metadata.json")
            for loss_index, loss in enumerate(LOSSES):
                for risk_index, (weight, arg) in enumerate(RISKS):
                    pair_id = f"case{case}_seed{seed}_{loss}_{weight}"
                    first = ("ALM", "ADMM") if (seed_index + loss_index + risk_index) % 2 == 0 else ("ADMM", "ALM")
                    for method in first:
                        task = dict(id=pair_id + "_" + method, pair_id=pair_id, out=str(out),
                            data_dir=str(data), case=case, seed=seed,
                            n=scaled_dimension(FORMAL_PROTOCOL["n_rule"], case),
                            d=scaled_dimension(FORMAL_PROTOCOL["d_rule"], case),
                            support_size=meta["support_size"],
                            loss=loss, weight_function=weight, weight_arg=arg, eta=ETAS[loss],
                            method=method, policy="common_internal_n", trace=True)
                        write_json(out / "controller_status.json", dict(status="running",
                            completed=order, expected=total, current_task=task["id"]))
                        run_task(task)
                        order += 1
                        aggregate(out, expected_fits)
                        print("FORMAL_SYNTHETIC_DONE", order, "/", total, task["id"], flush=True)
    rows = aggregate(out, expected_fits)
    write_json(out / "completion.json", dict(finished=True, completed=len(rows), expected=total,
        finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    write_json(out / "controller_status.json", dict(status="finished", completed=total, expected=total))


if __name__ == "__main__":
    main()
