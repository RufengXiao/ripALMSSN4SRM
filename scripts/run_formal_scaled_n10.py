"""Formal paired ALM/ADMM grid for the frozen scaled_n10 synthetic design."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

import run_synthetic_design_pilot as pilot
import run_safeguarded_location_experiments as corrected
import safeguarded_pava_backend as backend
import scaled_common_classification_design as design


ROOT = Path(__file__).resolve().parent.parent
RISKS = (("superquantile", 0.85), ("esrm", 1.0), ("extremile", 2.0))
SEEDS = (217, 42, 2017, 2021, 2024)
CASES = tuple(range(1, 10))
LOSSES = ("binary_cross_entropy", "smoothed_hinge", "hinge")
ETAS = {"binary_cross_entropy": 0.03, "smoothed_hinge": 0.03, "hinge": 0.1}
THREADS = 8
N_VALIDATION = 1000
N_TEST = 1000
PROCESS_TIMEOUT = 1800.0


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_manifest():
    modules = (pilot, corrected, backend, design)
    paths = {str(Path(__file__).resolve()), str(Path(__file__).resolve())}
    paths.update(str(Path(m.__file__).resolve()) for m in modules)
    paths.update(str((ROOT / name).resolve()) for name in (
        "DPALM_solver.py", "src/optim/objective.py", "src/util/data_loader.py",
        "src/util/PAVA.cpp", "src/util/linear_algebra.cpp", "src/util/PSQMR_solver.py",
        "hinge_data_geometry_design.py", "scripts/run_bce_policy_trace_pilot.py",
        "scripts/run_findstep_bracket_probe.py", "safeguarded_pava_backend.py"))
    paths.update(str(Path(p).resolve()) for p in pilot.source_hashes())
    paths.update(str(Path(p).resolve()) for p in corrected.helper_hashes())
    return {p: digest(p) for p in sorted(paths)}


def array_hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare_data(out, case, seed, config):
    import torch
    from hinge_data_geometry_design import generate_paired_data
    from src.util.data_loader import calculate_l1_reg_max

    n, d = 250 * case, 5000 * case
    support_size = min(d, max(20, n // 10))
    X, held, y, held_y, meta = generate_paired_data(
        n, N_VALIDATION + N_TEST, d, seed,
        support_size=support_size, signal_energy=20.0, sparsity=0.7)
    V, v = held[:N_VALIDATION].copy(), held_y[:N_VALIDATION].copy()
    T, t = held[N_VALIDATION:].copy(), held_y[N_VALIDATION:].copy()
    tx, ty = torch.from_numpy(X), torch.from_numpy(y)
    metadata = dict(meta, case=case, n=n, d=d, support_size=support_size,
        support_size_rule="min(d,max(20,floor(n/10)))", signal_energy=20.0,
        sparsity=0.7, n_validation=N_VALIDATION, n_test=N_TEST,
        evaluation_split="independent_validation_and_test", test_generated=True,
        lambda_ref_hinge=float(torch.max(torch.abs(tx.T @ ty))),
        legacy_upper_hinge={w: float(calculate_l1_reg_max(tx, ty, w, q, "hinge"))
                            for w, q in RISKS},
        X_sha256=array_hash(X), y_sha256=array_hash(y), V_sha256=array_hash(V),
        v_sha256=array_hash(v), test_X_sha256=array_hash(T), test_y_sha256=array_hash(t))
    data = Path(out) / "data" / f"case{case}_seed{seed}"
    if data.exists():
        old = read_json(data / "metadata.json")
        if old != metadata:
            raise RuntimeError("existing formal data metadata mismatch; refusing reuse")
        return data
    data.mkdir(parents=True)
    for name, array in (("X", X), ("y", y), ("V", V), ("v", v), ("test_X", T), ("test_y", t)):
        np.save(data / (name + ".npy"), array, allow_pickle=False)
    write_json(data / "metadata.json", metadata)
    return data


def test_metrics(w, data_dir, task):
    from src.optim.objective import get_weights
    arrays = {k: np.load(Path(data_dir) / (k + ".npy"), mmap_mode="r", allow_pickle=False)
              for k in ("test_X", "test_y")}
    scores = arrays["test_X"] @ w
    alpha = get_weights(task["weight_function"], task["weight_arg"])(len(scores)).numpy()
    return pilot.scores_metrics(scores, arrays["test_y"], task["loss"], alpha)


def worker(task_path):
    task_path = Path(task_path)
    task = read_json(task_path)
    out = Path(task["out"])
    config = read_json(out / "config.json")
    if source_manifest() != config["source_manifest"]:
        raise RuntimeError("formal source manifest changed")
    if backend.digest(config["protocol_path"]) != config["protocol_sha256"]:
        raise RuntimeError("formal protocol changed")
    original_read_json = pilot.read_json
    config_path = (out / "config.json").resolve()

    def task_config_read(path):
        payload = original_read_json(path)
        if Path(path).resolve() == config_path:
            payload["support_size"] = task["support_size"]
        return payload

    pilot.read_json = task_config_read
    try:
        corrected.worker(task_path)
    finally:
        pilot.read_json = original_read_json
    result_path = task_path.parent / "result.json"
    row = read_json(result_path)
    if row.get("status") != "finished":
        return
    with np.load(task_path.parent / "model.npz", allow_pickle=False) as model:
        w = model["w"]
    metrics = test_metrics(w, task["data_dir"], task)
    row.update(test_metrics=metrics, test_risk=metrics["risk"],
        test_accuracy=metrics["accuracy"], test_zero_risk=metrics["zero_risk"],
        evaluation_split="independent_test", test_generated=True,
        support_size=task["support_size"],
        formal_result=True, development_only=False,
        timing_is_formal=True,
        timing_scope="serial_solver_wall_time_setup_separate_checked_pava_midpoint_line_search")
    write_json(result_path, row)


def run_task(task, config):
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
            elapsed_seconds=None, residuals_are_final_iteration=False,
            returncode=code, process_seconds=time.monotonic() - started,
            formal_result=True))
        if status != "timeout":
            raise RuntimeError("formal worker failed; queue stopped at " + task["id"])
    return read_json(result_path)


def aggregate(out, protocol_sha):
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
    write_json(Path(out) / "status.json", dict(protocol_sha256=protocol_sha,
        expected=810, recorded=len(rows),
        stop_counts={s: sum(r.get("stop_reason") == s for r in rows) for s in
            ("kkt_converged", "stopped_without_strict_kkt", "iteration_cap", "timeout", "worker_error")}))
    return rows


def validate_protocol(protocol):
    expected = dict(schema="formal_scaled_n10_q085_esrm1_ext2_v1", status="frozen",
        data_family="scaled_common_class_conditional_gaussian",
        support_size_rule="min(d,max(20,floor(n/10)))", signal_energy=20.0,
        sparsity=0.7, risks=dict(superquantile=0.85, esrm=1.0, extremile=2.0),
        seeds=list(SEEDS), cases=list(CASES), losses=list(LOSSES), threads=THREADS,
        tol=1e-5, objtol=1e-7, alm_max_iter=350, admm_max_iter=30000,
        eta_by_loss=ETAS, n_validation=N_VALIDATION, n_test=N_TEST,
        expected_fits=810, no_cross_method_warm_start=True)
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("protocol does not match this versioned formal runner")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--backend-manifest", type=Path)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not (args.out and args.protocol and args.backend_manifest):
        parser.error("--out, --protocol, and --backend-manifest are required")
    out, protocol_path = args.out.resolve(), args.protocol.resolve()
    protocol = read_json(protocol_path)
    validate_protocol(protocol)
    existing = list(out.iterdir()) if out.exists() else []
    if any(not (path.is_file() and path.name.startswith("controller") and path.suffix == ".log")
           for path in existing):
        parser.error("formal output must be new or empty; resume is not supported")
    extension, backend_meta = backend.load_backend(args.backend_manifest)
    del extension
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("x")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(protocol=protocol, protocol_path=str(protocol_path),
        protocol_sha256=backend.digest(protocol_path), backend_manifest=str(args.backend_manifest.resolve()),
        backend_manifest_sha256=backend.digest(args.backend_manifest),
        backend_library_sha256=backend_meta["library_sha256"], source_manifest=source_manifest(),
        source_hashes=pilot.source_hashes(), helper_hashes=corrected.helper_hashes(),
        driver_sha256=backend.digest(corrected.__file__), support_size_rule=protocol["support_size_rule"],
        support_size=None, n_validation=N_VALIDATION, n_test=N_TEST, threads=THREADS,
        tol=protocol["tol"], objtol=protocol["objtol"], alm_max_iter=protocol["alm_max_iter"],
        admm_max_iter=protocol["admm_max_iter"], screen_timeout=PROCESS_TIMEOUT,
        paired_timeout=PROCESS_TIMEOUT, per_task_timeout=PROCESS_TIMEOUT,
        losses=list(LOSSES), etas=[ETAS[x] for x in LOSSES], formal_result=True)
    write_json(out / "config.json", config)
    write_json(out / "predeclared_grid.json", [dict(case=c, seed=s, loss=l,
        weight_function=w, weight_arg=a, eta=ETAS[l], methods=["ALM", "ADMM"])
        for c in CASES for s in SEEDS for l in LOSSES for w, a in RISKS])
    pilot.configure_numeric(THREADS)
    total, order = 810, 0
    write_json(out / "controller_status.json", dict(status="running", completed=0, expected=total))
    for case in CASES:
        for seed_index, seed in enumerate(SEEDS):
            data = prepare_data(out, case, seed, config)
            meta = read_json(data / "metadata.json")
            for loss_index, loss in enumerate(LOSSES):
                for risk_index, (weight, arg) in enumerate(RISKS):
                    pair_id = f"case{case}_seed{seed}_{loss}_{weight}"
                    first = ("ALM", "ADMM") if (seed_index + loss_index + risk_index) % 2 == 0 else ("ADMM", "ALM")
                    for method in first:
                        task = dict(id=pair_id + "_" + method, pair_id=pair_id, out=str(out),
                            data_dir=str(data), case=case, seed=seed, n=250*case, d=5000*case,
                            support_size=meta["support_size"],
                            loss=loss, weight_function=weight, weight_arg=arg, eta=ETAS[loss],
                            method=method, stage="formal_synthetic", family="scaled_n10",
                            line_search_variant="midpoint_recompute", policy="native", trace=(method == "ALM"),
                            audit_prox=False, process_timeout=PROCESS_TIMEOUT)
                        write_json(out / "controller_status.json", dict(status="running",
                            completed=order, expected=total, current_task=task["id"]))
                        run_task(task, config)
                        order += 1
                        aggregate(out, config["protocol_sha256"])
                        print("FORMAL_SYNTHETIC_DONE", order, "/", total, task["id"], flush=True)
    rows = aggregate(out, config["protocol_sha256"])
    write_json(out / "completion.json", dict(finished=True, completed=len(rows), expected=total,
        protocol_sha256=config["protocol_sha256"], source_manifest=config["source_manifest"],
        finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    write_json(out / "controller_status.json", dict(status="finished", completed=total, expected=total))


if __name__ == "__main__":
    main()
