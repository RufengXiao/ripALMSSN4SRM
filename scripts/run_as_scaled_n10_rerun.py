"""Rerun AS/Cold/Warm with the formal Synthetic training-data law.

Reuse Test3_AS_Warm.run_single_experiment without changing its screening,
regularization path, ALM settings, or initialization. Each worker runs one
dataset/loss/risk/seed and saves its complete result before aggregation.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent
DATASETS = {"Syn1": (200, 25000), "Syn2": (500, 50000)}
SEEDS = (217, 42, 2024)
LOSSES = ("binary_cross_entropy", "smoothed_hinge", "hinge")
RISKS = (("esrm", 1.0), ("extremile", 2.0), ("superquantile", 0.85))
THREADS = 8
SOURCE_FILES = (
    "scripts/run_as_scaled_n10_rerun.py", "Test3_AS_Warm.py", "as_path_core.py",
    "AS_DPALM_solver.py",
    "DPALM_solver.py", "scaled_common_classification_design.py",
    "hinge_data_geometry_design.py", "src/optim/objective.py",
    "src/util/data_loader.py", "src/util/PSQMR_solver.py",
    "src/util/PAVA.cpp", "src/util/linear_algebra.cpp",
)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_pickle(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        pickle.dump(value, stream)
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    files = [ROOT / name for name in SOURCE_FILES]
    for stem in ("PAVA", "linear_algebra"):
        files.extend(sorted((ROOT / "src/util").glob(stem + ".*.so")))
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def array_digest(array):
    import numpy as np
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def generate_training(n, d, seed):
    import scaled_common_classification_design as design
    X, _, y, _, metadata = design.generate(n, 0, d, seed)
    metadata.update(
        stage="as_scaled_n10", evaluation_split="training_only_solution_path",
        n_validation=0, n_test=0, test_generated=False,
        training_law_identical_to_formal_synthetic=True,
        standard_scaler_applied=False, row_normalization=True,
        X_sha256=array_digest(X), y_sha256=array_digest(y),
    )
    return X, y, metadata


def check_formal_alignment(reference):
    """Check byte equality against one archived formal draw, without fitting."""
    config = read_json(reference / "config.json")
    expected = config["source_manifest"]
    for name in ("DPALM_solver.py", "scaled_common_classification_design.py",
                 "hinge_data_geometry_design.py"):
        if digest(ROOT / name) != expected[str(ROOT / name)]:
            raise RuntimeError("source differs from completed Synthetic: " + name)
    saved = read_json(reference / "data/case1_seed217/metadata.json")
    X, y, meta = generate_training(250, 5000, 217)
    if (meta["X_sha256"] != saved["X_sha256"] or
            meta["y_sha256"] != saved["y_sha256"]):
        raise RuntimeError("AS generation does not reproduce formal training bytes")
    return dict(
        reference=str(reference), reference_protocol_sha256=config["protocol_sha256"],
        checked_geometry=[250, 5000], seed=217, exact_training_hash_match=True,
        X_sha256=meta["X_sha256"], y_sha256=meta["y_sha256"],
        reference_validation_size=1000, reference_test_size=1000,
        as_holdouts_not_needed=True,
        independent_holdout_rng_does_not_change_training_draw=True,
    )


def prepare_data(out, dataset, seed):
    import numpy as np
    directory = out / "data" / f"{dataset}_seed{seed}"
    if (directory / "metadata.json").exists():
        return directory
    n, d = DATASETS[dataset]
    X, y, meta = generate_training(n, d, seed)
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in (("X", X), ("y", y)):
        temp = directory / (name + ".npy.tmp")
        with temp.open("wb") as stream:
            np.save(stream, value, allow_pickle=False)
        temp.replace(directory / (name + ".npy"))
    write_json(directory / "metadata.json", dict(meta, dataset=dataset))
    return directory


def tasks(out):
    return [dict(
        id=f"{dataset}_{loss}_{risk}_seed{seed}", dataset=dataset,
        n=DATASETS[dataset][0], d=DATASETS[dataset][1], loss=loss,
        weight_function=risk, weight_arg=arg, seed=seed, out=str(out),
        data_dir=str(out / "data" / f"{dataset}_seed{seed}"),
    ) for dataset in DATASETS for loss in LOSSES for risk, arg in RISKS for seed in SEEDS]


class ProgressStream:
    """Forward solver output and save phase/path progress without changing it."""
    def __init__(self, stream, directory, task):
        self.stream, self.directory, self.task = stream, directory, task
        self.pending = ""
        self.phase, self.path_index = "AS", 0

    def write(self, value):
        self.stream.write(value)
        self.stream.flush()
        self.pending += value
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self.inspect(line)
        return len(value)

    def flush(self):
        self.stream.flush()

    def inspect(self, line):
        import re
        matched = re.search(r"\[Path\] Lambda index (\d+)/40", line)
        if matched:
            self.phase, self.path_index = "AS", int(matched.group(1))
        elif "[AS] Total Time:" in line:
            self.phase, self.path_index = "Cold", 0
        elif "[Cold] Total Time:" in line:
            self.phase, self.path_index = "Warm", 0
        elif "[Cold] l1=" in line or "[Warm] l1=" in line:
            self.path_index += 1
        else:
            return
        write_json(self.directory / "progress.json", dict(
            task=self.task["id"], phase=self.phase, lambda_index=self.path_index,
            lambda_count=40, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        ))


def observe_solves(experiment, progress):
    """Record native solver output; pass every argument and return unchanged."""
    native = experiment.ripALMSSN.ripALM
    counter = [0]
    def observed(self, *args, **kwargs):
        result = native(self, *args, **kwargs)
        counter[0] += 1
        fields = ("primal_fea1", "primal_fea2", "dual_fea1", "dual_fea2", "dual_fea3")
        residuals = {name: float(getattr(self, name + "_history")[-1]) for name in fields}
        kkt = max(residuals.values())
        import math
        finite = all(math.isfinite(x) for x in residuals.values())
        capped = self.ALM_iter >= kwargs.get("max_iter", 100) - 1
        row = dict(
            solve=counter[0], strategy=progress.phase,
            lambda_index=progress.path_index if progress.phase == "AS" else progress.path_index + 1,
            l1_reg=float(self.reg), n=self.num_row, active_d=self.num_feature,
            outer_iterations=self.ALM_iter + 1, ssn_iterations=sum(self.ssn_num_history),
            final_kkt=kkt if finite else None,
            strict_kkt=finite and kkt <= kwargs.get("tol", 1e-5),
            stop_reason="nonfinite" if not finite else "iteration_cap" if capped else
                        "kkt_converged" if kkt <= kwargs.get("tol", 1e-5) else "native_objtol_stop",
            residual_iteration=self.ALM_iter, residuals_not_independently_recomputed=True,
            solver_seconds=float(self.time_array[-1]),
        )
        with (progress.directory / "solver_calls.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        return result
    experiment.ripALMSSN.ripALM = observed


def worker(task_path):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    import Test3_AS_Warm as experiment
    task = read_json(task_path)
    out, directory = Path(task["out"]), Path(task_path).parent
    config = read_json(out / "config.json")
    if sources() != config["source_manifest"]:
        raise RuntimeError("sources changed during AS rerun")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(task["seed"])
    np.random.seed(task["seed"])
    data = Path(task["data_dir"])
    X, y = (np.load(data / (name + ".npy"), allow_pickle=False) for name in ("X", "y"))
    meta = read_json(data / "metadata.json")
    if array_digest(X) != meta["X_sha256"] or array_digest(y) != meta["y_sha256"]:
        raise RuntimeError("cached AS training data changed")
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    l1_max = float(experiment.calculate_l1_reg_max(
        X, y, task["weight_function"], task["weight_arg"], task["loss"]))
    # This is Test3_AS_Warm.main's effective synthetic path, which overrides
    # CONFIG's nominal .2/.004 values to .1/.002 for ALL synthetic losses.
    l1_regs = [(0.1 - 0.002 * index) * l1_max for index in range(40)]
    write_json(directory / "target.json", dict(task, l1_max=l1_max, l1_regs=l1_regs,
        data_X_sha256=meta["X_sha256"], data_y_sha256=meta["y_sha256"],
        path_basis="legacy_spectral_upper", path_changed=False))
    progress = ProgressStream(sys.stdout, directory, task)
    sys.stdout = progress
    observe_solves(experiment, progress)
    started = time.monotonic()
    with threadpool_limits(limits=THREADS):
        result = experiment.run_single_experiment(
            [(X, y, l1_regs, l1_max)], task["dataset"], task["loss"],
            task["weight_function"], task["weight_arg"])
    for method in ("AS", "Cold", "Warm"):
        if len(result[method]["times"]) != 40 or len(result[method]["objs"]) != 40:
            raise RuntimeError("incomplete solution path")
        if not all(np.isfinite(result[method][key]).all() for key in ("times", "objs")):
            raise RuntimeError("nonfinite path output")
    save_pickle(directory / "result.pkl", result)
    summary = dict(task, status="finished", process_seconds=time.monotonic() - started,
        path_points=40, data_X_sha256=meta["X_sha256"], data_y_sha256=meta["y_sha256"])
    for method in ("AS", "Cold", "Warm"):
        summary[method + "_seconds"] = sum(result[method]["times"])
        summary[method + "_mean_seconds"] = sum(result[method]["times"]) / 40
    write_json(directory / "result.json", summary)
    write_json(directory / "progress.json", dict(task=task["id"], phase="finished",
        lambda_index=40, lambda_count=40, finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))


def aggregate(out, planned):
    import numpy as np
    completed = []
    for task in planned:
        directory = out / "runs" / task["id"]
        if (directory / "result.json").exists():
            row = read_json(directory / "result.json")
            if row["status"] == "finished":
                completed.append(row)
    if completed:
        temp = out / "results.csv.tmp"
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(completed[0]))
            writer.writeheader()
            writer.writerows(completed)
        temp.replace(out / "results.csv")
    combinations = 0
    for dataset in DATASETS:
        for loss in LOSSES:
            for risk, _ in RISKS:
                group = [row for row in completed if (row["dataset"], row["loss"], row["weight_function"]) == (dataset, loss, risk)]
                if len(group) != len(SEEDS):
                    continue
                raw = []
                for row in group:
                    with (out / "runs" / row["id"] / "result.pkl").open("rb") as stream:
                        raw.append(pickle.load(stream))
                combined = {}
                for method in ("AS", "Cold", "Warm"):
                    mean = {}
                    for key in raw[0][method]:
                        values = [r[method][key] for r in raw]
                        mean[key] = (sum(values, []) if key == "diff_ratios" else
                                     np.mean(values, axis=0).tolist() if values[0] else [])
                    combined[method] = [mean]
                save_pickle(out / f"res_{dataset}_{loss}_{risk}.pkl", combined)
                combinations += 1
    return len(completed), combinations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--synthetic-reference", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.out or not args.synthetic_reference:
        parser.error("--out and --synthetic-reference are required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            config = read_json(out / "config.json")
            if config["source_manifest"] != sources():
                raise RuntimeError("cannot resume with changed source files")
        else:
            if (out / "config.json").exists():
                parser.error("existing experiment; use --resume or a fresh output")
            alignment = check_formal_alignment(args.synthetic_reference.resolve())
            config = dict(
                schema="as_scaled_n10_q085_esrm1_ext2_v1", created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                datasets=DATASETS, seeds=SEEDS, losses=LOSSES, risks=RISKS,
                source_manifest=sources(), synthetic_alignment=alignment,
                support_size_rule="min(d,max(20,floor(n/10)))", signal_energy=20.0,
                sparsity=0.7, preprocessing="row_l2_normalization_only_no_standard_scaler",
                path_points=40, path_start_scale=0.1, path_step_scale=0.002,
                path_last_scale=0.022, path_basis="legacy_spectral_upper",
                path_note="preserved AS path; distinct from Synthetic's one-lambda reference rule",
                tol=1e-5, objtol=1e-7, screening_tol=1e-6,
                inner_alm_max_iter=100, as_max_expansions=100, threads=THREADS,
                serial=True, strategies=["AS", "Cold", "Warm"],
                expected_seed_tasks=54, expected_complete_combinations=18,
                initialization_and_screening_unchanged=True,
                observed_native_stopping_not_strict_convergence_claim=True,
                prior_as_results_superseded_for_data_protocol_alignment=True,
                per_worker_timeout=None,
            )
            write_json(out / "config.json", config)
        planned = tasks(out)
        write_json(out / "predeclared_tasks.json", planned)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = str(THREADS)
        for task in planned:
            if sources() != config["source_manifest"]:
                raise RuntimeError("source changed during queue")
            completed, combinations = aggregate(out, planned)
            directory = out / "runs" / task["id"]
            result_path = directory / "result.json"
            if result_path.exists() and read_json(result_path)["status"] == "finished":
                continue
            prepare_data(out, task["dataset"], task["seed"])
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / "task.json", task)
            write_json(out / "controller_status.json", dict(status="running",
                completed_seed_tasks=completed, expected_seed_tasks=len(planned),
                completed_combinations=combinations, expected_combinations=18,
                current_task=task["id"], started_at=time.strftime("%Y-%m-%d %H:%M:%S")))
            with (directory / "solver.log").open("a") as log:
                process = subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                    "--worker", str(directory / "task.json")], cwd=ROOT, env=env,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write_json(directory / "process.json", dict(pid=process.pid, started_at=time.time()))
                code = process.wait()
            if code:
                write_json(out / "controller_status.json", dict(status="worker_error",
                    current_task=task["id"], returncode=code, completed_seed_tasks=completed,
                    completed_combinations=combinations))
                raise RuntimeError(f"AS worker failed: {task['id']}; inspect solver.log")
            print("AS_SCALED_DONE", task["id"], flush=True)
        completed, combinations = aggregate(out, planned)
        if completed != 54 or combinations != 18:
            raise RuntimeError("AS grid incomplete")
        finish = dict(status="finished", completed_seed_tasks=completed,
            completed_combinations=combinations, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_json(out / "completion.json", finish)
        write_json(out / "controller_status.json", finish)


if __name__ == "__main__":
    main()
