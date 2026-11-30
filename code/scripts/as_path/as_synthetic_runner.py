"""Run AS/Cold/Warm with the formal synthetic training-data law.

Reuse Test3_AS_Warm.run_single_experiment without changing its screening,
regularization path, ALM settings, or initialization. Each worker runs one
dataset/loss/risk/seed and saves its complete result before aggregation.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

from experiment_protocol import (
    AS_ALM_MAX_ITER,
    AS_MAX_EXPANSIONS,
    AS_PATH_POINTS,
    AS_SCREENING_TOL,
    AS_SYNTHETIC_DATASETS,
    AS_SYNTHETIC_PATH_STEP,
    AS_SYNTHETIC_PATH_START,
    AS_SYNTHETIC_SEEDS,
    OBJ_TOL,
    SYNTHETIC_EXACT_ZERO_RATE,
    SYNTHETIC_SIGNAL_ENERGY,
    SYNTHETIC_SEEDS,
    SYNTHETIC_SUPPORT_RULE,
    SYNTHETIC_CASES,
    SYNTHETIC_EXPECTED_FITS,
    THREADS,
    TOL,
    LOSSES,
    RISKS,
    USE_FIXED_PENALTY_SCHEDULE,
    lambda_scale,
)


ROOT = Path(__file__).resolve().parents[2]
DATASETS = AS_SYNTHETIC_DATASETS
SEEDS = AS_SYNTHETIC_SEEDS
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


def generate_training(n, d, seed):
    import syn_data as design
    X, _, y, _, metadata = design.generate(n, 0, d, seed)
    metadata.update(
        stage="as_synthetic", evaluation_split="training_only_solution_path",
        n_validation=0, n_test=0, test_generated=False,
        training_law_identical_to_formal_synthetic=True,
        standard_scaler_applied=False, row_normalization=True,
    )
    return X, y, metadata


def check_formal_alignment(reference=None):
    """Optionally audit a Test1 reference without making it an AS prerequisite.

    The synthetic AS suite generates its own training data from ``syn_data``.
    A Test1 directory is therefore useful only as an explicit protocol audit,
    not as an input to the AS paths.
    """
    alignment = dict(
        source="independent_as_synthetic_generator",
        generator="syn_data.generate",
        datasets={name: list(shape) for name, shape in DATASETS.items()},
        seeds=list(SEEDS),
        data_split="training_only_solution_path",
        reference_checked=False,
        test1_reference_required=False,
    )
    if reference is None:
        return alignment
    reference = Path(reference)
    config_path = reference / "config.json"
    completion_path = reference / "completion.json"
    results_path = reference / "results.csv"
    if not config_path.is_file() or not completion_path.is_file() or not results_path.is_file():
        raise FileNotFoundError(
            "Synthetic reference must contain config.json, completion.json, and results.csv")
    config = read_json(config_path)
    completion = read_json(completion_path)
    from Test1_SynData import FORMAL_PROTOCOL
    required = {
        "expected_fits": SYNTHETIC_EXPECTED_FITS,
        "seeds": list(SYNTHETIC_SEEDS),
        "objective_scale": "normalized_mean",
        "lambda_basis": "a_loss_max_abs_XTy_over_n",
        "formal_protocol": FORMAL_PROTOCOL,
    }
    for key, value in required.items():
        if config.get(key) != value:
            raise RuntimeError(f"Synthetic reference protocol mismatch for {key}: "
                               f"expected {value!r}, found {config.get(key)!r}")
    if completion.get("finished") is not True or completion.get("completed") != SYNTHETIC_EXPECTED_FITS:
        raise RuntimeError("Synthetic reference is not a complete 810-fit Test1 run")
    with results_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != SYNTHETIC_EXPECTED_FITS:
        raise RuntimeError(f"Synthetic reference has {len(rows)} rows; expected {SYNTHETIC_EXPECTED_FITS}")
    expected = {(case, seed, loss, risk, method)
                for case in SYNTHETIC_CASES for seed in SYNTHETIC_SEEDS
                for loss in LOSSES for risk, _ in RISKS for method in ("ALM", "ADMM")}
    found = {(int(row["case"]), int(row["seed"]), row["loss"],
              row["weight_function"], row["method"]) for row in rows}
    if found != expected:
        raise RuntimeError("Synthetic reference rows do not match the declared Test1 grid")
    alignment.update(reference=str(reference), reference_checked=True,
                     checked_fits=len(rows), checked_cases=list(SYNTHETIC_CASES),
                     checked_seeds=list(SYNTHETIC_SEEDS), checked_geometry=[250, 5000])
    return alignment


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


def tasks(out, seeds=SEEDS):
    return [dict(
        id=f"{dataset}_{loss}_{risk}_seed{seed}", dataset=dataset,
        n=DATASETS[dataset][0], d=DATASETS[dataset][1], loss=loss,
        weight_function=risk, weight_arg=arg, seed=seed, out=str(out),
        data_dir=str(out / "data" / f"{dataset}_seed{seed}"),
    ) for dataset in DATASETS for loss in LOSSES for risk, arg in RISKS for seed in seeds]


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
        matched = re.search(r"\[Path\] Lambda index (\d+)/%d" % AS_PATH_POINTS, line)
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
            lambda_count=AS_PATH_POINTS, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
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
        capped = self.ALM_iter >= kwargs.get("max_iter", AS_ALM_MAX_ITER) - 1
        row = dict(
            solve=counter[0], strategy=progress.phase,
            lambda_index=progress.path_index if progress.phase == "AS" else progress.path_index + 1,
            l1_reg=float(self.reg), n=self.num_row, active_d=self.num_feature,
            outer_iterations=self.ALM_iter + 1, ssn_iterations=sum(self.ssn_num_history),
            final_kkt=kkt if finite else None,
            strict_kkt=finite and kkt <= kwargs.get("tol", TOL),
            stop_reason="nonfinite" if not finite else "iteration_cap" if capped else
                        "kkt_converged" if kkt <= kwargs.get("tol", TOL) else "native_objtol_stop",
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
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(task["seed"])
    np.random.seed(task["seed"])
    data = Path(task["data_dir"])
    X, y = (np.load(data / (name + ".npy"), allow_pickle=False) for name in ("X", "y"))
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    l1_max = float(lambda_scale(X, y, task["loss"]))
    l1_regs = [(AS_SYNTHETIC_PATH_START - AS_SYNTHETIC_PATH_STEP * index) * l1_max
               for index in range(AS_PATH_POINTS)]
    write_json(directory / "target.json", dict(task, l1_max=l1_max, l1_regs=l1_regs,
        path_basis="correlation_scale", path_changed=False,
        lambda_basis="a_loss_max_abs_XTy_over_n", objective_scale="normalized_mean"))
    progress = ProgressStream(sys.stdout, directory, task)
    sys.stdout = progress
    observe_solves(experiment, progress)
    started = time.monotonic()
    with threadpool_limits(limits=THREADS):
        result = experiment.run_single_experiment(
            [(X, y, l1_regs, l1_max)], task["dataset"], task["loss"],
            task["weight_function"], task["weight_arg"])
    for method in ("AS", "Cold", "Warm"):
        if len(result[method]["times"]) != AS_PATH_POINTS or len(result[method]["objs"]) != AS_PATH_POINTS:
            raise RuntimeError("incomplete solution path")
        if not all(np.isfinite(result[method][key]).all() for key in ("times", "objs")):
            raise RuntimeError("nonfinite path output")
    save_pickle(directory / "result.pkl", result)
    summary = dict(task, status="finished", process_seconds=time.monotonic() - started,
        path_points=AS_PATH_POINTS, lambda_basis="a_loss_max_abs_XTy_over_n",
        objective_scale="normalized_mean")
    for method in ("AS", "Cold", "Warm"):
        summary[method + "_seconds"] = sum(result[method]["times"])
        summary[method + "_mean_seconds"] = sum(result[method]["times"]) / AS_PATH_POINTS
    write_json(directory / "result.json", summary)
    write_json(directory / "progress.json", dict(task=task["id"], phase="finished",
        lambda_index=AS_PATH_POINTS, lambda_count=AS_PATH_POINTS,
        finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))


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
                expected = sum((t["dataset"], t["loss"], t["weight_function"]) == (dataset, loss, risk)
                               for t in planned)
                if not expected or len(group) != expected:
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
    if not args.out:
        parser.error("--out is required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            config = read_json(out / "config.json")
        else:
            if (out / "config.json").exists():
                parser.error("existing experiment; use --resume or a fresh output")
            reference = (args.synthetic_reference.resolve()
                         if args.synthetic_reference else None)
            alignment = check_formal_alignment(reference)
            config = dict(
                schema="as_synthetic_protocol_v1", created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                datasets=DATASETS, seeds=SEEDS, losses=LOSSES, risks=RISKS,
                synthetic_reference=str(reference) if reference else None,
                synthetic_alignment=alignment,
                support_size_rule=SYNTHETIC_SUPPORT_RULE,
                signal_energy=SYNTHETIC_SIGNAL_ENERGY,
                sparsity=SYNTHETIC_EXACT_ZERO_RATE,
                preprocessing="row_l2_normalization_only_no_standard_scaler",
                path_points=AS_PATH_POINTS, path_start_scale=AS_SYNTHETIC_PATH_START,
                path_step_scale=AS_SYNTHETIC_PATH_STEP,
                path_last_scale=AS_SYNTHETIC_PATH_START - AS_SYNTHETIC_PATH_STEP * (AS_PATH_POINTS - 1),
                path_basis="correlation_scale",
                path_note="solution path uses the same manuscript lambda basis as Test1",
                tol=TOL, objtol=OBJ_TOL, screening_tol=AS_SCREENING_TOL,
                inner_alm_max_iter=AS_ALM_MAX_ITER, as_max_expansions=AS_MAX_EXPANSIONS,
                threads=THREADS,
                serial=True, strategies=["AS", "Cold", "Warm"],
                expected_seed_tasks=len(DATASETS) * len(LOSSES) * len(RISKS) * len(SEEDS),
                expected_complete_combinations=len(DATASETS) * len(LOSSES) * len(RISKS),
                initialization_and_screening_unchanged=True,
                observed_native_stopping_not_strict_convergence_claim=True,
                prior_as_results_superseded_for_data_protocol_alignment=True,
                per_worker_timeout=None, lambda_basis="a_loss_max_abs_XTy_over_n",
                objective_scale="normalized_mean",
                fixed_penalty_schedule=USE_FIXED_PENALTY_SCHEDULE,
            )
            write_json(out / "config.json", config)
        planned = tasks(out)
        write_json(out / "predeclared_tasks.json", planned)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = str(THREADS)
        for task in planned:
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
                completed_combinations=combinations,
                expected_combinations=len(DATASETS) * len(LOSSES) * len(RISKS),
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
        expected_combinations = len(DATASETS) * len(LOSSES) * len(RISKS)
        if completed != len(planned) or combinations != expected_combinations:
            raise RuntimeError("AS grid incomplete")
        finish = dict(status="finished", completed_seed_tasks=completed,
            completed_combinations=combinations, expected_seed_tasks=len(planned),
            expected_combinations=expected_combinations,
            finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_json(out / "completion.json", finish)
        write_json(out / "controller_status.json", finish)


if __name__ == "__main__":
    main()
