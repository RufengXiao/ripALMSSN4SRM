"""Cold-start BCE hyperparameter probes on fixed cached data/objectives.

No solver source is changed. Each isolated worker explicitly records the
actual ALM kwargs and full existing solver trace. Native objective/KKT stopping
and both algorithms' tolerances are untouched. This is not formal timing.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import run_synthetic_design_pilot as pilot


POLICIES = ("native", "adaptive_fast", "adaptive_moderate", "adaptive_conservative")


def policy_arguments(original, policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    kwargs = dict(original, trace=True)
    if policy != "native":
        kwargs.update(adaptive_beta_rho=True, beta0=.5 * kwargs["rho0"],
                      adaptive_ratio_base=.5, adaptive_ratio_min=.1, adaptive_ratio_max=3.,
                      adaptive_ratio_up=1.25, adaptive_ratio_down=1.1)
        kwargs["rho_scale"], kwargs["scale_count"] = {
            "adaptive_fast": (3., 2), "adaptive_moderate": (2., 2),
            "adaptive_conservative": (1.5, 3)}[policy]
    return kwargs


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return json_safe(value.item())
    return value


def worker(task_path):
    task = pilot.read_json(task_path)
    config = pilot.read_json(Path(task["out"]) / "config.json")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != config["trace_driver_sha256"]:
        raise RuntimeError("trace driver changed")
    import DPALM_solver
    original_class, original_arguments = DPALM_solver.ripALMSSN, pilot.alm_arguments
    captured = {}

    class CapturingSolver(original_class):
        def ripALM(self, **kwargs):
            captured["solver"] = self
            return super().ripALM(**kwargs)

    def configured_arguments(*args, **kwargs):
        return policy_arguments(original_arguments(*args, **kwargs), task["policy"])

    # These bindings exist only in this new worker process. Returning the
    # actual kwargs through the original helper makes its saved settings exact.
    DPALM_solver.ripALMSSN = CapturingSolver
    pilot.alm_arguments = configured_arguments
    try:
        pilot.worker(task_path)
    finally:
        DPALM_solver.ripALMSSN = original_class
        pilot.alm_arguments = original_arguments
    directory = Path(task_path).parent
    row = pilot.read_json(directory / "result.json")
    if "solver" in captured:
        solver = captured["solver"]
        trace = json_safe(solver.alm_iteration_trace)
        pilot.write_json(directory / "iteration_trace.json", trace)
        row.update(trace_outer_records=len(trace),
                   bad_subproblem_count=sum(r["bad_subproblem_flag"] != 0 for r in trace),
                   hard_subproblem_count=sum(r["hard_subproblem"] for r in trace))
    row.update(trace_driver_sha256=config["trace_driver_sha256"],
               timing_scope="instrumented_pilot_not_formal_timing")
    pilot.write_json(directory / "result.json", row)


def run_task(task, config):
    directory = Path(task["out"]) / "runs" / task["id"]
    result_path = directory / "result.json"
    if result_path.exists():
        return pilot.read_json(result_path)
    directory.mkdir(parents=True, exist_ok=True)
    pilot.write_json(directory / "task.json", task)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = str(config["threads"])
    started = time.monotonic()
    with (directory / "solver.log").open("a") as stream:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(directory / "task.json")],
                                   env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=config["screen_timeout"])
            status = "error" if code else "missing_result"
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code, status = process.returncode, "timeout"
    if not result_path.exists():
        pilot.write_json(result_path, dict(task, status=status, stop_reason=status,
                         strict_converged=False, final_kkt=None, returncode=code,
                         process_seconds=time.monotonic() - started))
    elif code:
        pilot.write_json(directory / "worker_error.json", dict(returncode=code,
                         note="solver result preserved; post-solve instrumentation may have failed"))
    row = pilot.read_json(result_path)
    print("TRACE_DONE", task["id"], row["stop_reason"], "kkt", row.get("final_kkt"),
          "seconds", row.get("elapsed_seconds"), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.source or not args.out:
        parser.error("--source and --out required")
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error("output must be separate from source")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = pilot.read_json(source / "mu1_primary" / "config.json")
    config = dict(base, trace_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_directory=str(source), policies=list(POLICIES),
                  screen_timeout=240., paired_timeout=240., timing_is_formal=False)
    if config["source_hashes"] != pilot.source_hashes():
        raise RuntimeError("source policy changed")
    if (out / "config.json").exists():
        if pilot.read_json(out / "config.json") != config:
            raise RuntimeError("refusing mixed trace configurations")
    else:
        pilot.write_json(out / "config.json", config)
    # Identical objectives across policies. Mu=.5 and ESRM are regressions,
    # not additional settings to choose by whichever favors a method.
    probes = (("mu1_primary", "superquantile", .85, .3),
              ("mu1_primary", "superquantile", .85, .03),
              ("mu05_sensitivity", "superquantile", .85, .3),
              ("mu1_primary", "esrm", .1, .1))
    for family, weight, arg, eta in probes:
        data = source / family / "data" / "case1_seed111"
        if not (data / "metadata.json").exists():
            raise RuntimeError("required cached dataset missing")
        for policy in POLICIES:
            task = dict(id=f"{family}_{weight}_eta{eta:g}_{policy}", out=str(out),
                        data_dir=str(data), stage="trace", case=1, seed=111,
                        loss="binary_cross_entropy", weight_function=weight, weight_arg=arg,
                        eta=eta, method="ALM", policy=policy, family=family)
            print("TRACE_RUN", task["id"], flush=True)
            run_task(task, config)
            pilot.aggregate(out)
    pilot.write_json(out / "completion.json", dict(finished=True,
                     time=time.strftime("%Y-%m-%d %H:%M:%S"), rows=len(pilot.aggregate(out))))


if __name__ == "__main__":
    main()
