"""Frozen, isolated corrected-prox pilots on the declared location families.

The original solver/extension, data and old results are read-only. Both ALM
and ADMM use one checked backend. Probe, screen and verification stages share
the same frozen configuration but have separate immutable task identities.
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
import run_synthetic_location_pilot as location
import run_findstep_bracket_probe as bracket
import run_bce_policy_trace_pilot as trace_helpers
import safeguarded_pava_backend as backend


FAMILIES = {"mu05_sensitivity": .5, "mu1_primary": 1.}


def helper_hashes():
    return {str(Path(m.__file__).resolve()): backend.digest(m.__file__)
            for m in (location, bracket, trace_helpers, backend)}


def worker(task_path):
    task = pilot.read_json(task_path)
    config = pilot.read_json(Path(task["out"]) / "config.json")
    if config["driver_sha256"] != backend.digest(__file__) or config["helper_hashes"] != helper_hashes():
        raise RuntimeError("isolated driver/helper source changed")
    if config["backend_manifest_sha256"] != backend.digest(config["backend_manifest"]):
        raise RuntimeError("backend manifest changed")
    extension, manifest = backend.load_backend(config["backend_manifest"])
    import DPALM_solver
    original_class, original_pava, original_arguments = (
        DPALM_solver.ripALMSSN, DPALM_solver.run_PAVA, pilot.alm_arguments)
    captured = {}

    class IsolatedSolver(original_class):
        def __init__(self, *args, **kwargs):
            captured["solver"] = self
            self.prox_audit_calls, self.prox_audit_bad, self.prox_audit_max = 0, 0, 0.
            super().__init__(*args, **kwargs)

        def prox_f(self, x, rho=None, need_sort=False):
            result = super().prox_f(x, rho=rho, need_sort=need_sort)
            if task.get("audit_prox", False) and self.loss == "binary_cross_entropy":
                from run_bce_prox_audit_probe import isotonic_bce_defect
                if need_sort:
                    z, _, mean = result[:3]
                else:
                    indices = x.argsort()
                    mean, z = x[indices], result[indices]
                penalty = float(self.rho if rho is None else rho)
                check = isotonic_bce_defect(self.sigma_array_cpu.numpy(),
                    mean.detach().numpy(), z.detach().numpy(), 1./penalty)
                self.prox_audit_calls += 1
                defect = check["normalized_defect"]
                self.prox_audit_bad += int(defect is None or defect > 1e-7 or
                                         check.get("monotonicity_violation", 0.) > 1e-7)
                self.prox_audit_max = max(self.prox_audit_max, defect or 0.)
            return result

    if task["line_search_variant"] != "legacy":
        IsolatedSolver.findstep = bracket.bracket_method(original_class.findstep, task["line_search_variant"])[0]

    def arguments(*args, **kwargs):
        actual = trace_helpers.policy_arguments(original_arguments(*args, **kwargs), task["policy"])
        actual["trace"] = task.get("trace", False)
        return actual

    DPALM_solver.ripALMSSN = IsolatedSolver
    DPALM_solver.run_PAVA = extension.run_PAVA
    pilot.alm_arguments = arguments
    try:
        pilot.worker(task_path)
    finally:
        DPALM_solver.ripALMSSN = original_class
        DPALM_solver.run_PAVA = original_pava
        pilot.alm_arguments = original_arguments
    directory = Path(task_path).parent
    row = pilot.read_json(directory / "result.json")
    solver = captured["solver"]
    if task.get("trace", False) and task["method"] == "ALM":
        iterations = trace_helpers.json_safe(solver.alm_iteration_trace)
        pilot.write_json(directory / "iteration_trace.json", iterations)
        row.update(bad_subproblem_count=sum(t["bad_subproblem_flag"] != 0 for t in iterations),
                   trace_outer_records=len(iterations))
    row.update(backend_library_sha256=manifest["library_sha256"],
               backend_manifest_sha256=config["backend_manifest_sha256"],
               prox_audit_calls=solver.prox_audit_calls, prox_audit_bad_calls=solver.prox_audit_bad,
               prox_audit_max_defect=solver.prox_audit_max,
               timing_scope="isolated_corrected_backend_pilot_not_formal_timing")
    pilot.write_json(directory / "result.json", row)


def cached_data(out, config, family, case, seed):
    existing = Path(config["source_directory"]) / family / "data" / f"case{case}_seed{seed}"
    if (existing / "metadata.json").exists():
        return existing
    # Fresh confirmation data are written here, never into the old pilot.
    return location.prepare_location_data(out / "cache" / family, case, seed,
                                          dict(config, mu=FAMILIES[family]))


def make_task(out, config, stage, family, case, seed, loss, weight, arg, eta,
              method="ALM", line_search="midpoint_recompute", trace=False, audit=False, policy="native"):
    data = cached_data(out, config, family, case, seed)
    return dict(id=f"{stage}_{family}_case{case}_seed{seed}_{weight}_{loss}_{method}_eta{eta:g}_{line_search}_{policy}",
                out=str(out), data_dir=str(data), stage=stage, family=family,
                case=case, seed=seed, loss=loss, weight_function=weight, weight_arg=arg,
                eta=eta, method=method, line_search_variant=line_search, policy=policy,
                trace=trace, audit_prox=audit,
                process_timeout=(1800. if method == "ADMM" else 900.) if stage == "large_confirmation" else
                                (900. if method == "ADMM" else 240.))


def run_task(task, config):
    if config["source_hashes"] != pilot.source_hashes() or config["helper_hashes"] != helper_hashes():
        raise RuntimeError("sources changed during corrected-backend pilot")
    directory = Path(task["out"]) / "runs" / task["id"]
    result_path = directory / "result.json"
    if (directory / "task.json").exists() and pilot.read_json(directory / "task.json") != task:
        raise RuntimeError("refusing to overwrite a different task")
    if result_path.exists():
        return pilot.read_json(result_path)
    directory.mkdir(parents=True, exist_ok=True)
    pilot.write_json(directory / "task.json", task)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = str(config["threads"])
    print("SAFE_RUN", task["id"], "process_limit", task["process_timeout"], flush=True)
    started = time.monotonic()
    with (directory / "solver.log").open("a") as stream:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(directory / "task.json")],
                                   env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=task["process_timeout"])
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
                         process_seconds=time.monotonic()-started))
    elif code:
        pilot.write_json(directory / "worker_error.json", dict(returncode=code,
                         note="solver result retained; postprocessing failed"))
    row = pilot.read_json(result_path)
    print("SAFE_DONE", task["id"], row["stop_reason"], "kkt", row.get("final_kkt"),
          "seconds", row.get("elapsed_seconds"), "risk", row.get("validation_risk"), flush=True)
    pilot.aggregate(Path(task["out"]))
    return row


def probe(out, config):
    inputs = (("mu1_primary", "superquantile", .85, .3),
              ("mu1_primary", "superquantile", .85, .03),
              ("mu05_sensitivity", "superquantile", .85, .3),
              ("mu1_primary", "esrm", .1, .1))
    for family, weight, arg, eta in inputs:
        for line in ("legacy", "midpoint_recompute"):
            run_task(make_task(out, config, "probe", family, 1, 111,
                              "binary_cross_entropy", weight, arg, eta,
                              line_search=line, trace=True, audit=True), config)
    for loss in ("hinge", "smoothed_hinge"):
        run_task(make_task(out, config, "probe", "mu1_primary", 1, 111, loss,
                          "superquantile", .85, .03, trace=True), config)
    for eta in (.3, .03):
        run_task(make_task(out, config, "probe", "mu1_primary", 1, 111,
                          "binary_cross_entropy", "superquantile", .85, eta, "ADMM", audit=True), config)


def screen(out, config):
    for family in FAMILIES:
        for weight, arg in pilot.WEIGHTS:
            for loss in pilot.LOSSES:
                for eta in config["etas"]:
                    run_task(make_task(out, config, "screen", family, 1, 111, loss, weight, arg, eta), config)
        rows = [r for r in pilot.aggregate(out) if r.get("family") == family]
        recommendations = pilot.choose_candidates(rows, config)
        pilot.write_json(out / f"recommendations_{family}.json", recommendations)
        for item in recommendations:
            if item["eta"] is not None:
                run_task(make_task(out, config, "confirmation", family, 1, config["confirmation_seed"],
                         item["loss"], item["weight_function"], item["weight_arg"], item["eta"]), config)


def verify_large(out, config):
    family = "mu1_primary"
    path = out / f"recommendations_{family}.json"
    if not path.exists():
        raise RuntimeError("corrected-backend screening must finish first")
    items = pilot.read_json(path)
    missing = [dict(loss=r["loss"], weight=r["weight_function"], status=r["status"])
               for r in items if r["eta"] is None]
    pilot.write_json(out / "verification_coverage.json", dict(unselected_combinations=missing,
                     expected_combinations=9, selected_combinations=9-len(missing)))
    # Large known-risk settings first; all selected settings still remain.
    items.sort(key=lambda r: (r["loss"] != "binary_cross_entropy", r["weight_function"] != "superquantile"))
    for case in (9, 4):
        for item in items:
            if item["eta"] is None:
                continue
            for method in ("ALM", "ADMM"):
                run_task(make_task(out, config, "large_confirmation", family, case, config["confirmation_seed"],
                         item["loss"], item["weight_function"], item["weight_arg"], item["eta"], method), config)
    for item in items:
        if item["eta"] is not None:
            run_task(make_task(out, config, "small_paired", family, 1, config["confirmation_seed"],
                     item["loss"], item["weight_function"], item["weight_arg"], item["eta"], "ADMM"), config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--backend-check", type=Path)
    parser.add_argument("--mode", choices=("probe", "screen", "verify"), default="probe")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not all((args.source, args.out, args.manifest, args.backend_check)):
        parser.error("--source, --out, --manifest and --backend-check required")
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source in out.parents or out in source.parents:
        parser.error("output must be separate from prior pilot")
    check = pilot.read_json(args.backend_check)
    manifest_sha = backend.digest(args.manifest)
    if not check["all_passed"] or check["manifest_sha256"] != manifest_sha:
        raise RuntimeError("backend has not passed the required reference checks")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = pilot.read_json(source / "mu1_primary" / "config.json")
    config = dict(base, source_directory=str(source), driver_sha256=backend.digest(__file__),
                  helper_hashes=helper_hashes(), backend_manifest=str(args.manifest.resolve()),
                  backend_manifest_sha256=manifest_sha, backend_check_sha256=backend.digest(args.backend_check),
                  backend_check=str(args.backend_check.resolve()), confirmation_seed=333,
                  confirmation_note="fresh seed333 after prior seed222 diagnostics; never formal seeds",
                  solver_policy="same tuned native policy, corrected shared BCE prox and bracketed line search",
                  families=FAMILIES, timing_is_formal=False)
    if config["source_hashes"] != pilot.source_hashes():
        raise RuntimeError("legacy solver source changed")
    if (out / "config.json").exists():
        if pilot.read_json(out / "config.json") != config:
            raise RuntimeError("frozen configuration mismatch")
    else:
        pilot.write_json(out / "config.json", config)
    pilot.configure_numeric(config["threads"])
    print("SAFE_STAGE_START", args.mode, time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    {"probe": probe, "screen": screen, "verify": verify_large}[args.mode](out, config)
    pilot.write_json(out / f"completion_{args.mode}.json", dict(finished=True, mode=args.mode,
                     time=time.strftime("%Y-%m-%d %H:%M:%S"), rows=len(pilot.aggregate(out))))
    print("SAFE_STAGE_DONE", args.mode, flush=True)


if __name__ == "__main__":
    main()
