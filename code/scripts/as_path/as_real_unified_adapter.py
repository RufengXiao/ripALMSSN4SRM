"""Unified AS numerical preparation for the missing real-data paths.

Same adapter as completed Syn1/Syn2, with the original real lambda path.
The AS screening, expansion and initialization remain unchanged.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import inspect
import json
import pickle
import time
from unittest.mock import patch

import solver_profile as profile
from scripts.as_path import as_synthetic_runner as aligned
from scripts.common import experiment_runtime as runtime
from experiment_protocol import (
    AS_ALM_MAX_ITER,
    AS_PATH_POINTS,
    LAMBDA_BASIS,
    OBJECTIVE_SCALE,
    SCALE_SETTINGS,
    as_real_factors,
)

ARMS = {"shared350": dict(shared=True, cap=AS_ALM_MAX_ITER)}
POINTS = AS_PATH_POINTS
METHODS = ("AS", "Cold", "Warm")


def original_path_factors(loss):
    """Original Test3 real path: .2/.004 for smooth losses, .1/.002 hinge."""
    return list(as_real_factors(loss))


def actual_arguments(supplied, loss, full_d, risk, arm):
    """Only apply the existing profile and the declared cap; keep warm vectors."""
    settings = ARMS[arm]
    actual = profile.apply_existing_profile(supplied, loss) if settings["shared"] else dict(supplied)
    actual["max_iter"] = settings["cap"]
    if settings["shared"]:
        from DPALM_solver import resolve_bce_newton_activation
        # Use the original problem geometry in restricted solves as well.
        # SQ stays undamped, exactly as in the completed first two stages.
        actual["bce_newton_activation"] = resolve_bce_newton_activation(loss, full_d, None, risk)
    for name in ("x0",):
        if name in supplied and actual.get(name) is not supplied[name]:
            raise RuntimeError("warm initialization identity changed")
    return actual


def run_path(X, y, task, target, extension, directory):
    import numpy as np
    import torch
    import DPALM_solver
    import AS_DPALM_solver as sieving
    import as_path_core as comparison

    arm = task["arm"]
    cap, shared = ARMS[arm]["cap"], ARMS[arm]["shared"]
    count = task["prefix_points"]
    regs = target["l1_regs"][:count]
    upper = target["l1_max"]
    factors = original_path_factors(task["loss"])
    if regs != [f * upper for f in factors[:count]]:
        raise RuntimeError("path differs from the original real-data protocol")
    signature = inspect.signature(DPALM_solver.ripALMSSN.ripALM)
    original = DPALM_solver.ripALMSSN
    records, paths, captured = [], {m: [] for m in ("Cold", "Warm")}, {}
    with ExitStack() as stack:
        if shared:
            stack.enter_context(patch.object(DPALM_solver, "run_PAVA", extension.run_PAVA))
        class Prepared(original):
            pass

        def factory(caller):
            class Observed(Prepared):
                def ripALM(self, *args, **kwargs):
                    supplied = {k: v for k, v in signature.bind(self, *args, **kwargs).arguments.items()
                                if k != "self"}
                    actual = actual_arguments(supplied, self.loss, X.shape[1], self.weight_function, arm)
                    index = min(range(count), key=lambda i: abs(regs[i] - self.normalized_lambda))
                    if not np.isclose(regs[index], self.normalized_lambda, rtol=1e-12, atol=1e-14):
                        raise RuntimeError("ALM received a lambda outside the original prefix")
                    strategy = caller if caller == "AS" else "Warm" if self.w0 is not None else "Cold"
                    actual["trace"] = index == count - 1
                    runtime.write_json(directory / "progress.json", dict(
                        status="running", strategy=strategy, lambda_index=index + 1,
                        prefix_points=count, next_solve=len(records) + 1,
                        updated_at=time.strftime("%Y-%m-%d %H:%M:%S")))
                    started = time.perf_counter()
                    result = super().ripALM(**actual)
                    elapsed = time.perf_counter() - started
                    residuals = dict(zip(runtime.RESIDUALS, self.final_residuals()))
                    kkt = max(residuals.values())
                    iterations = self.ALM_iter + 1
                    strict = np.isfinite(kkt) and kkt <= actual["tol"]
                    stop = ("nonfinite" if not np.isfinite(kkt) else "kkt_converged" if strict else
                            "iteration_cap" if self.stop_reason == "iteration_cap" else "objtol_converged")
                    row = dict(strategy=strategy, lambda_index=index + 1,
                        active_d=self.num_feature, full_d=X.shape[1], l1_reg=self.normalized_lambda,
                        outer_iterations=iterations, ssn_iterations=sum(self.ssn_num_history),
                        line_search_count=sum(self.line_search_history), final_kkt=kkt,
                        strict_kkt=bool(strict), stop_reason=stop,
                        residual_scope="restricted_subproblem" if strategy == "AS" else "full_problem",
                        residuals_independently_recomputed_at_return=True,
                        elapsed_seconds=elapsed, pava_seconds=self.PAVA_total_time,
                        equation_seconds=self.equation_total_time, findstep_seconds=self.findstep_total_time,
                        solve_inv_seconds=self.solve_inv_time,
                        actual_settings={k: v for k, v in actual.items()
                                         if v is None or type(v) in (int, float, bool, str)},
                        initial_state_present={k: getattr(self, k) is not None for k in ("w0", "u0", "z0")},
                        warm_x0_present=supplied.get("x0") is not None)
                    row.update(runtime.solver_measurements(self, iterations, actual["tol"]))
                    row["strict_kkt"] = row["strict_converged"]
                    runtime.save_solver_history(directory / "solves" / f"call{len(records) + 1:04d}", self)
                    records.append(row)
                    with (directory / "solver_calls.jsonl").open("a") as stream:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    if index == count - 1:
                        runtime.write_json(directory / f"target_trace_call{len(records):04d}.json",
                                           self.alm_iteration_trace)
                    if strategy != "AS":
                        paths[strategy].append((self.w.detach().numpy().copy(),
                                                (self.u / self.objective_multiplier).detach().numpy().copy()))
                    return result
            return Observed

        class CapturingAS(sieving.AS_NALM_Solver):
            def solve_path(self, *args, **kwargs):
                result = super().solve_path(*args, **kwargs)
                captured["W"] = result[0].detach().numpy().copy()
                captured["U"] = result[1].detach().numpy().copy()
                return result

        stack.enter_context(patch.object(sieving, "ripALMSSN", factory("AS")))
        stack.enter_context(patch.object(comparison, "ripALMSSN", factory("Full")))
        stack.enter_context(patch.object(comparison, "AS_NALM_Solver", CapturingAS))
        started = time.perf_counter()
        result = comparison.run_single_experiment([(X, y, regs, upper)], task["dataset"],
                                                  task["loss"], task["weight_function"], task["weight_arg"])
        path_wall = time.perf_counter() - started
    if len(paths["Cold"]) != count or len(paths["Warm"]) != count - 1:
        raise RuntimeError("Cold/Warm path lengths or first-state reuse changed")
    paths["Warm"] = paths["Cold"][:1] + paths["Warm"]
    models = {"AS_W": captured["W"], "AS_U": captured["U"]}
    for strategy in ("Cold", "Warm"):
        for j, field in enumerate(("W", "U")):
            models[strategy + "_" + field] = np.column_stack([state[j] for state in paths[strategy]])
    np.savez_compressed(directory / "model_paths.npz", **models)
    aligned.save_pickle(directory / "result.pkl", result)
    points = []
    for index, lam in enumerate(regs):
        row = dict(lambda_index=index + 1, l1_reg=lam, lambda_scale=upper,
                   factor=factors[index],
                   lambda_basis="a_loss_max_abs_XTy_over_n", objective_scale="normalized_mean")
        for strategy in ("AS", "Cold", "Warm"):
            matching = [r for r in records if r["strategy"] == strategy and r["lambda_index"] == index + 1]
            if strategy == "Warm" and index == 0:
                matching = [r for r in records if r["strategy"] == "Cold" and r["lambda_index"] == 1]
            last = matching[-1]
            for key in ("objective", "seconds", "final_kkt", "stop_reason",
                        "outer_iterations", "ssn_iterations", "line_search_count", "solver_calls", "nnz"):
                row[strategy + "_" + key] = dict(
                    objective=result[strategy]["objs"][index], seconds=result[strategy]["times"][index],
                    final_kkt=last["final_kkt"], stop_reason=last["stop_reason"],
                    outer_iterations=sum(r["outer_iterations"] for r in matching),
                    ssn_iterations=sum(r["ssn_iterations"] for r in matching),
                    line_search_count=sum(r["line_search_count"] for r in matching),
                    solver_calls=len(matching),
                    nnz=int(np.count_nonzero(models[strategy + "_W"][:, index])))[key]
        for strategy in ("AS", "Warm"):
            row[strategy + "_vs_Cold_signed_gap"] = (row[strategy + "_objective"] - row["Cold_objective"]) / (
                1 + abs(row["Cold_objective"]))
        row["AS_restricted_final_kkt"] = row["AS_final_kkt"]
        row["AS_final_kkt"] = result["AS"]["full_kkt"][index]
        row["AS_screening_residual"] = result["AS"]["screening_residuals"][index]
        row["AS_screening_converged"] = bool(result["AS"]["screening_converged"][index])
        points.append(row)
    return dict(task, status="finished", points=points, target_point=points[-1],
        method_prefix_seconds={m: sum(result[m]["times"]) for m in ("AS", "Cold", "Warm")},
        path_wall_seconds=path_wall, stop_counts={m: dict(Counter(r["stop_reason"] for r in records
            if r["strategy"] == m)) for m in ("AS", "Cold", "Warm")},
        numerical_preparation=dict(backend="safeguarded_pava" if shared else "native",
                                   line_search="midpoint", common_profile=shared),
        AS_rules_and_initialization_unchanged=True,
        no_ADMM_or_reference_warm_start=True)


def summarize(task, details, directory, target, process_seconds):
    """Verify every applied setting before accepting a complete seed result."""
    import numpy as np
    count = len(details["points"])
    with (directory / "result.pkl").open("rb") as stream:
        raw = pickle.load(stream)
    records = [json.loads(line) for line in (directory / "solver_calls.jsonl").read_text().splitlines()]
    if not records:
        raise RuntimeError("no recorded ALM solves")
    summary = dict(task, status="finished", path_points=count, process_seconds=process_seconds,
                   **SCALE_SETTINGS,
                   lambda_basis=LAMBDA_BASIS, objective_scale=OBJECTIVE_SCALE,
                   path_wall_seconds=details["path_wall_seconds"],
                   full_40_point_path=count == POINTS)
    for method in METHODS:
        if any(len(raw[method][key]) != count for key in ("times", "objs")):
            raise RuntimeError("incomplete recorded strategy path")
        if any(not np.isfinite(raw[method][key]).all() for key in ("times", "objs")):
            raise RuntimeError("nonfinite strategy result")
        summary[method + "_seconds"] = float(sum(raw[method]["times"]))
        summary[method + "_mean_seconds"] = summary[method + "_seconds"] / count
        for stop in ("kkt_converged", "objtol_converged", "iteration_cap"):
            summary[method + "_points_" + stop] = sum(
                p[method + "_stop_reason"] == stop for p in details["points"])
        summary[method + "_max_kkt"] = max(p[method + "_final_kkt"] for p in details["points"])
    for method in ("AS", "Warm"):
        summary[method + "_max_abs_vs_Cold_gap"] = max(
            abs(p[method + "_vs_Cold_signed_gap"]) for p in details["points"])
    return summary
