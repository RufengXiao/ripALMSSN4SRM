"""Validate formal experiment outputs before any table or figure is built.

Examples (run from the package's ``code`` directory)::

    python3 -m reporting.validate_outputs --kind synthetic --input results/synthetic
    python3 -m reporting.validate_outputs --kind real --input results/real
    python3 -m reporting.validate_outputs --kind as-synthetic --input results/as_synthetic
    python3 -m reporting.validate_outputs --kind as-real --input results/as_real
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiment_protocol as protocol
from Test1_SynData import FORMAL_PROTOCOL as SYNTHETIC_FORMAL_PROTOCOL
from reporting.common import close, integer, number, read_csv, read_json


REAL_DATASETS = {
    "dexter": (300, 20000),
    "Liver_GSE50579": (76, 36547),
    "Breast_GSE45827": (151, 54675),
}
AS_REAL_DATASETS = {
    "Liver_GSE50579": (76, 36547),
    "Breast_GSE45827": (151, 54675),
}
AS_SYNTHETIC_DATASETS = {name: shape for name, shape in protocol.AS_SYNTHETIC_DATASETS.items()}


def _numeric(row, key, errors, *, allow_blank=False):
    try:
        return number(row.get(key), allow_blank=allow_blank)
    except (TypeError, ValueError) as exc:
        errors.append(f"{row.get('id', '<row>')}: {key}: {exc}")
        return None


def _check_common_scale(row, errors):
    expected_scales = dict(protocol.SCALE_SETTINGS)
    expected_scales.update(objective_scale=protocol.OBJECTIVE_SCALE,
                           lambda_basis=protocol.LAMBDA_BASIS)
    for key, expected in expected_scales.items():
        if row.get(key) != expected:
            errors.append(f"{row.get('id', '<row>')}: {key}={row.get(key)!r}, expected {expected!r}")


def _check_config_scale(config, errors, prefix="config"):
    for key, expected in {
        "objective_scale": protocol.OBJECTIVE_SCALE,
        "lambda_basis": protocol.LAMBDA_BASIS,
        "scale_protocol": protocol.SCALE_SETTINGS["scale_protocol"],
    }.items():
        if config.get(key) != expected:
            errors.append(f"{prefix}.{key}={config.get(key)!r}, expected {expected!r}")


def _check_finished_solver_row(row, errors, *, alm=False, admm=False, allow_timeout=False):
    status = row.get("status")
    if status == "timeout":
        if not allow_timeout:
            errors.append(f"{row.get('id')}: timeout is not allowed in this report contract")
        for key in ("elapsed_seconds", "final_kkt", "final_objective"):
            if row.get(key, "") not in ("", "None", "null"):
                errors.append(f"{row.get('id')}: timeout row has {key}={row.get(key)!r}")
        return
    if status != "finished":
        errors.append(f"{row.get('id')}: unexpected status {status!r}")
        return
    for key in ("elapsed_seconds", "final_kkt", "final_objective", "l1_reg", "lambda_scale"):
        _numeric(row, key, errors)
    for key in ("primal_fea1", "primal_fea2", "dual_fea1", "dual_fea2", "dual_fea3"):
        _numeric(row, key, errors)
    if alm:
        for key in ("outer_iterations", "total_inner_iterations", "nnz", "ssn_iterations"):
            _numeric(row, key, errors)
    if admm:
        _numeric(row, "iterations", errors)
    if row.get("residuals_are_final_iteration") not in ("True", "true", True):
        errors.append(f"{row.get('id')}: residuals_are_final_iteration is not true")
    try:
        n = number(row.get("n"))
        multiplier = number(row.get("objective_multiplier"))
        if not close(multiplier, n):
            errors.append(f"{row.get('id')}: objective_multiplier={multiplier}, expected n={n}")
    except (TypeError, ValueError):
        errors.append(f"{row.get('id')}: objective_multiplier or n is invalid")
    try:
        n = number(row.get("n"))
        lam = number(row.get("l1_reg"))
        internal_lam = number(row.get("internal_l1_reg"))
        if not close(internal_lam, n * lam):
            errors.append(f"{row.get('id')}: internal_l1_reg is not n*l1_reg")
        residuals = [number(row.get(key)) for key in
                     ("primal_fea1", "primal_fea2", "dual_fea1", "dual_fea2", "dual_fea3")]
        kkt = number(row.get("final_kkt"))
        if not close(kkt, max(residuals), tol=1e-9):
            errors.append(f"{row.get('id')}: final_kkt does not equal the maximum residual")
        reason = row.get("stop_reason")
        if reason not in ("kkt_converged", "objtol_converged"):
            errors.append(f"{row.get('id')}: result did not stop by a manuscript termination rule ({reason!r})")
        if reason == "kkt_converged" and kkt >= protocol.TOL:
            errors.append(f"{row.get('id')}: kkt_converged row has final_kkt={kkt}")
        if reason == "objtol_converged" and kkt >= 10 * protocol.TOL:
            errors.append(f"{row.get('id')}: objtol_converged row has final_kkt={kkt}")
        strict = row.get("strict_converged") in ("True", "true", True)
        if strict != (kkt < protocol.TOL):
            errors.append(f"{row.get('id')}: strict_converged disagrees with final_kkt")
        objective = number(row.get("final_objective"))
        internal_objective = number(row.get("internal_objective"))
        if not close(internal_objective, n * objective, tol=1e-9):
            errors.append(f"{row.get('id')}: internal objective is not n*final_objective")
    except (TypeError, ValueError):
        errors.append(f"{row.get('id')}: normalized scale audit fields are invalid")


def validate_synthetic(root):
    errors = []
    root = Path(root)
    config = read_json(root / "config.json") if (root / "config.json").is_file() else {}
    rows = read_csv(root / "results.csv") if (root / "results.csv").is_file() else []
    expected = protocol.SYNTHETIC_EXPECTED_FITS
    if config.get("expected_fits") != expected:
        errors.append(f"config.expected_fits={config.get('expected_fits')!r}, expected {expected}")
    if config.get("seeds") != list(protocol.SYNTHETIC_SEEDS):
        errors.append(f"config.seeds={config.get('seeds')!r}, expected {list(protocol.SYNTHETIC_SEEDS)!r}")
    _check_config_scale(config, errors)
    for key, expected_value in (("tol", protocol.TOL), ("objtol", protocol.OBJ_TOL),
                                ("threads", protocol.THREADS),
                                ("timeout_seconds", protocol.RUN_TIMEOUT_SECONDS),
                                ("alm_max_iter", protocol.SYNTHETIC_ALM_MAX_ITER),
                                ("admm_max_iter", protocol.ADMM_MAX_ITER)):
        if not close(config.get(key), expected_value):
            errors.append(f"config.{key}={config.get(key)!r}, expected {expected_value!r}")
    if config.get("fixed_penalty_schedule") is not protocol.USE_FIXED_PENALTY_SCHEDULE:
        errors.append("config.fixed_penalty_schedule differs from the formal protocol")
    if config.get("formal_protocol") != SYNTHETIC_FORMAL_PROTOCOL:
        errors.append("config.formal_protocol differs from the frozen synthetic protocol")
    if len(rows) != expected:
        errors.append(f"results.csv has {len(rows)} rows, expected {expected}")
    expected_ids = {
        (case, seed, loss, risk, method)
        for case in protocol.SYNTHETIC_CASES for seed in protocol.SYNTHETIC_SEEDS
        for loss in protocol.LOSSES for risk, _ in protocol.RISKS for method in ("ALM", "ADMM")
    }
    found = set()
    scale_groups = {}
    data_metadata = {}
    for case in protocol.SYNTHETIC_CASES:
        n, d = protocol.synthetic_dimensions(case)
        support_size = min(d, max(20, n // 10))
        for seed in protocol.SYNTHETIC_SEEDS:
            directory = root / "data" / f"case{case}_seed{seed}"
            metadata_path = directory / "metadata.json"
            metadata = read_json(metadata_path) if metadata_path.is_file() else {}
            data_metadata[(case, seed)] = metadata
            expected_metadata = {
                "case": case,
                "n": n,
                "d": d,
                "seed": seed,
                "support_size": support_size,
                "support_size_rule": protocol.SYNTHETIC_SUPPORT_RULE,
                "signal_energy": protocol.SYNTHETIC_SIGNAL_ENERGY,
                "sparsity": protocol.SYNTHETIC_EXACT_ZERO_RATE,
                "family": "scaled_common_class_conditional_gaussian",
                "lambda_basis": protocol.LAMBDA_BASIS,
                "objective_scale": protocol.OBJECTIVE_SCALE,
            }
            if not metadata:
                errors.append(f"missing synthetic data metadata: case{case}_seed{seed}")
            for key, value in expected_metadata.items():
                if metadata.get(key) != value:
                    errors.append(f"case{case}_seed{seed} metadata.{key}={metadata.get(key)!r}, expected {value!r}")
            scales = metadata.get("lambda_scale", {})
            for loss in protocol.LOSSES:
                try:
                    if number(scales.get(loss)) <= 0:
                        raise ValueError("must be positive")
                except (TypeError, ValueError):
                    errors.append(f"case{case}_seed{seed} metadata has no valid {loss} lambda_scale")
    for row in rows:
        try:
            identity = (int(row["case"]), int(row["seed"]), row["loss"],
                        row["weight_function"], row["method"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"malformed synthetic identity: {row.get('id', '<row>')}")
            continue
        if identity in found:
            errors.append(f"duplicate synthetic row: {identity}")
        found.add(identity)
        if row.get("n") != str(250 * identity[0]) or row.get("d") != str(5000 * identity[0]):
            errors.append(f"{row.get('id')}: dimension does not match case {identity[0]}")
        expected_arg = dict(protocol.RISKS).get(identity[3])
        if expected_arg is None or not close(row.get("weight_arg"), expected_arg):
            errors.append(f"{row.get('id')}: spectral risk parameter differs from the manuscript")
        expected_factor = protocol.FORMAL_ETA_BY_LOSS.get(identity[2])
        if expected_factor is None or not close(row.get("eta", row.get("l1_factor")), expected_factor):
            errors.append(f"{row.get('id')}: synthetic lambda factor differs from the manuscript")
        if row.get("method") not in ("ALM", "ADMM"):
            errors.append(f"{row.get('id')}: unknown method")
        if row.get("status") == "finished":
            _check_common_scale(row, errors)
            metadata = data_metadata.get((identity[0], identity[1]), {})
            try:
                if not close(number(row.get("lambda_scale")),
                             number(metadata.get("lambda_scale", {}).get(identity[2])), tol=1e-10):
                    errors.append(f"{row.get('id')}: lambda_scale differs from its shared input data")
            except (TypeError, ValueError):
                errors.append(f"{row.get('id')}: lambda_scale cannot be checked against data metadata")
            scale_groups.setdefault((identity[0], identity[1], identity[2]), []).append(row)
        _check_finished_solver_row(row, errors, alm=row.get("method") == "ALM",
                                   admm=row.get("method") == "ADMM",
                                   allow_timeout=row.get("method") == "ADMM")
        if row.get("status") == "finished":
            try:
                if not close(number(row.get("l1_reg")),
                             expected_factor * number(row.get("lambda_scale")), tol=1e-10):
                    errors.append(f"{row.get('id')}: l1_reg is not eta*lambda_scale")
            except (TypeError, ValueError):
                errors.append(f"{row.get('id')}: invalid lambda scale fields")
    if found != expected_ids:
        errors.append(f"synthetic task identities differ: found {len(found)}, expected {len(expected_ids)}")
    for key, group in scale_groups.items():
        scales = [number(row.get("lambda_scale")) for row in group]
        if scales and any(not close(value, scales[0], tol=1e-10) for value in scales[1:]):
            errors.append(f"synthetic task {key}: lambda_scale varies across risks or methods")
    pairs = {}
    for row in rows:
        try:
            key = (int(row["case"]), int(row["seed"]), row["loss"], row["weight_function"])
        except (KeyError, TypeError, ValueError):
            continue
        pairs.setdefault(key, {})[row.get("method")] = row
    for key, group in pairs.items():
        if set(group) != {"ALM", "ADMM"}:
            errors.append(f"synthetic task {key} is not a complete ALM/ADMM pair")
            continue
        alm, admm = group["ALM"], group["ADMM"]
        if alm.get("status") == "finished" and admm.get("status") == "finished":
            for field in ("n", "d", "eta", "l1_factor", "lambda_basis", "objective_scale"):
                if field in alm or field in admm:
                    if alm.get(field) != admm.get(field):
                        errors.append(f"synthetic task {key}: ALM/ADMM {field} differs")
            for field in ("l1_reg", "lambda_scale"):
                try:
                    if not close(number(alm.get(field)), number(admm.get(field))):
                        errors.append(f"synthetic task {key}: ALM/ADMM {field} differs")
                except (TypeError, ValueError):
                    pass
    completion = read_json(root / "completion.json") if (root / "completion.json").is_file() else {}
    if completion.get("finished") is not True or completion.get("completed") != expected:
        errors.append("completion.json does not certify all 810 synthetic fits")
    return errors


def _real_expected():
    return {
        (dataset, loss, risk, factor, method)
        for dataset in REAL_DATASETS for loss in protocol.LOSSES for risk, _ in protocol.RISKS
        for factor in protocol.REAL_FACTORS[loss] for method in ("ALM", "ADMM")
    }


def validate_real(root):
    errors = []
    root = Path(root)
    config = read_json(root / "config.json") if (root / "config.json").is_file() else {}
    rows = read_csv(root / "results.csv") if (root / "results.csv").is_file() else []
    expected = _real_expected()
    if config.get("expected_solves") != len(expected):
        errors.append(f"config.expected_solves={config.get('expected_solves')!r}, expected {len(expected)}")
    _check_config_scale(config, errors)
    for key, expected_value in (("tol", protocol.TOL), ("objtol", protocol.OBJ_TOL),
                                ("threads", protocol.THREADS),
                                ("per_run_timeout", protocol.RUN_TIMEOUT_SECONDS),
                                ("alm_max_iter", protocol.REAL_ALM_MAX_ITER),
                                ("admm_max_iter", protocol.ADMM_MAX_ITER)):
        if not close(config.get(key), expected_value):
            errors.append(f"config.{key}={config.get(key)!r}, expected {expected_value!r}")
    if config.get("fixed_penalty_schedule") is not protocol.USE_FIXED_PENALTY_SCHEDULE:
        errors.append("config.fixed_penalty_schedule differs from the formal protocol")
    if len(rows) != len(expected):
        errors.append(f"results.csv has {len(rows)} rows, expected {len(expected)}")
    found = set()
    scale_groups = {}
    for row in rows:
        try:
            identity = (row["dataset"], row["loss"], row["weight_function"],
                        float(row["factor"]), row["method"])
        except (KeyError, TypeError, ValueError):
            errors.append(f"malformed real identity: {row.get('id', '<row>')}")
            continue
        if identity in found:
            errors.append(f"duplicate real row: {identity}")
        found.add(identity)
        if identity[0] not in REAL_DATASETS or identity[1] not in protocol.LOSSES:
            errors.append(f"{row.get('id')}: undeclared real target")
        else:
            expected_factors = protocol.REAL_FACTORS[identity[1]]
            if not any(close(identity[3], factor) for factor in expected_factors):
                errors.append(f"{row.get('id')}: undeclared factor {identity[3]}")
            n, d = REAL_DATASETS.get(identity[0], (None, None))
            if row.get("n") != str(n) or row.get("d") != str(d):
                errors.append(f"{row.get('id')}: real dimensions mismatch")
        expected_arg = dict(protocol.RISKS).get(identity[2])
        if expected_arg is None or not close(row.get("weight_arg"), expected_arg):
            errors.append(f"{row.get('id')}: spectral risk parameter differs from the manuscript")
        if row.get("status") != "finished":
            errors.append(f"{row.get('id')}: real table requires a completed solve")
        if row.get("status") == "finished":
            _check_common_scale(row, errors)
            scale_groups.setdefault((identity[0], identity[1]), []).append(row)
            try:
                if not close(number(row.get("l1_reg")), identity[3] * number(row.get("lambda_scale")), tol=1e-10):
                    errors.append(f"{row.get('id')}: l1_reg is not factor*lambda_scale")
            except (TypeError, ValueError):
                errors.append(f"{row.get('id')}: invalid lambda scale fields")
        _check_finished_solver_row(row, errors, alm=row.get("method") == "ALM",
                                   admm=row.get("method") == "ADMM")
    if found != expected:
        errors.append(f"real task identities differ: found {len(found)}, expected {len(expected)}")
    for key, group in scale_groups.items():
        scales = [number(row.get("lambda_scale")) for row in group]
        if scales and any(not close(value, scales[0], tol=1e-10) for value in scales[1:]):
            errors.append(f"real target {key}: lambda_scale varies across risks or factors")
    # A table cell is a paired comparison.  Verify that both methods really
    # used the same normalized target and lambda basis before allowing it.
    pairs = {}
    for row in rows:
        try:
            key = (row["dataset"], row["loss"], row["weight_function"], float(row["factor"]))
        except (KeyError, TypeError, ValueError):
            continue
        pairs.setdefault(key, {})[row.get("method")] = row
    for key, group in pairs.items():
        if set(group) != {"ALM", "ADMM"}:
            errors.append(f"real target {key} is not a complete ALM/ADMM pair")
            continue
        alm, admm = group["ALM"], group["ADMM"]
        if alm.get("status") != "finished" or admm.get("status") != "finished":
            continue
        for field in ("n", "d", "lambda_basis", "objective_scale"):
            if alm.get(field) != admm.get(field):
                errors.append(f"real target {key}: ALM/ADMM {field} differs")
        for field in ("l1_reg", "lambda_scale"):
            try:
                if not close(number(alm.get(field)), number(admm.get(field))):
                    errors.append(f"real target {key}: ALM/ADMM {field} differs")
            except (TypeError, ValueError):
                pass
    completion = read_json(root / "completion.json") if (root / "completion.json").is_file() else {}
    if completion.get("finished") is not True or completion.get("completed_targets") != len(expected):
        errors.append("completion.json does not certify all real solver rows")
    return errors


PATH_FIELDS = (
    "l1_reg", "lambda_scale", "factor",
    "AS_seconds", "AS_objective", "AS_final_kkt", "AS_restricted_final_kkt",
    "AS_outer_iterations", "AS_ssn_iterations", "AS_solver_calls", "AS_nnz", "AS_stop_reason",
    "Cold_seconds", "Cold_objective", "Cold_final_kkt", "Cold_outer_iterations", "Cold_ssn_iterations", "Cold_solver_calls", "Cold_nnz", "Cold_stop_reason",
    "Warm_seconds", "Warm_objective", "Warm_final_kkt", "Warm_outer_iterations", "Warm_ssn_iterations", "Warm_solver_calls", "Warm_nnz", "Warm_stop_reason",
    "AS_screening_residual", "AS_screening_converged", "AS_vs_Cold_signed_gap", "Warm_vs_Cold_signed_gap",
)


def _validate_as_paths(rows, expected_ids, errors):
    groups = {}
    for row in rows:
        key = (row.get("id"), row.get("lambda_index"))
        if key in groups:
            errors.append(f"duplicate AS path point {key}")
        groups[key] = row
        try:
            integer(row.get("lambda_index"))
        except (TypeError, ValueError) as exc:
            errors.append(f"{row.get('id')}: lambda_index: {exc}")
        for field in PATH_FIELDS:
            if field in ("AS_screening_converged", "AS_stop_reason", "Cold_stop_reason", "Warm_stop_reason"):
                if row.get(field) not in ("True", "False", "true", "false", True, False):
                    if field == "AS_screening_converged":
                        errors.append(f"{row.get('id')}: invalid {field}")
            if field in ("AS_stop_reason", "Cold_stop_reason", "Warm_stop_reason") and row.get(field) not in (
                    "kkt_converged", "objtol_converged"):
                errors.append(f"{row.get('id')}: invalid stop category {field}={row.get(field)!r}")
            elif field not in ("AS_stop_reason", "Cold_stop_reason", "Warm_stop_reason", "AS_screening_converged"):
                _numeric(row, field, errors)
        for field in ("lambda_index", "AS_outer_iterations", "AS_ssn_iterations",
                      "AS_solver_calls", "Cold_outer_iterations", "Cold_ssn_iterations",
                      "Cold_solver_calls", "AS_nnz", "Cold_nnz", "Warm_outer_iterations",
                      "Warm_ssn_iterations", "Warm_solver_calls", "Warm_nnz"):
            try:
                value = integer(row.get(field))
                if value < 0 or (field.endswith("solver_calls") and value < 1):
                    errors.append(f"{row.get('id')}: invalid nonnegative count {field}={value}")
            except (TypeError, ValueError):
                pass
        if row.get("objective_scale") != protocol.OBJECTIVE_SCALE or row.get("lambda_basis") != protocol.LAMBDA_BASIS:
            errors.append(f"{row.get('id')}: path point uses an unregistered objective/lambda scale")
        try:
            index = int(row["lambda_index"]) - 1
            loss = row["loss"]
            if row.get("dataset") in AS_SYNTHETIC_DATASETS:
                expected_factor = protocol.AS_SYNTHETIC_PATH_START - protocol.AS_SYNTHETIC_PATH_STEP * index
            else:
                expected_factor = protocol.as_real_factors(loss)[index]
            if not close(float(row["factor"]), expected_factor):
                errors.append(f"{row.get('id')}: path factor at index {index + 1} is incorrect")
            lambda_scale = float(row["lambda_scale"])
            l1_reg = float(row["l1_reg"])
            if not close(lambda_scale * float(row["factor"]), l1_reg, tol=1e-10):
                errors.append(f"{row.get('id')}: l1_reg is inconsistent with factor*lambda_scale")
            screening = row.get("AS_screening_converged") in ("True", "true", True)
            if screening != (float(row["AS_screening_residual"]) < protocol.AS_SCREENING_TOL):
                errors.append(f"{row.get('id')}: screening flag does not match screening residual")
            if not screening:
                errors.append(f"{row.get('id')}: AS screening did not converge")
            for method in ("AS", "Cold", "Warm"):
                kkt_field = method + ("_restricted_final_kkt" if method == "AS" else "_final_kkt")
                if float(row[kkt_field]) >= 10 * protocol.TOL:
                    errors.append(f"{row.get('id')}: {method} KKT exceeds the objective-gap termination bound")
            if float(row["AS_final_kkt"]) >= 10 * protocol.TOL:
                errors.append(f"{row.get('id')}: AS full-space KKT exceeds the objective-gap termination bound")
            for method in ("AS", "Cold", "Warm"):
                gap_key = method + "_vs_Cold_signed_gap"
                if method == "AS" or method == "Warm":
                    expected_gap = (float(row[method + "_objective"]) - float(row["Cold_objective"])) / (
                        1.0 + abs(float(row["Cold_objective"])))
                    if not close(float(row[gap_key]), expected_gap, tol=1e-10):
                        errors.append(f"{row.get('id')}: {gap_key} is inconsistent with objectives")
        except (KeyError, IndexError, TypeError, ValueError):
            errors.append(f"{row.get('id')}: missing or invalid path factor")
    for task_id in expected_ids:
        points = [row for (row_id, _), row in groups.items() if row_id == task_id]
        if len(points) != protocol.AS_PATH_POINTS:
            errors.append(f"{task_id}: {len(points)} path points, expected {protocol.AS_PATH_POINTS}")
        indices = sorted(int(row["lambda_index"]) for row in points if row.get("lambda_index", "").isdigit())
        if indices != list(range(1, protocol.AS_PATH_POINTS + 1)):
            errors.append(f"{task_id}: lambda indices are not 1..{protocol.AS_PATH_POINTS}")
    return groups


def _validate_as_call_audit(root, task_id, points, errors):
    path = Path(root) / "runs" / task_id / "solver_calls.jsonl"
    if not path.is_file():
        errors.append(f"{task_id}: missing solver_calls.jsonl")
        return
    by_key = {}
    try:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        errors.append(f"{task_id}: invalid solver_calls.jsonl: {exc}")
        return
    for record in records:
        strategy = record.get("strategy")
        try:
            index = integer(record.get("lambda_index"))
        except (TypeError, ValueError):
            index = None
        if strategy not in ("AS", "Cold", "Warm") or index is None or not 1 <= index <= protocol.AS_PATH_POINTS:
            errors.append(f"{task_id}: malformed solver-call identity")
            continue
        by_key.setdefault((strategy, index), []).append(record)
        if record.get("stop_reason") not in ("kkt_converged", "objtol_converged"):
            errors.append(f"{task_id}: solver call did not meet a manuscript stopping rule")
        try:
            kkt = number(record.get("final_kkt"))
            if kkt >= 10 * protocol.TOL:
                errors.append(f"{task_id}: solver-call KKT exceeds the objective-gap bound")
            for field in ("outer_iterations", "ssn_iterations", "line_search_count"):
                if integer(record.get(field)) < 0:
                    errors.append(f"{task_id}: negative {field} in solver call")
        except (TypeError, ValueError):
            errors.append(f"{task_id}: incomplete solver-call audit row")
    for point in points:
        try:
            index = integer(point.get("lambda_index"))
        except (TypeError, ValueError):
            continue
        for method in ("AS", "Cold", "Warm"):
            source_method = "Cold" if method == "Warm" and index == 1 else method
            matching = by_key.get((source_method, index), [])
            try:
                expected_calls = integer(point.get(method + "_solver_calls"))
                if len(matching) != expected_calls:
                    errors.append(f"{task_id}/{method}/lambda{index}: solver-call count differs")
                for field in ("outer_iterations", "ssn_iterations", "line_search_count"):
                    total = sum(integer(record[field]) for record in matching)
                    if total != integer(point.get(method + "_" + field)):
                        errors.append(f"{task_id}/{method}/lambda{index}: {field} total differs")
                if matching:
                    if matching[-1].get("stop_reason") != point.get(method + "_stop_reason"):
                        errors.append(f"{task_id}/{method}/lambda{index}: final stop category differs")
                    point_kkt = point.get("AS_restricted_final_kkt") if method == "AS" else point.get(method + "_final_kkt")
                    if not close(number(matching[-1].get("final_kkt")), number(point_kkt), tol=1e-9):
                        errors.append(f"{task_id}/{method}/lambda{index}: final KKT differs from call audit")
            except (KeyError, TypeError, ValueError):
                errors.append(f"{task_id}/{method}/lambda{index}: incomplete path call counters")


def _check_as_task_identity(row, expected_tasks, errors, source):
    expected = expected_tasks.get(row.get("id"))
    if expected is None:
        errors.append(f"{source}: unknown AS task id {row.get('id')!r}")
        return
    for field, value in expected.items():
        if str(row.get(field)) != str(value):
            errors.append(f"{source} {row.get('id')}: {field}={row.get(field)!r}, expected {value!r}")


def validate_as(root, suite):
    errors = []
    root = Path(root)
    config = read_json(root / "config.json") if (root / "config.json").is_file() else {}
    summary = read_csv(root / "results.csv") if (root / "results.csv").is_file() else []
    points = read_csv(root / "path_points.csv") if (root / "path_points.csv").is_file() else []
    if suite == "synthetic":
        datasets = AS_SYNTHETIC_DATASETS
        seeds = protocol.AS_SYNTHETIC_SEEDS
        expected_tasks = len(datasets) * len(protocol.LOSSES) * len(protocol.RISKS) * len(seeds)
        expected_combinations = len(datasets) * len(protocol.LOSSES) * len(protocol.RISKS)
        expected_ids = {
            f"{dataset}_{loss}_{risk}_seed{seed}"
            for dataset in datasets for loss in protocol.LOSSES for risk, _ in protocol.RISKS for seed in seeds
        }
        expected_task_fields = {
            f"{dataset}_{loss}_{risk}_seed{seed}": dict(
                dataset=dataset, loss=loss, weight_function=risk, seed=seed)
            for dataset in datasets for loss in protocol.LOSSES
            for risk, _ in protocol.RISKS for seed in seeds
        }
        if config.get("seeds") != list(seeds):
            errors.append(f"AS synthetic seeds={config.get('seeds')!r}, expected {list(seeds)!r}")
        alignment = config.get("synthetic_alignment", {})
        expected_alignment = {
            "source": "independent_as_synthetic_generator",
            "generator": "syn_data.generate",
            "datasets": {name: list(shape) for name, shape in AS_SYNTHETIC_DATASETS.items()},
            "seeds": list(seeds),
            "data_split": "training_only_solution_path",
            "test1_reference_required": False,
        }
        for key, value in expected_alignment.items():
            if alignment.get(key) != value:
                errors.append(f"AS synthetic alignment {key}={alignment.get(key)!r}, expected {value!r}")
        reference_checked = alignment.get("reference_checked")
        if reference_checked not in (True, False):
            errors.append("AS synthetic alignment reference_checked must be true or false")
        elif reference_checked:
            if not config.get("synthetic_reference") or alignment.get("reference") != config.get("synthetic_reference"):
                errors.append("AS synthetic checked reference is missing or inconsistent")
            for key, value in (("checked_fits", protocol.SYNTHETIC_EXPECTED_FITS),
                               ("checked_cases", list(protocol.SYNTHETIC_CASES)),
                               ("checked_seeds", list(protocol.SYNTHETIC_SEEDS)),
                               ("checked_geometry", [250, 5000])):
                if alignment.get(key) != value:
                    errors.append(f"AS synthetic optional reference audit {key}={alignment.get(key)!r}, expected {value!r}")
        elif config.get("synthetic_reference") not in (None, ""):
            errors.append("AS synthetic config records a reference while reference_checked is false")
    else:
        datasets = AS_REAL_DATASETS
        expected_tasks = len(datasets) * len(protocol.LOSSES) * len(protocol.RISKS)
        expected_combinations = expected_tasks
        expected_ids = {f"{dataset}_{loss}_{risk}"
                        for dataset in datasets for loss in protocol.LOSSES for risk, _ in protocol.RISKS}
        expected_task_fields = {
            f"{dataset}_{loss}_{risk}": dict(
                dataset=dataset, loss=loss, weight_function=risk)
            for dataset in datasets for loss in protocol.LOSSES for risk, _ in protocol.RISKS
        }
    if config.get("expected_seed_tasks", config.get("expected_tasks")) != expected_tasks:
        errors.append("AS config expected task count does not match the manuscript grid")
    combinations_key = "expected_complete_combinations" if suite == "synthetic" else "expected_combinations"
    if config.get(combinations_key) != expected_combinations:
        errors.append(f"AS config {combinations_key} does not match the manuscript grid")
    if config.get("path_points") != protocol.AS_PATH_POINTS:
        errors.append(f"AS config path_points={config.get('path_points')!r}, expected {protocol.AS_PATH_POINTS}")
    for key, expected in (("screening_tol", protocol.AS_SCREENING_TOL),
                          ("objective_scale", protocol.OBJECTIVE_SCALE),
                          ("lambda_basis", protocol.LAMBDA_BASIS)):
        matches = (close(config.get(key), expected)
                   if isinstance(expected, (int, float)) and config.get(key) is not None
                   else config.get(key) == expected)
        if not matches:
            errors.append(f"AS config {key}={config.get(key)!r}, expected {expected!r}")
    if suite == "synthetic":
        if config.get("inner_alm_max_iter") != protocol.AS_ALM_MAX_ITER:
            errors.append("AS synthetic inner ALM iteration cap differs from the frozen protocol")
        for key, expected in (("path_start_scale", protocol.AS_SYNTHETIC_PATH_START),
                              ("path_step_scale", protocol.AS_SYNTHETIC_PATH_STEP),
                              ("path_last_scale", protocol.AS_SYNTHETIC_PATH_START -
                               protocol.AS_SYNTHETIC_PATH_STEP * (protocol.AS_PATH_POINTS - 1))):
            try:
                matches = close(config.get(key), expected)
            except (TypeError, ValueError):
                matches = False
            if not matches:
                errors.append(f"AS config {key}={config.get(key)!r}, expected {expected!r}")
        data_root = root / "data"
        for dataset, (n, d) in datasets.items():
            for seed in seeds:
                metadata_path = data_root / f"{dataset}_seed{seed}" / "metadata.json"
                if not metadata_path.is_file():
                    errors.append(f"AS synthetic data metadata is missing: {metadata_path}")
                    continue
                metadata = read_json(metadata_path)
                expected_metadata = {
                    "dataset": dataset,
                    "n": n,
                    "d": d,
                    "seed": seed,
                    "family": "scaled_common_class_conditional_gaussian",
                    "support_size": min(d, max(20, n // 10)),
                    "support_size_rule": protocol.SYNTHETIC_SUPPORT_RULE,
                    "signal_energy": protocol.SYNTHETIC_SIGNAL_ENERGY,
                    "sparsity": protocol.SYNTHETIC_EXACT_ZERO_RATE,
                    "n_validation": 0,
                    "n_test": 0,
                    "test_generated": False,
                    "training_law_identical_to_formal_synthetic": True,
                    "standard_scaler_applied": False,
                    "row_normalization": True,
                    "evaluation_split": "training_only_solution_path",
                }
                for key, value in expected_metadata.items():
                    if metadata.get(key) != value:
                        errors.append(f"{metadata_path}: {key}={metadata.get(key)!r}, expected {value!r}")
                try:
                    import numpy as np
                    data_dir = metadata_path.parent
                    if np.load(data_dir / "X.npy", mmap_mode="r", allow_pickle=False).shape != (n, d):
                        errors.append(f"{data_dir}/X.npy has the wrong synthetic AS dimensions")
                    if np.load(data_dir / "y.npy", mmap_mode="r", allow_pickle=False).shape != (n,):
                        errors.append(f"{data_dir}/y.npy has the wrong synthetic AS dimensions")
                except (OSError, ValueError) as exc:
                    errors.append(f"{data_dir}: cannot validate synthetic AS arrays: {exc}")
    else:
        if config.get("max_iter") != protocol.AS_ALM_MAX_ITER:
            errors.append("AS real ALM iteration cap differs from the frozen protocol")
        if config.get("path_factors_by_loss") != {
                loss: list(protocol.as_real_factors(loss)) for loss in protocol.LOSSES}:
            errors.append("AS real config path_factors_by_loss differs from the registered 40-point paths")
    for key, expected in (("tol", protocol.TOL), ("objtol", protocol.OBJ_TOL),
                          ("threads", protocol.THREADS)):
        if config.get(key) != expected:
            errors.append(f"AS config {key}={config.get(key)!r}, expected {expected!r}")
    if config.get("as_max_expansions") != protocol.AS_MAX_EXPANSIONS:
        errors.append("AS config expansion limit differs from the frozen protocol")
    if config.get("fixed_penalty_schedule") is not protocol.USE_FIXED_PENALTY_SCHEDULE:
        errors.append("AS config fixed penalty schedule differs from the frozen protocol")
    if len(summary) != expected_tasks:
        errors.append(f"AS results.csv has {len(summary)} rows, expected {expected_tasks}")
    found = set()
    for row in summary:
        found.add(row.get("id"))
        _check_as_task_identity(row, expected_task_fields, errors, "AS summary")
        if suite == "synthetic":
            expected_n, expected_d = datasets.get(row.get("dataset"), (None, None))
            if row.get("n") != str(expected_n) or row.get("d") != str(expected_d):
                errors.append(f"{row.get('id')}: synthetic AS dimensions differ from its registered dataset")
        _check_config_scale(row, errors, prefix=f"{row.get('id')}.summary")
        if row.get("status") != "finished":
            errors.append(f"{row.get('id')}: summary status is not finished")
        if row.get("path_points") != str(protocol.AS_PATH_POINTS):
            errors.append(f"{row.get('id')}: path_points is not 40")
        for method in ("AS", "Cold", "Warm"):
            for field in ("_seconds", "_mean_seconds", "_max_kkt"):
                _numeric(row, method + field, errors)
    if found != expected_ids:
        errors.append(f"AS summary identities differ: found {len(found)}, expected {len(expected_ids)}")
    if len(points) != expected_tasks * protocol.AS_PATH_POINTS:
        errors.append(f"path_points.csv has {len(points)} rows, expected {expected_tasks * protocol.AS_PATH_POINTS}")
    scale_groups = {}
    for row in points:
        _check_as_task_identity(row, expected_task_fields, errors, "AS path")
        try:
            scale_key = (row.get("dataset"), row.get("loss"),
                         row.get("seed") if suite == "synthetic" else None)
            scale_groups.setdefault(scale_key, []).append(number(row.get("lambda_scale")))
        except (TypeError, ValueError):
            pass
    for key, values in scale_groups.items():
        if values and any(not close(value, values[0], tol=1e-10) for value in values[1:]):
            errors.append(f"AS target {key}: lambda_scale varies across spectral risks or path points")
    path_groups = _validate_as_paths(points, expected_ids, errors)
    summaries = {row.get("id"): row for row in summary}
    for task_id in expected_ids:
        task_points = [row for (row_id, _), row in path_groups.items() if row_id == task_id]
        if task_points:
            _validate_as_call_audit(root, task_id, task_points, errors)
        report = summaries.get(task_id)
        if report is None or len(task_points) != protocol.AS_PATH_POINTS:
            continue
        for method in ("AS", "Cold", "Warm"):
            seconds = [number(point[method + "_seconds"]) for point in task_points]
            mean_seconds = sum(seconds) / len(seconds)
            max_kkt = max(number(point[method + "_final_kkt"]) for point in task_points)
            if not close(number(report[method + "_seconds"]), sum(seconds), tol=1e-9):
                errors.append(f"{task_id}: {method} summary seconds disagree with path_points.csv")
            if not close(number(report[method + "_mean_seconds"]), mean_seconds, tol=1e-9):
                errors.append(f"{task_id}: {method} summary mean disagrees with path_points.csv")
            if not close(number(report[method + "_max_kkt"]), max_kkt, tol=1e-9):
                errors.append(f"{task_id}: {method} summary KKT disagrees with path_points.csv")
    completion = read_json(root / "completion.json") if (root / "completion.json").is_file() else {}
    completed_key = "completed_seed_tasks" if suite == "synthetic" else "completed_tasks"
    if (completion.get("status") != "finished" or completion.get(completed_key) != expected_tasks
            or completion.get("completed_combinations") != expected_combinations):
        errors.append("completion.json does not certify the complete AS grid")
    return errors


def validate(kind, root):
    if kind == "synthetic":
        errors = validate_synthetic(root)
    elif kind == "real":
        errors = validate_real(root)
    elif kind == "as-synthetic":
        errors = validate_as(root, "synthetic")
    elif kind == "as-real":
        errors = validate_as(root, "real")
    else:
        raise ValueError("unknown output kind")
    if errors:
        raise RuntimeError("\n".join(errors))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("synthetic", "real", "as-synthetic", "as-real"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate(args.kind, args.input)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"VALIDATION_FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"VALIDATION_OK: {args.kind} {args.input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
