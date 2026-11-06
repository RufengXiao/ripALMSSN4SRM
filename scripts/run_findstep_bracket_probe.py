"""Isolated, auditable two-line line-search correction experiment.

The legacy solver source and running experiments are untouched. AST edits
are restricted to the named scalar constant and, in a separate variant, the
final cached-objective guard. This avoids copying/changing unrelated solver
logic. Source/AST fingerprints and every actual ALM kwarg are recorded.
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import inspect
from pathlib import Path
import textwrap
import time

import run_synthetic_design_pilot as pilot
import run_bce_policy_trace_pilot as trace_driver


VARIANTS = ("midpoint", "midpoint_recompute")


def bracket_method(original, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    replacements = {"bracket_constant": 0, "return_objective": 0}

    class ExactEdits(ast.NodeTransformer):
        def visit_Assign(self, node):
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "alpconst"):
                if not isinstance(node.value, ast.Constant) or node.value.value != .7:
                    raise RuntimeError("unexpected legacy interpolation constant")
                node.value = ast.copy_location(ast.Constant(value=.5), node.value)
                replacements["bracket_constant"] += 1
            return self.generic_visit(node)

        def visit_If(self, node):
            expected = ast.parse("Ly is None", mode="eval").body
            if variant == "midpoint_recompute" and ast.dump(node.test) == ast.dump(expected):
                expected_body = ast.parse("Ly = compute_Ly()").body
                if [ast.dump(n) for n in node.body] != [ast.dump(n) for n in expected_body] or node.orelse:
                    raise RuntimeError("unexpected final objective-cache guard")
                replacements["return_objective"] += 1
                return node.body
            return self.generic_visit(node)

    tree = ExactEdits().visit(tree)
    if replacements != {"bracket_constant": 1, "return_objective": int(variant == "midpoint_recompute")}:
        raise RuntimeError(f"unexpected patch coverage: {replacements}")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    exec(compile(tree, "<isolated_findstep_" + variant + ">", "exec", dont_inherit=True), namespace)
    return namespace[original.__name__], dict(
        original_method_sha256=hashlib.sha256(source.encode()).hexdigest(),
        modified_ast_sha256=hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        exact_edits=replacements, line_search_variant=variant)


def worker(task_path):
    task = pilot.read_json(task_path)
    config = pilot.read_json(Path(task["out"]) / "config.json")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != config["bracket_driver_sha256"]:
        raise RuntimeError("bracket driver changed")
    import DPALM_solver
    original_class = DPALM_solver.ripALMSSN
    method, metadata = bracket_method(original_class.findstep, task["line_search_variant"])

    class BracketSolver(original_class):
        findstep = method

    DPALM_solver.ripALMSSN = BracketSolver
    try:
        trace_driver.worker(task_path)
    finally:
        DPALM_solver.ripALMSSN = original_class
    result_path = Path(task_path).parent / "result.json"
    row = pilot.read_json(result_path)
    row.update(metadata)
    pilot.write_json(result_path, row)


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
        parser.error("output must be separate")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = pilot.read_json(source / "mu1_primary" / "config.json")
    config = dict(base, bracket_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  trace_driver_sha256=hashlib.sha256(Path(trace_driver.__file__).read_bytes()).hexdigest(),
                  source_directory=str(source), line_search_variants=list(VARIANTS),
                  screen_timeout=240., timing_is_formal=False)
    if config["source_hashes"] != pilot.source_hashes():
        raise RuntimeError("legacy solver changed")
    if (out / "config.json").exists():
        if pilot.read_json(out / "config.json") != config:
            raise RuntimeError("refusing mixed probe configurations")
    else:
        pilot.write_json(out / "config.json", config)
    probes = (("mu1_primary", "superquantile", .85, .3, "binary_cross_entropy", "native"),
              ("mu1_primary", "superquantile", .85, .03, "binary_cross_entropy", "native"),
              ("mu05_sensitivity", "superquantile", .85, .3, "binary_cross_entropy", "native"),
              ("mu1_primary", "esrm", .1, .1, "binary_cross_entropy", "native"),
              ("mu1_primary", "superquantile", .85, .3, "binary_cross_entropy", "adaptive_fast"),
              ("mu1_primary", "superquantile", .85, .03, "smoothed_hinge", "native"),
              ("mu1_primary", "superquantile", .85, .03, "hinge", "native"),
              ("mu1_primary", "esrm", .1, .3, "hinge", "native"))
    # Reuse the existing timeout/recording code but launch this worker. The
    # temporary module __file__ binding affects only this orchestrator, and is
    # restored immediately after each call. No source file is edited.
    for family, weight, arg, eta, loss, policy in probes:
        for variant in VARIANTS:
            task = dict(id=f"{family}_{weight}_{loss}_eta{eta:g}_{policy}_{variant}",
                        out=str(out), data_dir=str(source / family / "data" / "case1_seed111"),
                        stage="bracket_probe", case=1, seed=111, loss=loss,
                        weight_function=weight, weight_arg=arg, eta=eta, method="ALM",
                        policy=policy, family=family, line_search_variant=variant)
            print("BRACKET_RUN", task["id"], flush=True)
            original_file = trace_driver.__file__
            trace_driver.__file__ = str(Path(__file__).resolve())
            try:
                trace_driver.run_task(task, config)
            finally:
                trace_driver.__file__ = original_file
            pilot.aggregate(out)
    pilot.write_json(out / "completion.json", dict(finished=True,
                     time=time.strftime("%Y-%m-%d %H:%M:%S"), rows=len(pilot.aggregate(out))))


if __name__ == "__main__":
    main()
