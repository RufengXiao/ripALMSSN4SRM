"""Isolated regularized-SSN experiment; the ALM objective is unchanged.

Only the Newton equation block uses beta_system = beta + rho*gamma.
gamma = coefficient*||gradient||, adapting to accepted line-search steps.
The legacy source, outer beta/rho feedback, line search, prox, inner budgets,
and KKT/objective tolerances are not changed. This is not a production preset.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import math
import textwrap


def update_coefficient(coefficient, previous_step, activation):
    if activation <= 0 or not math.isfinite(activation):
        raise ValueError("positive finite activation required")
    if previous_step is None:
        return coefficient
    if previous_step <= .25:
        return min(128., max(activation, 2.*coefficient))
    if previous_step >= .75:
        return coefficient/2.
    return coefficient


def damped_method(original, activation, observer=None):
    if activation <= 0 or not math.isfinite(activation):
        raise ValueError("positive finite activation required")
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    function = tree.body[0]
    loops = [node for node in ast.walk(function) if isinstance(node, ast.While)]
    expected_start = ast.dump(ast.parse("equation_solve_start = time.time()").body[0])
    expected_end = ast.dump(ast.parse("equation_solving_time = time.time() - equation_solve_start").body[0])
    matches = []
    for loop in loops:
        starts = [i for i, node in enumerate(loop.body) if ast.dump(node) == expected_start]
        ends = [i for i, node in enumerate(loop.body) if ast.dump(node) == expected_end]
        if starts or ends:
            if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
                raise RuntimeError("unexpected Newton block boundaries")
            matches.append((loop, starts[0], ends[0]))
    if len(matches) != 1:
        raise RuntimeError("expected exactly one Newton solve block")
    loop, start, end = matches[0]
    edits = [0]

    class EquationOnly(ast.NodeTransformer):
        def visit_Assign(self, node):
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "newton_system_beta"
                    and ast.dump(node.value) == ast.dump(ast.parse("self.beta", mode="eval").body)):
                edits[0] += 1
                node.value = ast.parse(
                    "diagnostic_system_beta(self, grad_norm, step_size_history)", mode="eval"
                ).body
            return self.generic_visit(node)

    loop.body[start+1:end] = [EquationOnly().visit(node) for node in loop.body[start+1:end]]
    if edits[0] != 1:
        raise RuntimeError(f"expected one Newton-system beta hook, found {edits[0]}")
    ast.fix_missing_locations(tree)

    def system_beta(solver, gradient_norm, previous_steps):
        if solver.loss != "binary_cross_entropy":
            raise ValueError("this validation changes BCE directions only")
        old = getattr(solver, "_diagnostic_damping_coefficient", 0.)
        previous = float(previous_steps[-1]) if previous_steps else None
        coefficient = update_coefficient(old, previous, activation)
        solver._diagnostic_damping_coefficient = coefficient
        gamma = coefficient*float(gradient_norm)
        if observer is not None:
            observer(dict(outer=int(solver.ALM_iter), ssn=len(previous_steps),
                          coefficient=coefficient, damping=gamma,
                          gradient_norm=float(gradient_norm), previous_step=previous,
                          outer_beta=float(solver.beta), outer_rho=float(solver.rho),
                          newton_system_beta=float(solver.beta+solver.rho*gamma)))
        return solver.beta+solver.rho*gamma

    namespace = dict(original.__globals__, diagnostic_system_beta=system_beta)
    exec(compile(tree, "<isolated_bce_regularized_ssn>", "exec", dont_inherit=True), namespace)
    metadata = dict(original_method_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    modified_ast_sha256=hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
                    equation_beta_hook_replacements=edits[0], activation=activation,
                    objective_or_outer_updates_changed=False,
                    policy="gamma=adaptive_coefficient*gradient_norm; short<=.25 grow2; full>=.75 halve")
    return namespace[original.__name__], metadata
