"""In-memory guard for the native final nnz percentage, not its algorithm.

Native empty-feature ALM can reach its stop then divide by zero while
printing 100*nnz/w.numel(), before publishing u/z/w. Replace ONLY that print
denominator by max(w.numel(), 1). Both study arms must use the same common
prepared method. Never catches a solver exception or manufactures a result.
Default source and all existing scientific workers are untouched.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import linecache
import textwrap


EXPRESSION = "100 * (w != 0).sum().item() / w.numel()"
GUARDED_EXPRESSION = "100 * (w != 0).sum().item() / max(w.numel(), 1)"


def guarded_method(original):
    source = textwrap.dedent(inspect.getsource(original))
    if source.count(EXPRESSION) != 1:
        raise RuntimeError("expected exactly one native final nnz-percentage expression")
    target = ast.dump(ast.parse(EXPRESSION, mode="eval").body)
    tree = ast.parse(source)
    occurrences = []

    def collect(node, parents=()):
        if ast.dump(node) == target:
            occurrences.append(parents)
        for child in ast.iter_child_nodes(node):
            collect(child, (*parents, node))

    collect(tree)
    if len(occurrences) != 1 or any(isinstance(node, (ast.For, ast.While)) for node in occurrences[0]):
        raise RuntimeError("nnz guard must be in final reporting outside the iteration loops")
    if not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "print" and any(
                   isinstance(part, ast.Constant) and isinstance(part.value, str)
                   and "w nnz:" in part.value for part in ast.walk(node))
               for node in occurrences[0]):
        raise RuntimeError("nnz guard is not inside the expected final print call")
    edits = [0]

    class ReportDenominator(ast.NodeTransformer):
        def visit_BinOp(self, node):
            if ast.dump(node) == target:
                edits[0] += 1
                # Parse the replacement so optional Constant fields match
                # Python 3.8's parsed AST as well as newer Python versions.
                node.right = ast.parse("max(w.numel(), 1)", mode="eval").body
                return node
            return self.generic_visit(node)

    expected = ReportDenominator().visit(tree)
    rewritten = source.replace(EXPRESSION, GUARDED_EXPRESSION)
    if edits != [1] or ast.dump(ast.parse(rewritten)) != ast.dump(expected):
        raise RuntimeError("reporting guard altered more than its single denominator")
    digest = hashlib.sha256(rewritten.encode()).hexdigest()
    filename = "<isolated_empty_feature_report_guard_" + digest + ">"
    # Keep inspect.getsource working for the later, unchanged policy AST
    # validator without writing a generated source/compiled file to disk.
    linecache.cache[filename] = (len(rewritten), None, rewritten.splitlines(keepends=True), filename)
    namespace = dict(original.__globals__)
    exec(compile(rewritten, filename, "exec", dont_inherit=True), namespace)
    return namespace[original.__name__], dict(
        original_method_sha256=hashlib.sha256(source.encode()).hexdigest(),
        guarded_source_sha256=digest, exact_reporting_denominator_edits=1,
        iteration_body_parameters_initialization_and_final_stops_unchanged=True,
        nonempty_percentage_exactly_unchanged=True,
        zero_feature_percentage_display=0.,
        exceptions_not_caught_and_no_fabricated_solution=True,
        default_source_or_existing_worker_changed=False)
