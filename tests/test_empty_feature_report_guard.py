from contextlib import redirect_stdout
from io import StringIO
import inspect
import textwrap
from types import MethodType
import unittest

import torch

import DPALM_solver
import alm_empty_feature_report_guard as guard
from run_synthetic_location_pilot import generate_location_data


class EmptyFeatureReportGuardTests(unittest.TestCase):
    def run_case(self, X, y, method, *, cap=100):
        solver = DPALM_solver.ripALMSSN(X, y, "esrm", .1, loss="hinge", l1_reg=.1,
                                       X_test=X, y_test=y)
        solver.ripALM = MethodType(method, solver)
        output = StringIO()
        with redirect_stdout(output):
            solver.ripALM(max_iter=cap, max_subiter=8, tol=1e-5, objtol=1e-7,
                rho0=2., beta0=2., rho_scale=2., scale_count=1, verbose=False)
        return solver, output.getvalue()

    def test_only_print_denominator_replaced_and_later_inspection_supported(self):
        native = DPALM_solver.ripALMSSN.ripALM
        method, metadata = guard.guarded_method(native)
        source = inspect.getsource(method)
        self.assertEqual(source, textwrap.dedent(inspect.getsource(native)).replace(
            guard.EXPRESSION, guard.GUARDED_EXPRESSION))
        self.assertEqual(metadata["exact_reporting_denominator_edits"], 1)
        self.assertTrue(metadata["iteration_body_parameters_initialization_and_final_stops_unchanged"])

    def test_nonempty_numeric_trajectory_is_exactly_unchanged(self):
        X, _, y, _, _ = generate_location_data(16, 15, 32, 111)
        X, y = torch.from_numpy(X), torch.from_numpy(y)
        native = DPALM_solver.ripALMSSN.ripALM
        guarded, _ = guard.guarded_method(native)
        a, _ = self.run_case(X, y, native, cap=4)
        b, _ = self.run_case(X, y, guarded, cap=4)
        for name in ("w", "u", "z", "x"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        for name in ("rho_arr", "beta_arr", "ssn_num_history", "line_search_history"):
            self.assertEqual(getattr(a, name), getattr(b, name))
        self.assertIs(DPALM_solver.ripALMSSN.ripALM, native)

    def test_empty_native_cap_trajectory_preserved_then_normal_return_possible(self):
        X = torch.empty((8, 0), dtype=torch.float64)
        y = torch.tensor([-1., 1.] * 4, dtype=torch.float64)
        native = DPALM_solver.ripALMSSN.ripALM
        guarded, _ = guard.guarded_method(native)
        # The old cap path did not print the offending final percentage.
        a, _ = self.run_case(X, y, native, cap=3)
        b, _ = self.run_case(X, y, guarded, cap=3)
        for name in ("w", "u", "z", "x"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)))
        with self.assertRaises(ZeroDivisionError):
            self.run_case(X, y, native)
        returned, output = self.run_case(X, y, guarded)
        self.assertEqual(returned.w.numel(), 0)
        self.assertIn("0 / 0 (0.00%)", output)
        self.assertLess(max(getattr(returned, name + "_history")[-1] for name in
            ("primal_fea1", "primal_fea2", "dual_fea1", "dual_fea2", "dual_fea3")), 1e-5)

    def test_expression_in_computation_instead_of_final_print_is_rejected(self):
        def not_a_print(w):
            return 100 * (w != 0).sum().item() / w.numel()
        with self.assertRaisesRegex(RuntimeError, "final print"):
            guard.guarded_method(not_a_print)


if __name__ == "__main__":
    unittest.main()
