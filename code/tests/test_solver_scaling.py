import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import DPALM_solver as module
import experiment_protocol as protocol
from scripts.common import experiment_runtime as runtime
from src.util.safeguarded_pava import load


class SolverScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime.configure_numeric(8)
        module.run_PAVA = load().run_PAVA
        generator = torch.Generator().manual_seed(217)
        cls.X = torch.randn(12, 8, generator=generator, dtype=torch.float64)
        cls.y = torch.where(torch.arange(12) % 2 == 0, 1., -1.).double()

    def make_solver(self, loss="binary_cross_entropy", risk="extremile", scale=12, **kwargs):
        return module.ripALMSSN(self.X, self.y, risk, protocol.risk_parameter(risk),
                               loss=loss, l1_reg=.03, objective_multiplier=scale,
                               X_test=self.X, y_test=self.y, **kwargs)

    def test_objective_and_all_kkt_residuals_match_normalized_problem(self):
        generator = torch.Generator().manual_seed(42)
        w, u, z, xi1, xi2 = [torch.randn(size, generator=generator, dtype=torch.float64) * .1
                             for size in (8, 12, 12, 8, 12)]
        for loss in protocol.LOSSES:
            for risk, _ in protocol.RISKS:
                with self.subTest(loss=loss, risk=risk):
                    normalized = self.make_solver(loss, risk, scale=1)
                    scaled = self.make_solver(loss, risk)
                    DTu = normalized.D.T @ u
                    expected = normalized.fea_compute(w, u, z, xi1, xi2, DTu)
                    actual = scaled.normalized_residuals(w, 12*u, z, 12*xi1, 12*xi2, 12*DTu)
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                    objective = scaled.objective.get_arrogate_loss(w)
                    internal = float(scaled.f(scaled.D @ w) + scaled.g(w))
                    self.assertAlmostEqual(objective, internal / 12, places=12)

    def test_internal_paths_and_warm_states_preserve_scaled_algorithm(self):
        for method in ("ALM", "ADMM"):
            with self.subTest(method=method), contextlib.redirect_stdout(io.StringIO()):
                scaled = self.make_solver()
                native = module.ripALMSSN(self.X, self.y, "extremile", 2.,
                                          loss="binary_cross_entropy", l1_reg=12*.03)
                native.sigma_array = native.sigma_array * 12
                native.sigma_array_cpu = native.sigma_array.cpu().contiguous()
                native.objective.sigmas = native.objective.sigmas * 12
                if method == "ALM":
                    kwargs = dict(max_iter=4, max_subiter=15, tol=1e-14, objtol=0,
                                  rho0=20., beta0=5., verbose=False, fixed_penalty_schedule=False)
                    native.ripALM(**kwargs)
                    scaled.ripALM(**kwargs)
                    self.assertEqual(native.ssn_num_history, scaled.ssn_num_history)
                    self.assertEqual(native.line_search_history, scaled.line_search_history)
                    # u and the auxiliary x are handed directly to another
                    # internally scaled solver; neither is normalized twice.
                    warm = self.make_solver(u0=scaled.u, w0=scaled.w, z0=scaled.z)
                    warm.ripALM(**kwargs, x0=scaled.x)
                    control = self.make_solver(u0=native.u, w0=native.w, z0=native.z)
                    control.ripALM(**kwargs, x0=native.x)
                    torch.testing.assert_close(warm.w, control.w, atol=0, rtol=0)
                else:
                    kwargs = dict(max_iter=50, tol=1e-14, objtol=0, rho=1., verbose=False)
                    native.ADMM_loop(**kwargs)
                    scaled.ADMM_loop(**kwargs)
                    self.assertEqual(scaled.ADMM_iterations, 50)
                    self.assertEqual(scaled.convergence_monitor_history[-1]["iteration"], 45)
                    report = runtime.solver_measurements(scaled, 50, 1e-5)
                    self.assertEqual(report["residuals_iteration"], 50)
                    self.assertEqual(report["last_stopping_check_iteration"], 45)
                for field in ("w", "u", "z"):
                    torch.testing.assert_close(getattr(scaled, field), getattr(native, field), atol=0, rtol=0)

    def test_restored_safeguard_and_shared_parameter_scale(self):
        resolve = module.resolve_bce_newton_activation
        self.assertEqual(resolve("binary_cross_entropy", 20000, None, "extremile"), .5)
        self.assertEqual(resolve("binary_cross_entropy", 20000, None, "superquantile"), 0.)
        self.assertEqual(resolve("binary_cross_entropy", 19999, None, "extremile"), 0.)
        config = dict(alm_max_iter=350, tol=1e-5, objtol=1e-7)
        actual = runtime.alm_arguments(1000, 20000, "binary_cross_entropy", .003, .1,
                                       config, objective_multiplier=1000)
        expected = runtime.alm_arguments(1000, 20000, "binary_cross_entropy", 3., 100., config)
        self.assertEqual(actual, expected)
        self.assertTrue(actual["adaptive_beta_rho"])
        self.assertEqual(actual["beta0"], .5 * actual["rho0"])

    def test_both_as_adapters_keep_normalized_paths_and_duals(self):
        from scripts.as_path import as_unified_solver_adapter as synthetic
        from scripts.as_path import as_real_unified_adapter as real
        for adapter, factors in ((synthetic, protocol.as_synthetic_factors()),
                                 (real, protocol.as_real_factors("binary_cross_entropy"))):
            with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
                directory = Path(temporary)
                upper = protocol.lambda_scale(self.X, self.y, "binary_cross_entropy")
                task = dict(arm="shared350", prefix_points=2, dataset="SynSmoke", seed=217,
                            loss="binary_cross_entropy", weight_function="extremile", weight_arg=2.)
                details = adapter.run_path(self.X, self.y, task,
                    dict(l1_regs=[f * upper for f in factors], l1_max=upper), load(), directory)
                self.assertEqual(len(details["points"]), 2)
                models = np.load(directory / "model_paths.npz")
                for point in details["points"]:
                    self.assertTrue(np.isfinite(point["AS_final_kkt"]))
                    self.assertTrue(point["AS_screening_converged"])
                    self.assertLess(abs(point["AS_vs_Cold_signed_gap"]), 1e-5)
                # The first AS solve has all features. Later points reset
                # the active set to the preceding support by the original rule.
                np.testing.assert_allclose(models["AS_U"][:, 0], models["Cold_U"][:, 0],
                                           atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(models["AS_U"], models["Cold_U"], atol=1e-5, rtol=1e-5)
                records = [json.loads(line) for line in (directory / "solver_calls.jsonl").read_text().splitlines()]
                for record in records:
                    self.assertEqual(record["objective_multiplier"], 12.)
                    self.assertAlmostEqual(record["internal_l1_reg"], 12 * record["l1_reg"])
                    self.assertIn(record["stop_reason"], ("kkt_converged", "objtol_converged"))
                    self.assertEqual(record["stopping_objective_scale"], "normalized_mean")


if __name__ == "__main__":
    unittest.main()
