import math
import unittest

import numpy as np

import experiment_protocol as protocol
from DPALM_solver import select_alm_settings


class ProtocolTests(unittest.TestCase):
    def test_risk_parameter_mapping(self):
        self.assertEqual(protocol.risk_parameter("superquantile"), 0.85)
        self.assertEqual(protocol.risk_parameter("esrm"), 1.0)
        self.assertEqual(protocol.risk_parameter("extremile"), 2.0)
        self.assertAlmostEqual(1.0 - 0.85, 0.15)

    def test_lambda_scale_uses_n_and_loss_factor(self):
        X = np.array([[1.0, -2.0], [3.0, 4.0]])
        y = np.array([-1.0, 1.0])
        correlation = np.max(np.abs(X.T @ y))
        self.assertAlmostEqual(
            protocol.lambda_scale(X, y, "binary_cross_entropy"),
            0.5 * correlation / 2.0,
        )
        self.assertAlmostEqual(
            protocol.lambda_scale(X, y, "hinge"), correlation / 2.0
        )

    def test_objective_metrics(self):
        self.assertAlmostEqual(protocol.objective_change_denominator(10, -2.0), 2.1)
        self.assertAlmostEqual(
            protocol.relative_objective_difference(4.0, 3.0), 1.0 / 5.0
        )

    def test_formal_grids(self):
        self.assertEqual(protocol.synthetic_dimensions(9), (2250, 45000))
        self.assertEqual(len(protocol.SYNTHETIC_SEEDS), 5)
        self.assertEqual(protocol.SYNTHETIC_EXPECTED_FITS, 810)
        self.assertFalse(protocol.USE_FIXED_PENALTY_SCHEDULE)
        self.assertEqual(protocol.AS_SCREENING_TOL, 1e-6)
        self.assertEqual(protocol.TOL, 1e-5)
        self.assertEqual(len(protocol.as_synthetic_factors()), protocol.AS_PATH_POINTS)
        for loss in protocol.LOSSES:
            factors = protocol.as_real_factors(loss)
            self.assertEqual(len(factors), protocol.AS_PATH_POINTS)
            self.assertTrue(all(math.isfinite(value) and value > 0 for value in factors))

    def test_alm_starting_policy(self):
        hinge = select_alm_settings(250, 5000, "hinge", 0.1)
        smooth = select_alm_settings(250, 5000, "smoothed_hinge", 0.03)
        bce = select_alm_settings(250, 5000, "binary_cross_entropy", 0.03)
        self.assertEqual((hinge.rho0, hinge.beta0, hinge.rho_scale, hinge.scale_count),
                         (20.0, 5.0, 2.0, 1))
        for setting in (smooth, bce):
            self.assertEqual((setting.rho0, setting.beta0, setting.rho_scale, setting.scale_count),
                             (20.0, 5.0, 3.0, 2))
        self.assertFalse(any(setting.adaptive_beta_rho for setting in (hinge, smooth, bce)))
        bce_large = select_alm_settings(500, 50000, "binary_cross_entropy", 0.03, 1.0)
        smooth_large = select_alm_settings(500, 50000, "smoothed_hinge", 0.05, 1.0)
        self.assertTrue(bce_large.adaptive_beta_rho)
        self.assertTrue(smooth_large.adaptive_beta_rho)


if __name__ == "__main__":
    unittest.main()
