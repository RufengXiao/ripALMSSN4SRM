"""Small numerical smoke tests for the public AS path support."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from scripts.as_path import as_unified_solver_adapter as adapter
from scripts.as_path import as_synthetic_runner as aligned
from scripts.common import experiment_runtime as runtime
from src.util.safeguarded_pava import load as load_pava
from DPALM_solver import select_alm_settings, resolve_bce_newton_activation
from src.util.data_loader import calculate_l1_reg_max


class ReleaseTests(unittest.TestCase):
    def test_reference_geometry_check_is_portable(self):
        with tempfile.TemporaryDirectory() as temporary:
            reference = Path(temporary)
            (reference / "config.json").write_text("{}")
            self.assertEqual(aligned.check_formal_alignment(reference)["checked_geometry"], [250, 5000])

    def test_shared_settings_are_used_at_full_dimension(self):
        for n, d in aligned.DATASETS.values():
            for loss in aligned.LOSSES:
                for risk, _ in aligned.RISKS:
                    selected = select_alm_settings(n, d, loss, .1, 1.)
                    supplied = dict(max_iter=100, max_subiter=selected.max_subiter,
                        tol=1e-5, objtol=1e-7, verbose=False,
                        rho0=selected.rho0, beta0=selected.beta0,
                        rho_scale=selected.rho_scale, beta_scale=selected.beta_scale,
                        scale_count=selected.scale_count,
                        adaptive_beta_rho=selected.adaptive_beta_rho,
                        adaptive_ratio_base=max(selected.beta0 / selected.rho0, .1),
                        adaptive_ratio_min=.1, adaptive_ratio_max=3.,
                        adaptive_ratio_up=1.25, adaptive_ratio_down=1.1)
                    actual = adapter.actual_arguments(supplied, loss, d, risk, "shared350")
                    expected = runtime.alm_arguments(n, d, loss, .1, 1.,
                        dict(alm_max_iter=350, tol=1e-5, objtol=1e-7))
                    expected["bce_newton_activation"] = resolve_bce_newton_activation(loss, d, None, risk)
                    self.assertEqual(actual, expected)

    def test_short_path_records_time_and_objective(self):
        torch.set_num_threads(1)
        extension = load_pava()
        X, y, _ = aligned.generate_training(8, 64, 987654321)
        X, y = torch.from_numpy(X), torch.from_numpy(y)
        upper = float(calculate_l1_reg_max(X, y, "superquantile", .85, "hinge"))
        task = dict(id="fixture", dataset="SynFixture", n=8, d=64, seed=987654321,
                    loss="hinge", weight_function="superquantile", weight_arg=.85,
                    arm="shared350", prefix_points=2)
        target = dict(l1_max=upper, l1_regs=[.1 * upper, .098 * upper])
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            details = adapter.run_path(X, y, task, target, extension, Path(temporary))
        self.assertEqual(len(details["points"]), 2)
        self.assertTrue(np.isfinite([p["Cold_objective"] for p in details["points"]]).all())
        self.assertTrue(np.isfinite([p["Cold_seconds"] for p in details["points"]]).all())


if __name__ == "__main__":
    unittest.main()
