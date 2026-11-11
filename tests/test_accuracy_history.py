from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from DPALM_solver import ripALMSSN
from src.util.calculate_acc import calculate_accuracy


class AccuracyHistoryTests(unittest.TestCase):
    def test_accuracy_supports_all_losses_and_signed_labels(self):
        X = torch.tensor([[1.0], [-1.0], [2.0], [-2.0]], dtype=torch.float64)
        w = torch.tensor([1.0], dtype=torch.float64)
        y = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
        for loss in ("binary_cross_entropy", "hinge", "smoothed_hinge"):
            self.assertEqual(calculate_accuracy(w, X, y, loss=loss), 1.0)

    def test_alm_tracks_accuracy_with_its_loss_history(self):
        torch.set_num_threads(1)
        X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
                         dtype=torch.float64)
        y = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
        solver = ripALMSSN(X, y, "erm", loss="hinge", l1_reg=0.1,
                           X_test=X, y_test=y)
        with redirect_stdout(StringIO()):
            solver.ripALM(max_iter=2, max_subiter=3, tol=0.0, objtol=0.0,
                          rho0=20.0, beta0=5.0, verbose=False)
        self.assertEqual(len(solver.train_acc_array), len(solver.train_losses))
        self.assertEqual(len(solver.test_acc_array), len(solver.test_losses))

    def test_admm_tracks_accuracy_at_each_iteration(self):
        torch.set_num_threads(1)
        X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
                         dtype=torch.float64)
        y = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
        solver = ripALMSSN(X, y, "erm", loss="hinge", l1_reg=0.1,
                           X_test=X, y_test=y)
        result = solver.ADMM_loop(max_iter=3, tol=0.0, objtol=0.0,
                                  rho=1.0, verbose=False)
        self.assertEqual(len(result[4]), len(result[3]))
        self.assertEqual(len(result[7]), len(result[3]))
        self.assertEqual(len(result[3]), 3)


if __name__ == "__main__":
    unittest.main()
