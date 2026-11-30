import json
import tempfile
import unittest
from pathlib import Path

import experiment_protocol as protocol
from Test1_SynData import FORMAL_PROTOCOL
from reporting.common import write_csv
from reporting.generate_as_table import DATASET_ORDER, build_table as build_as_table, summarize as summarize_as
from reporting.generate_real_table import DATASET_LABELS, build_table as build_real_table
from reporting.summarize_synthetic import build_summary, make_figure
from reporting.validate_outputs import _check_as_task_identity
from scripts.as_path.as_synthetic_runner import check_formal_alignment


class ReportingContractTests(unittest.TestCase):
    def test_synthetic_timeout_aggregation_and_pdf(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for case in protocol.SYNTHETIC_CASES:
                for seed in protocol.SYNTHETIC_SEEDS:
                    for loss in protocol.LOSSES:
                        for risk, _ in protocol.RISKS:
                            for method in ("ALM", "ADMM"):
                                timed_out = (case, seed, loss, risk, method) == (
                                    1, protocol.SYNTHETIC_SEEDS[0], protocol.LOSSES[0],
                                    "superquantile", "ADMM")
                                rows.append(dict(
                                    case=case, seed=seed, loss=loss, weight_function=risk,
                                    method=method,
                                    status="timeout" if timed_out else "finished",
                                    elapsed_seconds="" if timed_out else ("2" if method == "ALM" else "4"),
                                    final_objective="" if timed_out else ("1" if method == "ALM" else "1.5"),
                                ))
            write_csv(root / "results.csv", rows)
            summary = build_summary(root)
            lookup = {(row["case"], row["loss"], row["weight_function"]): row for row in summary}
            timed = lookup[(1, protocol.LOSSES[0], "superquantile")]
            self.assertEqual(timed["alm_time_mean"], 2.0)
            self.assertIsNone(timed["admm_time_mean"])
            self.assertTrue(timed["admm_time_omitted"])
            self.assertEqual(timed["admm_timeout_count"], 1)
            self.assertAlmostEqual(timed["relative_objective_difference_mean"], 0.2)
            complete = lookup[(1, protocol.LOSSES[0], "esrm")]
            self.assertEqual(complete["admm_time_mean"], 4.0)

            figure = root / "figure.pdf"
            make_figure(summary, figure)
            self.assertGreater(figure.stat().st_size, 1000)

    def test_real_table_template_uses_paired_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for dataset in DATASET_LABELS:
                for loss in protocol.LOSSES:
                    for risk, _ in protocol.RISKS:
                        for factor in protocol.REAL_FACTORS[loss]:
                            for method in ("ALM", "ADMM"):
                                rows.append(dict(
                                    dataset=dataset, loss=loss, weight_function=risk,
                                    factor=factor, method=method, elapsed_seconds=1.25,
                                    outer_iterations=2, total_inner_iterations=3,
                                    iterations=4, final_objective=1 if method == "ALM" else 2,
                                    final_kkt=1e-6, nnz=7,
                                ))
            write_csv(root / "results.csv", rows)
            table = build_real_table(root)
            self.assertIn(r"\label{tab:real-data-comparison}", table)
            self.assertIn("3.3e-01", table)
            self.assertIn("2(3)/4", table)

    def test_as_table_averages_all_seed_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for seed_index, seed in enumerate(protocol.AS_SYNTHETIC_SEEDS):
                for loss in protocol.LOSSES:
                    for risk, _ in protocol.RISKS:
                        for index in range(protocol.AS_PATH_POINTS):
                            rows.append(dict(
                                dataset="Syn1", loss=loss, weight_function=risk,
                                seed=seed, lambda_index=index + 1,
                                AS_seconds=seed_index + 1, Warm_seconds=2, Cold_seconds=4,
                            ))
            write_csv(root / "path_points.csv", rows)
            summary = summarize_as(root, ("Syn1",))
            self.assertEqual(len(summary), 9)
            self.assertEqual(summary[0]["path_rows"], 120)
            self.assertEqual(summary[0]["AS_mean_seconds"], 2.0)
            self.assertEqual(summary[0]["AS_speedup_vs_Cold"], 2.0)

            table_data = [dict(
                dataset=dataset, loss=loss, weight_function=risk,
                AS_mean_seconds=1.0, Warm_mean_seconds=2.0,
                Cold_mean_seconds=3.4, AS_speedup_vs_Cold=3.4,
            ) for dataset in DATASET_ORDER for loss in protocol.LOSSES
                for risk, _ in protocol.RISKS]
            table = build_as_table(table_data)
            self.assertIn(r"\label{tab:as-comparison}", table)
            self.assertIn("1.00(3x)", table)

    def test_as_synthetic_reference_is_optional_but_audit_is_complete(self):
        independent = check_formal_alignment()
        self.assertEqual(independent["source"], "independent_as_synthetic_generator")
        self.assertFalse(independent["reference_checked"])
        self.assertFalse(independent["test1_reference_required"])

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config.json").write_text(json.dumps(dict(
                expected_fits=protocol.SYNTHETIC_EXPECTED_FITS,
                seeds=list(protocol.SYNTHETIC_SEEDS),
                objective_scale=protocol.OBJECTIVE_SCALE,
                lambda_basis=protocol.LAMBDA_BASIS,
                formal_protocol=FORMAL_PROTOCOL,
            )))
            (root / "completion.json").write_text(json.dumps(dict(
                finished=True, completed=protocol.SYNTHETIC_EXPECTED_FITS,
            )))
            rows = [dict(case=case, seed=seed, loss=loss, weight_function=risk,
                         method=method)
                    for case in protocol.SYNTHETIC_CASES
                    for seed in protocol.SYNTHETIC_SEEDS
                    for loss in protocol.LOSSES
                    for risk, _ in protocol.RISKS
                    for method in ("ALM", "ADMM")]
            write_csv(root / "results.csv", rows)
            alignment = check_formal_alignment(root)
            self.assertEqual(alignment["checked_fits"], protocol.SYNTHETIC_EXPECTED_FITS)

            write_csv(root / "results.csv", rows[:-1])
            with self.assertRaises(RuntimeError):
                check_formal_alignment(root)

    def test_as_task_id_must_match_report_group_fields(self):
        task_id = "Syn1_binary_cross_entropy_superquantile_seed217"
        expected = {task_id: dict(
            dataset="Syn1", loss="binary_cross_entropy",
            weight_function="superquantile", seed=217,
        )}
        errors = []
        _check_as_task_identity(dict(
            id=task_id, dataset="Syn2", loss="binary_cross_entropy",
            weight_function="superquantile", seed=217,
        ), expected, errors, "AS path")
        self.assertEqual(len(errors), 1)
        self.assertIn("dataset", errors[0])


if __name__ == "__main__":
    unittest.main()
