from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ReleaseLayoutTests(unittest.TestCase):
    def test_public_entrypoints_are_present(self):
        for name in ("Test1_SynData.py", "Test2_RealData.py", "Test3_AS_Warm.py"):
            self.assertTrue((ROOT / name).is_file(), name)
        core = (ROOT / "as_path_core.py").read_text(encoding="utf-8")
        self.assertNotIn("def main(", core)
        self.assertNotIn("plot_data/as_comparison", core)

    def test_real_data_helpers_are_separate_from_the_old_experiment_driver(self):
        self.assertTrue((ROOT / "real_data.py").is_file())
        self.assertFalse((ROOT / "legacy_Test2_RealData.py").exists())
        sys.path.insert(0, str(ROOT))
        import real_data
        self.assertEqual(tuple(real_data.SPECS),
                         ("dexter", "Liver_GSE50579", "Breast_GSE45827"))

    def test_release_excludes_experiment_outputs(self):
        for name in ("results", "fig", "plot_fig"):
            self.assertFalse((ROOT / name).exists(), name)

    def test_frozen_protocol_is_embedded_and_backend_is_present(self):
        self.assertFalse((ROOT / "protocols/synthetic_scaled_n10_protocol.json").exists())
        sys.path.insert(0, str(ROOT))
        from Test1_SynData import FORMAL_PROTOCOL
        self.assertEqual(FORMAL_PROTOCOL["risks"],
                         {"superquantile": .85, "esrm": 1., "extremile": 2.})
        self.assertEqual(FORMAL_PROTOCOL["expected_fits"], 810)
        self.assertTrue((ROOT / "backend/pava_safeguarded_pilot.so").is_file())

    def test_runtime_modules_are_grouped_by_entrypoint(self):
        expected = {
            "common": ("experiment_runtime.py",),
            "synthetic": ("synthetic_runner.py",),
            "real": ("run_target_real_comparison.py",),
            "as_path": ("run_as_unified.py", "as_real_unified_rerun.py",
                        "as_synthetic_runner.py"),
        }
        for group, files in expected.items():
            for name in files:
                self.assertTrue((ROOT / "scripts" / group / name).is_file(), name)
        for name in ("experiment_runtime.py", "synthetic_runner.py",
                     "run_target_real_comparison.py", "run_as_unified.py"):
            self.assertFalse((ROOT / "scripts" / name).exists(), name)

    def test_development_diagnostics_are_not_in_the_release(self):
        for name in ("hinge_data_geometry_design.py", "scaled_common_classification_design.py",
                     "real_alm_validation_protocol.py", "target_risk_real_protocol.py",
                     "CITATION.bib"):
            self.assertFalse((ROOT / name).exists(), name)
        self.assertFalse((ROOT / "src/util/synthetic_data_v2.py").exists())
        for name in ("run_bce_policy_trace_pilot.py", "run_findstep_bracket_probe.py",
                     "run_synthetic_location_pilot.py", "run_safeguarded_location_experiments.py"):
            self.assertFalse(any((ROOT / "scripts").rglob(name)), name)


if __name__ == "__main__":
    unittest.main()
