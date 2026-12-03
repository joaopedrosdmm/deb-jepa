import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from project_code.evaluate import compare_arms as ca
from project_code.evaluate.prediction_error import evaluate_parameter_predictions_on_data
from project_code.train import run_baseline as runner


def fake_run(log_pred, log_true, species, device="cpu", mode="full", seed=42):
    return {"run": f"fake-{seed}", "mode": mode, "device": device, "seed": seed, "species": species,
            "log_pred": log_pred, "log_true": log_true}


class ScoringTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.truth = rng.normal(size=(60, 9))
        self.truth[rng.random((60, 9)) < 0.2] = np.nan  # ineligible entries
        self.pred = self.truth + rng.normal(scale=0.5, size=self.truth.shape)
        self.species = [f"s{i}" for i in range(60)]
        self.keep = np.ones(60, dtype=bool)

    def test_identical_arms_tie_with_zero_gap(self):
        runs = [fake_run(self.pred, self.truth, self.species)]
        s = ca.arm_summary(runs, runs, self.keep)
        self.assertEqual(s["seed_averaged_gap"], 0.0)
        self.assertEqual((s["gap_ci95"]["low"], s["gap_ci95"]["high"]), (0.0, 0.0))
        self.assertEqual(s["verdict"], "tie")

    def test_uniformly_lower_error_is_better(self):
        ref = [fake_run(self.pred, self.truth, self.species)]
        better = [fake_run(self.truth + 0.5 * (self.pred - self.truth), self.truth, self.species)]
        s = ca.arm_summary(better, ref, self.keep)
        self.assertLess(s["seed_averaged_gap"], 0)
        self.assertEqual(s["verdict"], "better")
        self.assertEqual(ca.arm_summary(ref, better, self.keep)["verdict"], "worse")

    def test_bootstrap_resamples_the_same_species_for_both_arms(self):
        err = np.abs(self.pred - self.truth)
        ci = ca.paired_bootstrap(err + 0.25, err, n_boot=300)
        # Unshared indices would spread the CI; shared ones give the constant shift exactly.
        self.assertAlmostEqual(ci["low"], 0.25, places=12)
        self.assertAlmostEqual(ci["high"], 0.25, places=12)

    def test_seed_average_is_taken_in_log_space(self):
        a = fake_run(self.truth + 0.3, self.truth, self.species, seed=42)
        b = fake_run(self.truth - 0.3, self.truth, self.species, seed=43)
        s = ca.arm_summary([a, b], None, self.keep)
        self.assertAlmostEqual(s["seed_averaged_logQ"], 0.0, places=12)
        self.assertAlmostEqual(s["per_seed_mean"], 0.3, places=12)

    def test_species_exclusion_removes_rows(self):
        keep = self.keep.copy()
        keep[[3, 7]] = False
        s = ca.arm_summary([fake_run(self.pred, self.truth, self.species)], None, keep)
        self.assertEqual(s["species"], 58)
        self.assertAlmostEqual(s["seed_averaged_logQ"], ca.logq(np.abs(self.pred - self.truth)[keep]), places=12)

    def test_comparability_guards(self):
        a = fake_run(self.pred, self.truth, self.species)
        with self.assertRaisesRegex(ValueError, "species IDs"):
            ca.check_comparable([a, fake_run(self.pred, self.truth, self.species[::-1])])
        shifted = self.truth.copy()
        shifted[0, 0] = 99.0
        with self.assertRaisesRegex(ValueError, "true values"):
            ca.check_comparable([a, fake_run(self.pred, shifted, self.species)])
        with self.assertRaisesRegex(ValueError, "devices"):
            ca.check_comparable([a, fake_run(self.pred, self.truth, self.species, device="cuda")])
        # Foundation-model runs are a separate recipe family and may use another device.
        ca.check_comparable([a, fake_run(self.pred, self.truth, self.species, device="cuda", mode="tfm")])


class OutputGuardTests(unittest.TestCase):
    def test_test_split_needs_final_test_flag_and_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "final-test"):
                ca.guard_output(Path(tmp) / "new", "test", False)
            with self.assertRaisesRegex(ValueError, "directly under"):
                ca.guard_output(Path(tmp) / "new", "test", True)
            with self.assertRaisesRegex(ValueError, "only to --split test"):
                ca.guard_output(Path(tmp) / "new", "val", True)

    def test_existing_output_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "already exists"):
                ca.guard_output(Path(tmp), "val", False)

    def test_library_refuses_test_split_without_final_test(self):
        # Checked before any run directory is read, so no runs are needed.
        with self.assertRaisesRegex(ValueError, "scored only with final_test"):
            ca.run_predictions("does-not-exist", "test")
        with self.assertRaisesRegex(ValueError, "scored only with final_test"):
            ca.compare("E0", ["E1"], [42], split="test")

    def test_arm_configs_name_the_same_arms(self):
        val = json.loads(ca.ARMS_CONFIG.read_text())
        final = json.loads((runner.ROOT / "configs/arms-final-test.json").read_text())
        self.assertEqual(val.keys(), final.keys())
        self.assertTrue(all(final[a].startswith("results/TFM-final/") for a in final if a.startswith("TFM-")))
        self.assertEqual({a: p for a, p in val.items() if not a.startswith("TFM-")},
                         {a: p for a, p in final.items() if not a.startswith("TFM-")})


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        config = json.loads((runner.ROOT / "configs/hc_initnet.json").read_text())
        cls.types, cls.tensors, _, cls.scalers, _ = runner.prepare(runner.ROOT / config["dataset"], 1)
        torch.manual_seed(0)
        cls.model = runner.make_model(config["training"], cls.types, cls.scalers).eval()

    def test_logq_matches_training_metric(self):
        data = self.tensors["val"]
        expected = evaluate_parameter_predictions_on_data(data, self.types, self.model).loc["log_accuracy_ratio"]
        log_pred, log_true = ca.log_parameters(self.model.predict(data["input"]), data["output"], data, self.types)
        self.assertAlmostEqual(ca.logq(np.abs(log_pred - log_true)), float(expected.mean()), delta=1e-9)

    def test_clipping_caps_bounded_outputs_and_counts_them(self):
        y = torch.full((5, len(self.types["output"]["all"])), 50.0)
        clipped_y, count = ca.clip_bounded(y, self.types, self.scalers["output"])
        bounded = [i for i, c in enumerate(self.types["output"]["all"])
                   if c in self.types["output"]["bounded01"] and c in self.types["output"]["log"]]
        self.assertEqual(count, 5 * len(bounded))
        params = self.scalers["output"].inverse_transform(clipped_y)
        self.assertTrue((params[:, bounded] < 1).all())
        unbounded = [i for i in range(y.shape[1]) if i not in bounded]
        self.assertTrue(torch.equal(clipped_y[:, unbounded], y[:, unbounded]))


@unittest.skipUnless((runner.ROOT / "results/E0/seed-42/checkpoint.pt").exists(), "E0 seed 42 not present")
class RecordedRunTests(unittest.TestCase):
    def test_e0_seed_42_reproduces_recorded_logq(self):
        r = ca.run_predictions(runner.ROOT / "results/E0/seed-42", "val")
        self.assertAlmostEqual(r["logQ"], r["recorded_logQ"], delta=ca.RECORD_TOLERANCE)
        self.assertEqual(len(r["species"]), r["log_pred"].shape[0])


if __name__ == "__main__":
    unittest.main()
