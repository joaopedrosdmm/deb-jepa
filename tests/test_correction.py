import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from project_code.evaluate import compare_arms
from project_code.tfm import export, oof
from project_code.train import run_correction as c
from tests.test_tfm import fake_factory


class HeadTests(unittest.TestCase):
    def test_zero_initialised_head_returns_tabicls_prediction(self):
        torch.manual_seed(0)
        t = torch.randn(30, 10)
        pred, delta = c.Correction(10)(t)
        torch.testing.assert_close(pred, t)
        self.assertEqual(float(delta.abs().max()), 0.0)

    def test_masked_mse_ignores_unobserved_entries(self):
        pred, y = torch.zeros(2, 2), torch.tensor([[1.0, 100.0], [3.0, 100.0]])
        m = torch.tensor([[True, False], [True, False]])
        self.assertEqual(float(c.masked_mse(pred, y, m)), 5.0)

    def test_large_lambda_keeps_the_correction_near_zero(self):
        torch.manual_seed(0)
        t = torch.randn(80, 3)
        y = t + 1.0
        m = torch.ones_like(y, dtype=torch.bool)
        free, _ = c.train(t, y, m, 0.0, 0, 300)
        held, _ = c.train(t, y, m, 1e4, 0, 300)
        with torch.no_grad():
            self.assertLess(float(held(t)[1].abs().mean()), 0.05)
            self.assertGreater(float(free(t)[1].abs().mean()), 0.5)

    def test_epoch_zero_is_a_candidate_and_wins_when_training_only_hurts(self):
        torch.manual_seed(0)
        t = torch.randn(60, 3)
        m = torch.ones(60, 3, dtype=torch.bool)
        # Training targets pull away from t; the evaluation targets equal t, so any step hurts.
        model, (score, epoch) = c.train(t, t + 1.0, m, 0.0, 0, 30, t, t.clone(), m, patience=5)
        self.assertEqual((epoch, score), (0, 0.0))
        refit, _ = c.train(t, t + 1.0, m, 0.0, 0, epoch)
        with torch.no_grad():
            torch.testing.assert_close(refit(t)[0], t)

    def test_training_is_chosen_when_it_helps(self):
        torch.manual_seed(0)
        t = torch.randn(60, 3)
        m = torch.ones(60, 3, dtype=torch.bool)
        _, (score, epoch) = c.train(t, t + 1.0, m, 0.0, 0, 30, t, t + 1.0, m, patience=5)
        self.assertGreater(epoch, 0)
        self.assertLess(score, 1.0)

    def test_select_uses_an_inner_split_of_the_given_rows(self):
        torch.manual_seed(0)
        t = torch.randn(50, 2)
        y, m = t.clone(), torch.ones(50, 2, dtype=torch.bool)
        best, rows, start = c.select(t, y, m, seed=1, lambdas=(0.0, 1.0), max_epochs=5)
        self.assertEqual([r["lambda"] for r in rows], [0.0, 1.0])
        self.assertEqual(start, 0.0)
        self.assertIn(best, rows)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data/trainval.npz"
        export.export(cls.data)
        with patch("builtins.print"):
            oof.run("tabicl", 7, cls.data, cls.root / "oof-seed-7", device="cpu", factory=fake_factory)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_smoke_never_predicts_validation(self):
        report = c.run(self.root / "oof-seed-7", 7, self.root / "runs/smoke", data=self.data, smoke=True)
        self.assertEqual(report["splits_predicted"], ["smoke"])
        self.assertEqual(report["training_species"], 200)
        self.assertEqual(len(report["lambda_search"]), 1)

    def test_run_is_scorable_and_refuses_existing_output_or_another_seed(self):
        out = self.root / "runs/full"
        report = c.run(self.root / "oof-seed-7", 7, out, data=self.data, lambdas=(1.0,), max_epochs=3)
        self.assertEqual(report["splits_predicted"], ["val"])
        self.assertEqual(report["training_species"], 1647)
        self.assertTrue(np.isfinite(compare_arms.run_predictions(out, "val")["logQ"]))
        with self.assertRaisesRegex(ValueError, "already exists"):
            c.run(self.root / "oof-seed-7", 7, out, data=self.data)
        with self.assertRaisesRegex(ValueError, "seed"):
            c.run(self.root / "oof-seed-7", 8, self.root / "runs/other", data=self.data, smoke=True)
        self.assertFalse((self.root / "runs/other").exists())


if __name__ == "__main__":
    unittest.main()
