import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from project_code.evaluate import compare_arms
from project_code.tfm import export, run_relmean as r


def taxon(genus, family="F", order="O", cls="C", phylum="P"):
    return [genus, family, order, cls, phylum]


class ShrinkageTests(unittest.TestCase):
    """Hand examples; columns are RANKS (genus, family, order, class, phylum)."""

    def setUp(self):
        self.tax = np.array([taxon("A"), taxon("A"), taxon("B"), taxon("C", family="G")], dtype=str)
        self.y = np.array([[1.0], [3.0], [10.0], [100.0]])
        self.m = np.ones((4, 1), dtype=bool)

    def test_k_zero_gives_the_lowest_shared_rank_mean(self):
        query = np.array([taxon("A"), taxon("Z"), taxon("Z", family="Q")], dtype=str)
        pred = r.shrunk_means(self.tax, self.y, self.m, query, k=0)
        np.testing.assert_allclose(pred[:, 0], [2.0, (1 + 3 + 10) / 3, (1 + 3 + 10 + 100) / 4])

    def test_large_k_pulls_the_genus_mean_to_its_parent(self):
        query = np.array([taxon("A")], dtype=str)
        pred = r.shrunk_means(self.tax, self.y, self.m, query, k=1e9)
        np.testing.assert_allclose(pred[0, 0], (1 + 3 + 10 + 100) / 4, rtol=1e-6)

    def test_finite_k_is_the_weighted_formula(self):
        query = np.array([taxon("A")], dtype=str)
        k = 2.0
        root = 114 / 4
        phylum = (114 + k * root) / (4 + k)  # phylum, class and order hold all 4 rows
        cls = (114 + k * phylum) / (4 + k)
        order = (114 + k * cls) / (4 + k)
        family = (14 + k * order) / (3 + k)  # family F: rows 0-2
        expected = (4 + k * family) / (2 + k)  # genus A: rows 0-1
        pred = r.shrunk_means(self.tax, self.y, self.m, query, k=k)
        np.testing.assert_allclose(pred[0, 0], expected)

    def test_equal_genus_names_in_different_families_are_different_groups(self):
        query = np.array([taxon("A", family="G")], dtype=str)
        pred = r.shrunk_means(self.tax, self.y, self.m, query, k=0)
        np.testing.assert_allclose(pred[0, 0], 100.0)  # family G, not genus A of family F

    def test_leave_one_out_never_uses_a_rows_own_value(self):
        base = r.shrunk_means(self.tax, self.y, self.m, self.tax, k=1.5, exclude_self=True)
        for i in range(len(self.y)):
            changed = self.y.copy()
            changed[i] = 1e6
            again = r.shrunk_means(self.tax, changed, self.m, self.tax, k=1.5, exclude_self=True)
            self.assertAlmostEqual(again[i, 0], base[i, 0])

    def test_unobserved_rows_are_ignored(self):
        m = self.m.copy()
        m[1] = False
        query = np.array([taxon("A")], dtype=str)
        pred = r.shrunk_means(self.tax, self.y, m, query, k=0)
        self.assertEqual(pred[0, 0], 1.0)

    def test_closest_level(self):
        query = np.array([taxon("A"), taxon("Z"), taxon("Z", family="Q"), taxon("Z", "Q", "Q", "Q", "Q")], dtype=str)
        np.testing.assert_array_equal(r.closest_level(self.tax, query), [0, 1, 2, 5])
        np.testing.assert_array_equal(r.closest_level(self.tax, self.tax, exclude_self=True), [0, 0, 1, 2])

    def test_size_on_recovers_an_exact_size_trend(self):
        rng = np.random.default_rng(0)
        tax = np.array([taxon(g) for g in "AABBCC"], dtype=str)
        w = rng.normal(size=6)
        y = (0.5 + 2.0 * w)[:, None]
        query_w = np.array([3.0])
        pred = r.predict(tax, w, y, np.ones_like(y, dtype=bool), np.array([taxon("A")], dtype=str), query_w,
                         {"k": 1, "size": "on"})
        np.testing.assert_allclose(pred[0, 0], 0.5 + 2.0 * 3.0)

    def test_features_are_out_of_fold_for_training_rows(self):
        choice = {"k": 0, "size": "off"}
        feats = r.features(self.tax, np.zeros(4), self.y, self.m, self.tax[:1], np.zeros(1), choice, folds=2, seed=0)
        ids = r.oof_mod.fold_ids(4, 2, 0)
        for f in range(2):
            fit, held = ids != f, ids == f
            np.testing.assert_array_equal(feats["train"][0][held],
                                          r.predict(self.tax[fit], np.zeros(fit.sum()), self.y[fit], self.m[fit],
                                                    self.tax[held], np.zeros(held.sum()), choice))
            np.testing.assert_array_equal(feats["train"][1][held], r.closest_level(self.tax[fit], self.tax[held]))
        self.assertEqual(feats["val"][0][0, 0], 2.0)  # a validation query sees both congeners

    def test_training_features_ignore_every_label_of_the_rows_fold(self):
        choice = {"k": 1, "size": "on"}
        w = np.array([0.1, -0.3, 0.8, 1.2])
        base = r.features(self.tax, w, self.y, self.m, self.tax[:1], w[:1], choice, folds=2, seed=0)
        ids = r.oof_mod.fold_ids(4, 2, 0)
        for f in range(2):
            changed = self.y.copy()
            changed[ids == f] += 1000.0
            again = r.features(self.tax, w, changed, self.m, self.tax[:1], w[:1], choice, folds=2, seed=0)
            np.testing.assert_allclose(again["train"][0][ids == f], base["train"][0][ids == f])


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name) / "data/trainval.npz"
        export.export(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_search_sees_training_species_only(self):
        seen = []

        def fake_cv(tax, logw, y, m, choice, data, types, scaler, folds=r.CV_FOLDS, seed=r.CV_SEED):
            seen.append((len(y), len(data["output"]), folds))
            return float(choice["k"])

        with mock.patch.object(r, "cv_logq", fake_cv):
            report = r.run(42, self.data, Path(self.tmp.name) / "runs/search", grid=r.GRID[:3])
        self.assertEqual(seen, [(1647, 1647, 10)] * 3)
        self.assertEqual(report["chosen"], {"k": 0, "size": "off"})
        self.assertEqual(sum(report["validation_closest_level"].values()), 353)

    def test_run_is_scorable_deterministic_and_refuses_existing_output(self):
        a, b = Path(self.tmp.name) / "runs/a", Path(self.tmp.name) / "runs/b"
        report = r.run(42, self.data, a, grid=r.GRID[:1], folds=2)
        r.run(43, self.data, b, grid=r.GRID[:1], folds=2)
        self.assertFalse(report["test_scored"])
        self.assertEqual(report["splits_predicted"], ["val"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            r.run(42, self.data, a, grid=r.GRID[:1], folds=2)
        sa, sb = compare_arms.run_predictions(a, "val"), compare_arms.run_predictions(b, "val")
        self.assertTrue(np.isfinite(sa["logQ"]))
        self.assertEqual(sa["logQ"], sb["logQ"])
        with self.assertRaisesRegex(ValueError, "scored only with final_test"):
            compare_arms.run_predictions(a, "test")

    def test_smoke_never_predicts_validation(self):
        report = r.run(42, self.data, Path(self.tmp.name) / "runs/smoke", smoke=True)
        self.assertEqual(report["splits_predicted"], ["smoke"])
        self.assertEqual(report["training_species"], 200)
        self.assertEqual(len(report["hyperparameter_search"]), 1)
        self.assertTrue(np.isfinite(report["hyperparameter_search"][0]["cv_logQ"]))


if __name__ == "__main__":
    unittest.main()
