import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from project_code.algorithms.taxonomic_1nn import TaxonomicKNNRegressor
from project_code.evaluate import compare_arms
from project_code.tfm import export, run_taxo1nn as r
from project_code.train import run_baseline as readiness


class Taxo1nnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name) / "data/trainval.npz"
        export.export(cls.data)
        with np.load(cls.data, allow_pickle=False) as saved:
            cls.saved = dict(saved)
        cls.frames, cls.types = r.load_taxo()
        cls.encoder = r.make_encoder(cls.frames["train"], cls.types)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def matrix(self, frame):
        cols = self.types["input"]["all"]
        x = self.encoder.transform(frame)[cols].astype(float).to_numpy()
        x[:, cols.index("Wwi")] = np.log(x[:, cols.index("Wwi")])
        return x

    def test_loader_reads_train_and_val_only_and_matches_d0_species(self):
        self.assertEqual(set(self.frames), {"train", "val"})
        self.assertEqual(set(self.frames["train"].index), set(self.saved["species_train"].tolist()))
        self.assertEqual(set(self.frames["val"].index), set(self.saved["species_val"].tolist()))

    def test_fast_distance_equals_diogos_loops(self):
        q = self.matrix(r.remove_estimated_values(self.frames["val"].iloc[:30], self.types))
        x = self.matrix(self.frames["train"].iloc[:80])
        for choice in (r.GRID[0], {"ultimate_weight_factor": 0.688, "deb_model_factor": 0.4}):
            kw = dict(col_types=self.types, taxonomy_encoder=self.encoder, n_neighbors=1,
                      use_scaling_relationships=True, **choice)
            slow, fast = TaxonomicKNNRegressor(**kw), r.FastTaxonomicKNNRegressor(**kw)
            self.assertTrue(np.array_equal(slow._compute_distance_matrix(q, x), fast._compute_distance_matrix(q, x)))
            self.assertTrue(np.array_equal(slow._compute_distance_matrix(x, x, "train"),
                                           fast._compute_distance_matrix(x, x, "train")))

    def test_estimated_values_are_removed_and_never_change_predictions(self):
        val = self.frames["val"].iloc[:25]
        blanked = r.remove_estimated_values(val, self.types)
        for col in self.types["output"]["all"]:
            estimated = val[f"estim_{col}"].astype(bool)
            self.assertTrue(blanked.loc[estimated, col].isna().all())
            self.assertTrue((blanked.loc[~estimated, col] == val.loc[~estimated, col]).all())
        model = r.fit(self.frames["train"].iloc[:300], self.types, self.encoder, r.GRID[0])
        poisoned = val.copy()
        for col in self.types["output"]["all"]:
            estimated = poisoned[f"estim_{col}"].astype(bool)
            poisoned.loc[estimated, col] = poisoned.loc[estimated, col] * 7.0
        a = r.predict_parameters(model, val, self.types, self.encoder)
        b = r.predict_parameters(model, poisoned, self.types, self.encoder)
        self.assertTrue(np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True))

    def test_true_parameters_round_trip_to_the_scorers_truth(self):
        meta = json.loads(self.data.with_suffix(".json").read_text())
        e0_types, tensors, _, scalers, _ = readiness.prepare(Path(meta["dataset_directory"]), 1)
        species = self.saved["species_val"].tolist()
        truth = self.frames["val"].loc[species, self.types["output"]["all"]]
        mask = tensors["val"]["mask"].numpy().astype(bool)
        y_natural = r.to_outputs(truth, self.saved["output_columns"].tolist())
        np.testing.assert_allclose(y_natural[mask], tensors["val"]["output"].numpy()[mask], rtol=1e-6)
        y = torch.tensor(r.to_model_scale(y_natural, scalers["output"], mask, tensors["val"]["output"].dtype),
                         dtype=tensors["val"]["output"].dtype)
        y, _ = compare_arms.clip_bounded(y, e0_types, scalers["output"])
        log_pred, log_true = compare_arms.log_parameters(scalers["output"].inverse_transform(y),
                                                         tensors["val"]["output"], tensors["val"], e0_types)
        eligible = np.isfinite(log_true)
        self.assertLess(np.abs(log_pred[eligible] - log_true[eligible]).max(), 1e-5)

    def test_search_sees_training_species_only(self):
        seen = []

        def fake_evaluate(config, base_model, col_types, data, random_state, n_splits):
            seen.append((len(data["input"]), random_state, n_splits))
            import pandas as pd
            return pd.DataFrame({"logQ": [config["ultimate_weight_factor"]]})

        with mock.patch("project_code.train.calibrate_sklearn_model.evaluate_config", fake_evaluate):
            out = Path(self.tmp.name) / "runs/search"
            report = r.run(42, self.data, out, grid=r.GRID[:3], folds=10)
        self.assertEqual(seen, [(1647, r.CV_STATE, 10)] * 3)
        self.assertEqual(report["chosen"], {k: r.GRID[0][k] for k in r.GRID[0]})
        self.assertEqual(report["training_species"], 1647)

    def test_run_is_scorable_deterministic_and_refuses_existing_output(self):
        a, b = Path(self.tmp.name) / "runs/a", Path(self.tmp.name) / "runs/b"
        report = r.run(42, self.data, a, grid=r.GRID[:1], folds=2)
        r.run(43, self.data, b, grid=r.GRID[:1], folds=2)
        self.assertFalse(report["test_scored"])
        self.assertEqual(report["splits_predicted"], ["val"])
        self.assertEqual(sorted(report["taxonomy_files"]), sorted(r.TAXO_FILES))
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


if __name__ == "__main__":
    unittest.main()
