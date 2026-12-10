import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from project_code.evaluate import compare_arms
from project_code.tfm import export, oof, run_tfm
from project_code.train import run_baseline as readiness
from project_code.train import run_full, run_stack

CONFIG = json.loads((readiness.ROOT / "configs/hc_initnet.json").read_text())


class Memorizer:
    """1-nearest-neighbour regressor: predicts the label of the closest fitted row, so it leaks any label it saw."""
    fitted_rows = []
    fitted_labels = []

    def fit(self, x, y):
        Memorizer.fitted_rows.append(len(x))
        Memorizer.fitted_labels.append(np.asarray(y, dtype=np.float64).copy())
        self.x, self.y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        return self

    def predict(self, x):
        d = ((np.asarray(x, dtype=np.float64)[:, None, :] - self.x[None, :, :]) ** 2).sum(-1)
        return self.y[d.argmin(axis=1)]


def memorizer():
    return Memorizer(), lambda r: None


def toy(seed=0, n=40, outputs=3):
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(n, 4)), rng.normal(size=(n, outputs))
    m = rng.random((n, outputs)) > 0.2
    return x, y, m, rng.normal(size=(7, 4))


class FoldTests(unittest.TestCase):
    def test_folds_cover_every_row_once_and_are_seeded(self):
        ids = oof.fold_ids(1647, 5, 42)
        self.assertEqual(sorted(np.unique(ids)), [0, 1, 2, 3, 4])
        self.assertEqual(np.bincount(ids).tolist(), [330, 330, 329, 329, 329])
        np.testing.assert_array_equal(ids, oof.fold_ids(1647, 5, 42))
        self.assertFalse(np.array_equal(ids, oof.fold_ids(1647, 5, 43)))
        for bad in (1, 1648):
            with self.assertRaises(ValueError):
                oof.fold_ids(1647, bad, 42)

    def test_out_of_fold_feature_never_sees_its_own_label(self):
        x, y, m, x_val = toy()
        ids = oof.fold_ids(len(x), 5, 1)
        base, base_val, _, _ = oof.cross_fit(memorizer, x, y, m, {"val": x_val}, ids)
        for i in (0, 13, 39):
            changed = y.copy()
            changed[i] += 100.0
            got, got_val, _, _ = oof.cross_fit(memorizer, x, changed, m, {"val": x_val}, ids)
            np.testing.assert_array_equal(got[i], base[i])
        # The memorizer does pass labels on: some other row's feature moves when a label changes.
        changed = y + 100.0
        got, got_val, _, _ = oof.cross_fit(memorizer, x, changed, m, {"val": x_val}, ids)
        self.assertTrue(np.all(got != base))
        self.assertTrue(np.all(got_val["val"] != base_val["val"]))

    def test_each_fold_fits_on_the_observed_rows_of_the_other_folds(self):
        x, y, m, x_val = toy()
        ids = oof.fold_ids(len(x), 5, 1)
        Memorizer.fitted_rows, Memorizer.fitted_labels = [], []
        _, preds, rows, _ = oof.cross_fit(memorizer, x, y, m, {"val": x_val}, ids)
        expected = [int(m[ids != k, j].sum()) for k in range(5) for j in range(3)] + m.sum(axis=0).tolist()
        self.assertEqual(Memorizer.fitted_rows, expected)
        # Exactly the observed labels of the other folds, in order (not just the right count).
        want = [y[(ids != k) & m[:, j], j] for k in range(5) for j in range(3)] + [y[m[:, j], j] for j in range(3)]
        for got, exp in zip(Memorizer.fitted_labels, want):
            np.testing.assert_array_equal(got, exp)
        self.assertEqual(rows["all"], {j: int(m[:, j].sum()) for j in range(3)})
        # Validation features are the ordinary full fit, as in run_tfm.
        full, _, _, _, _ = run_tfm.fit_predict(memorizer, x, y, m, {"val": x_val})
        np.testing.assert_array_equal(preds["val"], full["val"])


class StackRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data/trainval.npz"
        export.export(cls.data)
        with patch("builtins.print"):
            cls.report = oof.run("tabicl", 7, cls.data, cls.root / "oof-seed-7", device="cpu", factory=memorizer)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_module_imports_without_foundation_model_packages(self):
        for name in ("tabpfn", "tabicl", "autogluon"):
            self.assertNotIn(name, sys.modules)

    def test_oof_file_has_every_train_and_val_species_once(self):
        frame = pd.read_csv(self.root / "oof-seed-7/oof.csv", index_col="species")
        with np.load(self.data, allow_pickle=False) as saved:
            train, val = list(saved["species_train"]), list(saved["species_val"])
        self.assertEqual(list(frame.index), train + val)
        self.assertEqual(frame["split"].value_counts().to_dict(), {"train": 1647, "val": 353})
        self.assertEqual(sorted(frame.loc[frame["split"] == "train", "fold"].unique()), [0, 1, 2, 3, 4])
        self.assertEqual(list(frame.columns[2:]), [f"st_{j}" for j in range(10)])
        self.assertTrue(np.isfinite(frame.iloc[:, 2:].to_numpy()).all())
        r = self.report
        self.assertFalse(r["test_scored"])
        self.assertFalse(r["test_predicted"])
        self.assertEqual(r["fold_sizes"], [330, 330, 329, 329, 329])
        self.assertEqual(r["columns"]["st_1"], "1-kap")
        with self.assertRaisesRegex(ValueError, "already exists"):
            oof.run("tabicl", 7, self.data, self.root / "oof-seed-7", device="cpu", factory=memorizer)

    def run_stack(self, name, oof_dir, seed=7, **kwargs):
        calls = []

        def fake_full(config, device, seed, output, epochs=None, verbose=False):
            calls.append((config, device, seed, output, epochs))
            return {}

        output = self.root / name
        with patch.object(run_full, "run", side_effect=fake_full), patch("builtins.print"):
            run_stack.run(CONFIG, oof_dir, seed, output, epochs=2, **kwargs)
        return output, calls

    def test_derived_dataset_aligns_features_by_species_and_marks_test_placeholder(self):
        # Shuffle the feature file: alignment must follow species IDs, not row order.
        src = self.root / "oof-seed-7"
        shuffled = self.root / "oof-shuffled"
        shuffled.mkdir()
        frame = pd.read_csv(src / "oof.csv", index_col="species")
        frame.sample(frac=1.0, random_state=0).to_csv(shuffled / "oof.csv", lineterminator="\n", float_format="%.17g")
        report = json.loads((src / "report.json").read_text())
        report["oof_sha256"] = readiness.sha256(shuffled / "oof.csv")
        (shuffled / "report.json").write_text(json.dumps(report))
        output, calls = self.run_stack("stack-seed-7", shuffled)
        config, device, seed, out, epochs = calls[0]
        self.assertEqual((device.type, seed, out, epochs), ("cpu", 7, output / "downstream", 2))
        derived = output / "init_net"
        self.assertEqual(Path(config["dataset"]), derived)
        types = readiness.load_col_types("init_net", datasets_folder=output)
        self.assertEqual(types["input"]["all"][34:], [f"st_{j}" for j in range(10)])
        self.assertEqual(types["input"]["scale"][-10:], [f"st_{j}" for j in range(10)])
        _, tensors, _, _, manifest = readiness.prepare(derived, 1)
        _, raw, _, _, _ = readiness.prepare(readiness.ROOT / CONFIG["dataset"], 1)
        for split in ("train", "val"):
            torch.testing.assert_close(tensors[split]["input"][:, :34], raw[split]["input"])
            want = frame.loc[manifest["species_ids"][split], [f"st_{j}" for j in range(10)]].to_numpy()
            np.testing.assert_allclose(tensors[split]["input"][:, 34:].double().numpy(), want, rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.all(tensors["test"]["input"][:, 34:] == 0))
        self.assertEqual(json.loads((derived / "placeholder-splits.json").read_text()).keys(), {"test"})
        stack = json.loads((output / "stack.json").read_text())
        self.assertEqual((stack["placeholder_splits"], stack["seed"], stack["test_scored"]), (["test"], 7, False))
        self.assertEqual((stack["inputs"], stack["removed_inputs"]), ("traits+predictions", []))

        # The scorer refuses the placeholder test inputs, even in final-test mode.
        run_dir = self.root / "fake-run"
        run_dir.mkdir()
        (run_dir / "report.json").write_text(json.dumps({"mode": "full", "dataset_directory": str(derived)}))
        with self.assertRaisesRegex(ValueError, "placeholder"):
            compare_arms.run_predictions(run_dir, "test", final_test=True)

    def test_predictions_only_removes_the_raw_inputs(self):
        output, calls = self.run_stack("stack-only-seed-7", self.root / "oof-seed-7", inputs="predictions")
        derived = output / "init_net"
        self.assertEqual(Path(calls[0][0]["dataset"]), derived)
        columns = [f"st_{j}" for j in range(10)]
        types = readiness.load_col_types("init_net", datasets_folder=output)
        self.assertEqual(types["input"]["all"], columns)
        self.assertEqual(types["input"]["scale"], columns)
        _, raw, _, _, _ = readiness.prepare(readiness.ROOT / CONFIG["dataset"], 1)
        _, tensors, _, _, manifest = readiness.prepare(derived, 1)
        frame = pd.read_csv(self.root / "oof-seed-7/oof.csv", index_col="species")
        for split in ("train", "val"):
            want = frame.loc[manifest["species_ids"][split], columns].to_numpy()
            np.testing.assert_allclose(tensors[split]["input"].double().numpy(), want, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(tensors[split]["output"], raw[split]["output"], equal_nan=True)
        self.assertTrue(torch.all(tensors["test"]["input"] == 0))
        stack = json.loads((output / "stack.json").read_text())
        raw_types = readiness.load_col_types(Path(CONFIG["dataset"]).name,
                                             datasets_folder=readiness.ROOT / Path(CONFIG["dataset"]).parent)
        self.assertEqual((stack["inputs"], stack["removed_inputs"]), ("predictions", raw_types["input"]["all"]))
        self.assertEqual(len(stack["removed_inputs"]), 34)

    def test_refuses_unknown_inputs(self):
        with self.assertRaisesRegex(ValueError, "inputs must be one of"):
            self.run_stack("stack-bad-inputs", self.root / "oof-seed-7", inputs="traits")
        self.assertFalse((self.root / "stack-bad-inputs").exists())

    def test_refuses_features_from_another_seed_or_dataset(self):
        with self.assertRaisesRegex(ValueError, "seed 7"):
            self.run_stack("stack-wrong-seed", self.root / "oof-seed-7", seed=8)
        self.assertFalse((self.root / "stack-wrong-seed").exists())
        stale = self.root / "oof-stale"
        stale.mkdir()
        report = json.loads((self.root / "oof-seed-7/report.json").read_text())
        report["data_files"]["train.csv"]["sha256"] = "0" * 64
        (stale / "report.json").write_text(json.dumps(report))
        (stale / "oof.csv").write_bytes((self.root / "oof-seed-7/oof.csv").read_bytes())
        with self.assertRaisesRegex(ValueError, "data files differ"):
            self.run_stack("stack-stale", stale)
        edited = self.root / "oof-edited"
        edited.mkdir()
        (edited / "report.json").write_text((self.root / "oof-seed-7/report.json").read_text())
        (edited / "oof.csv").write_bytes((self.root / "oof-seed-7/oof.csv").read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "differs from the hash"):
            self.run_stack("stack-edited", edited)
        with self.assertRaisesRegex(ValueError, "expected tabpfn"):
            self.run_stack("stack-wrong-model", self.root / "oof-seed-7", model="tabpfn")

    def test_final_test_export_gives_real_test_features(self):
        data = self.root / "data/trainvaltest.npz"
        export.export(data, final_test=True)
        with patch("builtins.print"):
            report = oof.run("tabicl", 7, data, self.root / "oof-final-seed-7", device="cpu", factory=memorizer)
        self.assertTrue(report["test_predicted"])
        with self.assertRaisesRegex(ValueError, "need --trainval-oof"):
            self.run_stack("stack-final-unchecked", self.root / "oof-final-seed-7")
        # The reference must be the validated train/val run, not the final-test run checked against itself.
        with self.assertRaisesRegex(ValueError, "not one with test predictions"):
            self.run_stack("stack-final-self", self.root / "oof-final-seed-7",
                           trainval_oof=self.root / "oof-final-seed-7")
        output, _ = self.run_stack("stack-final-seed-7", self.root / "oof-final-seed-7",
                                   trainval_oof=self.root / "oof-seed-7")
        self.assertEqual(json.loads((output / "stack.json").read_text())["trainval_check"]["max_abs_difference"], 0.0)
        # Features beyond the tolerance are refused.
        moved = self.root / "oof-final-moved"
        moved.mkdir()
        frame = pd.read_csv(self.root / "oof-final-seed-7/oof.csv", index_col="species")
        frame.iloc[0, frame.columns.get_loc("st_0")] += 1e-3
        frame.to_csv(moved / "oof.csv", lineterminator="\n", float_format="%.17g")
        report = json.loads((self.root / "oof-final-seed-7/report.json").read_text())
        report["oof_sha256"] = readiness.sha256(moved / "oof.csv")
        (moved / "report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "differ from"):
            self.run_stack("stack-final-moved", moved, trainval_oof=self.root / "oof-seed-7")
        derived = output / "init_net"
        self.assertFalse((derived / "placeholder-splits.json").exists())
        frame = pd.read_csv(self.root / "oof-final-seed-7/oof.csv", index_col="species")
        _, tensors, _, _, manifest = readiness.prepare(derived, 1)
        want = frame.loc[manifest["species_ids"]["test"], [f"st_{j}" for j in range(10)]].to_numpy()
        np.testing.assert_allclose(tensors["test"]["input"][:, 34:].double().numpy(), want, rtol=1e-6, atol=1e-6)
        # Train and validation features match the train/val export's: the final-test run only adds test.
        base = pd.read_csv(self.root / "oof-seed-7/oof.csv", index_col="species")
        pd.testing.assert_frame_equal(frame.loc[base.index], base)


if __name__ == "__main__":
    unittest.main()
