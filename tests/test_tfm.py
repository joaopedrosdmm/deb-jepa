import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from project_code.evaluate import compare_arms
from project_code.tfm import export, run_tfm


class FakeRegressor:
    fitted_rows = []

    def fit(self, x, y):
        FakeRegressor.fitted_rows.append(len(x))
        self.mean = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.mean)


def fake_factory():
    return FakeRegressor(), lambda r: None


class StandInTabICL:
    """Predicts a different constant for the mean and the median, so a test can tell which was read."""

    model_path_ = "tabicl.ckpt"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, x, y):
        self.rows = len(x)
        return self

    def predict(self, x, output_type="mean"):
        return np.full(len(x), {"mean": 100.0, "median": self.kwargs.get("median", 0.5)}[output_type])


class StandInFinetunedTabICL(StandInTabICL):
    """The part of tabicl 2.2.0's fine-tuning loop the runner relies on: one validation before any update, one
    per epoch, best score kept. ``medians`` holds the median each pass predicts (targets are 0)."""

    medians = []

    def __init__(self, device, random_state, epochs, **kwargs):
        super().__init__(device=device, random_state=random_state, epochs=epochs, **kwargs)
        self.device, self.epochs = device, epochs

    def fit(self, x, y):
        super().fit(x, y)
        self._best_metric_ = -np.inf
        for median in self.medians:
            inner = StandInTabICL(median=median)
            primary = self._run_validation(inner, x[1:], y[1:], x[:1], np.zeros(1)).primary
            self._best_metric_ = max(self._best_metric_, primary)
        return self


def stand_in_tabicl():
    """Replaces the tabicl package (the real one lives in deb-tfm) by the stand-ins above."""
    import dataclasses
    import types
    from unittest import mock
    metrics = dataclasses.make_dataclass("ValidationMetrics", ["primary"])
    package = types.SimpleNamespace(TabICLRegressor=StandInTabICL, FinetunedTabICLRegressor=StandInFinetunedTabICL)
    return mock.patch.dict(sys.modules, {"tabicl": package, "tabicl._finetune": types.SimpleNamespace(),
                                         "tabicl._finetune.base": types.SimpleNamespace(ValidationMetrics=metrics)})


class TfmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data = Path(cls.tmp.name) / "data/trainval.npz"
        export.export(cls.data)
        with np.load(cls.data, allow_pickle=False) as saved:
            cls.saved = dict(saved)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_module_imports_without_foundation_model_packages(self):
        for name in ("tabpfn", "tabicl", "autogluon"):
            self.assertNotIn(name, sys.modules)

    def test_export_has_train_and_val_only(self):
        s = self.saved
        self.assertEqual(s["x_train"].shape, (1647, 34))
        self.assertEqual(s["x_val"].shape, (353, 34))
        self.assertEqual(s["y_train"].shape, s["m_train"].shape)
        self.assertEqual(s["m_train"].dtype, np.bool_)
        self.assertFalse(any(k.endswith("_test") for k in s))
        meta = json.loads(self.data.with_suffix(".json").read_text())
        self.assertEqual(meta["splits"], ["train", "val"])
        self.assertIn("project_code/tfm/export.py", meta["source_sha256"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            export.export(self.data)

    def test_each_output_fits_on_its_observed_rows(self):
        s = self.saved
        FakeRegressor.fitted_rows = []
        preds, rows, _, _, _ = run_tfm.fit_predict(fake_factory, s["x_train"], s["y_train"], s["m_train"],
                                                {"val": s["x_val"]})
        expected = s["m_train"].sum(axis=0).tolist()
        self.assertEqual(FakeRegressor.fitted_rows, expected)
        self.assertEqual([rows[j] for j in range(len(expected))], expected)
        self.assertEqual(preds["val"].shape, (353, s["y_train"].shape[1]))

    def test_run_writes_scorable_predictions_and_refuses_existing_output(self):
        out = Path(self.tmp.name) / "runs/fake-seed-42"
        report = run_tfm.run("tabpfn", 42, self.data, out, device="cpu", factory=fake_factory)
        self.assertFalse(report["test_scored"])
        self.assertEqual(report["splits_predicted"], ["val"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            run_tfm.run("tabpfn", 42, self.data, out, device="cpu", factory=fake_factory)
        scored = compare_arms.run_predictions(out, "val")
        self.assertEqual(scored["mode"], "tfm")
        self.assertTrue(np.isfinite(scored["logQ"]))
        self.assertIsNone(scored["recorded_logQ"])
        with self.assertRaisesRegex(ValueError, "scored only with final_test"):
            compare_arms.run_predictions(out, "test")
        with self.assertRaisesRegex(ValueError, "no test predictions"):
            compare_arms.run_predictions(out, "test", final_test=True)
        self.assertEqual(report["data_files"], json.loads(self.data.with_suffix(".json").read_text())["data_files"])
        stale = json.loads((out / "report.json").read_text())
        stale["data_files"]["val.csv"]["sha256"] = "0" * 64
        (out / "report.json").write_text(json.dumps(stale))
        with self.assertRaisesRegex(ValueError, "data files differ"):
            compare_arms.run_predictions(out, "val")

    def test_smoke_never_predicts_validation(self):
        out = Path(self.tmp.name) / "runs/smoke"
        FakeRegressor.fitted_rows = []
        report = run_tfm.run("tabpfn", 42, self.data, out, device="cpu", smoke=True, factory=fake_factory)
        self.assertEqual(report["splits_predicted"], ["smoke"])
        self.assertEqual(FakeRegressor.fitted_rows, [200])
        self.assertEqual(report["tuning_per_output"], {})
        run_tfm.run("tabpfn", 42, self.data, out.with_name("smoke-500"), device="cpu", smoke=True,
                    factory=fake_factory, smoke_rows=500)
        self.assertEqual(FakeRegressor.fitted_rows, [200, 500])

    def test_tabicl_median_differs_from_tabicl_only_in_the_point_it_reads(self):
        with stand_in_tabicl():
            loaded = {m: run_tfm.make_regressor(m, 7, "cpu") for m in ("tabicl", "tabicl-median")}
        x = np.zeros((3, 2))
        for reg, path in loaded.values():
            reg.fit(x, np.zeros(3))
            self.assertEqual(path(reg), "tabicl.ckpt")
        self.assertEqual(loaded["tabicl"][0].kwargs, loaded["tabicl-median"][0].estimator.kwargs)
        np.testing.assert_array_equal(loaded["tabicl"][0].predict(x), 100.0)
        np.testing.assert_array_equal(loaded["tabicl-median"][0].predict(x), 0.5)

    def test_finetuned_tabicl_selects_its_epoch_on_the_median_and_records_it(self):
        from unittest import mock
        out = Path(self.tmp.name) / "runs/finetune-smoke"
        medians = [0.5, 0.25, 0.75]
        checkpoint = Path(self.tmp.name) / "tabicl.ckpt"
        checkpoint.write_bytes(b"weights")
        with stand_in_tabicl(), mock.patch.dict(run_tfm.FINETUNE, epochs=2), \
                mock.patch.multiple(StandInFinetunedTabICL, medians=medians, model_path_=str(checkpoint)):
            report = run_tfm.run("tabicl-ft", 42, self.data, out, device="cpu", smoke=True, smoke_rows=5000)
            settings = dict(run_tfm.FINETUNE)
        self.assertEqual(report["tuning_per_output"], {0: {"settings": settings, "inner_mae": medians,
                                                          "selected_epoch": 1, "peak_gpu_reserved_bytes": None}})
        self.assertEqual(report["training_rows_per_output"], {0: int(self.saved["m_train"][:, 0].sum())})
        self.assertEqual(report["checkpoints"], {str(checkpoint): run_tfm.sha256(checkpoint)})
        with np.load(out / "predictions.npz") as saved:
            np.testing.assert_array_equal(saved["y_smoke"][:, 0], 0.5)
        self.assertFalse(run_tfm.FINETUNE["early_stopping"])

    def test_finetuned_tabicl_refuses_an_incomplete_or_non_finite_run(self):
        from unittest import mock
        x, y = np.zeros((4, 2)), np.zeros(4)
        for medians in ([0.5, 0.25], [0.5, np.nan, 0.25]):
            with self.subTest(medians=medians), stand_in_tabicl(), mock.patch.dict(run_tfm.FINETUNE, epochs=2), \
                    mock.patch.object(StandInFinetunedTabICL, "medians", medians):
                reg, _ = run_tfm.make_regressor("tabicl-ft", 7, "cpu")
                with self.assertRaisesRegex(ValueError, "inner scores"):
                    reg.fit(x, y)

    def test_tuned_search_records_cv_choice_per_output(self):
        from sklearn.linear_model import Ridge
        from scipy.stats import loguniform
        s = self.saved
        searches = []

        def factory():
            searches.append(run_tfm.tuned_search(Ridge(), {"alpha": loguniform(1e-3, 1e3)}, seed=7, draws=4))
            return searches[-1], lambda r: None

        preds, _, _, _, tuned = run_tfm.fit_predict(factory, s["x_train"], s["y_train"], s["m_train"],
                                                    {"val": s["x_val"]}, targets=[0, 3])
        self.assertEqual(sorted(tuned), [0, 3])
        self.assertEqual(set(tuned[0]["params"]), {"alpha"})
        self.assertGreater(tuned[0]["cv_mae"], 0)
        self.assertEqual(searches[0].cv.n_splits, run_tfm.CV_FOLDS)
        self.assertEqual(searches[0].scoring, "neg_mean_absolute_error")
        self.assertTrue(np.isfinite(preds["val"][:, [0, 3]]).all())
        _, _, _, _, again = run_tfm.fit_predict(factory, s["x_train"], s["y_train"], s["m_train"],
                                                {"val": s["x_val"]}, targets=[0, 3])
        self.assertEqual(again, tuned)

    def test_tabpfn_model_names_load_their_checkpoint_version(self):
        """Through a stand-in tabpfn package (the real one lives in deb-tfm), check the version each name loads."""
        import enum
        import types
        from unittest import mock

        class ModelVersion(str, enum.Enum):
            V2 = "v2"
            V3_5 = "v3.5"

        class StandInRegressor:
            @classmethod
            def create_default_for_version(cls, version, **kwargs):
                reg = cls()
                reg.version, reg.kwargs, reg.model_path = version, kwargs, f"ckpt-{version.value}"
                return reg

        package = types.SimpleNamespace(TabPFNRegressor=StandInRegressor)
        constants = types.SimpleNamespace(ModelVersion=ModelVersion)
        with mock.patch.dict(sys.modules, {"tabpfn": package, "tabpfn.constants": constants}):
            loaded = {m: run_tfm.make_regressor(m, 7, "cpu") for m in ("tabpfn", "tabpfn35")}
        self.assertIs(loaded["tabpfn"][0].version, ModelVersion.V2)
        self.assertIs(loaded["tabpfn35"][0].version, ModelVersion.V3_5)
        for reg, path in loaded.values():
            self.assertEqual(reg.kwargs, {"device": "cpu", "random_state": 7})
            self.assertEqual(path(reg), f"ckpt-{reg.version.value}")
        for name in ("tabpfn", "tabpfn.constants"):
            self.assertNotIn(name, sys.modules)
        self.assertTrue(set(run_tfm.TABPFN_VERSIONS) <= set(run_tfm.MODELS))

    def test_tabdpt_passes_its_seed_at_predict_time(self):
        """Through a stand-in tabdpt package (the real one lives in deb-dpt), check defaults, seed and checkpoint."""
        import types
        from unittest import mock

        class StandInRegressor:
            def __init__(self, **kwargs):
                self.kwargs, self.path, self.calls = kwargs, "tabdpt1_3.safetensors", []

            def fit(self, x, y):
                self.mean = float(np.mean(y))
                return self

            def predict(self, x, **kwargs):
                self.calls.append(kwargs)
                return np.full(len(x), self.mean)

        with mock.patch.dict(sys.modules, {"tabdpt": types.SimpleNamespace(TabDPTRegressor=StandInRegressor)}):
            reg, path = run_tfm.make_regressor("tabdpt", 7, "cpu")
        self.assertIn("tabdpt", run_tfm.MODELS)
        self.assertEqual(reg.estimator.kwargs, {"device": "cpu", "compile": False, "use_flash": False, "verbose": False})
        self.assertIs(reg.fit(np.zeros((4, 2)), np.arange(4.0)), reg)
        np.testing.assert_allclose(reg.predict(np.zeros((3, 2))), 1.5)
        self.assertEqual(reg.estimator.calls, [{"seed": 7}])
        self.assertEqual(path(reg), "tabdpt1_3.safetensors")
        self.assertNotIn("tabdpt", sys.modules)

    def test_baselines_are_runner_models_with_a_fixed_space(self):
        self.assertIn("lightgbm", run_tfm.MODELS)
        self.assertIn("realmlp", run_tfm.MODELS)
        space = run_tfm.lightgbm_space()
        self.assertEqual(set(space), {"objective", "num_leaves", "learning_rate", "n_estimators", "min_child_samples",
                                      "subsample", "colsample_bytree", "reg_lambda"})
        self.assertEqual(run_tfm.LGBM_SEARCH_DRAWS, 40)


if __name__ == "__main__":
    unittest.main()
