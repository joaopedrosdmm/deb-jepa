import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from project_code.train import run_baseline as readiness
from project_code.train import run_full
from project_code.train import train_pytorch_model as trainer


class FullRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = json.loads((readiness.ROOT / "configs/hc_initnet.json").read_text())
        cls.prepared = readiness.prepare(readiness.ROOT / cls.config["dataset"], 1)
        cls.types, cls.tensors, _, cls.scalers, _ = cls.prepared

    def fake_train(self, calls):
        def train(config, model_class, name, **kwargs):
            calls.append((config, kwargs))
            model = readiness.make_model(config, self.types, self.scalers)
            with torch.no_grad():
                next(model.parameters()).add_(0.01)
            traces = pd.DataFrame({"train_loss": [2.0, 1.0], "val_loss": [2.5, 1.5], "logQ": [0.9, 0.8]})
            return model, traces.iloc[-1], {"optimizer_steps": 10, "epochs_completed": 2,
                                            "selected_epoch": 2, "traces": traces}
        return train

    def run_fixture(self, output, **kwargs):
        calls = []
        with patch.object(readiness, "prepare", return_value=copy.deepcopy(self.prepared)), \
             patch.object(trainer, "train_neural_network", side_effect=self.fake_train(calls)), \
             patch("builtins.print"):
            report = run_full.run(self.config, torch.device("cpu"), 7, output, **kwargs)
        return report, calls

    def test_writes_reloadable_outputs_without_scoring_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "E0" / "seed-7"
            report, calls = self.run_fixture(output, epochs=2)
            self.assertEqual(sorted(p.name for p in output.iterdir()),
                             ["checkpoint.pt", "data-manifest.json", "report.json", "traces.csv"])
            self.assertFalse(report["test_scored"])
            self.assertEqual((report["seed"], report["device"], report["optimizer_updates"]), (7, "cpu", 10))
            self.assertEqual(report["reload_max_abs_difference"], 0.0)
            self.assertEqual(len(pd.read_csv(output / "traces.csv")), 2)
            self.assertNotIn(b"\r\n", (output / "report.json").read_bytes())
            config, kwargs = calls[0]
            self.assertEqual(config["max_epochs"], 2)
            self.assertEqual(kwargs["seed"], 7)
            self.assertTrue(kwargs["return_traces"])
            self.assertNotIn("timeout_seconds", report["config"])

    def test_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "already exists"):
                run_full.run(self.config, torch.device("cpu"), 7, Path(tmp))

    def test_claims_output_before_training_and_releases_it_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "seed-7"
            def fail(*args, **kwargs):
                self.assertTrue(output.is_dir())  # claimed before training starts
                raise RuntimeError("training failed")
            with patch.object(readiness, "prepare", return_value=copy.deepcopy(self.prepared)), \
                 patch.object(trainer, "train_neural_network", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "training failed"):
                    run_full.run(self.config, torch.device("cpu"), 7, output)
            self.assertFalse(output.exists())

    def test_rejects_cuda_when_unavailable(self):
        with patch.object(run_full.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA requested"):
                run_full.resolve_device("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cuda_preparation_and_evaluation_match_cpu(self):
        from project_code.data.load_data import load_dataframes
        from project_code.data.prepare_data_pytorch import prepare_data_tensors
        from project_code.evaluate.prediction_error import evaluate_parameter_predictions_on_data
        dataset = readiness.ROOT / self.config["dataset"]
        frames, types = load_dataframes(dataset.name, datasets_folder=dataset.parent)
        metrics = {}
        for name in ("cpu", "cuda"):
            device = torch.device(name)
            tensors, _, _, scalers = prepare_data_tensors(copy.deepcopy(frames), types, 1, "log_standardize", device)
            self.assertEqual(scalers["input"].mean.device.type, name)
            torch.manual_seed(0)
            model = readiness.make_model(self.config["training"], types, scalers).to(device).eval()
            metrics[name] = evaluate_parameter_predictions_on_data(tensors["val"], types, model)
        self.assertEqual(metrics["cpu"].index.tolist(), metrics["cuda"].index.tolist())
        self.assertEqual(metrics["cpu"].columns.tolist(), metrics["cuda"].columns.tolist())
        cpu, cuda = (metrics[k].to_numpy(dtype=float) for k in ("cpu", "cuda"))
        self.assertTrue(np.isfinite(cpu).all())
        np.testing.assert_allclose(cuda, cpu, rtol=1e-4)

    def test_trainer_traces_require_stats(self):
        with self.assertRaisesRegex(ValueError, "return_traces"):
            trainer.train_neural_network({}, None, "fixture", return_traces=True)


if __name__ == "__main__":
    unittest.main()
