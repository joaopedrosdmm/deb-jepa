import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from project_code.jepa.model import TJEPA, momentum_schedule, sample_masks, sigreg, token_groups
from project_code.jepa.pretrain import effective_rank, pretrain, ridge_probe
from project_code.train import run_baseline as readiness
from project_code.train import run_e1, run_e1_screen, run_full

CONFIG = json.loads((readiness.ROOT / "configs/e1_tjepa.json").read_text())


class TJEPAModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        downstream = json.loads((readiness.ROOT / CONFIG["downstream_config"]).read_text())
        cls.types = readiness.load_col_types(Path(downstream["dataset"]).name,
                                             datasets_folder=readiness.ROOT / Path(downstream["dataset"]).parent)
        cls.columns = cls.types["input"]["all"]
        cls.groups = token_groups(cls.columns, CONFIG["group_prefixes"])

    def model(self, seed=0):
        torch.manual_seed(seed)
        return TJEPA(self.groups, CONFIG["model"])

    def test_groups_cover_every_input_once(self):
        self.assertEqual(len(self.columns), 34)
        self.assertEqual(len(self.groups), 14)
        self.assertEqual(sorted(i for g in self.groups for i in g["indices"]), list(range(34)))
        widths = sorted(len(g["indices"]) for g in self.groups)
        self.assertEqual(widths, [1] * 10 + [4, 5, 5, 10])

    def test_targets_never_overlap_context(self):
        generator = torch.Generator().manual_seed(1)
        p = CONFIG["pretrain"]
        for _ in range(50):
            context, targets = sample_masks(8, 14, generator, p["context_share"], p["target_share"], p["n_targets"])
            self.assertEqual(len(targets), p["n_targets"])
            for row in range(8):
                seen = set(context[row].tolist())
                self.assertEqual(len(seen), context.size(1))
                for t in targets:
                    self.assertFalse(seen.intersection(t[row].tolist()))
                    self.assertEqual(len(set(t[row].tolist())), t.size(1))

    def test_ema_update_and_gradients(self):
        model = self.model()
        x = torch.randn(16, 34)
        generator = torch.Generator().manual_seed(2)
        context, targets = sample_masks(16, 14, generator, (0.3, 0.5), (0.2, 0.3), 4)
        model.loss(x, context, targets).backward()
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.context_encoder.parameters()))
        with torch.no_grad():
            next(model.context_encoder.parameters()).add_(1.0)
        before = [p.clone() for p in model.target_encoder.parameters()]
        model.update_target(1.0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, model.target_encoder.parameters())))
        model.update_target(0.0)
        self.assertTrue(all(torch.equal(q, k) for q, k in
                            zip(model.context_encoder.parameters(), model.target_encoder.parameters())))
        self.assertEqual(momentum_schedule(0, 10, 0.996, 1.0), 0.996)
        self.assertEqual(momentum_schedule(10, 10, 0.996, 1.0), 1.0)

    def test_short_pretraining_is_finite_and_deterministic(self):
        cfg = dict(CONFIG["pretrain"], epochs=2, batch_size=32, warmup_epochs=1)
        x = torch.randn(70, 34)
        embeddings = []
        for _ in range(2):
            model = self.model(3)
            losses = []
            steps = pretrain(model, x, cfg, torch.Generator().manual_seed(3), lambda e, l: losses.append(l))
            self.assertEqual(steps, 6)
            self.assertTrue(np.isfinite(losses).all())
            embeddings.append(model.embed(x))
        self.assertEqual(embeddings[0].shape, (70, 64))
        torch.testing.assert_close(embeddings[0], embeddings[1], rtol=0, atol=0)

    def test_probe_and_rank(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 5))
        y = x @ rng.normal(size=(5, 3))
        m = np.ones_like(y, dtype=bool)
        m[:50, 0] = False
        self.assertLess(ridge_probe((x[:150], y[:150], m[:150]), (x[150:], y[150:], m[150:]), 1e-6), 1e-8)
        self.assertAlmostEqual(effective_rank(np.outer(rng.normal(size=100), rng.normal(size=8))), 1.0, places=6)
        self.assertGreater(effective_rank(rng.normal(size=(500, 8))), 7.0)


class ScreenVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TJEPAModelTests.setUpClass.__func__(cls)

    def batch(self):
        generator = torch.Generator().manual_seed(4)
        context, targets = sample_masks(32, 14, generator, (0.3, 0.5), (0.2, 0.3), 4)
        return torch.randn(32, 34), context, targets, generator

    def test_residual_bias_is_trained_and_absent_by_default(self):
        self.assertIsNone(TJEPA(self.groups, CONFIG["model"]).predictor.residual_bias)
        model = TJEPA(self.groups, dict(CONFIG["model"], predictor_residual_bias=10.0))
        x, context, targets, _ = self.batch()
        model.loss(x, context, targets).backward()
        self.assertIsNotNone(model.predictor.residual_bias.grad)

    def test_regularized_losses_are_finite(self):
        x, context, targets, generator = self.batch()
        vic = {"kind": "vicreg", "variance": 1.0, "covariance": 0.04}
        model = TJEPA(self.groups, CONFIG["model"])
        loss = model.loss(x, context, targets, vic, generator)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(model.last_terms), {"prediction", "variance", "covariance"})
        model = TJEPA(self.groups, dict(CONFIG["model"], final_norm=False))
        loss = model.loss(x, context, targets, {"kind": "sigreg", "weight": 0.05}, generator)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        # SIGReg gradients reach the encoder through the target path as well.
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))

    def test_sigreg_prefers_gaussian_embeddings(self):
        g = torch.Generator().manual_seed(5)
        gaussian = sigreg(torch.randn(512, 16, generator=g), torch.Generator().manual_seed(6))
        collapsed = sigreg(torch.zeros(512, 16), torch.Generator().manual_seed(6))
        self.assertLess(gaussian, 0.1 * collapsed)

    def test_sigreg_pretraining_keeps_target_equal_to_context(self):
        cfg = dict(CONFIG["pretrain"], epochs=1, batch_size=32, warmup_epochs=1,
                   regularizer={"kind": "sigreg", "weight": 0.05, "slices": 16})
        model = TJEPA(self.groups, dict(CONFIG["model"], final_norm=False))
        pretrain(model, torch.randn(64, 34), cfg, torch.Generator().manual_seed(7))
        self.assertTrue(all(torch.equal(q, k) for q, k in
                            zip(model.context_encoder.parameters(), model.target_encoder.parameters())))

    def test_screen_runs_every_variant_on_training_split_only(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            for variant in run_e1_screen.VARIANTS:
                output = Path(tmp) / variant
                with patch("builtins.print"):
                    report = run_e1_screen.run(CONFIG, variant, 3, output, epochs=1)
                self.assertFalse(report["validation_used"])
                self.assertEqual(sorted(p.name for p in output.iterdir()), ["encoder.pt", "report.json", "traces.csv"])
                self.assertEqual(report["optimizer_updates"], 0 if variant == "untrained" else 7)
                self.assertTrue(np.isfinite(list(report["final"].values())).all())


class E1RunnerTests(unittest.TestCase):
    def run_fixture(self, output, arm):
        calls = []

        def fake_full(config, device, seed, out, epochs, verbose):
            calls.append((copy.deepcopy(config), device, seed, out, epochs))
            return {"validation_metrics": {}}

        cfg = copy.deepcopy(CONFIG)
        cfg["pretrain"].update(batch_size=512, diagnostics_every=1)
        with patch.object(run_full, "run", side_effect=fake_full), patch("builtins.print"):
            run_e1.run(cfg, arm, 5, output, pretrain_epochs=1, epochs=3)
        return calls

    def test_derived_dataset_aligns_embeddings_and_feeds_run_full(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "tjepa-seed-5"
            calls = self.run_fixture(output, "tjepa")
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["init_net", "pretrain"])
            config, device, seed, out, epochs = calls[0]
            self.assertEqual((device.type, seed, out, epochs), ("cpu", 5, output / "downstream", 3))
            self.assertEqual(Path(config["dataset"]), output / "init_net")
            derived = output / "init_net"
            types = readiness.load_col_types("init_net", datasets_folder=output)
            self.assertEqual(len(types["input"]["all"]), 34 + 64)
            self.assertEqual(types["input"]["all"][-64:], [f"z_{i}" for i in range(64)])
            self.assertEqual(types["input"]["scale"][-64:], [f"z_{i}" for i in range(64)])
            # The derived dataset passes the readiness audit, and z matches a fresh embedding.
            _, tensors, _, scalers, manifest = readiness.prepare(derived, 1)
            source = readiness.ROOT / "data/processed/init_net"
            _, raw, _, raw_scalers, _ = readiness.prepare(source, 1)
            saved = torch.load(output / "pretrain/encoder.pt", weights_only=True)
            torch.manual_seed(0)
            model = TJEPA(saved["groups"], saved["config"]["model"])
            model.target_encoder.load_state_dict(saved["target_encoder"])
            for split in ("train", "val", "test"):
                torch.testing.assert_close(tensors[split]["input"][:, :34], raw[split]["input"])
                z = model.embed(raw_scalers["input"].transform(raw[split]["input"])).double()
                torch.testing.assert_close(tensors[split]["input"][:, 34:].double(), z, rtol=1e-5, atol=1e-6)
            report = json.loads((output / "pretrain/report.json").read_text())
            self.assertFalse(report["test_scored"])
            self.assertEqual(report["optimizer_updates"], 4)
            traces = pd.read_csv(output / "pretrain/traces.csv")
            self.assertEqual(traces["epoch"].tolist(), [0, 1])

    def test_rand_arm_skips_pretraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "rand-seed-5"
            self.run_fixture(output, "rand")
            report = json.loads((output / "pretrain/report.json").read_text())
            self.assertEqual(report["optimizer_updates"], 0)
            self.assertEqual(pd.read_csv(output / "pretrain/traces.csv")["epoch"].tolist(), [0])

    def test_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_e1.run(CONFIG, "tjepa", 5, Path(tmp))


if __name__ == "__main__":
    unittest.main()
