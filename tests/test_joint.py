import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from project_code.algorithms.neural_networks import DEBNetHC
from project_code.evaluate import compare_arms
from project_code.jepa import joint
from project_code.jepa.model import token_groups
from project_code.train import run_baseline as runner
from project_code.train import run_joint

ROOT = runner.ROOT
NOREG = ROOT / "results/E1/noreg-seed-42"
RAND = ROOT / "results/E1/rand-seed-42"


@unittest.skipUnless((NOREG / "pretrain/encoder.pt").exists(), "E1 encoders not present")
class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.jcfg = json.loads((ROOT / "configs/j1_lpft.json").read_text())
        cls.config = json.loads((ROOT / cls.jcfg["downstream_config"]).read_text())
        cls.enc = json.loads((ROOT / cls.jcfg["encoder_config"]).read_text())
        cls.types, cls.tensors, _, cls.scalers, _ = runner.prepare(ROOT / cls.config["dataset"], 1)
        cls.x = {s: cls.scalers["input"].transform(cls.tensors[s]["input"]) for s in ("train", "val")}
        cls.groups = token_groups(cls.types["input"]["all"], cls.enc["group_prefixes"])
        saved = joint.load_encoder(NOREG / "pretrain/encoder.pt", cls.types["input"]["all"], cls.scalers["input"])
        cls.state = saved["target_encoder"]
        cls.z_mean, cls.z_std = joint.z_stats(joint.embed(cls.state, cls.groups, cls.enc["model"], cls.x["train"]))

    def model(self, seed=42, z_only=False):
        torch.manual_seed(seed)
        factory = joint.make_factory(self.config["training"], self.groups, self.enc["model"], self.state,
                                     self.z_mean, self.z_std, z_only)
        t = self.config["training"]
        return factory(col_types=self.types, shared_hidden_layers=t["shared_hidden_layers"],
                       par_hidden_layers=t["par_hidden_layers"], dropout_prob=t["dropout_prob"],
                       output_transformer=self.scalers["output"], input_transformer=self.scalers["input"],
                       use_skip_connection=t["use_skip_connection"])

    @unittest.skipUnless((RAND / "pretrain/encoder.pt").exists(), "E1-rand encoder not present")
    def test_initial_encoder_recipe_reproduces_e1_rand_encoder(self):
        saved = torch.load(RAND / "pretrain/encoder.pt", weights_only=True)
        before = torch.get_rng_state()
        state = joint.initial_encoder(42, saved["groups"], saved["config"]["model"])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(state.keys(), saved["target_encoder"].keys())
        for k, v in saved["target_encoder"].items():
            self.assertTrue(torch.equal(state[k], v), k)

    def test_head_and_rng_match_a_plain_98_input_debnethc(self):
        model = self.model(7)
        after = torch.get_rng_state()
        torch.manual_seed(7)
        t = self.config["training"]
        plain = DEBNetHC(joint.augment_types(self.types, 64), t["shared_hidden_layers"], t["par_hidden_layers"],
                         t["dropout_prob"], self.scalers["output"], self.scalers["input"], t["use_skip_connection"],
                         t["clamp_function"])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        for (k, a), (_, b) in zip(model.head.state_dict().items(), plain.state_dict().items()):
            self.assertTrue(torch.equal(a, b), k)

    @unittest.skipUnless((NOREG / "init_net/val.csv").exists(), "E1-noreg derived dataset not present")
    def test_step_zero_head_input_matches_e1_derived_dataset(self):
        types, tensors, _, scalers, _ = runner.prepare(NOREG / "init_net", 1)
        self.assertEqual(types["input"]["all"], joint.augment_types(self.types, 64)["input"]["all"])
        e1_input = scalers["input"].transform(tensors["val"]["input"])
        model = self.model().eval()
        with torch.no_grad():
            j1_input = torch.cat([self.x["val"], model.z(self.x["val"])], dim=1)
        torch.testing.assert_close(j1_input, e1_input, rtol=1e-5, atol=1e-5)

    def test_lp_ft_keeps_encoder_frozen_until_unfreeze_then_trains_it(self):
        model = self.model()
        optimizer = joint.optimizer_factory(model, self.config["training"])
        y = {s: self.scalers["output"].transform(self.tensors[s]["output"]).numpy() for s in ("train", "val")}
        m = {s: self.tensors[s]["mask"].numpy() for s in ("train", "val")}
        schedule = joint.LPFTSchedule(1, 1e-3, 0.0, 1, self.x, y, m)
        start = copy.deepcopy(model.encoder.state_dict())
        xb = self.x["train"][:32]

        def step():
            model.train()
            optimizer.zero_grad()
            model(xb).pow(2).mean().backward()
            optimizer.step()

        schedule(0, model, optimizer)
        step()
        self.assertEqual(len(optimizer.param_groups), 1)
        for k, v in model.encoder.state_dict().items():
            self.assertTrue(torch.equal(v, start[k]), k)
        schedule(1, model, optimizer)
        self.assertEqual([(g["lr"], g["weight_decay"]) for g in optimizer.param_groups],
                         [(self.config["training"]["learning_rate"], self.config["training"]["weight_decay"]),
                          (1e-3, 0.0)])
        step()
        self.assertFalse(model.encoder.training)
        self.assertTrue(any(not torch.equal(v, start[k]) for k, v in model.encoder.state_dict().items()))
        self.assertEqual([r["epoch"] for r in schedule.rows], [0, 1])
        self.assertEqual(schedule.rows[0]["encoder_relative_drift"], 0.0)

    def test_one_epoch_run_reloads_exactly_and_rescores(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "j1"
            with patch("builtins.print"):
                report = run_joint.run(self.jcfg, "rand", 42, out, epochs=1, unfreeze_epoch=0)
            self.assertEqual(report["mode"], "joint")
            self.assertTrue(report["encoder_unfrozen"])
            self.assertEqual(report["reload_max_abs_difference"], 0.0)
            self.assertFalse(report["test_scored"])
            scored = compare_arms.run_predictions(out, "val")  # raises unless it matches the recorded logQ
            self.assertAlmostEqual(scored["logQ"], report["validation_metrics"]["logQ"], delta=1e-6)
            wrong = joint.augment_types(self.types, 64)
            with self.assertRaisesRegex(ValueError, "column types differ"):
                joint.restore_checkpoint(out / "checkpoint.pt", col_types=wrong)
            with self.assertRaisesRegex(ValueError, "already exists"):
                run_joint.run(self.jcfg, "rand", 42, out, epochs=1)

    def test_z_only_head_and_rng_match_a_plain_64_input_debnethc(self):
        model = self.model(7, z_only=True)
        after = torch.get_rng_state()
        torch.manual_seed(7)
        t = self.config["training"]
        types = joint.z_only_types(self.types, 64)
        self.assertEqual(types["input"]["all"], [f"z_{i}" for i in range(64)])
        self.assertEqual(types["output"], self.types["output"])
        plain = DEBNetHC(types, t["shared_hidden_layers"], t["par_hidden_layers"], t["dropout_prob"],
                         self.scalers["output"], self.scalers["input"], t["use_skip_connection"], t["clamp_function"])
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertEqual(model.head.n_inputs, 64)
        for (k, a), (_, b) in zip(model.head.state_dict().items(), plain.state_dict().items()):
            self.assertTrue(torch.equal(a, b), k)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(self.x["val"]), model.head(model.z(self.x["val"])), rtol=0, atol=0)

    @unittest.skipUnless((ROOT / "results/E1-z/seed-42/init_net/val.csv").exists(), "E1-z derived dataset not present")
    def test_z_only_step_zero_head_input_matches_e1z_derived_dataset(self):
        types, tensors, _, scalers, _ = runner.prepare(ROOT / "results/E1-z/seed-42/init_net", 1)
        self.assertEqual(types["input"], joint.z_only_types(self.types, 64)["input"])
        e1z_input = scalers["input"].transform(tensors["val"]["input"])
        model = self.model(z_only=True).eval()
        with torch.no_grad():
            torch.testing.assert_close(model.z(self.x["val"]), e1z_input, rtol=1e-5, atol=1e-5)

    def test_z_only_one_epoch_run_reloads_exactly_and_rescores(self):
        jcfg = json.loads((ROOT / "configs/j1z_lpft.json").read_text())
        self.assertEqual({k: v for k, v in jcfg.items() if k not in ("description", "z_only")},
                         {k: v for k, v in self.jcfg.items() if k != "description"})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "j1z"
            with patch("builtins.print"):
                report = run_joint.run(jcfg, "rand", 42, out, epochs=1, unfreeze_epoch=0)
            self.assertTrue(report["joint"]["z_only"])
            self.assertEqual(report["reload_max_abs_difference"], 0.0)
            restored = joint.restore_checkpoint(out / "checkpoint.pt", col_types=self.types)
            self.assertTrue(restored.z_only)
            self.assertEqual(restored.head.n_inputs, 64)
            scored = compare_arms.run_predictions(out, "val")
            self.assertAlmostEqual(scored["logQ"], report["validation_metrics"]["logQ"], delta=1e-6)
        with self.assertRaisesRegex(ValueError, "z_only must be"):
            with tempfile.TemporaryDirectory() as tmp:
                run_joint.run({**jcfg, "z_only": "yes"}, "rand", 42, Path(tmp) / "bad", epochs=1)


if __name__ == "__main__":
    unittest.main()
