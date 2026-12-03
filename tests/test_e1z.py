import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from project_code.evaluate import compare_arms
from project_code.jepa import joint
from project_code.jepa.model import token_groups
from project_code.train import run_baseline as runner
from project_code.train import run_e1z

ROOT = runner.ROOT
NOREG = ROOT / "results/E1/noreg-seed-42"


@unittest.skipUnless((NOREG / "pretrain/encoder.pt").exists(), "E1 encoders not present")
class E1zTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = json.loads((ROOT / "configs/e1z.json").read_text())
        cls.downstream = json.loads((ROOT / cls.cfg["downstream_config"]).read_text())
        cls.enc = json.loads((ROOT / cls.cfg["encoder_config"]).read_text())
        cls.dataset = (ROOT / cls.downstream["dataset"]).resolve()
        cls.types, cls.tensors, _, cls.scalers, cls.manifest = runner.prepare(cls.dataset, 1)
        cls.groups = token_groups(cls.types["input"]["all"], cls.enc["group_prefixes"])

    def z_frame(self, state):
        x = {s: self.scalers["input"].transform(self.tensors[s]["input"]) for s in run_e1z.SPLITS}
        cols = [f"z_{i}" for i in range(64)]
        return pd.concat([pd.DataFrame(joint.embed(state, self.groups, self.enc["model"], x[s]).double().numpy(),
                                       index=self.manifest["species_ids"][s], columns=cols) for s in run_e1z.SPLITS])

    def test_z_only_dataset_drops_every_raw_input_and_keeps_outputs(self):
        state, _ = run_e1z.encoder_start("rand", 42, self.cfg, self.groups, self.enc["model"], self.types,
                                         self.scalers)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "init_net"
            run_e1z.write_z_only_dataset(self.dataset, target, self.z_frame(state), self.types["input"]["all"])
            types, tensors, _, _, manifest = runner.prepare(target, 1)
        self.assertEqual(types["input"]["all"], [f"z_{i}" for i in range(64)])
        self.assertEqual(types["output"], self.types["output"])
        self.assertEqual(manifest["species_ids"], self.manifest["species_ids"])
        for s in run_e1z.SPLITS:
            self.assertTrue(torch.equal(tensors[s]["output"], self.tensors[s]["output"], ), s)
            self.assertTrue(torch.equal(tensors[s]["mask"], self.tensors[s]["mask"]), s)

    @unittest.skipUnless((NOREG / "init_net/val.csv").exists(), "E1-noreg derived dataset not present")
    def test_pretrained_z_matches_the_z_columns_e1_noreg_trained_on(self):
        state, source = run_e1z.encoder_start("pretrained", 42, self.cfg, self.groups, self.enc["model"],
                                              self.types, self.scalers)
        self.assertTrue(source["path"].endswith("noreg-seed-42/pretrain/encoder.pt"))
        ours = self.z_frame(state)
        e1 = pd.read_csv(NOREG / "init_net/val.csv", index_col=0)[ours.columns]
        pd.testing.assert_frame_equal(ours.loc[e1.index], e1, check_exact=False, rtol=1e-6, atol=1e-6)

    def test_one_epoch_run_rescores_and_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "e1z"
            with patch("builtins.print"):
                result = run_e1z.run(self.cfg, "rand", 42, out, epochs=1)
            emb = json.loads((out / "embedding.json").read_text())
            self.assertEqual(emb["removed_inputs"], self.types["input"]["all"])
            self.assertFalse(emb["test_scored"])
            report = result["downstream"]
            self.assertFalse(report["test_scored"])
            scored = compare_arms.run_predictions(out / "downstream", "val")
            self.assertAlmostEqual(scored["logQ"], report["validation_metrics"]["logQ"], delta=1e-6)
            with self.assertRaisesRegex(ValueError, "already exists"):
                run_e1z.run(self.cfg, "rand", 42, out, epochs=1)


if __name__ == "__main__":
    unittest.main()
