import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from project_code.tfm import augment_taxo as a, export, run_relmean, run_tfm
from tests.test_tfm import fake_factory

CHOICE = {"k": 1, "size": "off"}


class AugmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.base = root / "data/trainval.npz"
        export.export(cls.base)
        cls.out = root / "data/trainval-taxo.npz"
        cls.meta = a.augment(cls.base, cls.out, CHOICE, sources=["r.json"])
        with np.load(cls.base, allow_pickle=False) as npz:
            cls.saved = dict(npz)
        with np.load(cls.out, allow_pickle=False) as npz:
            cls.aug = dict(npz)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_adds_eleven_columns_and_keeps_everything_else(self):
        self.assertEqual(self.aug["x_train"].shape, (1647, 45))
        self.assertEqual(self.aug["x_val"].shape, (353, 45))
        np.testing.assert_array_equal(self.aug["x_train"][:, :34], self.saved["x_train"])
        np.testing.assert_array_equal(self.aug["x_val"][:, :34], self.saved["x_val"])
        for key in ("y_train", "m_train", "species_train", "species_val", "output_columns"):
            np.testing.assert_array_equal(self.aug[key], self.saved[key])
        self.assertEqual(self.aug["input_columns"].tolist()[-1], "relative_level")
        self.assertNotIn("y_val", self.aug)

    def test_meta_hash_matches_and_keeps_the_base_data_files(self):
        self.assertEqual(run_tfm.sha256(self.out), self.meta["npz_sha256"])
        base_meta = json.loads(self.base.with_suffix(".json").read_text())
        self.assertEqual(self.meta["data_files"], base_meta["data_files"])
        self.assertEqual(self.meta["augmented_from"]["sha256"], base_meta["npz_sha256"])
        self.assertEqual(self.meta["relmean_setting"], CHOICE)

    def test_training_columns_never_use_a_rows_own_label(self):
        y = self.saved["y_train"].astype(np.float64)
        species = {s: self.saved[f"species_{s}"].tolist() for s in ("train", "val")}
        taxo = run_relmean.load_taxo(species)
        (tax, lw), (tax_v, lw_v) = taxo["train"], taxo["val"]
        lw, lw_v = run_relmean.standardize_weight(lw, lw_v)
        for row in (0, 500, 1646):  # one row at a time: other rows legitimately use this row's label
            changed = y.copy()
            changed[row] += 50.0
            again = run_relmean.features(tax, lw, changed, self.saved["m_train"], tax_v, lw_v, CHOICE)
            np.testing.assert_allclose(again["train"][0][row], self.aug["x_train"][row, 34:44], rtol=1e-5, atol=1e-5)

    def test_training_columns_are_out_of_fold(self):
        self.assertEqual(self.meta["training_columns"], {"scheme": "out-of-fold", "folds": 10, "seed": 42})
        y = self.saved["y_train"].astype(np.float64)
        species = {s: self.saved[f"species_{s}"].tolist() for s in ("train", "val")}
        taxo = run_relmean.load_taxo(species)
        (tax, lw), (tax_v, lw_v) = taxo["train"], taxo["val"]
        lw, lw_v = run_relmean.standardize_weight(lw, lw_v)
        held = run_relmean.oof_mod.fold_ids(len(y), 10, 42) == 3
        changed = y.copy()
        changed[held] += 50.0  # every label of one fold
        again = run_relmean.features(tax, lw, changed, self.saved["m_train"], tax_v, lw_v, CHOICE)
        np.testing.assert_allclose(again["train"][0][held], self.aug["x_train"][held, 34:44], rtol=1e-5, atol=1e-5)

    def test_refuses_to_overwrite(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            a.augment(self.base, self.out, CHOICE)

    def test_run_tfm_accepts_the_augmented_export(self):
        report = run_tfm.run("tabicl", 42, self.out, Path(self.tmp.name) / "runs/tabicl", device="cpu",
                             smoke=True, factory=fake_factory)
        self.assertEqual(report["input_sha256"], self.meta["npz_sha256"])

    def test_chosen_setting_requires_agreeing_full_runs(self):
        root = Path(self.tmp.name) / "relmean"
        for seed, choice in ((42, CHOICE), (43, CHOICE)):
            (root / f"seed-{seed}").mkdir(parents=True)
            (root / f"seed-{seed}/report.json").write_text(json.dumps(
                {"model": "relmean", "smoke": False, "chosen": choice}))
        self.assertEqual(a.chosen_setting(root)[0], CHOICE)
        (root / "seed-44").mkdir()
        (root / "seed-44/report.json").write_text(json.dumps({"model": "relmean", "smoke": False,
                                                              "chosen": {"k": 2, "size": "off"}}))
        with self.assertRaisesRegex(ValueError, "different settings"):
            a.chosen_setting(root)


if __name__ == "__main__":
    unittest.main()
