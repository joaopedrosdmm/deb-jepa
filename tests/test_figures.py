import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from project_code.evaluate import compare_arms as ca
from project_code.inference.parameters import PARAMETER_COLS
from project_code.report import bundle, figures

SEEDS = [1, 2]
SPECIES = [f"Genus_s{i}" for i in range(40)]
OVERLAP = ["Genus_s3"]


class FakeResults:
    """A tiny results tree: arms E0 and X, two seeds, one committed-style comparison."""

    def __init__(self, root):
        self.root = Path(root)
        rng = np.random.default_rng(3)
        truth = rng.normal(size=(len(SPECIES), len(PARAMETER_COLS)))
        truth[rng.random(truth.shape) < 0.2] = np.nan
        self.preds = {(a, s): truth + rng.normal(scale=0.4 if a == "E0" else 0.3, size=truth.shape)
                      for a in ("E0", "X") for s in SEEDS}
        self.truth = truth
        patterns, runs_json = {}, {}
        for a in ("E0", "X"):
            patterns[a] = str(self.root / "runs" / a / "seed-{seed}")
            for s in SEEDS:
                d = Path(patterns[a].format(seed=s))
                d.mkdir(parents=True)
                pd.DataFrame({"epoch_index": range(5), "train_loss": np.linspace(1, 0.5, 5),
                              "val_loss": np.linspace(1, 0.6, 5), "MAPE": 0.0, "sMAPE": 0.0,
                              "logQ": np.linspace(1.2, 0.8, 5), "DEB Loss": 0.0}).to_csv(d / "traces.csv", index=False)
        self.arms_config = self.root / "arms.json"
        self.arms_config.write_text(json.dumps(patterns))
        runs = {a: [self.predict(Path(patterns[a].format(seed=s)), "val") for s in SEEDS] for a in ("E0", "X")}
        keep = {"all": np.ones(len(SPECIES), bool), "without_overlap": ~np.isin(SPECIES, OVERLAP)}
        self.comparison = {
            "split": "val", "reference": "E0", "seeds": SEEDS, "excluded_overlap_species": OVERLAP,
            "runs": {a: [{"run": r["run"], "mode": "full", "device": "cpu", "seed": r["seed"], "logQ": r["logQ"],
                          "recorded_logQ": r["logQ"], "clipped_outputs": None, "code_commit": "abc"} for r in rs]
                     for a, rs in runs.items()},
            "arms": {a: {b: ca.arm_summary(runs[a], None if a == "E0" else runs["E0"], k) for b, k in keep.items()}
                     for a in ("E0", "X")}}
        self.comparisons = self.root / "comparisons"
        (self.comparisons / "2026-01-01-x").mkdir(parents=True)
        self.write_comparison()
        self.descriptions = self.root / "descriptions.json"
        self.descriptions.write_text(json.dumps({"groups": ["Reference", "Same-table T-JEPA"], "arms": {
            "E0": {"label": "E0", "group": "Reference", "inputs": "34", "encoder": "none", "pretraining": "none",
                   "training": "MLP"},
            "X": {"label": "Ex", "group": "Same-table T-JEPA", "inputs": "98", "encoder": "frozen",
                  "pretraining": "train", "training": "MLP"}}}))
        self.overlap = self.root / "overlap.json"
        self.overlap.write_text(json.dumps({"val": OVERLAP, "test": []}))
        self.taxonomy = self.root / "taxonomy.csv"
        pd.DataFrame({"Row": SPECIES[:-1], "phylum": "Chordata", "class": ["Aves", "Mammalia"] * 19 + ["Aves"],
                      "order": "o"}).to_csv(self.taxonomy, index=False)

    def write_comparison(self):
        (self.comparisons / "2026-01-01-x" / "comparison.json").write_text(json.dumps(self.comparison))

    def predict(self, run_dir, split):
        if split != "val":
            raise AssertionError("the bundle must only ask for validation predictions")
        a, s = Path(run_dir).parent.name, int(Path(run_dir).name.split("-")[1])
        pred = self.preds[(a, s)]
        return {"run": str(run_dir), "seed": s, "species": SPECIES, "log_pred": pred, "log_true": self.truth,
                "logQ": ca.logq(np.abs(pred - self.truth))}

    @staticmethod
    def overview(_):
        counts = pd.DataFrame([{"split": sp, "parameter": p, "count": n}
                               for sp, n in (("train", 100), ("val", 40), ("test", 40))
                               for p in ["species"] + PARAMETER_COLS])
        return counts, pd.DataFrame({"input": ["ab", "am"], "missing_fraction": [0.0, 0.1]})

    def build(self, output):
        return bundle.build(output, comparisons_dir=self.comparisons, arms_config=self.arms_config,
                            descriptions_path=self.descriptions, overlap_path=self.overlap,
                            taxonomy_csv=self.taxonomy, predict=self.predict, overview=self.overview)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fake = FakeResults(self.tmp.name)
        self.out = Path(self.tmp.name) / "bundle"

    def tearDown(self):
        self.tmp.cleanup()

    def test_tables_copy_the_comparison_and_reproduce_its_logq(self):
        tables, meta = self.fake.build(self.out)
        x = tables["gaps"].set_index(["arm", "block"]).loc[("X", "all")]
        s = self.fake.comparison["arms"]["X"]["all"]
        self.assertEqual(x["gap"], s["seed_averaged_gap"])
        self.assertEqual((x["ci_low"], x["ci_high"]), (s["gap_ci95"]["low"], s["gap_ci95"]["high"]))
        self.assertEqual(x["verdict"], s["verdict"])
        self.assertLessEqual(meta["max_logQ_difference_from_comparisons"], bundle.TOLERANCE)
        self.assertEqual(len(tables["per_seed"]), 4)
        self.assertEqual(len(tables["per_parameter"]), 2 * 2 * len(PARAMETER_COLS))
        self.assertEqual(int(np.isfinite(self.fake.truth).sum()) * 2, len(tables["species_errors"]))
        self.assertEqual(len(tables["curves"]), 2 * 2 * 5)
        sp = tables["species"].set_index("species")
        self.assertEqual(sp.loc[SPECIES[-1], "class"], "unknown")
        self.assertTrue(sp.loc[OVERLAP[0], "overlap"])
        for name in ("gaps", "species_errors", "manifest"):
            self.assertTrue(any(self.out.glob(f"{name}.*")))

    def test_refuses_an_existing_output_folder(self):
        self.out.mkdir()
        with self.assertRaises(ValueError):
            self.fake.build(self.out)

    def test_refuses_a_comparison_on_the_test_split(self):
        self.fake.comparison["split"] = "test"
        self.fake.write_comparison()
        with self.assertRaises(ValueError):
            self.fake.build(self.out)

    def test_mismatch_with_the_comparison_raises(self):
        self.fake.comparison["arms"]["X"]["all"]["seed_averaged_logQ"] += 1e-3
        self.fake.write_comparison()
        with self.assertRaises(ValueError):
            self.fake.build(self.out)

    def test_bundle_js_holds_every_table(self):
        tables, _ = self.fake.build(self.out)
        text = (self.out / "bundle.js").read_text()
        prefix = "window.DEB_BUNDLE = "
        self.assertTrue(text.startswith(prefix))
        payload = json.loads(text[len(prefix):].rstrip().rstrip(";"))
        self.assertEqual(set(payload["tables"]), set(tables))
        self.assertEqual(payload["meta"]["arms"], ["E0", "X"])

    def test_joint_arm_takes_the_unfreeze_epoch_from_its_report(self):
        for run in self.fake.comparison["runs"]["X"]:
            run["mode"] = "joint"
            d = Path(run["run"])
            pd.DataFrame({"epoch": [0, 25, 50], "encoder_trainable": [False, False, True],
                          "encoder_relative_drift": [0.0, 0.0, 0.1]}).to_csv(d / "joint-traces.csv", index=False)
            (d / "report.json").write_text(json.dumps({"joint": {"unfreeze_epoch": 37}}))
        self.fake.write_comparison()
        tables, _ = self.fake.build(self.out)
        enc = tables["encoder"]
        un = enc[(enc["arm"] == "X") & (enc["metric"] == "unfreeze_epoch")]
        self.assertEqual(un["value"].tolist(), [37.0, 37.0])
        self.assertEqual(un["epoch"].tolist(), [37, 37])
        self.assertEqual(len(enc[(enc["arm"] == "X") & (enc["metric"] == "encoder_relative_drift")]), 6)
        figures.render(self.out, Path(self.tmp.name) / "figures")

    def test_figures_render_every_file(self):
        self.fake.build(self.out)
        written = figures.render(self.out, Path(self.tmp.name) / "figures")
        names = sorted(p.name for p in written)
        self.assertEqual(names, sorted(f"{n}.{e}" for n in figures.FIGURES for e in ("png", "svg")))
        self.assertTrue(all(p.stat().st_size > 0 for p in written))


if __name__ == "__main__":
    unittest.main()
