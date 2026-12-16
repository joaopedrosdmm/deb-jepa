import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from project_code.evaluate import compare_arms as ca
from project_code.inference.parameters import PARAMETER_COLS
from project_code.report import bundle, figures, synthesis_figures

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
        return {"run": str(run_dir), "mode": "full", "device": "cpu", "seed": s, "species": SPECIES,
                "log_pred": pred, "log_true": self.truth, "logQ": ca.logq(np.abs(pred - self.truth))}

    @staticmethod
    def features(_, species):
        return pd.DataFrame({"species": species,
                             "class_input": ["class_other" if i % 4 == 0 else "own one-hot" for i in range(len(species))],
                             "nn_distance": np.linspace(0.5, 3.0, len(species))})

    @staticmethod
    def ranks(species):
        levels = ["genus"] * 20 + ["family"] * 12 + ["class or farther"] * (len(species) - 32)
        return pd.DataFrame({"species": species, "taxon_level": levels})

    def add_average(self):
        """An averaged arm 'AV' of E0 and X, scored against E0 like the real scorer does."""
        patterns = json.loads(self.arms_config.read_text())
        patterns["AV"] = {"average": ["E0", "X"]}
        self.arms_config.write_text(json.dumps(patterns))
        load = lambda path: self.predict(path, "val")
        runs = {a: ca.arm_runs(a, patterns, SEEDS, load) for a in ("E0", "AV")}
        keep = {"all": np.ones(len(SPECIES), bool), "without_overlap": ~np.isin(SPECIES, OVERLAP)}
        self.comparison["runs"]["AV"] = [{k: r[k] for k in ("run", "mode", "device", "seed", "logQ", "recorded_logQ",
                                                            "clipped_outputs", "code_commit")} for r in runs["AV"]]
        self.comparison["arms"]["AV"] = {b: ca.arm_summary(runs["AV"], runs["E0"], k) for b, k in keep.items()}
        self.write_comparison()
        desc = json.loads(self.descriptions.read_text())
        desc["groups"].append("Averages of arms")
        desc["arms"]["AV"] = {"label": "E0 + Ex", "group": "Averages of arms", "inputs": "34", "encoder": "none",
                              "pretraining": "none", "training": "none"}
        self.descriptions.write_text(json.dumps(desc))

    @staticmethod
    def overview(_):
        counts = pd.DataFrame([{"split": sp, "parameter": p, "count": n}
                               for sp, n in (("train", 100), ("val", 40), ("test", 40))
                               for p in ["species"] + PARAMETER_COLS])
        return counts, pd.DataFrame({"input": ["ab", "am"], "missing_fraction": [0.0, 0.1]})

    def build(self, output):
        return bundle.build(output, comparisons_dir=self.comparisons, arms_config=self.arms_config,
                            descriptions_path=self.descriptions, overlap_path=self.overlap,
                            taxonomy_csv=self.taxonomy, predict=self.predict, overview=self.overview,
                            features=self.features, ranks=self.ranks)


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

    def test_averaged_arm_is_bundled_and_left_out_of_best_single_arm(self):
        self.fake.add_average()
        tables, meta = self.fake.build(self.out)
        self.assertLessEqual(meta["max_logQ_difference_from_comparisons"], bundle.TOLERANCE)
        arms = tables["arms"].set_index("arm")
        self.assertEqual(arms.loc["AV", "mode"], "average")
        self.assertEqual(arms.loc["AV", "run_pattern"], "average of E0, X")
        self.assertTrue(tables["curves"][tables["curves"]["arm"] == "AV"].empty)
        av = tables["species_errors"][tables["species_errors"]["arm"] == "AV"].set_index(["species", "parameter"])
        s = SPECIES.index("Genus_s5")
        j = next(j for j, p in enumerate(PARAMETER_COLS) if np.isfinite(self.fake.truth[s, j]))
        expected = np.mean([self.fake.preds[(a, seed)][s, j] for a in ("E0", "X") for seed in SEEDS])
        self.assertAlmostEqual(av.loc[("Genus_s5", PARAMETER_COLS[j]), "log_pred"], expected, places=12)
        self.assertEqual(figures._best_arm(tables["gaps"], tables["arms"]), "X")
        figures.render(self.out, Path(self.tmp.name) / "figures")

    def test_breakdown_pools_small_groups_and_matches_scores(self):
        tables, meta = self.fake.build(self.out)
        bd, sp = tables["breakdown"], tables["species"]
        self.assertEqual(set(bd["facet"]), set(bundle.FACETS))
        self.assertTrue(meta["breakdown"]["exploratory"])
        # The fake taxonomy has no model column: every species is one "unknown" level.
        self.assertEqual(bd[(bd["facet"] == "model") & (bd["arm"] == "E0")]["level"].tolist(), ["unknown"])
        # The class-input facet keeps its small 'class_other' level (10 species) unpooled.
        ci = bd[(bd["facet"] == "class_input") & (bd["arm"] == "E0")]
        self.assertEqual(ci["level"].tolist(), ["own one-hot", "class_other"])
        self.assertEqual(ci["species"].tolist(), [30, 10])
        bands = bd[(bd["facet"] == "distance_band") & (bd["arm"] == "X")]
        self.assertEqual(bands["level"].tolist(), bundle.DISTANCE_BANDS)
        self.assertEqual(bands["species"].sum(), len(SPECIES))
        for r in bd[bd["arm"] == "X"].itertuples():
            self.assertAlmostEqual(r.gap, r.score - r.reference_score, places=12)
            self.assertLessEqual(r.ci_low, r.ci_high)
        self.assertTrue(bd[bd["arm"] == "E0"]["gap"].isna().all())
        # Over every species the score equals the protocol logQ when each parameter has an eligible species.
        err = bundle.error_matrix(tables["species_errors"], "X", SPECIES)
        whole = bd[(bd["facet"] == "distance_band") & (bd["arm"] == "X")]
        self.assertAlmostEqual(float(bundle._group_scores(err)), ca.logq(err), places=12)
        self.assertEqual(len(whole), 4)
        self.assertIn("nn_distance", sp.columns)
        # The closest-relative facet keeps the rank order and drops ranks with no species (here: order).
        tl = bd[(bd["facet"] == "taxon_level") & (bd["arm"] == "X")]
        self.assertEqual(tl["level"].tolist(), ["genus", "family", "class or farther"])
        self.assertEqual(tl["species"].tolist(), [20, 12, len(SPECIES) - 32])

    def test_identical_arm_has_zero_breakdown_gap(self):
        errors = pd.DataFrame({"arm": ["E0", "Y"] * 4, "species": ["a", "a", "b", "b", "c", "c", "d", "d"],
                               "parameter": PARAMETER_COLS[0], "abs_error": [0.1, 0.1, 0.4, 0.4, 0.2, 0.2, 0.3, 0.3]})
        sp = pd.DataFrame({"species": list("abcd"), "class": "Aves", "model": "std", "class_input": "own one-hot",
                           "nn_distance": [1.0, 2.0, 3.0, 4.0], "taxon_level": "genus"})
        bd = bundle.breakdown(errors, sp, ["E0", "Y"], min_level=1, draws=200)
        y = bd[bd["arm"] == "Y"]
        self.assertTrue((y["gap"] == 0).all() and (y["ci_low"] == 0).all() and (y["ci_high"] == 0).all())

    def test_arm_map_columns_never_overlap(self):
        long = "34 traits + 10 TabICL predictions = 44, a deliberately long entry"
        arms = pd.DataFrame([
            {"arm": "E0", "label": "E0", "group": "Reference", "inputs": "34 traits", "encoder": "none",
             "pretraining": "none", "training": "MLP"},
            {"arm": "ST-x", "label": "TabICL \u2192 MLP, long label", "group": "Stacking", "inputs": long,
             "encoder": "TabICL v2 (out-of-fold for training species)", "pretraining": "synthetic tables",
             "training": "MLP on traits plus cross-fitted predictions"}])
        fig = figures.arm_map({"arms": arms})
        renderer = fig.canvas.get_renderer()
        rows = {}
        for text in fig.axes[0].texts:
            rows.setdefault(round(text.get_position()[1], 3), []).append(text.get_window_extent(renderer))
        cells = [sorted(r, key=lambda b: b.x0) for r in rows.values() if len(r) == 5]
        self.assertEqual(len(cells), 3)  # the column titles and the two arms
        for row in cells:
            for left, right in zip(row, row[1:]):
                self.assertLess(left.x1, right.x0)
        figures.plt.close(fig)

    def test_figures_render_every_file(self):
        self.fake.build(self.out)
        written = figures.render(self.out, Path(self.tmp.name) / "figures")
        names = sorted(p.name for p in written)
        self.assertEqual(names, sorted(f"{n}.{e}" for n in figures.FIGURES for e in ("png", "svg")))
        self.assertTrue(all(p.stat().st_size > 0 for p in written))

    def test_synthesis_figures_render_from_a_bundle(self):
        self.fake.build(self.out)
        written = synthesis_figures.render(self.out, Path(self.tmp.name) / "synthesis", channels=[("Test", ["X"])])
        self.assertEqual(sorted(p.name for p in written), sorted(f"{n}.svg" for n in synthesis_figures.SVG))
        self.assertTrue(all(p.stat().st_size > 0 for p in written))

    def test_synthesis_forest_refuses_an_arm_missing_from_the_channels(self):
        self.fake.build(self.out)
        with self.assertRaisesRegex(ValueError, r"not in any synthesis channel: \['X'\]"):
            synthesis_figures.render(self.out, Path(self.tmp.name) / "synthesis")


class SpeciesFeatureTests(unittest.TestCase):
    def test_closest_rank_is_the_lowest_shared_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"species": ["t1", "t2"], "genus": ["G1", "G2"], "family": ["F1", "F2"],
                          "order": ["O1", "O1"]}).to_csv(Path(tmp) / "train.csv", index=False)
            pd.DataFrame({"species": ["g", "f", "o", "c"], "genus": ["G1", "Gx", "Gy", "Gz"],
                          "family": ["F1", "F2", "Fy", "Fz"], "order": ["O1", "O1", "O1", "Oz"]}
                         ).to_csv(Path(tmp) / "val.csv", index=False)
            r = bundle.closest_rank(["c", "g", "o", "f"], tmp).set_index("species")["taxon_level"]
            self.assertEqual(r.to_dict(), {"c": "class or farther", "g": "genus", "o": "order", "f": "family"})
            with self.assertRaisesRegex(ValueError, "not in"):
                bundle.closest_rank(["g", "absent"], tmp)

    def test_distance_and_class_input(self):
        rng = np.random.default_rng(0)
        cols = bundle.DISTANCE_INPUTS
        with tempfile.TemporaryDirectory() as tmp:
            train = pd.DataFrame(np.exp(rng.normal(size=(30, len(cols)))), columns=cols,
                                 index=pd.Index([f"t{i}" for i in range(30)], name="species"))
            near = train.iloc[:1].rename(index={"t0": "near"})
            far = (train.iloc[:1] * np.exp(8)).rename(index={"t0": "far"})
            val = pd.concat([near, far])
            val["class_other"] = [False, True]
            train.to_csv(Path(tmp) / "train.csv")
            val.to_csv(Path(tmp) / "val.csv")
            f = bundle.species_features(tmp, ["far", "near"]).set_index("species")
            self.assertGreater(f.loc["far", "nn_distance"], f.loc["near", "nn_distance"])
            self.assertEqual(f.loc["far", "class_input"], "class_other")
            self.assertEqual(f.loc["near", "class_input"], "own one-hot")
            with self.assertRaisesRegex(ValueError, "not in"):
                bundle.species_features(tmp, ["near", "absent"])


DASHBOARD = Path(__file__).resolve().parents[1] / "project_code" / "report" / "dashboard" / "index.html"
WIRING_CHECK = r"""
const fs = require("fs");
const [html, bundleJs] = [fs.readFileSync(process.argv[2], "utf8"), fs.readFileSync(process.argv[3], "utf8")];
const window = {}; eval(bundleJs);
const t = window.DEB_BUNDLE.tables.arms, cols = Object.keys(t);
const ARMS = t[cols[0]].map((_, i) => Object.fromEntries(cols.map(c => [c, t[c][i]])));
function arm(a) { return ARMS.find(r => r.arm === a); }
const src = html.slice(html.indexOf("function members(a)"), html.indexOf("var zOnly"));
eval(src + html.slice(html.indexOf("var zOnly"), html.indexOf("return w2;") + 10) + "}");
const ids = new Set([...html.matchAll(/id="a-([ne])-(\w+)"/g)].map(m => m[1] + m[2]));
console.log(JSON.stringify(ARMS.map(a => {
  const w = wiring(a);
  return {arm: a.arm, group: a.group, mode: a.mode, inputs: a.inputs, n: w.n, e: w.e, fm: w.fm ? w.fm.label : null,
          residual: !!w.residual,
          missing: w.n.map(x => "n" + x).concat(w.e.map(x => "e" + x)).filter(x => !ids.has(x))};
})));
"""


@unittest.skipUnless(shutil.which("node"), "Node.js not installed")
class DashboardWiringTests(unittest.TestCase):
    """Runs the dashboard's own wiring() over every arm of the latest committed bundle."""

    def test_every_arm_has_a_valid_path(self):
        bundles = sorted(Path(__file__).resolve().parents[1].glob("results/figures/*/bundle/bundle.js"))
        if not bundles:
            self.skipTest("no committed figure bundle")
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "check.js"
            script.write_text(WIRING_CHECK, encoding="utf-8")
            out = subprocess.run(["node", str(script), str(DASHBOARD), str(bundles[-1])],
                                 capture_output=True, text=True, check=True).stdout
        for w in json.loads(out):
            with self.subTest(arm=w["arm"]):
                self.assertEqual(w["missing"], [], "wiring names a node or edge the diagram lacks")
                self.assertIn("In", w["n"]); self.assertIn("O", w["n"])
                self.assertEqual(len(w["n"]), len(set(w["n"])), "a node is listed twice")
                self.assertEqual(len(w["e"]), len(set(w["e"])), "an edge is listed twice")
                into_out = {"MO", "IO", "AO"} & set(w["e"])
                if w["residual"]:
                    self.assertEqual(into_out, {"MO", "IO"}, "residual head: model and head both feed the output")
                else:
                    self.assertEqual(len(into_out), 1, "exactly one path into the output")
                if w["group"] == "Stacking":
                    self.assertTrue({"InI", "IM", "MO"} <= set(w["e"]))
                    self.assertEqual("Raw" in w["e"], "traits" in w["inputs"], "traits -> MLP edge iff traits are inputs")
                    self.assertNotIn("T", w["n"])
                    self.assertIsNotNone(w["fm"])
                if w["mode"] == "tfm" and w["group"] != "Stacking":
                    self.assertEqual(w["e"], ["InI", "IO"])


if __name__ == "__main__":
    unittest.main()
