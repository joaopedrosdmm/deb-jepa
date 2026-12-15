"""Add the tree to TabICL's inputs: an export with relative-mean columns (TFM-tabicl-taxo; runs in deb-jepa).

Reads the ordinary export (``results/TFM/data/trainval.npz``) and BL-relmean's chosen setting
(``k``, ``size``; chosen by CV on training species only, read from the BL-relmean reports, which
must all agree). Adds 11 input columns: the 10 relative-mean predictions (``relmean_<output>``,
standardized log scale) and the lowest rank shared with a training species (``relative_level``,
0 genus ... 4 phylum, 5 none). Training rows get out-of-fold values (10 folds, the folds of
BL-relmean's search; no label of the row's fold is used); validation rows use all training
species, as at prediction time. Writes a new export ``trainval-taxo.npz`` + ``.json`` with its own hash and the base
export's data files and provenance, so ``run_tfm`` runs on it unchanged and ``compare_arms``
scores the result like any foundation-model run. Never reads validation labels or test data.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..train import run_full
from . import run_relmean, run_tfm

ROOT = run_tfm.ROOT
DATA_DIR = ROOT / "results/TFM/data"
RELMEAN_RUNS = ROOT / "results/BL/relmean"


def chosen_setting(run_root=RELMEAN_RUNS):
    """BL-relmean's chosen ``{"k", "size"}``; every seed's report must agree and be a full run."""
    reports = sorted(Path(run_root).glob("seed-*/report.json"))
    if not reports:
        raise ValueError(f"no BL-relmean reports under {run_root}")
    choices = []
    for path in reports:
        rep = json.loads(path.read_text())
        if rep.get("model") != "relmean" or rep.get("smoke"):
            raise ValueError(f"{path}: not a full BL-relmean run")
        choices.append(rep["chosen"])
    if any(c != choices[0] for c in choices):
        raise ValueError("BL-relmean seeds chose different settings")
    return choices[0], [str(p) for p in reports]


def augment(base, output, choice, taxo_dir=run_relmean.TAXO_DIR, sources=()):
    base, output = Path(base).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f"{output} already exists; exports are never overwritten")
    meta = json.loads(base.with_suffix(".json").read_text())
    if run_tfm.sha256(base) != meta["npz_sha256"]:
        raise ValueError("base export differs from the hash recorded at export time")
    if meta.get("final_test"):
        raise ValueError("augment the train/val export only")
    with np.load(base, allow_pickle=False) as npz:
        saved = dict(npz)
    species = {s: saved[f"species_{s}"].tolist() for s in ("train", "val")}
    taxo = run_relmean.load_taxo(species, taxo_dir)
    (tax_tr, lw_tr), (tax_va, lw_va) = taxo["train"], taxo["val"]
    lw_tr, lw_va = run_relmean.standardize_weight(lw_tr, lw_va)
    feats = run_relmean.features(tax_tr, lw_tr, saved["y_train"].astype(np.float64), saved["m_train"],
                                 tax_va, lw_va, choice)
    names = [f"relmean_{c}" for c in saved["output_columns"].tolist()] + ["relative_level"]
    arrays = dict(saved)
    for split in ("train", "val"):
        means, level = feats[split]
        extra = np.column_stack([means, level.astype(float)]).astype(saved[f"x_{split}"].dtype)
        if not np.isfinite(extra).all():
            raise ValueError(f"non-finite tree columns for {split}")
        arrays[f"x_{split}"] = np.concatenate([saved[f"x_{split}"], extra], axis=1)
    arrays["input_columns"] = np.array(saved["input_columns"].tolist() + names)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "xb") as fh:
        np.savez(fh, **arrays)
    new = {**meta, "npz_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
           "augmented_from": {"file": str(base), "sha256": meta["npz_sha256"]},
           "tree_columns": names, "relmean_setting": choice,
           "training_columns": {"scheme": "out-of-fold", "folds": run_relmean.CV_FOLDS, "seed": run_relmean.CV_SEED}, "relmean_reports": list(sources),
           "taxonomy_files": {n: run_tfm.sha256(Path(taxo_dir) / n) for n in run_relmean.TAXO_FILES},
           "augment_code_commit": run_tfm.git_head(), "augment_working_tree_clean": run_tfm.git_clean()}
    new["source_sha256"] = {**meta["source_sha256"],
                            "project_code/tfm/augment_taxo.py": run_tfm.sha256(Path(__file__)),
                            "project_code/tfm/run_relmean.py": run_tfm.sha256(Path(run_relmean.__file__))}
    run_full.write_json(output.with_suffix(".json"), new)
    print(json.dumps({"output": str(output), "columns": len(arrays["input_columns"]), "setting": choice,
                      "sha256": new["npz_sha256"]}))
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=DATA_DIR / "trainval.npz")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "trainval-taxo.npz")
    parser.add_argument("--relmean-runs", type=Path, default=RELMEAN_RUNS)
    args = parser.parse_args()
    choice, sources = chosen_setting(args.relmean_runs)
    augment(args.base, args.output, choice, sources=sources)


if __name__ == "__main__":
    main()
