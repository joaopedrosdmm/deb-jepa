"""Cross-fitted foundation-model predictions for stacking (ST arms; runs in deb-tfm).

Reads the export written by ``project_code.tfm.export``. The training species are split
into ``--folds`` folds by a seeded shuffle. For each fold the model is fitted per output
on the observed rows of the other folds and predicts every species of this fold, so no
training species' feature was made with its own label (out-of-fold, OOF). Validation
species get the ordinary prediction: the model fitted on all training species, as in
``run_tfm``. The export holds no validation or test labels, so those features cannot
depend on them. Test species are predicted (never scored) only from a ``--final-test``
export, run into ``results/ST-final/``; from the ordinary export ``run_stack`` fills a
placeholder for them, which the scorer refuses on the test split.

Writes ``oof.csv`` (species, split, one column per output in the standardized log scale of
E0) and ``report.json``. Never scores anything. Only numpy, pandas and the standard library
are imported at module level, so the module (and its tests) also load in deb-jepa.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import run_tfm

ROOT = run_tfm.ROOT
FOLDS = 5
PREFIX = "st_"


def fold_ids(n, folds, seed):
    """Fold index of each of ``n`` rows: a seeded shuffle cut into ``folds`` near-equal parts."""
    if not 2 <= folds <= n:
        raise ValueError("folds must be between 2 and the number of rows")
    ids = np.empty(n, dtype=np.int64)
    for k, part in enumerate(np.array_split(np.random.default_rng(seed).permutation(n), folds)):
        ids[part] = k
    return ids


def cross_fit(factory, x_train, y_train, m_train, x_eval, folds):
    """Out-of-fold predictions for the training rows, and full-fit predictions for each array of ``x_eval``.

    ``folds`` is the fold index per training row. Returns ``(oof, eval_preds, rows)`` where
    ``rows[k][j]`` is the number of training rows output ``j`` was fitted on for fold ``k``
    (``"all"`` for the full fit).
    """
    oof = np.full(y_train.shape, np.nan, dtype=np.float64)
    rows = {}
    for k in np.unique(folds):
        held, rest = folds == k, folds != k
        preds, fitted, _, _, _ = run_tfm.fit_predict(factory, x_train[rest], y_train[rest], m_train[rest],
                                                     {"fold": x_train[held]})
        oof[held] = preds["fold"]
        rows[int(k)] = fitted
    preds, fitted, _, checkpoints, _ = run_tfm.fit_predict(factory, x_train, y_train, m_train, x_eval)
    rows["all"] = fitted
    return oof, preds, rows, checkpoints


def run(model, seed, data, output, device="cuda", folds=FOLDS, factory=None, reference=None):
    start = time.monotonic()
    output = Path(output).resolve()
    if model not in run_tfm.MODELS:
        raise ValueError(f"model must be one of {run_tfm.MODELS}")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(model, seed, Path(data).resolve(), output, device, folds, factory, reference, start)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(model, seed, data, output, device, folds, factory, reference, start):
    meta = json.loads(data.with_suffix(".json").read_text())
    if run_tfm.sha256(data) != meta["npz_sha256"]:
        raise ValueError("export file differs from the hash recorded at export time")
    with np.load(data, allow_pickle=False) as npz:
        saved = dict(npz)
    x_train, y_train, m_train = saved["x_train"], saved["y_train"], saved["m_train"]
    if factory is None:
        factory = lambda: run_tfm.make_regressor(model, seed, device)
    seeded = lambda: (run_tfm.seed_everything(seed), factory())[1]
    ids = fold_ids(len(x_train), folds, seed)
    splits = [s for s in ("val", "test") if f"x_{s}" in saved]
    oof, preds, rows, checkpoints = cross_fit(seeded, x_train, y_train, m_train,
                                              {s: saved[f"x_{s}"] for s in splits}, ids)
    if not (np.isfinite(oof).all() and all(np.isfinite(p).all() for p in preds.values())):
        raise ValueError("non-finite stacking features")

    outputs = [str(c) for c in saved["output_columns"]]
    columns = [f"{PREFIX}{j}" for j in range(len(outputs))]
    frame = pd.concat(
        [pd.DataFrame(oof, index=saved["species_train"], columns=columns).assign(split="train", fold=ids)]
        + [pd.DataFrame(preds[s], index=saved[f"species_{s}"], columns=columns).assign(split=s, fold=-1)
           for s in splits])
    frame.index.name = "species"
    frame = frame[["split", "fold"] + columns]
    frame.to_csv(output / "oof.csv", lineterminator="\n", float_format="%.17g")

    agreement = None
    if reference is not None:
        # The full fit is the run_tfm recipe; its validation predictions should match that arm's.
        with np.load(Path(reference) / "predictions.npz", allow_pickle=False) as npz:
            ref = dict(npz)
        if list(ref["species_val"]) != list(saved["species_val"]):
            raise ValueError("reference run predicts different validation species")
        agreement = {"reference": str(reference),
                     "max_abs_difference_val": float(np.max(np.abs(ref["y_val"] - preds["val"])))}

    report = {"mode": "tfm-oof", "model": model, "seed": seed, "device": device, "folds": folds,
              "test_scored": False, "test_predicted": "test" in splits, "columns": dict(zip(columns, outputs)),
              "fold_sizes": np.bincount(ids).tolist(), "training_rows_per_fold_and_output": rows,
              "reference_agreement": agreement,
              "dataset_directory": meta["dataset_directory"], "input_file": str(data),
              "input_sha256": meta["npz_sha256"], "data_files": meta["data_files"],
              "export_code_commit": meta["code_commit"],
              "oof_sha256": run_tfm.sha256(output / "oof.csv"),
              "checkpoints": {c: run_tfm.sha256(c) for c in checkpoints},
              "code_commit": run_tfm.git_head(), "working_tree_clean": run_tfm.git_clean(),
              "source_sha256": {f"project_code/tfm/{p}": run_tfm.sha256(Path(__file__).with_name(p))
                                for p in ("oof.py", "run_tfm.py")},
              "environment": {**run_tfm.environment(), "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")},
              "duration_seconds": time.monotonic() - start}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", newline="\n")
    print(json.dumps({"mode": "tfm-oof", "model": model, "seed": seed, "output": str(output),
                      "reference_agreement": agreement, "duration_seconds": report["duration_seconds"]}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=run_tfm.MODELS, default="tabicl")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "results/TFM/data/trainval.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="run_tfm folder of the same model and seed, to compare val")
    parser.add_argument("--folds", type=int, default=FOLDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-download", action="store_true", help="let the packages fetch missing checkpoints")
    args = parser.parse_args()
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    import torch
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but torch.cuda.is_available() is False")
    run(args.model, args.seed, args.data, args.output, args.device, args.folds, reference=args.reference)


if __name__ == "__main__":
    main()
