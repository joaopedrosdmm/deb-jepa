"""BL-relmean: predict a species' DEB outputs from the mean of its relatives in training (runs in deb-jepa).

The taxonomic 1-NN (``run_taxo1nn``) predicts from one relative and is far noisier than E0;
the mean over several congeners is about as accurate as E0 (note 12, F7). This runner turns
that pooled tree signal into a scorable arm. Per output, over the training species where the
output is observed, it shrinks each rank's mean towards its parent's:

    m_rank = (sum_rank + k * m_parent) / (n_rank + k),   phylum -> class -> order -> family -> genus,

with the global training mean as the root, so a species whose genus has no observed relative
falls back to the lowest rank it shares with training (k = 0 gives that rank's plain mean).
With ``size = "on"`` a per-output linear slope on log ultimate weight (fitted on training) is
removed first and added back, so relatives of different body size are compared fairly.

Labels are the export's standardized log outputs of E0 (``results/TFM/data/trainval.npz``,
D0's targets); taxonomy and ultimate weight come from ``data/processed/taxo1nn/{train,val}.csv``
(validation rows: inputs only; ``test.csv`` is never read). ``k`` and ``size`` are chosen on the
training species only, by the scorer's logQ of 10-fold out-of-fold predictions. The output is a
``predictions.npz`` + ``report.json`` in mode ``tfm``, scored by ``compare_arms`` like the
foundation models. Never scores anything. ``features`` also serves ``augment_taxo`` (TFM-tabicl-taxo; out-of-fold for training rows).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..evaluate.compare_arms import clip_bounded, log_parameters, logq
from ..train import run_baseline as readiness
from . import oof as oof_mod
from . import run_tfm

ROOT = run_tfm.ROOT
TAXO_DIR = ROOT / "data/processed/taxo1nn"
TAXO_FILES = ("train.csv", "val.csv")
RANKS = ("genus", "family", "order", "class", "phylum")  # lowest first
NO_RELATIVE = len(RANKS)  # level code: 0 genus ... 4 phylum, 5 none shared
GRID = tuple({"k": k, "size": s} for s in ("off", "on") for k in (0, 0.5, 1, 2, 5, 10, 20, 50))
CV_FOLDS = 10
CV_SEED = 42


def rank_keys(tax):
    """For each rank, the full path from phylum down to it, so equal names in different families differ."""
    tax = pd.DataFrame(tax, columns=list(RANKS)).astype(str)
    keys, path = {}, None
    for rank in reversed(RANKS):
        path = tax[rank] if path is None else path + "|" + tax[rank]
        keys[rank] = path.to_numpy()
    return keys


def _group_stats(keys, values, observed):
    frame = pd.DataFrame({"key": keys[observed], "v": values[observed]})
    grouped = frame.groupby("key")["v"]
    return grouped.sum().to_dict(), grouped.size().to_dict()


def shrunk_means(tax_train, y, m, tax_query, k, exclude_self=False):
    """Shrunk relative means for each query row and output.

    ``tax_*``: (n, 5) taxonomy in RANKS order; ``y``: (n_train, d) values; ``m``: (n_train, d)
    observed mask. With ``exclude_self`` the queries are the training rows themselves and each
    row's own value is left out (leave-one-out). Returns an (n_query, d) array.
    """
    y, m = np.asarray(y, dtype=float), np.asarray(m, dtype=bool)
    if exclude_self and len(tax_query) != len(tax_train):
        raise ValueError("exclude_self needs the training rows as queries")
    if k < 0:
        raise ValueError("k must be non-negative")
    train_keys, query_keys = rank_keys(tax_train), rank_keys(tax_query)
    out = np.empty((len(tax_query), y.shape[1]))
    for j in range(y.shape[1]):
        obs = m[:, j]
        if not obs.any():
            raise ValueError(f"output {j} has no observed training rows")
        own = np.where(exclude_self & obs, y[:, j], 0.0) if exclude_self else 0.0
        own_n = (obs.astype(float) if exclude_self else 0.0)
        total, count = y[obs, j].sum(), obs.sum()
        pred = np.full(len(tax_query), (total - own) / np.maximum(count - own_n, 1))
        for rank in reversed(RANKS):
            sums, counts = _group_stats(train_keys[rank], y[:, j], obs)
            s = np.array([sums.get(q, 0.0) for q in query_keys[rank]]) - own
            n = np.array([counts.get(q, 0) for q in query_keys[rank]], dtype=float) - own_n
            has = n > 0
            with np.errstate(invalid="ignore", divide="ignore"):
                pred = np.where(has, (s + k * pred) / (n + k), pred)
        out[:, j] = pred
    return out


def closest_level(tax_train, tax_query, exclude_self=False):
    """Lowest rank each query shares with a training row (0 genus ... 4 phylum, 5 none)."""
    train_keys, query_keys = rank_keys(tax_train), rank_keys(tax_query)
    level = np.full(len(tax_query), NO_RELATIVE)
    for i, rank in reversed(list(enumerate(RANKS))):
        counts = pd.Series(train_keys[rank]).value_counts().to_dict()
        n = np.array([counts.get(q, 0) for q in query_keys[rank]]) - (1 if exclude_self else 0)
        level = np.where(n > 0, i, level)
    return level


def size_slope(logw, y, m):
    """Per-output least-squares intercept and slope of y on log weight, over observed rows."""
    coef = np.empty((y.shape[1], 2))
    for j in range(y.shape[1]):
        obs = m[:, j]
        coef[j] = np.polyfit(logw[obs], y[obs, j], 1)[::-1]
    return coef


def predict(tax_train, logw_train, y, m, tax_query, logw_query, choice, exclude_self=False):
    """Relative-mean predictions (standardized log outputs) for the queries under ``choice``."""
    if choice["size"] == "off":
        return shrunk_means(tax_train, y, m, tax_query, choice["k"], exclude_self)
    if choice["size"] != "on":
        raise ValueError("size must be 'off' or 'on'")
    coef = size_slope(logw_train, y, m)
    trend = lambda w: coef[:, 0][None, :] + np.asarray(w)[:, None] * coef[:, 1][None, :]
    residual = shrunk_means(tax_train, y - trend(logw_train), m, tax_query, choice["k"], exclude_self)
    return residual + trend(logw_query)


def features(tax_train, logw_train, y, m, tax_val, logw_val, choice, folds=CV_FOLDS, seed=CV_SEED):
    """TabICL columns: out-of-fold relative means and levels for training, full-training ones for validation.

    Training rows are not leave-one-out: within a genus a leave-one-out mean moves against the
    row's own label (correlation -0.7 to -0.9 on D0), a pattern TabICL could learn and validation
    rows do not have. Out-of-fold columns (the size trend refitted in each fold) use no label of
    the row's fold.
    """
    ids = oof_mod.fold_ids(len(y), folds, seed)
    means = np.empty((len(y), np.asarray(y).shape[1]))
    level = np.empty(len(y), dtype=int)
    for f in range(folds):
        fit, held = ids != f, ids == f
        means[held] = predict(tax_train[fit], logw_train[fit], y[fit], m[fit], tax_train[held], logw_train[held], choice)
        level[held] = closest_level(tax_train[fit], tax_train[held])
    return {"train": (means, level),
            "val": (predict(tax_train, logw_train, y, m, tax_val, logw_val, choice),
                    closest_level(tax_train, tax_val))}


def cv_logq(tax, logw, y, m, choice, data, types, scaler, folds=CV_FOLDS, seed=CV_SEED):
    """The scorer's logQ of out-of-fold predictions on the training species (training labels only)."""
    ids = oof_mod.fold_ids(len(y), folds, seed)
    y_oof = np.empty_like(np.asarray(y, dtype=float))
    for f in range(folds):
        fit, held = ids != f, ids == f
        y_oof[held] = predict(tax[fit], logw[fit], y[fit], m[fit], tax[held], logw[held], choice)
    y_model, _ = clip_bounded(torch.tensor(y_oof, dtype=data["output"].dtype), types, scaler)
    y_pred = scaler.inverse_transform(y_model)
    log_pred, log_true = log_parameters(y_pred, data["output"], data, types)
    return logq(np.abs(log_pred - log_true))


def search(tax, logw, y, m, data, types, scaler, grid=GRID, folds=CV_FOLDS):
    rows = [{**c, "cv_logQ": cv_logq(tax, logw, y, m, c, data, types, scaler, folds)} for c in grid]
    best = min(rows, key=lambda r: r["cv_logQ"])  # ties: first grid point
    return {"k": best["k"], "size": best["size"]}, rows


def load_taxo(species, taxo_dir=TAXO_DIR):
    """Taxonomy (RANKS order) and log ultimate weight for train and val, in the export's species order."""
    taxo_dir = Path(taxo_dir)
    out = {}
    for split in ("train", "val"):
        frame = pd.read_csv(taxo_dir / f"{split}.csv", index_col=0)
        if set(frame.index) != set(species[split]):
            raise ValueError(f"taxo1nn {split} species differ from the export's")
        frame = frame.loc[species[split]]
        if frame[list(RANKS)].isna().any().any() or not (frame["Wwi"] > 0).all():
            raise ValueError(f"taxo1nn {split}: missing taxonomy or non-positive ultimate weight")
        out[split] = (frame[list(RANKS)].to_numpy(dtype=str), np.log(frame["Wwi"].to_numpy(dtype=float)))
    return out


def standardize_weight(logw_train, logw_other):
    mu, sd = logw_train.mean(), logw_train.std()
    return (logw_train - mu) / sd, (logw_other - mu) / sd


def run(seed, data, output, smoke=False, taxo_dir=TAXO_DIR, grid=GRID, folds=CV_FOLDS):
    start = time.monotonic()
    output = Path(output).resolve()
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(seed, Path(data).resolve(), output, smoke, Path(taxo_dir), grid, folds, start)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(seed, data, output, smoke, taxo_dir, grid, folds, start):
    meta = json.loads(data.with_suffix(".json").read_text())
    if run_tfm.sha256(data) != meta["npz_sha256"]:
        raise ValueError("export file differs from the hash recorded at export time")
    with np.load(data, allow_pickle=False) as npz:
        saved = dict(npz)
    species = {s: saved[f"species_{s}"].tolist() for s in ("train", "val")}
    taxo = load_taxo(species, taxo_dir)
    types, tensors, _, scalers, manifest = readiness.prepare(Path(meta["dataset_directory"]), 1)
    if manifest["files"] != meta["data_files"] or manifest["species_ids"]["train"] != species["train"]:
        raise ValueError("dataset differs from the export")
    np.random.seed(seed)
    (tax_tr, lw_tr), (tax_va, lw_va) = taxo["train"], taxo["val"]
    lw_tr, lw_va = standardize_weight(lw_tr, lw_va)
    y, m = saved["y_train"].astype(np.float64), saved["m_train"]
    train_data = tensors["train"]
    if smoke:
        # Mechanics only: the first grid point, 2 folds on 200 training rows, predictions on 10 of them.
        grid, folds, n = grid[:1], 2, 200
        tax_tr, lw_tr, y, m = tax_tr[:n], lw_tr[:n], y[:n], m[:n]
        train_data = {key: value[:n] for key, value in train_data.items()}
    choice, table = search(tax_tr, lw_tr, y, m, train_data, types, scalers["output"], grid, folds)
    if smoke:
        arrays = {"y_smoke": predict(tax_tr, lw_tr, y, m, tax_tr[:10], lw_tr[:10], choice)}
        levels = {}
    else:
        y_val = predict(tax_tr, lw_tr, y, m, tax_va, lw_va, choice)
        if not np.isfinite(y_val).all():
            raise ValueError("non-finite relative-mean predictions")
        arrays = {"y_val": y_val, "species_val": saved["species_val"]}
        level = closest_level(tax_tr, tax_va)
        levels = {RANKS[i] if i < NO_RELATIVE else "none": int((level == i).sum()) for i in range(NO_RELATIVE + 1)}
    np.savez(output / "predictions.npz", **arrays)
    report = {"mode": "tfm", "model": "relmean", "seed": seed, "device": "cpu", "smoke": smoke, "test_scored": False,
              "splits_predicted": sorted(k[2:] for k in arrays if k.startswith("y_")),
              "dataset_directory": meta["dataset_directory"], "input_file": str(data),
              "input_sha256": meta["npz_sha256"], "data_files": meta["data_files"],
              "export_code_commit": meta["code_commit"], "export_source_sha256": meta["source_sha256"],
              "taxonomy_files": {n: run_tfm.sha256(taxo_dir / n) for n in TAXO_FILES},
              "training_species": int(len(y)), "cv_folds": folds, "cv_seed": CV_SEED,
              "hyperparameter_search": table, "chosen": choice, "validation_closest_level": levels,
              "code_commit": run_tfm.git_head(), "working_tree_clean": run_tfm.git_clean(),
              "source_sha256": {"project_code/tfm/run_relmean.py": run_tfm.sha256(Path(__file__))},
              "environment": run_tfm.environment(), "duration_seconds": time.monotonic() - start}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", newline="\n")
    print(json.dumps({"mode": "tfm", "model": "relmean", "seed": seed, "output": str(output), "smoke": smoke,
                      "chosen": choice, "duration_seconds": report["duration_seconds"]}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "results/TFM/data/trainval.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="one grid point, 200 training rows, no validation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.seed, args.data, args.output, args.smoke)


if __name__ == "__main__":
    main()
