"""Diogo's taxonomic 1-NN as a scorable run, written like a foundation-model run (runs in deb-jepa).

The model (``project_code/algorithms/taxonomic_1nn.py``) predicts a species' DEB parameters
from its taxonomically nearest training species, rescaled to the query's body size. Its data
``data/processed/taxo1nn`` holds the same species as D0; only ``train.csv`` and ``val.csv``
are read here, never ``test.csv``. Hyperparameters come from a fixed grid, chosen by
10-fold cross-validation on the training species only (pre-registered in
docs/evaluation-protocol.md). Before prediction, the values of estimated parameters are
removed from the validation inputs: the model reads a query's parameter values only where
they are fixed, and this makes that guarantee explicit.

Predictions are mapped to E0's ten outputs, standardized with E0's scalers and saved as
``predictions.npz`` with a ``report.json`` in mode ``tfm``, so ``compare_arms`` scores the
run exactly like the foundation models. This runner never scores anything.

``FastTaxonomicKNNRegressor`` computes the same distance matrix as Diogo's model with numpy
instead of Python loops (equality is tested); predictions go through the original code.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..algorithms.taxonomic_1nn import TaxonomicKNNRegressor, TaxonomicLabelEncoder
from ..data.load_data import load_col_types
from ..data.prepare_data_sklearn import get_features_targets
from ..train import run_baseline as readiness
from . import run_tfm

ROOT = run_tfm.ROOT
TAXO_DIR = ROOT / "data/processed/taxo1nn"
TAXO_FILES = ("train.csv", "val.csv", "types_of_col.json")
GRID = tuple({"ultimate_weight_factor": u, "deb_model_factor": d}
             for u in (0.001, 0.01, 0.1, 0.688, 1, 10, 100) for d in (0, 0.4))
CV_FOLDS = 10
CV_STATE = 42
FIXED = {"n_neighbors": 1, "use_scaling_relationships": True, "output_scaler_type": "none"}


class FastTaxonomicKNNRegressor(TaxonomicKNNRegressor):
    """Diogo's regressor with a vectorized distance matrix (same terms, same order of additions)."""

    def _compute_distance_matrix(self, data_queries, data_indexed, data_split='test'):
        q, x = np.asarray(data_queries, dtype=float), np.asarray(data_indexed, dtype=float)
        taxonomy = np.zeros((q.shape[0], x.shape[0]))
        for c in self.taxonomy_cols:
            taxonomy += q[:, c][:, None] != x[:, c][None, :]
        weight = np.abs(q[:, self.wi_col][:, None] - x[:, self.wi_col][None, :])
        fixed = np.zeros_like(taxonomy)
        with np.errstate(divide="ignore", invalid="ignore"):
            for col, col_idx in self.input_col_idx_dict.items():
                rows = np.flatnonzero(q[:, self.estim_col_idx_dict[col]] == 0)
                if rows.size:
                    fixed[rows] += np.abs(np.log(q[rows, col_idx])[:, None] - np.log(x[:, col_idx])[None, :])
        distance = taxonomy + self.ultimate_weight_factor * weight + self.PENALTY_NO_ESTIM * fixed
        distance += self.deb_model_factor * (q[:, self.abj_col][:, None] + x[:, self.abj_col][None, :])
        if data_split == 'train':
            off_diagonal = np.arange(q.shape[0])[:, None] != np.arange(x.shape[0])[None, :]
            distance[(distance == 0) & off_diagonal] += 1e-10
        return distance


def load_taxo(taxo_dir=TAXO_DIR):
    """Training and validation frames (index = species) and the column types; test is never read."""
    taxo_dir = Path(taxo_dir)
    types = load_col_types(taxo_dir.name, datasets_folder=taxo_dir.parent)
    frames = {s: pd.read_csv(taxo_dir / f"{s}.csv", index_col=0) for s in ("train", "val")}
    return frames, types


def remove_estimated_values(df, types):
    """Blank the values of parameters that are estimated (the prediction targets) in a query frame."""
    out = df.copy()
    for col in types["output"]["all"]:
        estimated = out[f"estim_{col}"].astype(bool)
        out.loc[estimated, col] = np.nan
    return out


def make_encoder(train, types):
    encoder = TaxonomicLabelEncoder(all_col_names=types["input"]["all"] + types["output"]["all"],
                                    taxonomy_col_names=types["input"]["category"])
    encoder.fit_transform(train)
    return encoder


def make_config(choice, types, encoder):
    return {**FIXED, **choice, "col_types": types, "taxonomy_encoder": encoder}


def search(data, types, encoder, grid=GRID, folds=CV_FOLDS):
    """Mean CV logQ (Diogo's evaluator) for each grid point; the lowest wins, ties to the first."""
    from ..train.calibrate_sklearn_model import evaluate_config
    rows = []
    for choice in grid:
        cv = evaluate_config(config=make_config(choice, types, encoder), base_model=FastTaxonomicKNNRegressor,
                             col_types=types, data=data, random_state=CV_STATE, n_splits=folds)
        rows.append({**choice, "cv_logQ": float(cv["logQ"].mean())})
    best = min(rows, key=lambda r: r["cv_logQ"])
    return {k: best[k] for k in grid[0]}, rows


def fit(train, types, encoder, choice):
    from ..train.train_sklearn_model import train_sklearn_model
    data = get_features_targets(data={"train": encoder.transform(train)}, col_types=types)["train"]
    return train_sklearn_model(base_model=FastTaxonomicKNNRegressor, config=make_config(choice, types, encoder),
                               data=data, col_types=types)


def predict_parameters(model, query, types, encoder):
    """Predicted parameters (taxo1nn output columns) for the rows of ``query``, estimated values removed."""
    blanked = encoder.transform(remove_estimated_values(query, types))
    x = blanked[types["input"]["all"]].astype(float).to_numpy()
    return pd.DataFrame(model.predict(x), index=query.index, columns=types["output"]["all"])


def to_outputs(params, columns):
    """E0's output columns (natural scale) from DEB parameters."""
    p = params
    out = {"p_M": p["p_M"], "1-kap": 1 - p["kap"], "v": p["v"], "s_p_M": p["s_p_M"],
           "s_Hb_p": p["E_Hb"] / p["E_Hp"], "s_Hb_j": p["E_Hb"] / p["E_Hj"], "s_Hj_p": p["E_Hj"] / p["E_Hp"],
           "E_Hp": p["E_Hp"], "k_J": p["k_J"], "1/s_M": 1 / p["s_M"]}
    missing = [c for c in columns if c not in out]
    if missing:
        raise ValueError(f"no mapping for E0 outputs {missing}")
    return np.column_stack([np.asarray(out[c], dtype=np.float64) for c in columns])


def to_model_scale(y_natural, scaler, mask, dtype):
    """Standardized log outputs as the scorer reads them; entries the scorer imputes (mask 0) are set to 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = scaler.transform(torch.tensor(y_natural, dtype=dtype)).numpy().astype(np.float64)
    m = np.asarray(mask, dtype=bool)
    if not np.isfinite(y[m]).all():
        raise ValueError("non-finite predictions on eligible outputs")
    y[~m] = 0.0
    return y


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
    frames, types = load_taxo(taxo_dir)
    train, val = frames["train"], frames["val"]
    if set(train.index) != set(saved["species_train"].tolist()) or set(val.index) != set(saved["species_val"].tolist()):
        raise ValueError("taxo1nn species differ from the export's training or validation species")
    train = train.loc[saved["species_train"].tolist()]
    np.random.seed(seed)
    if smoke:
        # Mechanics only: the first grid point, 2 folds on 200 training rows, predictions on 10 of them.
        grid, folds, train = grid[:1], 2, train.iloc[:200]
    encoder = make_encoder(train, types)
    data_train = get_features_targets(data={"train": encoder.transform(train)}, col_types=types)["train"]
    choice, table = search(data_train, types, encoder, grid=grid, folds=folds)
    model = fit(train, types, encoder, choice)
    if smoke:
        arrays = {"y_smoke": predict_parameters(model, train.iloc[:10], types, encoder).to_numpy()}
    else:
        dataset = Path(meta["dataset_directory"])
        e0_types, tensors, _, scalers, _ = readiness.prepare(dataset, 1)
        species = saved["species_val"].tolist()
        params = predict_parameters(model, val.loc[species], types, encoder)
        y_natural = to_outputs(params, saved["output_columns"].tolist())
        arrays = {"y_val": to_model_scale(y_natural, scalers["output"], tensors["val"]["mask"].numpy(),
                                          tensors["val"]["output"].dtype),
                  "species_val": saved["species_val"]}
    np.savez(output / "predictions.npz", **arrays)
    report = {"mode": "tfm", "model": "taxo1nn", "seed": seed, "device": "cpu", "smoke": smoke, "test_scored": False,
              "splits_predicted": sorted(k[2:] for k in arrays if k.startswith("y_")),
              "dataset_directory": meta["dataset_directory"], "input_file": str(data),
              "input_sha256": meta["npz_sha256"], "data_files": meta["data_files"],
              "export_code_commit": meta["code_commit"], "export_source_sha256": meta["source_sha256"],
              "taxonomy_files": {n: run_tfm.sha256(taxo_dir / n) for n in TAXO_FILES},
              "training_species": int(len(train)), "fixed_settings": FIXED, "cv_folds": folds,
              "cv_random_state": CV_STATE, "hyperparameter_search": table, "chosen": choice,
              "code_commit": run_tfm.git_head(), "working_tree_clean": run_tfm.git_clean(),
              "source_sha256": {f"project_code/{p}": run_tfm.sha256(ROOT / "project_code" / p)
                                for p in ("tfm/run_taxo1nn.py", "algorithms/taxonomic_1nn.py")},
              "environment": run_tfm.environment(), "duration_seconds": time.monotonic() - start}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", newline="\n")
    print(json.dumps({"mode": "tfm", "model": "taxo1nn", "seed": seed, "output": str(output), "smoke": smoke,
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
