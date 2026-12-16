"""ST-tabicl-corr: TabICL's prediction plus a small learned correction (runs in deb-jepa, CPU).

A stack that cannot lose TabICL's answer (note 06, item 2). For each species the output is

    y_hat = t + delta(t),

where ``t`` holds TabICL's 10 predictions (standardized log scale of E0) and ``delta`` is a
small MLP whose last layer starts at zero, so training starts exactly at TabICL. The loss is
the masked mean squared error on the observed training outputs plus ``lam * mean(delta**2)``,
which pulls the correction towards zero.

Features are the cross-fitted TabICL predictions of ``project_code.tfm.oof`` (out-of-fold for
training species, full-fit for validation species), read and checked with
``run_stack.load_features``. ``lam`` and the number of epochs are chosen on an inner 80/20 split
of the training species (seeded; validation labels are never read), then the head is refitted
on all training species for that many epochs. Epoch 0 (no correction: TabICL's prediction) is
one of the candidates, so the head can choose to change nothing. Writes ``predictions.npz`` + ``report.json`` in
mode ``tfm``, scored by ``compare_arms`` like the foundation models. Never scores anything.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..tfm import oof as oof_mod
from ..tfm import run_tfm
from . import run_baseline as readiness
from .run_stack import load_features

ROOT = readiness.ROOT
LAMBDAS = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
HIDDEN = 64
LR = 1e-3
MAX_EPOCHS = 2000
PATIENCE = 50
INNER_FOLDS = 5  # one fold (20 %) is the inner validation set


class Correction(nn.Module):
    def __init__(self, d, hidden=HIDDEN):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                   nn.Linear(hidden, d))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, t):
        d = self.delta(t)
        return t + d, d


def masked_mse(pred, y, m):
    return ((pred - y) ** 2)[m].mean()


def evaluate(model, t, y, m):
    model.eval()
    with torch.no_grad():
        return float(masked_mse(model(t)[0], y, m))


def train(t, y, m, lam, seed, epochs, t_eval=None, y_eval=None, m_eval=None, patience=PATIENCE):
    """Full-batch Adam. With an evaluation set, stop early and return the best epoch and its loss.

    Epoch 0 is a candidate: the untrained head, whose zero last layer returns TabICL's prediction
    unchanged. Ties keep the earlier epoch, so "no correction" wins unless training strictly helps.
    """
    torch.manual_seed(seed)
    model = Correction(t.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best = (evaluate(model, t_eval, y_eval, m_eval), 0) if t_eval is not None else (float("inf"), 0)
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred, delta = model(t)
        loss = masked_mse(pred, y, m) + lam * (delta ** 2).mean()
        loss.backward()
        opt.step()
        if t_eval is not None:
            score = evaluate(model, t_eval, y_eval, m_eval)
            if score < best[0]:
                best = (score, epoch)
            elif epoch - best[1] >= patience:
                break
    return model, best


def select(t, y, m, seed, lambdas=LAMBDAS, max_epochs=MAX_EPOCHS):
    """Inner split of the training species: masked MSE of each lambda at its best epoch; lowest wins."""
    inner = oof_mod.fold_ids(len(t), INNER_FOLDS, seed) == 0
    rows = []
    for lam in lambdas:
        _, (score, epoch) = train(t[~inner], y[~inner], m[~inner], lam, seed, max_epochs,
                                  t[inner], y[inner], m[inner])
        rows.append({"lambda": lam, "inner_mse": score, "best_epoch": epoch})
    best = min(rows, key=lambda r: r["inner_mse"])  # ties: first lambda
    start_mse = float(masked_mse(t[inner], y[inner], m[inner]))
    return best, rows, start_mse


def run(oof_dir, seed, output, data=None, smoke=False, lambdas=LAMBDAS, max_epochs=MAX_EPOCHS):
    start = time.monotonic()
    output = Path(output).resolve()
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(Path(oof_dir).resolve(), seed, output, data, smoke, lambdas, max_epochs, start)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(oof_dir, seed, output, data, smoke, lambdas, max_epochs, start):
    data = Path(data or ROOT / "results/TFM/data/trainval.npz").resolve()
    meta = json.loads(data.with_suffix(".json").read_text())
    if run_tfm.sha256(data) != meta["npz_sha256"]:
        raise ValueError("export file differs from the hash recorded at export time")
    with np.load(data, allow_pickle=False) as npz:
        saved = dict(npz)
    _, _, _, _, manifest = readiness.prepare(Path(meta["dataset_directory"]), 1)
    if manifest["files"] != meta["data_files"]:
        raise ValueError("dataset differs from the export")
    features, oof_report = load_features(oof_dir, seed, manifest, model="tabicl")
    train_ids, val_ids = manifest["species_ids"]["train"], manifest["species_ids"]["val"]
    if saved["species_train"].tolist() != train_ids:
        raise ValueError("export training species differ from the dataset")
    t = torch.tensor(features.loc[train_ids].to_numpy(), dtype=torch.float32)
    y = torch.tensor(saved["y_train"], dtype=torch.float32)
    m = torch.tensor(saved["m_train"], dtype=torch.bool)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if smoke:
        # Mechanics only: the first lambda, 20 epochs, 200 training rows, predictions on 10 of them.
        lambdas, max_epochs = lambdas[:1], 20
        t, y, m = t[:200], y[:200], m[:200]
    best, table, start_mse = select(t, y, m, seed, lambdas, max_epochs)
    model, _ = train(t, y, m, best["lambda"], seed, best["best_epoch"])
    model.eval()
    with torch.no_grad():
        if smoke:
            arrays = {"y_smoke": model(t[:10])[0].numpy().astype(np.float64)}
        else:
            t_val = torch.tensor(features.loc[val_ids].to_numpy(), dtype=torch.float32)
            y_val, delta = model(t_val)
            arrays = {"y_val": y_val.numpy().astype(np.float64), "species_val": np.array(val_ids)}
    if not all(np.isfinite(v).all() for k, v in arrays.items() if k.startswith("y_")):
        raise ValueError("non-finite corrected predictions")
    np.savez(output / "predictions.npz", **arrays)
    report = {"mode": "tfm", "model": "tabicl-corr", "seed": seed, "device": "cpu", "smoke": smoke,
              "test_scored": False, "splits_predicted": sorted(k[2:] for k in arrays if k.startswith("y_")),
              "dataset_directory": meta["dataset_directory"], "input_file": str(data),
              "input_sha256": meta["npz_sha256"], "data_files": meta["data_files"],
              "feature_dir": str(oof_dir), "feature_sha256": oof_report["oof_sha256"],
              "training_species": int(len(t)), "inner_folds": INNER_FOLDS, "lambda_search": table,
              "inner_mse_at_tabicl": start_mse, "chosen": best,
              "settings": {"hidden": HIDDEN, "lr": LR, "max_epochs": max_epochs, "patience": PATIENCE},
              "validation_mean_abs_correction": None if smoke else float(delta.abs().mean()),
              "code_commit": run_tfm.git_head(), "working_tree_clean": run_tfm.git_clean(),
              "source_sha256": {"project_code/train/run_correction.py": run_tfm.sha256(Path(__file__))},
              "environment": run_tfm.environment(), "duration_seconds": time.monotonic() - start}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", newline="\n")
    print(json.dumps({"mode": "tfm", "model": "tabicl-corr", "seed": seed, "output": str(output), "smoke": smoke,
                      "chosen": best, "duration_seconds": report["duration_seconds"]}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", type=Path, required=True, help="project_code.tfm.oof output folder (TabICL), same seed")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="export (default results/TFM/data/trainval.npz)")
    parser.add_argument("--smoke", action="store_true", help="one lambda, 20 epochs, 200 training rows, no validation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.oof, args.seed, args.output, args.data, args.smoke)


if __name__ == "__main__":
    main()
