"""Fit a tabular foundation model or a tuned baseline per DEB output and save its predictions (runs in deb-tfm).

Reads the export written by ``project_code.tfm.export`` in deb-jepa. For each of the
ten outputs the model is conditioned on the training species where that output is
observed (``m_train[:, j]``) and predicts every validation species, in the
standardized log scale of E0. Package defaults are used and recorded; checkpoints are
read from the local cache (``HF_HUB_OFFLINE=1``). The two same-table baselines are fitted
the same way: ``lightgbm`` (hyperparameters chosen per output by a seeded random search
with 5-fold cross-validation inside the training rows, refit on all of them) and
``realmlp`` (pytabkit's RealMLP-TD tuned defaults, a 5-fold cross-validated ensemble whose
members pick their best epoch on their own held-out training fold). Scoring happens in deb-jepa with
``python -m project_code.evaluate.compare_arms``; this runner never scores anything.

``tabicl-median`` is ``tabicl`` read at the median of its predictive distribution instead of
the mean. ``tabicl-ft`` fine-tunes TabICL's weights on each output's training rows with the
package's own loop (settings in ``FINETUNE``), then predicts the median with every training row
in context. The rows that choose its epoch are an inner split of the training rows.

``tabdpt`` runs in its own env, deb-dpt (a clone of deb-tfm): it needs huggingface-hub < 2.0,
which would break transformers (Mitra) in deb-tfm.

Only numpy and the standard library are imported at module level, so the module (and
its tests) also load in deb-jepa, where the foundation-model packages are absent.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("tabpfn", "tabpfn35", "tabicl", "tabicl-median", "tabicl-ft", "mitra", "tabdpt", "lightgbm", "realmlp")
# TabPFN checkpoints by runner model name (tabpfn.constants.ModelVersion member names).
TABPFN_VERSIONS = {"tabpfn": "V2", "tabpfn35": "V3_5"}
PACKAGES = ("torch", "numpy", "scikit-learn", "tabpfn", "tabicl", "autogluon.tabular", "huggingface-hub",
            "lightgbm", "pytabkit", "tabdpt", "faiss-cpu")
LGBM_SEARCH_DRAWS = 40
CV_FOLDS = 5
SMOKE_ROWS = 200
# TabICL fine-tuning (draft pre-registration in docs/d1-plan.md); everything else is the tabicl 2.2.0 default.
# Below 10,000 rows an epoch is one optimizer step, so patience could end the run during the 10-step warmup:
# all epochs run and the package restores the epoch with the best inner-validation error, epoch 0 included.
FINETUNE = {"epochs": 100, "learning_rate": 1e-5, "early_stopping": False, "validation_split_ratio": 0.1,
            "eval_metric": "mae"}


def lightgbm_space():
    """The LightGBM random-search space (pre-registered in docs/evaluation-protocol.md)."""
    from scipy.stats import loguniform, randint, uniform
    return {"objective": ["regression", "regression_l1"], "num_leaves": randint(4, 64),
            "learning_rate": loguniform(0.01, 0.2), "n_estimators": randint(100, 1501),
            "min_child_samples": randint(5, 61), "subsample": uniform(0.5, 0.5),
            "colsample_bytree": uniform(0.4, 0.6), "reg_lambda": loguniform(1e-3, 10.0)}


def tuned_search(estimator, space, seed, draws=LGBM_SEARCH_DRAWS, folds=CV_FOLDS):
    """Random search scored by mean absolute error (logQ's per-output term up to a constant) on CV folds."""
    from sklearn.model_selection import KFold, RandomizedSearchCV
    return RandomizedSearchCV(estimator, space, n_iter=draws, scoring="neg_mean_absolute_error",
                              cv=KFold(folds, shuffle=True, random_state=seed), refit=True, random_state=seed)


class PredictWith:
    """Wraps a regressor that needs predict() arguments (TabDPT's seed, TabICL's median) to match the others."""

    def __init__(self, estimator, **kwargs):
        self.estimator, self.kwargs = estimator, kwargs

    def fit(self, x, y):
        self.estimator.fit(x, y)
        return self

    def predict(self, x):
        return self.estimator.predict(x, **self.kwargs)


def finetuned_tabicl(seed, device):
    """TabICL fine-tuned on the rows it is fitted on; it selects its epoch on, and predicts, the median."""
    import torch
    from tabicl import FinetunedTabICLRegressor
    from tabicl._finetune.base import ValidationMetrics

    class MedianFinetunedTabICL(FinetunedTabICLRegressor):
        def _run_validation(self, inner, x_train, y_train, x_val, y_val):
            # The package scores the mean here; logQ is an absolute log error, which the median minimises.
            inner.fit(x_train, y_train)
            mae = float(np.mean(np.abs(inner.predict(x_val, output_type="median") - y_val)))
            self.inner_mae_.append(mae)
            return ValidationMetrics(primary=-mae)

        def fit(self, x, y):
            self.inner_mae_ = []
            on_gpu = str(self.device).startswith("cuda")
            if on_gpu:
                torch.cuda.reset_peak_memory_stats()
            super().fit(x, y)
            # One score before any update plus one per epoch; anything else means the package's loop changed.
            if len(self.inner_mae_) != self.epochs + 1 or not np.isfinite(self.inner_mae_).all():
                raise ValueError(f"fine-tuning recorded {len(self.inner_mae_)} inner scores for {self.epochs} epochs, "
                                 "or a non-finite one")
            self.finetune_record_ = {"settings": dict(FINETUNE), "inner_mae": self.inner_mae_,
                                     "selected_epoch": self.inner_mae_.index(-self._best_metric_),
                                     "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if on_gpu else None}
            return self

        def predict(self, x):
            return super().predict(x, output_type="median")

    return MedianFinetunedTabICL(device=device, random_state=seed, **FINETUNE)


def make_regressor(model, seed, device):
    """A fresh scikit-learn style regressor with package defaults, plus its checkpoint path getter."""
    if model in TABPFN_VERSIONS:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        version = ModelVersion[TABPFN_VERSIONS[model]]
        reg = TabPFNRegressor.create_default_for_version(version, device=device, random_state=seed)
        return reg, lambda r: r.model_path
    if model == "tabicl":
        from tabicl import TabICLRegressor
        reg = TabICLRegressor(device=device, random_state=seed)
        return reg, lambda r: r.model_path_
    if model == "tabicl-median":
        reg, _ = make_regressor("tabicl", seed, device)
        return PredictWith(reg, output_type="median"), lambda r: r.estimator.model_path_
    if model == "tabicl-ft":
        return finetuned_tabicl(seed, device), lambda r: r.model_path_
    if model == "mitra":
        from autogluon.tabular.models.mitra.sklearn_interface import MitraRegressor
        from huggingface_hub import try_to_load_from_cache
        reg = MitraRegressor(device=device, seed=seed)
        return reg, lambda r: try_to_load_from_cache(r.hf_reg_model, "model.safetensors")
    if model == "tabdpt":
        # TabDPT takes its seed at predict time. Windows PyTorch has neither triton (torch.compile) nor FlashAttention,
        # so compile and use_flash are off: float32 with the standard attention kernels.
        from tabdpt import TabDPTRegressor
        reg = PredictWith(TabDPTRegressor(device=device, compile=False, use_flash=False, verbose=False), seed=seed)
        return reg, lambda r: r.estimator.path
    if model == "lightgbm":
        from lightgbm import LGBMRegressor
        threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
        base = LGBMRegressor(subsample_freq=1, random_state=seed, n_jobs=threads, verbosity=-1)
        return tuned_search(base, lightgbm_space(), seed), lambda r: None
    if model == "realmlp":
        from pytabkit import RealMLP_TD_Regressor
        reg = RealMLP_TD_Regressor(device=device, random_state=seed, n_cv=CV_FOLDS, verbosity=0)
        return reg, lambda r: None
    raise ValueError(f"model must be one of {MODELS}")


def seed_everything(seed):
    np.random.seed(seed)  # Mitra draws its fine-tuning split from the global generator
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def fit_predict(factory, x_train, y_train, m_train, x_eval, targets=None, max_train_rows=None):
    """Fit one regressor per output on its observed training rows; predict every row of each x_eval."""
    targets = range(y_train.shape[1]) if targets is None else targets
    preds = {k: np.full((x.shape[0], y_train.shape[1]), np.nan, dtype=np.float64) for k, x in x_eval.items()}
    rows, timings, checkpoints, tuned = {}, {}, set(), {}
    for j in targets:
        observed = np.flatnonzero(m_train[:, j])
        if max_train_rows is not None:
            observed = observed[:max_train_rows]
        start = time.monotonic()
        reg, checkpoint = factory()
        reg.fit(x_train[observed], y_train[observed, j])
        for k, x in x_eval.items():
            preds[k][:, j] = np.asarray(reg.predict(x), dtype=np.float64).reshape(-1)
        rows[int(j)] = int(observed.size)
        timings[int(j)] = time.monotonic() - start
        if hasattr(reg, "best_params_"):
            tuned[int(j)] = {"params": {k: v.item() if hasattr(v, "item") else v for k, v in reg.best_params_.items()},
                             "cv_mae": float(-reg.best_score_)}
        if hasattr(reg, "finetune_record_"):
            tuned[int(j)] = reg.finetune_record_
        path = checkpoint(reg)
        if path is not None:
            checkpoints.add(str(path))
    return preds, rows, timings, sorted(checkpoints), tuned


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions():
    out = {}
    for p in PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def git_head():
    return git("rev-parse", "HEAD")


def git_clean():
    return not git("status", "--porcelain", "--untracked-files=no")


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions()}


def run(model, seed, data, output, device="cuda", smoke=False, factory=None, smoke_rows=SMOKE_ROWS):
    start = time.monotonic()
    output = Path(output).resolve()
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(model, seed, Path(data).resolve(), output, device, smoke, factory, smoke_rows, start)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(model, seed, data, output, device, smoke, factory, smoke_rows, start):
    meta = json.loads(data.with_suffix(".json").read_text())
    if sha256(data) != meta["npz_sha256"]:
        raise ValueError("export file differs from the hash recorded at export time")
    with np.load(data, allow_pickle=False) as npz:
        saved = dict(npz)
    x_train, y_train, m_train = saved["x_train"], saved["y_train"], saved["m_train"]
    if factory is None:
        factory = lambda: make_regressor(model, seed, device)
    seeded = lambda: (seed_everything(seed), factory())[1]
    if smoke:
        # Mechanics only: one output, up to smoke_rows training rows, predictions on 10 training rows; no validation.
        preds, rows, timings, checkpoints, tuned = fit_predict(seeded, x_train, y_train, m_train,
                                                               {"smoke": x_train[:10]}, targets=[0],
                                                               max_train_rows=smoke_rows)
        arrays = {"y_smoke": preds["smoke"]}
    else:
        splits = [s for s in ("val", "test") if f"x_{s}" in saved]
        preds, rows, timings, checkpoints, tuned = fit_predict(seeded, x_train, y_train, m_train,
                                                               {s: saved[f"x_{s}"] for s in splits})
        if not all(np.isfinite(p).all() for p in preds.values()):
            raise ValueError("non-finite foundation-model predictions")
        arrays = {}
        for s in splits:
            arrays[f"y_{s}"] = preds[s]
            arrays[f"species_{s}"] = saved[f"species_{s}"]
    np.savez(output / "predictions.npz", **arrays)
    report = {"mode": "tfm", "model": model, "seed": seed, "device": device, "smoke": smoke, "test_scored": False,
              "splits_predicted": sorted(k[2:] for k in arrays if k.startswith("y_")),
              "dataset_directory": meta["dataset_directory"], "input_file": str(data), "input_sha256": meta["npz_sha256"],
              "data_files": meta["data_files"], "export_code_commit": meta["code_commit"],
              "export_source_sha256": meta["source_sha256"],
              "training_rows_per_output": rows, "seconds_per_output": timings,
              "checkpoints": {c: sha256(c) for c in checkpoints}, "tuning_per_output": tuned,
              "code_commit": git_head(), "working_tree_clean": git_clean(),
              "source_sha256": {"project_code/tfm/run_tfm.py": sha256(Path(__file__))},
              "environment": {**environment(), "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")},
              "duration_seconds": time.monotonic() - start}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", newline="\n")
    print(json.dumps({"mode": "tfm", "model": model, "seed": seed, "output": str(output), "smoke": smoke,
                      "duration_seconds": report["duration_seconds"]}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "results/TFM/data/trainval.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="one output, --smoke-rows training rows, no validation")
    parser.add_argument("--smoke-rows", type=int, default=SMOKE_ROWS,
                        help="training rows of a smoke; use the full count to measure fine-tuning memory and time")
    parser.add_argument("--allow-download", action="store_true", help="let the packages fetch missing checkpoints")
    args = parser.parse_args()
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    import torch
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but torch.cuda.is_available() is False")
    run(args.model, args.seed, args.data, args.output, args.device, args.smoke, smoke_rows=args.smoke_rows)


if __name__ == "__main__":
    main()
