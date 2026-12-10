"""ST: cross-fitted stacking. The E0 recipe on the 34 raw traits plus a foundation model's predictions.

The stacking features come from ``project_code.tfm.oof`` (run in deb-tfm): out-of-fold
predictions for the training species, ordinary full-fit predictions for the validation
species, one column ``st_<j>`` per DEB output in the standardized log scale of E0. This
runner checks that file against the dataset (same data files, same species, same seed),
adds the columns as standardized inputs of a derived dataset (``run_e1.write_derived_dataset``)
and trains DEBNetHC on it with the E0 configuration on CPU through ``run_full``.
With ``--inputs predictions`` (ST-tabicl-only) the raw input columns are removed, as in E1-z,
and the MLP sees the foundation model's predictions alone.

``oof`` predicts test species only from a final-test export (runs under ``results/ST-final/``).
Without them the test columns hold a placeholder (0, the mean of the standardized output
scale) so the dataset loads; ``placeholder-splits.json`` in the derived dataset marks this and
the scorer refuses to score the test split of such a run. A final-test feature run must also
name the validated train/val feature run (``--trainval-oof``, which must itself hold no test
predictions): its training and validation
features must equal those within ``TRAINVAL_TOLERANCE`` (TabICL on the GPU repeats itself
only to about 5e-7), so the arm scored on test is the arm validated.
Test is never scored here.

Layout of ``--output``: ``stack.json`` (feature source, provenance), ``init_net/`` (derived
dataset, ignored by git; rebuilt only by rerunning run_stack into a fresh output folder,
which also retrains) and ``downstream/``
(run_full). Refuses an existing output.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import pandas as pd
import torch

from . import run_baseline as readiness
from . import run_full
from .run_e1 import write_derived_dataset
from .run_e1z import write_z_only_dataset

ROOT = readiness.ROOT
SOURCES = ("project_code/train/run_stack.py", "project_code/train/run_e1.py", "project_code/train/run_e1z.py",
           "project_code/tfm/oof.py")
INPUTS = ("traits+predictions", "predictions")
PLACEHOLDER_FILE = "placeholder-splits.json"
PREFIX = "st_"
TRAINVAL_TOLERANCE = 1e-5  # standardized output units


def provenance():
    launched = run_full.provenance()
    launched["source_sha256"].update({s: readiness.sha256(ROOT / s) for s in SOURCES})
    return launched


def load_features(oof_dir, seed, manifest, model="tabicl"):
    """Read ``oof.csv`` and check it matches the dataset, seed and model; returns (features, oof report)."""
    oof_dir = Path(oof_dir)
    report = json.loads((oof_dir / "report.json").read_text())
    if report.get("mode") != "tfm-oof":
        raise ValueError(f"{oof_dir}: not an out-of-fold run")
    if report["model"] != model:
        raise ValueError(f"{oof_dir}: features from {report['model']}, expected {model}")
    if readiness.sha256(oof_dir / "oof.csv") != report["oof_sha256"]:
        raise ValueError(f"{oof_dir}: oof.csv differs from the hash recorded when it was written")
    if report["seed"] != seed:
        raise ValueError(f"{oof_dir}: features made with seed {report['seed']}, run seed is {seed}")
    if report.get("test_scored"):
        raise ValueError(f"{oof_dir}: feature run reports test_scored=true")
    if report["data_files"] != manifest["files"]:
        raise ValueError(f"{oof_dir}: data files differ from the ones the features were made from")
    frame = pd.read_csv(oof_dir / "oof.csv", index_col="species")
    columns = [c for c in frame.columns if c.startswith(PREFIX)]
    if columns != list(report["columns"]):
        raise ValueError(f"{oof_dir}: feature columns differ from the report")
    expected = {"train", "val", "test"} if report["test_predicted"] else {"train", "val"}
    if set(frame["split"]) != expected:
        raise ValueError(f"{oof_dir}: splits {sorted(set(frame['split']))}, expected {sorted(expected)}")
    for split in expected:
        got = frame.index[frame["split"] == split]
        if sorted(got) != sorted(manifest["species_ids"][split]) or got.duplicated().any():
            raise ValueError(f"{oof_dir}: {split} species differ from the dataset")
    return frame[columns].astype("float64"), report


def check_same_trainval(features, trainval_dir, seed, manifest, model):
    """A final-test feature run must reproduce the validated run's train and validation features."""
    validated, report = load_features(trainval_dir, seed, manifest, model)
    if report["test_predicted"]:
        raise ValueError(f"{trainval_dir}: --trainval-oof must be the validated train/val feature run, "
                         "not one with test predictions")
    ids = manifest["species_ids"]["train"] + manifest["species_ids"]["val"]
    diff = (features.loc[ids] - validated.loc[ids]).abs().to_numpy().max()
    if not diff <= TRAINVAL_TOLERANCE:
        raise ValueError(f"train/val features differ from {trainval_dir} (max abs difference {diff})")
    return float(diff)


def run(config, oof_dir, seed, output, epochs=None, verbose=False, model="tabicl", trainval_oof=None,
        inputs="traits+predictions"):
    if inputs not in INPUTS:
        raise ValueError(f"inputs must be one of {INPUTS}")
    if epochs is not None and epochs < 1:
        raise ValueError("epochs must be positive")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(config, Path(oof_dir).resolve(), seed, output, epochs, verbose, model, trainval_oof, inputs)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(config, oof_dir, seed, output, epochs, verbose, model, trainval_oof, inputs):
    start = time.monotonic()
    launched = provenance()
    downstream = copy.deepcopy(config)
    dataset = (ROOT / downstream["dataset"]).resolve()
    types, tensors, _, scalers, manifest = readiness.prepare(dataset, downstream["training"]["batch_size"])
    readiness.check_scalers(tensors, scalers)

    features, oof_report = load_features(oof_dir, seed, manifest, model)
    placeholders = [] if oof_report["test_predicted"] else ["test"]
    trainval_check = None
    if not placeholders:
        if trainval_oof is None:
            raise ValueError("features with test predictions need --trainval-oof (the validated feature run)")
        trainval_check = {"trainval_oof": str(Path(trainval_oof).resolve()),
                          "max_abs_difference": check_same_trainval(features, Path(trainval_oof), seed, manifest, model)}
    if placeholders:
        test = pd.DataFrame(0.0, index=manifest["species_ids"]["test"], columns=features.columns)
        features = pd.concat([features, test])
    derived = output / "init_net"
    removed = []
    if inputs == "predictions":
        removed = list(types["input"]["all"])
        write_z_only_dataset(dataset, derived, features, removed)
    else:
        write_derived_dataset(dataset, derived, features)
    if placeholders:
        run_full.write_json(derived / PLACEHOLDER_FILE,
                            {"test": "stacking features not computed (no final-test export); placeholder 0"})

    stack = {"mode": "stack", "seed": seed, "test_scored": False, "feature_source": str(oof_dir),
             "feature_model": oof_report["model"], "feature_columns": oof_report["columns"],
             "feature_report_sha256": readiness.sha256(oof_dir / "report.json"),
             "feature_file_sha256": readiness.sha256(oof_dir / "oof.csv"), "inputs": inputs, "removed_inputs": removed,
             "placeholder_splits": placeholders, "trainval_check": trainval_check, "dataset_directory": str(dataset),
             "duration_seconds": time.monotonic() - start, **launched, "config": config,
             "environment": run_full.environment(torch.device("cpu"))}
    run_full.write_json(output / "stack.json", stack)
    print(json.dumps({"mode": "stack", "seed": seed, "feature_source": str(oof_dir),
                      "inputs": inputs, "feature_columns": len(features.columns)}), flush=True)

    downstream["dataset"] = str(derived)
    report = run_full.run(downstream, torch.device("cpu"), seed, output / "downstream", epochs, verbose)
    return {"stack": stack, "downstream": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hc_initnet.json")
    parser.add_argument("--oof", type=Path, required=True, help="project_code.tfm.oof output folder, same seed")
    parser.add_argument("--model", default="tabicl", help="foundation model the features must come from")
    parser.add_argument("--trainval-oof", type=Path,
                        help="validated train/val feature run; required when --oof also predicts test")
    parser.add_argument("--inputs", choices=INPUTS, default="traits+predictions",
                        help="MLP inputs: the raw traits plus the predictions (ST-tabicl), or the predictions alone")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="override downstream max_epochs, e.g. for a smoke run")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for Torch (default 1)")
    parser.add_argument("--timeout-hours", type=float, help="abort the run after this many hours")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.timeout_hours is not None and args.timeout_hours * 3600 < 1:
        parser.error("--timeout-hours must be at least one second")
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text())
    call = lambda: run(config, args.oof, args.seed, args.output.resolve(), args.epochs, args.verbose,
                       args.model, args.trainval_oof, args.inputs)
    if args.timeout_hours is None:
        call()
    else:
        with readiness.deadline(round(args.timeout_hours * 3600), "stacking run exceeded --timeout-hours"):
            call()


if __name__ == "__main__":
    main()
