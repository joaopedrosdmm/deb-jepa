"""Full-length HC-InitNet training with the upstream trainer, on CPU or CUDA.

Audits the data like the readiness runner, trains with ``train_neural_network``,
saves a self-describing checkpoint, the per-epoch validation traces, the data
manifest and a provenance report, and prints one final JSON line. It never
scores the test split and refuses to write into an existing directory.
"""
import argparse
import copy
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ..algorithms.neural_networks import DEBNetHC
from . import run_baseline as readiness
from . import train_pytorch_model as trainer

ROOT = readiness.ROOT
SOURCES = ("project_code/train/run_full.py", "project_code/train/run_baseline.py",
           "project_code/train/train_pytorch_model.py", "project_code/algorithms/neural_networks.py",
           "project_code/data/prepare_data_pytorch.py")


def write_json(path, payload):
    # LF line endings so reports are byte-comparable across operating systems.
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", newline="\n")


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(name)


def environment(device):
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "packages": {p: importlib.metadata.version(p) for p in
                         ("torch", "numpy", "pandas", "scikit-learn", "ray")}}
    if device.type == "cuda":
        info.update(cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
    return info


def checkpoint_payload(model, config, types):
    return {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": config, "column_types": types,
            "scalers": {k: {a: getattr(model.input_transformer if k == "input" else
                                       model.output_transformer, a).detach().cpu()
                            for a in ("mean", "std")}
                        for k in ("input", "output")}}


def run(config, device, seed, output, epochs=None, verbose=False):
    if config["model_class"] != "DEBNetHC" or config["training"]["scaling_type"] != "log_standardize":
        raise ValueError("full runner supports only DEBNetHC with log_standardize")
    if epochs is not None and epochs < 1:
        raise ValueError("epochs must be positive")
    # Claim the directory before training, so a duplicate run fails at once rather than after hours.
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(config, device, seed, output, epochs, verbose)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()  # nothing written: release the claim
        raise


def provenance():
    """Record the code identity at launch, before a long run can outlive a checkout change."""
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    return {"code_commit": git("rev-parse", "HEAD"),
            "working_tree_clean": not git("status", "--porcelain", "--untracked-files=no"),
            "source_sha256": {s: readiness.sha256(ROOT / s) for s in SOURCES}}


def _run(config, device, seed, output, epochs, verbose):
    start = time.monotonic()
    launched = provenance()
    config = copy.deepcopy(config)
    config.update(seed=seed, device=device.type)
    if epochs is not None:
        config["training"]["max_epochs"] = epochs
    for key in ("epochs", "timeout_seconds", "max_output_bytes"):
        config.pop(key, None)  # readiness-only bounds; not used by full runs
    dataset = (ROOT / config["dataset"]).resolve()
    types, tensors, _, scalers, manifest = readiness.prepare(dataset, config["training"]["batch_size"])
    manifest["dataset_directory"] = str(dataset)
    readiness.check_scalers(tensors, scalers)

    model, metrics, stats = trainer.train_neural_network(
        copy.deepcopy(config["training"]), DEBNetHC, dataset.name, device=device, seed=seed,
        verbose=verbose, datasets_folder=dataset.parent, return_training_stats=True, return_traces=True)
    traces = stats.pop("traces")
    if not np.isfinite(metrics.to_numpy(dtype=float)).all():
        raise ValueError("non-finite validation metrics")
    model.eval()
    val_input = tensors["val"]["input"]
    with torch.no_grad():
        expected = model(model.input_transformer.transform(val_input.to(device))).cpu()
    if not torch.isfinite(expected).all():
        raise ValueError("non-finite post-training predictions")

    checkpoint = output / "checkpoint.pt"
    torch.save(checkpoint_payload(model, config, types), checkpoint)
    restored = readiness.restore_checkpoint(checkpoint, config, types)
    with torch.no_grad():
        actual = restored(restored.input_transformer.transform(val_input))
    # CPU reload must be exact; CUDA kernels round differently from CPU ones.
    tolerance = {"rtol": 0, "atol": 0} if device.type == "cpu" else {"rtol": 1e-4, "atol": 1e-5}
    torch.testing.assert_close(actual, expected, **tolerance)

    traces.index.name = "epoch_index"
    traces.to_csv(output / "traces.csv", lineterminator="\n")
    report = {"mode": "full", "seed": seed, "device": device.type, "test_scored": False,
              "optimizer_updates": stats["optimizer_steps"], "epochs_completed": stats["epochs_completed"],
              "selected_epoch": stats["selected_epoch"], "epochs_requested": config["training"]["max_epochs"],
              "validation_metrics": {k: float(v) for k, v in metrics.items()},
              "reload_max_abs_difference": float((actual - expected).abs().max()),
              "dataset_directory": str(dataset), "baseline_commit": config["baseline_commit"],
              **launched, "config": config, "environment": environment(device)}
    report["duration_seconds"] = time.monotonic() - start
    write_json(output / "data-manifest.json", manifest)
    write_json(output / "report.json", report)
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    print(json.dumps({"mode": "full", "output": str(output), "device": device.type, "seed": seed,
                      "epochs_completed": report["epochs_completed"],
                      "optimizer_updates": report["optimizer_updates"],
                      "duration_seconds": report["duration_seconds"], "bytes": size,
                      "val_logQ": report["validation_metrics"].get("logQ")}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hc_initnet.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="override max_epochs, e.g. for a timing probe")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for Torch (default 1)")
    parser.add_argument("--timeout-hours", type=float, help="abort the run after this many hours")
    parser.add_argument("--verbose", action="store_true", help="print one line per epoch")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.timeout_hours is not None and args.timeout_hours * 3600 < 1:
        parser.error("--timeout-hours must be at least one second")
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text())
    device = resolve_device(args.device)
    call = lambda: run(config, device, args.seed, args.output.resolve(), args.epochs, args.verbose)
    if args.timeout_hours is None:
        call()
    else:
        with readiness.deadline(round(args.timeout_hours * 3600), "full run exceeded --timeout-hours"):
            call()


if __name__ == "__main__":
    main()
