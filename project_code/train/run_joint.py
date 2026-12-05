"""J1 / J1-rand: the T-JEPA encoder and DEBNetHC trained together by LP-FT, on CPU.

Arm ``pretrained`` starts from E1-noreg's pretrained target encoder for the same seed;
arm ``rand`` from the same encoder's initial weights (what E1-noreg started pretraining
from), so the two arms differ only in pretraining. The head is E0's DEBNetHC recipe on
raw inputs plus z, as in E1. The encoder is frozen until ``unfreeze_epoch`` and then
fine-tuned with its own learning rate (configs/j1_lpft.json).

J1-z / J1-z-rand: the same with ``"z_only": true`` (configs/j1z_lpft.json). The head sees
z alone, as in E1-z, so everything it learns passes through the encoder.

Writes ``checkpoint.pt``, ``traces.csv`` (the trainer's per-epoch validation traces),
``joint-traces.csv`` (encoder drift, z rank and z probe), ``data-manifest.json`` and
``report.json``, and prints one final JSON line. Never scores the test split; refuses an
existing output directory.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..jepa import joint
from ..jepa.model import token_groups
from . import run_baseline as readiness
from . import run_full
from . import train_pytorch_model as trainer

ROOT = readiness.ROOT
ARMS = ("pretrained", "rand")
SOURCES = ("project_code/train/run_joint.py", "project_code/jepa/joint.py", "project_code/jepa/model.py",
           "project_code/jepa/pretrain.py")


def provenance():
    launched = run_full.provenance()
    launched["source_sha256"].update({s: readiness.sha256(ROOT / s) for s in SOURCES})
    return launched


def run(config, arm, seed, output, epochs=None, unfreeze_epoch=None, verbose=False):
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if epochs is not None and epochs < 1:
        raise ValueError("epochs must be positive")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(config, arm, seed, output, epochs, unfreeze_epoch, verbose)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def encoder_start(arm, seed, jcfg, groups, enc_model, types, scalers):
    if arm == "rand":
        return joint.initial_encoder(seed, groups, enc_model), {"initial_weights_seed": seed}
    path = ROOT / jcfg["encoder_path"].format(seed=seed)
    saved = joint.load_encoder(path, types["input"]["all"], scalers["input"])
    if saved["config"]["model"] != enc_model or saved["groups"] != groups:
        raise ValueError(f"{path}: encoder architecture or token groups differ from {jcfg['encoder_config']}")
    return saved["target_encoder"], {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                                     "sha256": readiness.sha256(path)}


def _run(jcfg, arm, seed, output, epochs, unfreeze_epoch, verbose):
    start = time.monotonic()
    launched = provenance()
    jcfg = copy.deepcopy(jcfg)
    if unfreeze_epoch is not None:
        jcfg["unfreeze_epoch"] = unfreeze_epoch
    config = json.loads((ROOT / jcfg["downstream_config"]).read_text())
    enc = json.loads((ROOT / jcfg["encoder_config"]).read_text())
    config.update(seed=seed, device="cpu")
    if epochs is not None:
        config["training"]["max_epochs"] = epochs
    for key in ("epochs", "timeout_seconds", "max_output_bytes"):
        config.pop(key, None)
    dataset = (ROOT / config["dataset"]).resolve()
    types, tensors, _, scalers, manifest = readiness.prepare(dataset, config["training"]["batch_size"])
    manifest["dataset_directory"] = str(dataset)
    readiness.check_scalers(tensors, scalers)

    x = {s: scalers["input"].transform(tensors[s]["input"]) for s in ("train", "val")}
    y = {s: scalers["output"].transform(tensors[s]["output"]).numpy() for s in ("train", "val")}
    m = {s: tensors[s]["mask"].numpy() for s in ("train", "val")}
    groups = token_groups(types["input"]["all"], enc["group_prefixes"])
    encoder_state, source = encoder_start(arm, seed, jcfg, groups, enc["model"], types, scalers)
    z_mean, z_std = joint.z_stats(joint.embed(encoder_state, groups, enc["model"], x["train"]))
    z_only = jcfg.get("z_only", False)
    if not isinstance(z_only, bool):
        raise ValueError("z_only must be true or false")
    schedule = joint.LPFTSchedule(jcfg["unfreeze_epoch"], jcfg["encoder_learning_rate"],
                                  jcfg["encoder_weight_decay"], jcfg["diagnostics_every"], x, y, m, jcfg["probe_ridge"])

    model, metrics, stats = trainer.train_neural_network(
        copy.deepcopy(config["training"]),
        joint.make_factory(config["training"], groups, enc["model"], encoder_state, z_mean, z_std, z_only),
        dataset.name, device=torch.device("cpu"), seed=seed, verbose=verbose, datasets_folder=dataset.parent,
        return_training_stats=True, return_traces=True,
        optimizer_factory=joint.optimizer_factory, on_epoch_start=schedule)
    schedule.log(stats["epochs_completed"], model)  # state after the last epoch
    traces = stats.pop("traces")
    if not np.isfinite(metrics.to_numpy(dtype=float)).all():
        raise ValueError("non-finite validation metrics")
    model.eval()
    with torch.no_grad():
        expected = model(x["val"])
    if not torch.isfinite(expected).all():
        raise ValueError("non-finite post-training predictions")

    meta = {"arm": arm, "groups": groups, "encoder_model": enc["model"], "encoder_source": source,
            "unfreeze_epoch": jcfg["unfreeze_epoch"], "encoder_learning_rate": jcfg["encoder_learning_rate"],
            "encoder_weight_decay": jcfg["encoder_weight_decay"], "encoder_config": jcfg["encoder_config"],
            "z_only": z_only}
    checkpoint = output / "checkpoint.pt"
    torch.save(joint.checkpoint_payload(model, config, types, meta), checkpoint)
    restored = joint.restore_checkpoint(checkpoint)
    with torch.no_grad():
        actual = restored(x["val"])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    traces.index.name = "epoch_index"
    traces.to_csv(output / "traces.csv", lineterminator="\n")
    pd.DataFrame(schedule.rows).to_csv(output / "joint-traces.csv", index=False, lineterminator="\n")
    report = {"mode": "joint", "arm": arm, "seed": seed, "device": "cpu", "test_scored": False,
              "optimizer_updates": stats["optimizer_steps"], "epochs_completed": stats["epochs_completed"],
              "selected_epoch": stats["selected_epoch"], "epochs_requested": config["training"]["max_epochs"],
              "encoder_unfrozen": model.encoder_trainable,
              "validation_metrics": {k: float(v) for k, v in metrics.items()},
              "final_joint_diagnostics": schedule.rows[-1],
              "reload_max_abs_difference": float((actual - expected).abs().max()),
              "dataset_directory": str(dataset), "baseline_commit": config["baseline_commit"],
              **launched, "config": config, "joint": {k: v for k, v in meta.items() if k != "groups"},
              "joint_config": jcfg, "environment": run_full.environment(torch.device("cpu"))}
    report["duration_seconds"] = time.monotonic() - start
    run_full.write_json(output / "data-manifest.json", manifest)
    run_full.write_json(output / "report.json", report)
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    print(json.dumps({"mode": "joint", "arm": arm, "z_only": z_only, "output": str(output), "seed": seed,
                      "epochs_completed": report["epochs_completed"], "optimizer_updates": report["optimizer_updates"],
                      "encoder_unfrozen": report["encoder_unfrozen"], "duration_seconds": report["duration_seconds"],
                      "bytes": size, "val_logQ": report["validation_metrics"].get("logQ")}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/j1_lpft.json")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="override max_epochs, e.g. for a smoke run")
    parser.add_argument("--unfreeze-epoch", type=int, help="override the epoch at which the encoder unfreezes")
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
    call = lambda: run(config, args.arm, args.seed, args.output.resolve(), args.epochs, args.unfreeze_epoch,
                       args.verbose)
    if args.timeout_hours is None:
        call()
    else:
        with readiness.deadline(round(args.timeout_hours * 3600), "J1 run exceeded --timeout-hours"):
            call()


if __name__ == "__main__":
    main()
