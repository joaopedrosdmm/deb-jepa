"""E1: T-JEPA representation of the species inputs, then the E0 recipe on raw inputs ⊕ z.

Arm ``tjepa`` pretrains a T-JEPA encoder on the training split only (no DEB targets);
arm ``rand`` keeps the randomly initialized encoder as the matched control. Either way
the frozen target encoder embeds every species, the mean-pooled tokens become 64 extra
input columns ``z_0..z_63`` of a derived dataset, and ``run_full`` trains DEBNetHC on it
with the E0 configuration on CPU. Validation and test species are never used for
pretraining; their diagnostics use the validation split only, and test is never scored.

Layout of ``--output``: ``pretrain/`` (encoder, traces, report), ``init_net/`` (derived
dataset, ignored by git, reproducible from the encoder) and ``downstream/`` (run_full).
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..jepa.model import TJEPA, token_groups
from ..jepa.pretrain import diagnostics, effective_rank, pretrain, ridge_probe
from . import run_baseline as readiness
from . import run_full

ROOT = readiness.ROOT
ARMS = ("tjepa", "rand")
SOURCES = ("project_code/train/run_e1.py", "project_code/jepa/model.py", "project_code/jepa/pretrain.py")
SPLITS = ("train", "val", "test")


def provenance():
    launched = run_full.provenance()
    launched["source_sha256"].update({s: readiness.sha256(ROOT / s) for s in SOURCES})
    return launched


def write_derived_dataset(source, target, z_by_species):
    """Copy the dataset adding standardized-input columns z_* aligned by species ID."""
    target.mkdir()
    z_columns = list(z_by_species.columns)
    for name in ("init_net.csv",) + tuple(f"{s}.csv" for s in SPLITS):
        df = pd.read_csv(source / name, index_col=0)
        if df.index.difference(z_by_species.index).size:
            raise ValueError(f"{name}: species without an embedding")
        df = pd.concat([df, z_by_species.loc[df.index]], axis=1)
        df.to_csv(target / name, lineterminator="\n")
    types = json.loads((source / "types_of_col.json").read_text())
    if set(types).intersection(z_columns):
        raise ValueError("source dataset already has z columns")
    types.update({c: {"classes": ["input"], "qualifiers": ["scale"]} for c in z_columns})
    run_full.write_json(target / "types_of_col.json", types)


def run(config, arm, seed, output, pretrain_epochs=None, epochs=None, verbose=False):
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if pretrain_epochs is not None and pretrain_epochs < 1:
        raise ValueError("pretrain_epochs must be positive")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(config, arm, seed, output, pretrain_epochs, epochs, verbose)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(config, arm, seed, output, pretrain_epochs, epochs, verbose):
    start = time.monotonic()
    launched = provenance()
    config = copy.deepcopy(config)
    if pretrain_epochs is not None:
        config["pretrain"]["epochs"] = pretrain_epochs
    pcfg = config["pretrain"]
    downstream = json.loads((ROOT / config["downstream_config"]).read_text())
    dataset = (ROOT / downstream["dataset"]).resolve()
    types, tensors, _, scalers, manifest = readiness.prepare(dataset, downstream["training"]["batch_size"])
    readiness.check_scalers(tensors, scalers)

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    x = {s: scalers["input"].transform(tensors[s]["input"]) for s in SPLITS}
    y = {s: scalers["output"].transform(tensors[s]["output"]).numpy() for s in SPLITS}
    m = {s: tensors[s]["mask"].numpy() for s in SPLITS}
    groups = token_groups(types["input"]["all"], config["group_prefixes"])
    if sorted(i for g in groups for i in g["indices"]) != list(range(len(types["input"]["all"]))):
        raise ValueError("token groups do not cover every input column exactly once")
    model = TJEPA(groups, config["model"])

    alpha = pcfg["probe_ridge"]
    raw_probe = ridge_probe((x["train"].numpy(), y["train"], m["train"]), (x["val"].numpy(), y["val"], m["val"]), alpha)
    traces = [{"epoch": 0, "loss": float("nan"), **diagnostics(model, x, y, m, alpha)}]

    def on_epoch(epoch, loss):
        row = {"epoch": epoch, "loss": loss}
        if epoch % pcfg["diagnostics_every"] == 0 or epoch == pcfg["epochs"]:
            row.update(diagnostics(model, x, y, m, alpha))
        traces.append(row)
        if verbose:
            print(json.dumps(row), flush=True)

    steps = pretrain(model, x["train"], pcfg, generator, on_epoch) if arm == "tjepa" else 0
    final = diagnostics(model, x, y, m, alpha)
    z = {s: model.embed(x[s]).double().numpy() for s in SPLITS}
    if not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("non-finite embeddings")

    pre = output / "pretrain"
    pre.mkdir()
    torch.save({"target_encoder": {k: v.detach().cpu() for k, v in model.target_encoder.state_dict().items()},
                "context_encoder": {k: v.detach().cpu() for k, v in model.context_encoder.state_dict().items()},
                "predictor": {k: v.detach().cpu() for k, v in model.predictor.state_dict().items()},
                "groups": groups, "input_columns": types["input"]["all"], "config": config,
                "input_scaler": {"mean": scalers["input"].mean.cpu(), "std": scalers["input"].std.cpu()}},
               pre / "encoder.pt")
    pd.DataFrame(traces).to_csv(pre / "traces.csv", index=False, lineterminator="\n")

    columns = [f"z_{i}" for i in range(z["train"].shape[1])]
    z_frame = pd.concat([pd.DataFrame(z[s], index=manifest["species_ids"][s], columns=columns) for s in SPLITS])
    derived = output / "init_net"
    write_derived_dataset(dataset, derived, z_frame)

    pre_report = {"mode": "e1-pretrain", "arm": arm, "seed": seed, "test_scored": False,
                  "optimizer_updates": steps, "groups": groups, "raw_input_probe_val_mse": raw_probe,
                  "final_diagnostics": final, "z_effective_rank_val": effective_rank(z["val"]),
                  "duration_seconds": time.monotonic() - start, "dataset_directory": str(dataset),
                  **launched, "config": config, "environment": run_full.environment(torch.device("cpu"))}
    run_full.write_json(pre / "report.json", pre_report)
    print(json.dumps({"mode": "e1-pretrain", "arm": arm, "seed": seed, "optimizer_updates": steps,
                      "raw_input_probe_val_mse": raw_probe, **final}), flush=True)

    downstream["dataset"] = str(derived)
    report = run_full.run(downstream, torch.device("cpu"), seed, output / "downstream", epochs, verbose)
    return {"pretrain": pre_report, "downstream": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/e1_tjepa.json")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretrain-epochs", type=int, help="override pretraining epochs, e.g. for a smoke run")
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
    call = lambda: run(config, args.arm, args.seed, args.output.resolve(), args.pretrain_epochs,
                       args.epochs, args.verbose)
    if args.timeout_hours is None:
        call()
    else:
        with readiness.deadline(round(args.timeout_hours * 3600), "E1 run exceeded --timeout-hours"):
            call()


if __name__ == "__main__":
    main()
