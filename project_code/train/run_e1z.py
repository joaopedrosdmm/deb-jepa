"""E1-z: the E0 recipe on the T-JEPA representation z alone, without the 34 raw traits.

Decided at the 3 December 2026 meeting: E1 fed DEBNetHC the raw traits plus z, so the
head could ignore z. E1-z removes the raw input columns and keeps only ``z_0..z_63``,
which shows how much of the DEB parameters z carries by itself.

No new pretraining. Arm ``pretrained`` embeds every species with E1-noreg's frozen
target encoder for the same seed; arm ``rand`` with that encoder's initial weights (the
J1-rand recipe), so the two arms differ only in pretraining. ``run_full`` then trains
DEBNetHC with the E0 configuration on CPU. DEBNetHC's own skip connection stays on, and
now carries z.

Layout of ``--output``: ``embedding.json`` (encoder source, z diagnostics, provenance),
``init_net/`` (derived dataset, ignored by git, reproducible from the encoder) and
``downstream/`` (run_full). Never scores the test split; refuses an existing output.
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
from ..jepa.pretrain import effective_rank
from . import run_baseline as readiness
from . import run_full
from .run_joint import encoder_start

ROOT = readiness.ROOT
ARMS = ("pretrained", "rand")
SOURCES = ("project_code/train/run_e1z.py", "project_code/train/run_joint.py", "project_code/jepa/joint.py",
           "project_code/jepa/model.py")
SPLITS = ("train", "val", "test")


def provenance():
    launched = run_full.provenance()
    launched["source_sha256"].update({s: readiness.sha256(ROOT / s) for s in SOURCES})
    return launched


def write_z_only_dataset(source, target, z_by_species, raw_inputs):
    """Copy the dataset replacing the raw input columns by z_* (aligned by species ID)."""
    target.mkdir()
    z_columns = list(z_by_species.columns)
    types = json.loads((source / "types_of_col.json").read_text())
    if set(types).intersection(z_columns):
        raise ValueError("source dataset already has z columns")
    for name in ("init_net.csv",) + tuple(f"{s}.csv" for s in SPLITS):
        df = pd.read_csv(source / name, index_col=0)
        if df.index.difference(z_by_species.index).size:
            raise ValueError(f"{name}: species without an embedding")
        df = pd.concat([df.drop(columns=list(raw_inputs)), z_by_species.loc[df.index]], axis=1)
        df.to_csv(target / name, lineterminator="\n")
    for col in raw_inputs:
        del types[col]
    types.update({c: {"classes": ["input"], "qualifiers": ["scale"]} for c in z_columns})
    run_full.write_json(target / "types_of_col.json", types)


def run(config, arm, seed, output, epochs=None, verbose=False):
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if epochs is not None and epochs < 1:
        raise ValueError("epochs must be positive")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(config, arm, seed, output, epochs, verbose)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(config, arm, seed, output, epochs, verbose):
    start = time.monotonic()
    launched = provenance()
    config = copy.deepcopy(config)
    downstream = json.loads((ROOT / config["downstream_config"]).read_text())
    enc = json.loads((ROOT / config["encoder_config"]).read_text())
    dataset = (ROOT / downstream["dataset"]).resolve()
    types, tensors, _, scalers, manifest = readiness.prepare(dataset, downstream["training"]["batch_size"])
    readiness.check_scalers(tensors, scalers)

    raw_inputs = types["input"]["all"]
    groups = token_groups(raw_inputs, enc["group_prefixes"])
    encoder_state, source = encoder_start(arm, seed, config, groups, enc["model"], types, scalers)
    x = {s: scalers["input"].transform(tensors[s]["input"]) for s in SPLITS}
    z = {s: joint.embed(encoder_state, groups, enc["model"], x[s]).double().numpy() for s in SPLITS}
    if not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("non-finite embeddings")

    columns = [f"{joint.Z_PREFIX}{i}" for i in range(z["train"].shape[1])]
    z_frame = pd.concat([pd.DataFrame(z[s], index=manifest["species_ids"][s], columns=columns) for s in SPLITS])
    derived = output / "init_net"
    write_z_only_dataset(dataset, derived, z_frame, raw_inputs)

    embedding = {"mode": "e1z-embed", "arm": arm, "seed": seed, "test_scored": False, "encoder_source": source,
                 "encoder_config": config["encoder_config"], "removed_inputs": raw_inputs, "z_columns": columns,
                 "z_effective_rank_val": effective_rank(z["val"]), "dataset_directory": str(dataset),
                 "duration_seconds": time.monotonic() - start, **launched, "config": config,
                 "environment": run_full.environment(torch.device("cpu"))}
    run_full.write_json(output / "embedding.json", embedding)
    print(json.dumps({"mode": "e1z-embed", "arm": arm, "seed": seed, "encoder_source": source,
                      "z_effective_rank_val": embedding["z_effective_rank_val"]}), flush=True)

    downstream["dataset"] = str(derived)
    report = run_full.run(downstream, torch.device("cpu"), seed, output / "downstream", epochs, verbose)
    return {"embedding": embedding, "downstream": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/e1z.json")
    parser.add_argument("--arm", choices=ARMS, required=True)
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
    call = lambda: run(config, args.arm, args.seed, args.output.resolve(), args.epochs, args.verbose)
    if args.timeout_hours is None:
        call()
    else:
        with readiness.deadline(round(args.timeout_hours * 3600), "E1-z run exceeded --timeout-hours"):
            call()


if __name__ == "__main__":
    main()
