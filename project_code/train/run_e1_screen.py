"""E1 pretraining screen: anti-collapse variants of the T-JEPA encoder, pretraining only.

Each variant changes one thing relative to ``configs/e1_tjepa.json`` (see
docs/e1-anticollapse-research.md §3.2). Pretraining and every diagnostic use the
training split only: probes are 5-fold ridge regressions inside it, so the
validation split stays untouched for the downstream comparison. No DEBNetHC is
trained here.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import pandas as pd
import torch

from ..jepa.model import TJEPA, token_groups
from ..jepa.pretrain import cv_ridge_probe, pretrain, screen_diagnostics
from . import run_baseline as readiness
from . import run_full
from .run_e1 import provenance

ROOT = readiness.ROOT
VARIANTS = {
    "untrained": {"pretrain": {"epochs": 0}},
    "default": {},
    "no-reg": {"model": {"reg_tokens": 0}},
    "context-30-70": {"pretrain": {"context_share": [0.3, 0.7]}},
    "residual-pred": {"model": {"predictor_residual_bias": 10.0}},
    "vicreg": {"pretrain": {"regularizer": {"kind": "vicreg", "variance": 1.0, "covariance": 0.04}}},
    "sigreg": {"model": {"final_norm": False},
               "pretrain": {"regularizer": {"kind": "sigreg", "weight": 0.05, "slices": 256}}},
}
EVERY = 25


def merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def run(config, variant, seed, output, epochs=None):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        raise ValueError("output directory already exists; choose a fresh run directory") from None
    try:
        return _run(config, variant, seed, output, epochs)
    except BaseException:
        if not any(output.iterdir()):
            output.rmdir()
        raise


def _run(config, variant, seed, output, epochs):
    start = time.monotonic()
    launched = provenance()
    config = merge(config, VARIANTS[variant])
    if epochs is not None and variant != "untrained":
        config["pretrain"]["epochs"] = epochs
    pcfg = config["pretrain"]
    downstream = json.loads((ROOT / config["downstream_config"]).read_text())
    dataset = (ROOT / downstream["dataset"]).resolve()
    types, tensors, _, scalers, _ = readiness.prepare(dataset, downstream["training"]["batch_size"])
    x = scalers["input"].transform(tensors["train"]["input"])
    y = scalers["output"].transform(tensors["train"]["output"]).numpy()
    m = tensors["train"]["mask"].numpy()

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = TJEPA(token_groups(types["input"]["all"], config["group_prefixes"]), config["model"])
    alpha = pcfg["probe_ridge"]
    traces = [{"epoch": 0, "loss": float("nan"), **screen_diagnostics(model, x, y, m, alpha)}]

    def on_epoch(epoch, loss):
        row = {"epoch": epoch, "loss": loss, **model.last_terms}
        if epoch % EVERY == 0 or epoch == pcfg["epochs"]:
            row.update(screen_diagnostics(model, x, y, m, alpha))
        traces.append(row)

    steps = pretrain(model, x, pcfg, generator, on_epoch)
    final = traces[-1] if steps else traces[0]
    final = {k: v for k, v in final.items() if k not in ("epoch", "loss", "prediction", "variance",
                                                          "covariance", "sigreg")}
    output.joinpath("traces.csv").write_text(pd.DataFrame(traces).to_csv(index=False, lineterminator="\n"),
                                             newline="\n")
    torch.save({"target_encoder": {k: v.detach().cpu() for k, v in model.target_encoder.state_dict().items()},
                "config": config, "variant": variant}, output / "encoder.pt")
    report = {"mode": "e1-screen", "variant": variant, "seed": seed, "validation_used": False,
              "optimizer_updates": steps, "final": final,
              "raw_input_probe": cv_ridge_probe(x.double().numpy(), y, m, alpha),
              "duration_seconds": time.monotonic() - start, **launched, "config": config,
              "environment": run_full.environment(torch.device("cpu"))}
    run_full.write_json(output / "report.json", report)
    print(json.dumps({"variant": variant, "seed": seed, "updates": steps, **final,
                      "raw_input_probe": report["raw_input_probe"]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/e1_tjepa.json")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="override pretraining epochs, e.g. for a smoke run")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(json.loads(args.config.read_text()), args.variant, args.seed, args.output.resolve(), args.epochs)


if __name__ == "__main__":
    main()
