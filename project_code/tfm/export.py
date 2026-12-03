"""Export E0's preprocessed data for the tabular foundation models (runs in deb-jepa).

The foundation models live in a separate Conda environment (deb-tfm), so the data
crosses over as one ``.npz`` file: E0-transformed inputs (log then standardized with
training statistics), standardized log outputs, the output masks and the species IDs.
Without ``--final-test`` the file holds no test arrays. Predictions come back through
``run_tfm`` and are scored here by ``compare_arms``.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..train import run_baseline as readiness
from ..train import run_full

ROOT = readiness.ROOT
DATA_DIR = ROOT / "results/TFM/data"


def export(output, final_test=False, config_path=ROOT / "configs/hc_initnet.json"):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"{output} already exists; exports are never overwritten")
    config = json.loads(Path(config_path).read_text())
    dataset = (ROOT / config["dataset"]).resolve()
    types, tensors, _, scalers, manifest = readiness.prepare(dataset, config["training"]["batch_size"])
    readiness.check_scalers(tensors, scalers)
    splits = ("train", "val", "test") if final_test else ("train", "val")
    arrays = {"input_columns": np.array(types["input"]["all"]), "output_columns": np.array(types["output"]["all"]),
              "y_train": scalers["output"].transform(tensors["train"]["output"]).numpy(),
              "m_train": tensors["train"]["mask"].numpy().astype(bool),
              "input_mean": scalers["input"].mean.numpy(), "input_std": scalers["input"].std.numpy(),
              "output_mean": scalers["output"].mean.numpy(), "output_std": scalers["output"].std.numpy()}
    for s in splits:
        arrays[f"x_{s}"] = scalers["input"].transform(tensors[s]["input"]).numpy()
        arrays[f"species_{s}"] = np.array(manifest["species_ids"][s])
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "xb") as fh:
        np.savez(fh, **arrays)
    meta = {"dataset_directory": str(dataset), "splits": list(splits), "final_test": final_test,
            "npz_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "data_files": manifest["files"], "counts": manifest["counts"],
            "eligible_outputs": manifest["eligible_outputs"], **run_full.provenance()}
    meta["source_sha256"]["project_code/tfm/export.py"] = readiness.sha256(Path(__file__))
    run_full.write_json(output.with_suffix(".json"), meta)
    print(json.dumps({"output": str(output), "splits": list(splits), "sha256": meta["npz_sha256"]}))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="default results/TFM/data/trainval.npz (trainvaltest.npz with --final-test)")
    parser.add_argument("--final-test", action="store_true", help="also export test inputs (final scoring only)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    default = DATA_DIR / ("trainvaltest.npz" if args.final_test else "trainval.npz")
    export(args.output or default, args.final_test)


if __name__ == "__main__":
    main()
