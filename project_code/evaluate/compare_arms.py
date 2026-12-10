"""Compare arms against a reference arm on one split, following docs/evaluation-protocol.md.

For every arm and seed the scorer rebuilds the validation (or, once, test) predictions
from the saved run, converts them to the nine DEB parameters exactly as training does,
and reports:

* per-seed logQ (the primary endpoint: final epoch, no early stopping), mean and sd,
  and how many seeds the arm beats the reference on;
* the seed-averaged logQ: predictions averaged over seeds in log-parameter space, then
  scored;
* the gap of the seed-averaged logQ to the reference with a 95 % paired species
  bootstrap (the same resampled species for both arms) and the verdict of the protocol;
* the same with the same-binomial overlap species left out.

Run modes: ``full`` (run_full / E1 downstream), ``joint`` (run_joint) and ``tfm``
(run_tfm predictions, clipped at DEBNetHC's bound). An arm entry ``{"average": [arms]}``
in the arms config is the per-seed, equal-weight log-space mean of those arms (mode
``average``, nothing trained). The test split needs
``--final-test``, an output under ``results/final-test/`` and an empty such folder; the
library functions refuse it too unless ``final_test=True``. Foundation-model runs only
predict test when made from a ``--final-test`` export, so the test scoring reads them
through ``--arms-config configs/arms-final-test.json``.
"""
import argparse
import csv
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch

from ..algorithms.neural_networks import LogScaleOutputClamp
from ..inference.parameters import PARAMETER_COLS, UPPER_BOUNDS, convert_output_to_parameter_predictions
from ..train import run_baseline as readiness

ROOT = readiness.ROOT
ARMS_CONFIG = ROOT / "configs/arms.json"
FINAL_TEST = ROOT / "results/final-test"
SPLITS = ("val", "test")
CHECKPOINT_MODES = ("full", "joint")
RECORD_TOLERANCE = 1e-6


def logq(err):
    """Mean over parameters of each parameter's mean |ln ratio| over eligible species (NaN = not eligible)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(err, axis=0).mean())


def per_parameter(err):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(err, axis=0)


def paired_bootstrap(err_arm, err_ref, n_boot=10_000, seed=0, chunk=500):
    """95 % percentile CI of logQ(arm) - logQ(ref), resampling species with shared indices."""
    if err_arm.shape != err_ref.shape:
        raise ValueError("paired bootstrap needs errors on the same species and parameters")
    rng = np.random.default_rng(seed)
    n = err_arm.shape[0]
    gaps = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for start in range(0, n_boot, chunk):
            idx = rng.integers(0, n, (min(chunk, n_boot - start), n))
            gaps.append(np.nanmean(err_arm[idx], axis=1).mean(axis=1) - np.nanmean(err_ref[idx], axis=1).mean(axis=1))
    gaps = np.concatenate(gaps)
    finite = gaps[np.isfinite(gaps)]
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {"low": float(lo), "high": float(hi), "draws": int(n_boot), "dropped_draws": int(n_boot - finite.size),
            "seed": seed}


def verdict(gap, ci):
    """Protocol rule: 'better' needs gap < 0 and a CI below 0; 'worse' is the mirror; else 'tie'."""
    if gap < 0 and ci["high"] < 0:
        return "better"
    if gap > 0 and ci["low"] > 0:
        return "worse"
    return "tie"


def clip_bounded(y_model_scale, types, output_scaler):
    """Clip standardized log outputs of bounded01 columns where DEBNetHC's logsigmoid clamp would cap them."""
    y = y_model_scale.clone()
    clipped = 0
    for idx, col in enumerate(types["output"]["all"]):
        if col in types["output"]["bounded01"] and col in types["output"]["log"]:
            bound = (np.log(UPPER_BOUNDS[col]) - float(output_scaler.mean[idx])) / float(output_scaler.std[idx])
            bound -= LogScaleOutputClamp.EPSILON
            over = y[:, idx] > bound
            clipped += int(over.sum())
            y[over, idx] = bound
    return y, clipped


def log_parameters(y_pred, y_true, data, types):
    """Log DEB parameters of predictions and truth, NaN where the parameter is not eligible."""
    n = len(types["output"]["all"])
    y_true = y_true.reshape(-1, n)
    t = convert_output_to_parameter_predictions(y=y_true, y_true=y_true, mask=data["mask"], col_types=types)
    p = convert_output_to_parameter_predictions(y=y_pred.reshape(-1, n), y_true=y_true, mask=data["mask"],
                                                col_types=types)
    eligible = np.asarray(data["param_mask"], dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_true = np.where(eligible, np.log(t.to_numpy(dtype=float)), np.nan)
        log_pred = np.where(eligible, np.log(p.to_numpy(dtype=float)), np.nan)
    if not np.isfinite(log_pred[eligible]).all():
        raise ValueError("non-finite predicted parameters on eligible entries")
    return log_pred, log_true


def run_predictions(run_dir, split="val", final_test=False):
    """Rebuild one run's predictions on ``split`` and check them against the recorded logQ.

    The test split is refused unless ``final_test`` is true (the one scoring of test).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not final_test:
        raise ValueError("the test split is scored only with final_test=True (see docs/evaluation-protocol.md)")
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text())
    mode = report["mode"]
    if report.get("test_scored"):
        raise ValueError(f"{run_dir}: run reports test_scored=true")
    placeholders = Path(report["dataset_directory"]) / "placeholder-splits.json"
    if placeholders.exists() and split in json.loads(placeholders.read_text()):
        raise ValueError(f"{run_dir}: the {split} split of its dataset holds placeholder inputs")
    types, tensors, _, scalers, manifest = readiness.prepare(Path(report["dataset_directory"]), 1)
    data = tensors[split]
    clipped = None
    if mode == "full":
        model = readiness.restore_checkpoint(run_dir / "checkpoint.pt", report["config"], types)
        y_pred = model.predict(data["input"])
    elif mode == "joint":
        from ..jepa import joint
        model = joint.restore_checkpoint(run_dir / "checkpoint.pt", col_types=types)
        y_pred = model.predict(data["input"])
    elif mode == "tfm":
        if report.get("data_files") != manifest["files"]:
            raise ValueError(f"{run_dir}: data files differ from the ones the export was made from")
        with np.load(run_dir / "predictions.npz", allow_pickle=False) as npz:
            saved = dict(npz)
        if f"y_{split}" not in saved:
            raise ValueError(f"{run_dir}: no {split} predictions (test needs a --final-test export)")
        if list(saved[f"species_{split}"]) != manifest["species_ids"][split]:
            raise ValueError(f"{run_dir}: species order differs from the dataset")
        y_model = torch.tensor(saved[f"y_{split}"], dtype=data["output"].dtype)
        y_model, clipped = clip_bounded(y_model, types, scalers["output"])
        y_pred = scalers["output"].inverse_transform(y_model)
    else:
        raise ValueError(f"{run_dir}: unknown run mode {mode!r}")
    log_pred, log_true = log_parameters(y_pred, data["output"], data, types)
    score = logq(np.abs(log_pred - log_true))
    recorded = report.get("validation_metrics", {}).get("logQ") if split == "val" else None
    if recorded is not None and abs(score - recorded) > RECORD_TOLERANCE:
        raise ValueError(f"{run_dir}: recomputed logQ {score!r} differs from recorded {recorded!r}")
    return {"run": str(run_dir), "mode": mode, "device": report.get("device"), "seed": report.get("seed"),
            "species": manifest["species_ids"][split], "log_pred": log_pred, "log_true": log_true,
            "logQ": score, "recorded_logQ": recorded, "clipped_outputs": clipped,
            "code_commit": report.get("code_commit")}


def check_comparable(runs):
    """All runs must score the same species with the same truth; checkpoint arms share one device."""
    first = runs[0]
    for r in runs[1:]:
        if r["species"] != first["species"]:
            raise ValueError(f"{r['run']}: species IDs differ from {first['run']}")
        if not np.array_equal(r["log_true"], first["log_true"], equal_nan=True):
            raise ValueError(f"{r['run']}: true values differ from {first['run']}")
    devices = {r["device"] for r in runs if r["mode"] in CHECKPOINT_MODES}
    if len(devices) > 1:
        raise ValueError(f"checkpoint arms were trained on different devices: {sorted(devices)}")


def arm_runs(arm, patterns, seeds, load):
    """The runs of one arm for ``seeds``; ``load(path)`` rebuilds one run's predictions.

    An arm entry is a run-directory pattern, or ``{"average": [arm, ...]}``: for each seed, the
    equal-weight mean in log-parameter space of those arms' same-seed predictions (no training).
    """
    spec = patterns[arm]
    if isinstance(spec, str):
        return [load(ROOT / spec.format(seed=s)) for s in seeds]
    if not (isinstance(spec, dict) and set(spec) == {"average"}):
        raise ValueError(f"{arm}: an arm entry is a run pattern or {{'average': [arms]}}")
    members = spec["average"]
    if len(members) < 2 or len(set(members)) != len(members) or \
            any(not isinstance(patterns.get(m), str) for m in members):
        raise ValueError(f"{arm}: 'average' needs two or more distinct arms that are run patterns")
    parts = {m: arm_runs(m, patterns, seeds, load) for m in members}
    check_comparable([r for rs in parts.values() for r in rs])
    out = []
    for i, s in enumerate(seeds):
        runs = [parts[m][i] for m in members]
        if any(r["seed"] != s for r in runs):
            raise ValueError(f"{arm}: member seeds {[r['seed'] for r in runs]} differ from {s}")
        truth = runs[0]["log_true"]
        log_pred = np.mean([r["log_pred"] for r in runs], axis=0)
        out.append({"run": " + ".join(r["run"] for r in runs), "mode": "average", "device": None, "seed": s,
                    "species": runs[0]["species"], "log_pred": log_pred, "log_true": truth,
                    "logQ": logq(np.abs(log_pred - truth)), "recorded_logQ": None, "clipped_outputs": None,
                    "code_commit": None})
    return out


def arm_summary(runs, ref_runs, keep):
    """Per-seed and seed-averaged statistics of one arm on the species selected by ``keep``."""
    err = lambda lp, lt: np.abs(lp - lt)[keep]
    truth = runs[0]["log_true"]
    per_seed = [logq(err(r["log_pred"], truth)) for r in runs]
    avg_pred = np.mean([r["log_pred"] for r in runs], axis=0)
    out = {"per_seed_logQ": per_seed, "per_seed_mean": float(np.mean(per_seed)),
           "per_seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
           "seed_averaged_logQ": logq(err(avg_pred, truth)),
           "seed_averaged_per_parameter": dict(zip(PARAMETER_COLS, per_parameter(err(avg_pred, truth)).tolist())),
           "species": int(keep.sum())}
    if ref_runs is not None:
        ref_seed = [logq(err(r["log_pred"], truth)) for r in ref_runs]
        ref_avg = np.mean([r["log_pred"] for r in ref_runs], axis=0)
        gap = out["seed_averaged_logQ"] - logq(err(ref_avg, truth))
        ci = paired_bootstrap(err(avg_pred, truth), err(ref_avg, truth))
        out.update(seed_averaged_gap=gap, gap_ci95=ci, verdict=verdict(gap, ci),
                   per_seed_gap_mean=float(np.mean(per_seed) - np.mean(ref_seed)),
                   seeds_better_than_reference=int(sum(a < b for a, b in zip(per_seed, ref_seed))))
    return out


def guard_output(output, split, final_test):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("output directory already exists; choose a fresh directory")
    if split == "test":
        if not final_test:
            raise ValueError("the test split is scored only with --final-test (see docs/evaluation-protocol.md)")
        if output.parent != FINAL_TEST.resolve():
            raise ValueError(f"final-test output must be a folder directly under {FINAL_TEST}")
        if FINAL_TEST.exists() and any(FINAL_TEST.iterdir()):
            raise ValueError(f"{FINAL_TEST} is not empty: the test split has already been scored")
    elif final_test:
        raise ValueError("--final-test applies only to --split test")
    return output


def compare(reference, arms, seeds, split="val", overlap=None, arms_config=ARMS_CONFIG, final_test=False):
    patterns = json.loads(Path(arms_config).read_text())
    names = [reference] + [a for a in arms if a != reference]
    unknown = [a for a in names if a not in patterns]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; add them to {arms_config}")
    load = lambda path: run_predictions(path, split, final_test)
    runs = {a: arm_runs(a, patterns, seeds, load) for a in names}
    check_comparable([r for rs in runs.values() for r in rs])
    for a in names:
        if [r["seed"] for r in runs[a]] != list(seeds):
            raise ValueError(f"{a}: run seeds {[r['seed'] for r in runs[a]]} differ from {list(seeds)}")
    species = runs[reference][0]["species"]
    excluded = sorted(set(overlap or []).intersection(species))
    blocks = {"all": np.ones(len(species), dtype=bool),
              "without_overlap": ~np.isin(species, excluded)}
    result = {"split": split, "reference": reference, "seeds": list(seeds), "excluded_overlap_species": excluded,
              "averages": {a: patterns[a]["average"] for a in names if isinstance(patterns[a], dict)},
              "runs": {a: [{k: r[k] for k in ("run", "mode", "device", "seed", "logQ", "recorded_logQ",
                                              "clipped_outputs", "code_commit")} for r in rs]
                       for a, rs in runs.items()},
              "arms": {}}
    for a in names:
        ref = None if a == reference else runs[reference]
        result["arms"][a] = {b: arm_summary(runs[a], ref, keep) for b, keep in blocks.items()}
    return result


def write_outputs(result, output, command):
    output.mkdir(parents=True)
    git = lambda *a: subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    result = {"command": command, "code_commit": git("rev-parse", "HEAD"),
              "working_tree_clean": not git("status", "--porcelain", "--untracked-files=no"), **result}
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", newline="\n")
    ref = result["reference"]
    with open(output / "per_parameter.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["block", "arm"] + PARAMETER_COLS)
        for arm, blocks in result["arms"].items():
            for block, s in blocks.items():
                w.writerow([block, arm] + [f"{s['seed_averaged_per_parameter'][p]:.6f}" for p in PARAMETER_COLS])
    lines = [f"# Arm comparison on {result['split']}", "",
             f"Reference {ref}; seeds {', '.join(map(str, result['seeds']))}; commit {result['code_commit'][:8]}.",
             f"Overlap species left out in the second table: {', '.join(result['excluded_overlap_species']) or 'none'}.",
             ""]
    for block in ("all", "without_overlap"):
        lines += [f"## {block.replace('_', ' ')}", "",
                  "| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to " + ref
                  + " | 95 % CI | Verdict |", "|---|---|---|---|---|---|---|"]
        for arm, blocks in result["arms"].items():
            s = blocks[block]
            sd = "" if s["per_seed_sd"] is None else f" ± {s['per_seed_sd']:.4f}"
            if arm == ref:
                lines.append(f"| {arm} | {s['per_seed_mean']:.4f}{sd} | — | {s['seed_averaged_logQ']:.4f} | — | — | reference |")
            else:
                lines.append(f"| {arm} | {s['per_seed_mean']:.4f}{sd} | {s['seeds_better_than_reference']}/"
                             f"{len(s['per_seed_logQ'])} | {s['seed_averaged_logQ']:.4f} | {s['seed_averaged_gap']:+.4f} | "
                             f"[{s['gap_ci95']['low']:+.4f}, {s['gap_ci95']['high']:+.4f}] | {s['verdict']} |")
        lines.append("")
    (output / "summary.md").write_text("\n".join(lines), newline="\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default="E0")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--overlap", type=Path, help="JSON with species lists per split to report without")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final-test", action="store_true", help="the one scoring of the test split")
    parser.add_argument("--arms-config", type=Path, default=ARMS_CONFIG,
                        help="arm name -> run directory pattern (configs/arms-final-test.json for the test scoring)")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    output = guard_output(args.output, args.split, args.final_test)
    overlap = json.loads(args.overlap.read_text())[args.split] if args.overlap else []
    result = compare(args.reference, args.arms, args.seeds, args.split, overlap, args.arms_config, args.final_test)
    command = "python -m project_code.evaluate.compare_arms " + " ".join(argv if argv is not None else
                                                                         __import__("sys").argv[1:])
    result = write_outputs(result, output, command)
    print(json.dumps({"output": str(output), "split": args.split, "reference": args.reference,
                      **{a: {"seed_averaged_logQ": round(b["all"]["seed_averaged_logQ"], 6),
                             "verdict": b["all"].get("verdict", "reference")}
                         for a, b in result["arms"].items()}}))
    return result


if __name__ == "__main__":
    main()
