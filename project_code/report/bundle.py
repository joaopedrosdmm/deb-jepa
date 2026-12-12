"""Collect committed results into one tidy, validation-only data bundle for figures and the dashboard.

Protocol numbers (gaps, confidence intervals, verdicts, per-seed and per-parameter logQ) are
copied from the committed ``results/comparisons/*/comparison.json`` files, never recomputed into
new verdicts. Per-species errors are rebuilt with ``compare_arms.run_predictions`` on the
validation split only, averaged over seeds in log-parameter space exactly as the scorer does,
and checked against the committed seed-averaged logQ. The test split is never read beyond its
species and eligibility counts.

``breakdown`` (exploratory, no verdicts) splits the validation species by class, DEB model type,
how the class enters the inputs, and distance to the training species, and reports each arm's
error and its difference to E0 there with a 95 % species bootstrap.
"""
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluate import compare_arms as ca
from ..inference.parameters import PARAMETER_COLS

ROOT = ca.ROOT
SPLIT = "val"
REFERENCE = "E0"
TOLERANCE = 1e-9
BLOCKS = ("all", "without_overlap")
DEFAULTS = {
    "comparisons": ROOT / "results/comparisons",
    "arms_config": ca.ARMS_CONFIG,
    "descriptions": ROOT / "configs/arm-descriptions.json",
    "overlap": ROOT / "configs/same-binomial-overlap.json",
    "taxonomy": ROOT / "data/raw/raw_amp_dataset_20261204.csv",
    "ranks": ROOT / "data/processed/taxo1nn",
}


def load_comparisons(directory):
    """Every committed comparison, oldest folder first; all must be on the validation split."""
    out = []
    for path in sorted(Path(directory).glob("*/comparison.json")):
        comp = json.loads(path.read_text())
        if comp["split"] != SPLIT:
            raise ValueError(f"{path}: split {comp['split']!r}; the bundle is validation-only")
        out.append((path.parent.name, comp))
    if not out:
        raise ValueError(f"no comparison.json under {directory}")
    return out


def _same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= TOLERANCE)


def protocol_tables(comparisons, order):
    """Gap, pairwise, per-seed and per-parameter tables copied from the comparison files."""
    gaps, pairwise, per_seed, per_param = [], [], [], []
    seen_ref, seen_arm, seen_runs = {}, {}, {}
    for name, comp in comparisons:
        ref = comp["reference"]
        for arm, runs in comp["runs"].items():
            values = [r["logQ"] for r in runs]
            if arm in seen_runs:
                if len(values) != len(seen_runs[arm]) or not all(map(_same, values, seen_runs[arm])):
                    raise ValueError(f"{arm}: per-seed logQ differs between comparisons ({name})")
                continue
            seen_runs[arm] = values
            for r in runs:
                per_seed.append({"arm": arm, "seed": r["seed"], "logQ": r["logQ"], "mode": r["mode"],
                                 "device": r["device"], "code_commit": r["code_commit"], "comparison": name})
        for arm, blocks in comp["arms"].items():
            for block in BLOCKS:
                s = blocks[block]
                if arm == ref:
                    key = (arm, block)
                    if key in seen_ref and not _same(seen_ref[key], s["seed_averaged_logQ"]):
                        raise ValueError(f"reference {arm} ({block}) differs between comparisons ({name})")
                    seen_ref[key] = s["seed_averaged_logQ"]
                    if ref != REFERENCE:
                        continue
                row = {"comparison": name, "reference": ref, "arm": arm, "block": block,
                       "species": s["species"], "seed_averaged_logQ": s["seed_averaged_logQ"],
                       "per_seed_mean": s["per_seed_mean"], "per_seed_sd": s["per_seed_sd"],
                       "gap": s.get("seed_averaged_gap"), "ci_low": s.get("gap_ci95", {}).get("low"),
                       "ci_high": s.get("gap_ci95", {}).get("high"), "verdict": s.get("verdict", "reference"),
                       "per_seed_gap_mean": s.get("per_seed_gap_mean"),
                       "seeds_better": s.get("seeds_better_than_reference"), "seeds": len(s["per_seed_logQ"])}
                if ref == REFERENCE:
                    key = (arm, block)
                    if key in seen_arm:
                        if not _same(seen_arm[key], s["seed_averaged_logQ"]):
                            raise ValueError(f"{arm} ({block}) has two different results against {REFERENCE}")
                        continue
                    seen_arm[key] = s["seed_averaged_logQ"]
                    gaps.append(row)
                    for p in PARAMETER_COLS:
                        per_param.append({"arm": arm, "block": block, "parameter": p,
                                          "value": s["seed_averaged_per_parameter"][p]})
                elif arm != ref:
                    pairwise.append(row)
    rank = {a: i for i, a in enumerate(order)}
    key = lambda r: (rank.get(r["arm"], len(rank)), r.get("block", ""), r.get("seed", 0))
    gap_cols = ["comparison", "reference", "arm", "block", "species", "seed_averaged_logQ", "per_seed_mean",
                "per_seed_sd", "gap", "ci_low", "ci_high", "verdict", "per_seed_gap_mean", "seeds_better", "seeds"]
    columns = {"gaps": gap_cols, "pairwise": gap_cols,
               "per_seed": ["arm", "seed", "logQ", "mode", "device", "code_commit", "comparison"],
               "per_parameter": ["arm", "block", "parameter", "value"]}
    return {name: pd.DataFrame(sorted(rows, key=key), columns=columns[name]) for name, rows in
            (("gaps", gaps), ("pairwise", pairwise), ("per_seed", per_seed), ("per_parameter", per_param))}


def species_errors(arms, seeds_of, patterns, predict=ca.run_predictions):
    """Seed-averaged log predictions per arm, species and eligible parameter (validation only)."""
    rows, species, truth, cache = [], None, None, {}

    def load(path):
        if str(path) not in cache:
            cache[str(path)] = predict(path, SPLIT)
        return cache[str(path)]

    for arm in arms:
        runs = ca.arm_runs(arm, patterns, seeds_of[arm], load)
        if species is None:
            species, truth = runs[0]["species"], runs[0]["log_true"]
        for r in runs:
            if r["species"] != species or not np.array_equal(r["log_true"], truth, equal_nan=True):
                raise ValueError(f"{r['run']}: species or truth differ from the first run")
        avg = np.mean([r["log_pred"] for r in runs], axis=0)
        for i, sp in enumerate(species):
            for j, p in enumerate(PARAMETER_COLS):
                if np.isfinite(truth[i, j]):
                    rows.append({"arm": arm, "species": sp, "parameter": p, "log_pred": float(avg[i, j]),
                                 "log_true": float(truth[i, j]), "abs_error": float(abs(avg[i, j] - truth[i, j]))})
    return pd.DataFrame(rows), species


def error_matrix(errors, arm, species):
    """Species × parameter |ln ratio| matrix of one arm, NaN where not eligible."""
    sub = errors[errors["arm"] == arm].pivot(index="species", columns="parameter", values="abs_error")
    return sub.reindex(index=species, columns=PARAMETER_COLS).to_numpy(dtype=float)


def check_errors(errors, species, gaps, excluded):
    """Seed-averaged logQ from the species errors must equal the committed comparison values."""
    keep = {"all": np.ones(len(species), bool), "without_overlap": ~np.isin(species, list(excluded))}
    worst = 0.0
    for row in gaps.itertuples():
        err = error_matrix(errors, row.arm, species)[keep[row.block]]
        diff = abs(ca.logq(err) - row.seed_averaged_logQ)
        worst = max(worst, diff)
        if diff > TOLERANCE:
            raise ValueError(f"{row.arm} ({row.block}): logQ from species errors {ca.logq(err)!r} differs "
                             f"from the comparison {row.seed_averaged_logQ!r}")
    return worst


def curves(arms, seeds_of, patterns, modes):
    """Training curves of checkpoint arms from each run's traces.csv."""
    out = []
    for arm in arms:
        if modes[arm] not in ca.CHECKPOINT_MODES:
            continue
        for s in seeds_of[arm]:
            t = pd.read_csv(ROOT / patterns[arm].format(seed=s) / "traces.csv")
            out.append(pd.DataFrame({"arm": arm, "seed": s, "epoch": t["epoch_index"], "train_loss": t["train_loss"],
                                     "val_loss": t["val_loss"], "val_logQ": t["logQ"]}))
    columns = ["arm", "seed", "epoch", "train_loss", "val_loss", "val_logQ"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=columns)


def encoder_traces(arms, seeds_of, patterns, modes, descriptions):
    """Encoder diagnostics in long form: E1 pretraining traces and J1 joint-training traces."""
    out = []
    for arm in arms:
        for s in seeds_of[arm]:
            sources = []
            pre = descriptions.get(arm, {}).get("pretrain_traces")
            if pre:
                sources.append(("pretraining", ROOT / pre.format(seed=s)))
            if modes[arm] == "joint":
                sources.append(("joint", ROOT / patterns[arm].format(seed=s) / "joint-traces.csv"))
            for phase, path in sources:
                t = pd.read_csv(path)
                metrics = [c for c in t.columns if c != "epoch"]
                long = t.melt(id_vars="epoch", value_vars=metrics, var_name="metric", value_name="value")
                long.insert(0, "phase", phase)
                long.insert(0, "seed", s)
                long.insert(0, "arm", arm)
                out.append(long)
            if modes[arm] == "joint":
                # Traces are logged every few epochs; the exact switch comes from the run's report.
                report = json.loads((ROOT / patterns[arm].format(seed=s) / "report.json").read_text())
                e = report["joint"]["unfreeze_epoch"]
                out.append(pd.DataFrame([{"arm": arm, "seed": s, "phase": "joint", "epoch": e,
                                          "metric": "unfreeze_epoch", "value": e}]))
    columns = ["arm", "seed", "phase", "epoch", "metric", "value"]
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=columns)
    if not df.empty:
        as_number = lambda v: float(v) if isinstance(v, (bool, np.bool_)) else v
        df["value"] = pd.to_numeric(df["value"].map(as_number), errors="coerce")
    return df


def species_table(species, overlap, taxonomy_csv):
    """Validation species with taxonomy and DEB model type (joined by name) and the overlap flag."""
    wanted = ["Row", "phylum", "class", "order", "model"]
    tax = pd.read_csv(taxonomy_csv, usecols=lambda c: c in wanted).drop_duplicates("Row").set_index("Row")
    df = pd.DataFrame({"species": species, "split": SPLIT})
    df = df.join(tax, on="species")
    for c in wanted[1:]:
        df[c] = df[c].fillna("unknown") if c in df else "unknown"
    df["overlap"] = df["species"].isin(overlap)
    return df


DISTANCE_INPUTS = ["ab", "am", "d_V", "Wwb", "Wwp", "Wwi", "Ri", "T_typical"]
NEIGHBOURS = 5


def species_features(dataset_dir, species):
    """How each validation species' class enters the inputs, and its distance to the training species.

    Distance: mean Euclidean distance to the ``NEIGHBOURS`` nearest training species over the
    continuous inputs, log-transformed and standardized with the training mean and sd.
    """
    d = Path(dataset_dir)
    train = pd.read_csv(d / "train.csv", index_col=0)
    val = pd.read_csv(d / "val.csv", index_col=0)
    missing = sorted(set(species) - set(val.index))
    if missing:
        raise ValueError(f"{len(missing)} species are not in {d / 'val.csv'}, e.g. {missing[:3]}")
    val = val.loc[species]
    with np.errstate(divide="ignore", invalid="ignore"):
        xt, xv = np.log(train[DISTANCE_INPUTS].astype(float)), np.log(val[DISTANCE_INPUTS].astype(float))
    if not (np.isfinite(xt.to_numpy()).all() and np.isfinite(xv.to_numpy()).all()):
        raise ValueError("distance inputs must be positive and finite")
    mu, sd = xt.mean(), xt.std()
    zt, zv = ((xt - mu) / sd).to_numpy(), ((xv - mu) / sd).to_numpy()
    dist = np.sqrt(((zv[:, None, :] - zt[None, :, :]) ** 2).sum(-1))
    return pd.DataFrame({"species": species,
                         "class_input": np.where(val["class_other"].astype(bool), "class_other", "own one-hot"),
                         "nn_distance": np.sort(dist, axis=1)[:, :NEIGHBOURS].mean(axis=1)})


RANKS = ["genus", "family", "order"]
RANK_LEVELS = ["genus", "family", "order", "class or farther"]


def closest_rank(species, taxo_dir=None):
    """Lowest taxonomic rank each validation species shares with any training species.

    Read from the taxonomic 1-NN's data (``data/processed/taxo1nn``, same species as D0);
    ranks above order are pooled into "class or farther".
    """
    d = Path(taxo_dir or DEFAULTS["ranks"])
    train = pd.read_csv(d / "train.csv", index_col=0, usecols=["species", *RANKS])
    val = pd.read_csv(d / "val.csv", index_col=0, usecols=["species", *RANKS])
    missing = sorted(set(species) - set(val.index))
    if missing:
        raise ValueError(f"{len(missing)} species are not in {d / 'val.csv'}, e.g. {missing[:3]}")
    val = val.loc[species]
    level = pd.Series(RANK_LEVELS[-1], index=val.index)
    for rank in reversed(RANKS):
        level[val[rank].isin(set(train[rank]))] = rank
    return pd.DataFrame({"species": species, "taxon_level": level.to_numpy()})


MIN_LEVEL = 15
FACETS = {"class": "Class", "model": "DEB model type", "class_input": "Class in the inputs",
          "distance_band": "Distance to the training species",
          "taxon_level": "Closest relative in training"}
DISTANCE_BANDS = ["Q1 nearest", "Q2", "Q3", "Q4 farthest"]
POOLED = ("class", "model")


def facet_levels(sp, min_level=MIN_LEVEL):
    """Facet -> (label per species, ordered levels).

    Class and model-type levels with fewer than ``min_level`` species are pooled; the two-level
    class-input facet is kept as it is (its small level is the point of the view).
    """
    out = {}
    for facet in FACETS:
        if facet == "distance_band":
            labels = pd.qcut(sp["nn_distance"], 4, labels=DISTANCE_BANDS).astype(str)
            out[facet] = (labels.to_numpy(), DISTANCE_BANDS)
            continue
        if facet == "taxon_level":
            out[facet] = (sp[facet].astype(str).to_numpy(), [lv for lv in RANK_LEVELS if (sp[facet] == lv).any()])
            continue
        labels = sp[facet].astype(str)
        counts = labels.value_counts()
        small = counts.index[counts < min_level] if facet in POOLED else []
        labels = labels.where(~labels.isin(small), f"other (< {min_level} species each)")
        levels = [lv for lv in labels.value_counts().index if not lv.startswith("other (")]
        levels += [lv for lv in labels.unique() if lv.startswith("other (")]
        out[facet] = (labels.to_numpy(), levels)
    return out


def _group_scores(err):
    """Mean over parameters (those with an eligible species) of the mean |ln ratio|; err (..., species, parameter)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.nanmean(err, axis=-2), axis=-1)


def breakdown(errors, sp, arms, reference=REFERENCE, min_level=MIN_LEVEL, draws=2000, seed=0):
    """Exploratory: each arm's seed-averaged error within subgroups of validation species, and its
    difference to the reference with a 95 % species-bootstrap interval (same draws for every arm)."""
    species = sp["species"].tolist()
    mats = {a: error_matrix(errors, a, species) for a in arms}
    rng = np.random.default_rng(seed)
    rows = []
    for facet, (labels, levels) in facet_levels(sp, min_level).items():
        for level in levels:
            idx = np.flatnonzero(labels == level)
            boot = rng.integers(0, len(idx), (draws, len(idx)))
            ref = mats[reference][idx]
            ref_score, ref_boot = float(_group_scores(ref)), _group_scores(ref[boot])
            for a in arms:
                m = mats[a][idx]
                row = {"facet": facet, "facet_label": FACETS[facet], "level": level, "species": len(idx),
                       "parameters": int(np.isfinite(m).any(axis=0).sum()), "arm": a,
                       "score": float(_group_scores(m)), "reference_score": ref_score,
                       "gap": None, "ci_low": None, "ci_high": None}
                if a != reference:
                    diff = _group_scores(m[boot]) - ref_boot
                    lo, hi = np.percentile(diff[np.isfinite(diff)], [2.5, 97.5])
                    row.update(gap=row["score"] - ref_score, ci_low=float(lo), ci_high=float(hi))
                rows.append(row)
    return pd.DataFrame(rows)


def data_overview(dataset_dir):
    """Species and eligible-parameter counts per split; missing fraction of each training input."""
    from ..train import run_baseline as readiness
    types, tensors, _, _, manifest = readiness.prepare(Path(dataset_dir), 1)
    counts = []
    for split, t in tensors.items():
        mask = np.asarray(t["param_mask"], dtype=bool)
        counts.append({"split": split, "parameter": "species", "count": int(mask.shape[0])})
        for j, p in enumerate(PARAMETER_COLS):
            counts.append({"split": split, "parameter": p, "count": int(mask[:, j].sum())})
    train = pd.read_csv(Path(dataset_dir) / "train.csv", index_col=0)
    missing = pd.DataFrame({"input": manifest["input_columns"],
                            "missing_fraction": [float(train[c].isna().mean()) for c in manifest["input_columns"]]})
    return pd.DataFrame(counts), missing


def build(output, comparisons_dir=None, arms_config=None, descriptions_path=None, overlap_path=None,
          taxonomy_csv=None, predict=ca.run_predictions, dataset_dir=None, overview=data_overview,
          features=species_features, ranks=closest_rank, command=""):
    """Write the bundle CSVs and bundle.js into ``output`` (a fresh folder); return the tables."""
    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists; choose a fresh folder")
    comparisons_dir = Path(comparisons_dir or DEFAULTS["comparisons"])
    patterns = json.loads(Path(arms_config or DEFAULTS["arms_config"]).read_text())
    desc = json.loads(Path(descriptions_path or DEFAULTS["descriptions"]).read_text())
    overlap = json.loads(Path(overlap_path or DEFAULTS["overlap"]).read_text())[SPLIT]

    comps = load_comparisons(comparisons_dir)
    scored = []
    for _, c in comps:
        scored += [a for a in c["runs"] if a not in scored]
    missing = [a for a in scored if a not in desc["arms"]]
    if missing:
        raise ValueError(f"arms {missing} have no entry in the arm descriptions; add them")
    order = [a for a in desc["arms"] if a in scored]
    tables = protocol_tables(comps, order)

    seeds_of, modes = {}, {}
    for a in order:
        rows = tables["per_seed"][tables["per_seed"]["arm"] == a]
        seeds_of[a], modes[a] = rows["seed"].tolist(), rows["mode"].iloc[0]
    errors, species = species_errors(order, seeds_of, patterns, predict)
    worst = check_errors(errors, species, tables["gaps"], overlap)

    pattern_text = lambda p: p if isinstance(p, str) else "average of " + ", ".join(p["average"])
    arms_rows = [{"arm": a, "seeds": len(seeds_of[a]), "mode": modes[a], "run_pattern": pattern_text(patterns[a]),
                  **{k: v for k, v in desc["arms"][a].items() if k != "pretrain_traces"}} for a in order]
    tables["arms"] = pd.DataFrame(arms_rows)
    tables["species_errors"] = errors
    if dataset_dir is None and (overview is data_overview or features is species_features):
        report = json.loads((ROOT / patterns[REFERENCE].format(seed=seeds_of[REFERENCE][0]) / "report.json").read_text())
        dataset_dir = report["dataset_directory"]
    sp = species_table(species, overlap, taxonomy_csv or DEFAULTS["taxonomy"])
    sp = sp.merge(features(dataset_dir, species), on="species", how="left", validate="one_to_one")
    tables["species"] = sp.merge(ranks(species), on="species", how="left", validate="one_to_one")
    tables["breakdown"] = breakdown(errors, tables["species"], order)
    tables["curves"] = curves(order, seeds_of, patterns, modes)
    tables["encoder"] = encoder_traces(order, seeds_of, patterns, modes, desc["arms"])
    tables["split_counts"], tables["input_missing"] = overview(dataset_dir)

    output.mkdir(parents=True)
    for name, df in tables.items():
        df.to_csv(output / f"{name}.csv", index=False, lineterminator="\n", float_format="%.10g")
    git = lambda *a: subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    meta = {"command": command, "split": SPLIT, "reference": REFERENCE, "code_commit": git("rev-parse", "HEAD"),
            "working_tree_clean": not git("status", "--porcelain", "--untracked-files=no"),
            "comparisons": [n for n, _ in comps], "arms": order, "groups": desc["groups"],
            "parameters": PARAMETER_COLS, "excluded_overlap_species": overlap,
            "breakdown": {"facets": FACETS, "min_level": MIN_LEVEL, "distance_inputs": DISTANCE_INPUTS,
                          "neighbours": NEIGHBOURS, "exploratory": True},
            "max_logQ_difference_from_comparisons": worst, "rows": {n: len(df) for n, df in tables.items()}}
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", newline="\n")
    write_js(output / "bundle.js", tables, meta)
    return tables, meta


def _columnar(df):
    cols = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_float_dtype(s):
            cols[c] = [None if not np.isfinite(v) else round(float(v), 6) for v in s]
        elif pd.api.types.is_bool_dtype(s):
            cols[c] = [bool(v) for v in s]
        elif pd.api.types.is_integer_dtype(s):
            cols[c] = [int(v) for v in s]
        else:
            cols[c] = [None if (isinstance(v, float) and np.isnan(v)) else v for v in s]
    return cols


def write_js(path, tables, meta):
    """bundle.js: ``window.DEB_BUNDLE = {meta, tables: {name: {column: [values]}}}`` for the dashboard."""
    payload = {"meta": meta, "tables": {n: _columnar(df) for n, df in tables.items()}}
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    Path(path).write_text(f"window.DEB_BUNDLE = {text};\n", newline="\n")
