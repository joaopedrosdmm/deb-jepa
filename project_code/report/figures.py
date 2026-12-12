"""Thesis figures (PNG 300 dpi + SVG) drawn only from a bundle folder written by ``bundle.build``.

Colour encodes the arm group (fixed, validated categorical hues; E0 in grey) and is never the
only cue: every arm is labelled directly and verdicts are written as text. Per-species views
are exploratory and say so on the figure.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID, AXIS = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2"
GROUP_COLOURS = {"Reference": "#5f5e5a", "Outside knowledge (foundation models)": "#257de0",
                 "Same-table T-JEPA": "#f47230", "Random-encoder controls": "#00b894",
                 "Averages of arms": "#f2a600",
                 "Same-table baselines": "#ee7fac", "Stacking": "#6a4ce2",
                 "Taxonomy (outside the traits)": "#008a17"}
DIVERGING = LinearSegmentedColormap.from_list("better_worse", ["#257de0", "#efefef", "#ec4647"])
RESOLUTION = 0.025
EXPLORATORY = "Exploratory, not a protocol result"
FIGURES = ("01-arm-map", "02-data-overview", "03-gap-to-e0", "04-per-seed", "05-per-parameter",
           "06-training-curves", "07-encoder-diagnostics", "08-per-species", "09-predicted-vs-true",
           "10-error-breakdown")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "normal",
                     "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "svg.fonttype": "none", "figure.dpi": 100})


def load(bundle_dir):
    b = Path(bundle_dir)
    import json
    t = {p.stem: pd.read_csv(p) for p in b.glob("*.csv")}
    t["meta"] = json.loads((b / "manifest.json").read_text())
    return t


def _fmt(v):
    return ("−" if v < 0 else "+") + f"{abs(v):.3f}"


def _grid(ax, axis="x"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _colour(arms, arm):
    return GROUP_COLOURS[arms.set_index("arm").loc[arm, "group"]]


def _label(arms, arm):
    return arms.set_index("arm").loc[arm, "label"]


def _best_arm(gaps, arms):
    """Best single arm against E0; averages of arms are left out (they contain E0)."""
    averages = set(arms.loc[arms["mode"] == "average", "arm"])
    g = gaps[(gaps["block"] == "all") & gaps["gap"].notna() & ~gaps["arm"].isin(averages)]
    return g.sort_values("gap").iloc[0]["arm"]


def _rows_with_headers(arms, include_reference=True):
    """[(kind, arm or group)] in display order, a header row before each new group."""
    rows, prev = [], None
    for r in arms.itertuples():
        if r.group == "Reference" and not include_reference:
            continue
        if r.group != prev:
            rows.append(("head", r.group))
            prev = r.group
        rows.append(("arm", r.arm))
    return rows


ARM_MAP_MARKER_IN = 0.2  # room for the group square before the arm label, inches
ARM_MAP_GAP_IN = 0.25    # space between columns, inches


def arm_map(t, ax_fig=None):
    """Table of what each arm feeds the MLP; columns are as wide as their longest entry (x axis in inches)."""
    arms = t["arms"]
    cols = [("label", "Arm"), ("inputs", "MLP inputs"), ("encoder", "Encoder"),
            ("pretraining", "Pretraining data"), ("training", "Training")]
    rows = _rows_with_headers(arms)
    by_arm = arms.set_index("arm")
    fig, ax = plt.subplots(figsize=(13.5, 0.32 * len(rows) + 0.8))
    ax.axis("off")
    ax.set_ylim(len(rows) + 0.5, -1)
    renderer = fig.canvas.get_renderer()

    def width_in(text):
        probe = ax.text(0, 0, text, fontsize=8.5)
        width = probe.get_window_extent(renderer).width / fig.dpi
        probe.remove()
        return width

    starts, x = {}, 0.0
    for key, title in cols:
        x += ARM_MAP_MARKER_IN if key == "label" else 0.0
        starts[key] = x
        cells = [title] + [str(by_arm.loc[val, key]) for kind, val in rows if kind == "arm"]
        x += max(width_in(c) for c in cells) + ARM_MAP_GAP_IN
    total = x - ARM_MAP_GAP_IN
    margin = 0.2
    fig.set_figwidth(total + 2 * margin)
    pos = ax.get_position()
    ax.set_position([margin / (total + 2 * margin), pos.y0, total / (total + 2 * margin), pos.height])
    ax.set_xlim(0, total)
    for key, title in cols:
        ax.text(starts[key], -0.5, title, color=INK2, fontsize=8.5, va="center")
    ax.axhline(-0.05, color=AXIS, linewidth=0.8)
    for i, (kind, val) in enumerate(rows, start=0):
        y = i + 0.4
        if kind == "head":
            ax.text(0, y, val, color=INK2, fontsize=8.5, fontweight="bold", va="center")
            continue
        r = by_arm.loc[val]
        ax.scatter([0.06], [y], s=40, marker="s", color=GROUP_COLOURS[r["group"]])
        for key, _ in cols:
            ax.text(starts[key], y, str(r[key]), color=INK, fontsize=8.5, va="center")
    ax.set_title("What each arm feeds the MLP", loc="left", color=INK, fontsize=11)
    return fig


def data_overview(t):
    counts, missing = t["split_counts"], t["input_missing"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 2.2, 2.2]})
    sp = counts[counts["parameter"] == "species"].set_index("split").reindex(["train", "val", "test"])
    ax = axes[0]
    ax.barh(sp.index, sp["count"], color="#888780", height=0.5)
    for y, v in enumerate(sp["count"]):
        ax.text(v, y, f" {int(v):,}", va="center", color=INK, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Species per split", loc="left")
    ax = axes[1]
    params = [p for p in t["meta"]["parameters"]]
    for k, (split, shade) in enumerate((("train", "#5f5e5a"), ("val", "#b4b2a9"))):
        c = counts[(counts["split"] == split) & (counts["parameter"] != "species")].set_index("parameter").reindex(params)
        total = sp.loc[split, "count"]
        ax.scatter(c["count"] / total, np.arange(len(params)) + (k - 0.5) * 0.25, color=shade, s=22, label=split,
                   zorder=3)
    ax.set_yticks(range(len(params)), params)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _grid(ax)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set_title("Species with an estimated (eligible) parameter", loc="left")
    ax = axes[2]
    m = missing[missing["missing_fraction"] > 0].sort_values("missing_fraction", ascending=False)
    if m.empty:
        ax.axis("off")
        ax.text(0, 0.5, "No missing values in the 34 training inputs\n(the processed table is complete)",
                color=INK2, fontsize=9, va="center")
    else:
        m = m.head(15)
        ax.barh(m["input"], m["missing_fraction"], color="#888780", height=0.6)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        _grid(ax)
    ax.set_title("Missing training inputs", loc="left")
    fig.suptitle("Data: 1,647 training species, 353 validation, 353 test (test only counted)", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    return fig


def gap_forest(t):
    arms, gaps = t["arms"], t["gaps"]
    g = gaps[gaps["block"] == "all"].set_index("arm")
    rows = _rows_with_headers(arms, include_reference=False)
    lo = min(g["ci_low"].min(), g["per_seed_gap_mean"].min()) - 0.01
    hi = max(g["ci_high"].max(), g["per_seed_gap_mean"].max()) + 0.01
    fig, ax = plt.subplots(figsize=(9, 0.34 * len(rows) + 1.3))
    ax.axvspan(-RESOLUTION, RESOLUTION, color="#888780", alpha=0.12, linewidth=0)
    ax.axvline(0, color=AXIS, linewidth=1)
    labels = []
    for i, (kind, val) in enumerate(rows):
        if kind == "head":
            labels.append(val)
            continue
        r, c = g.loc[val], _colour(arms, val)
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter([r["per_seed_gap_mean"]], [i], s=36, facecolors="white", edgecolors=c, linewidths=1.5, zorder=3)
        ax.scatter([r["gap"]], [i], s=48, color=c, edgecolors="white", linewidths=1.5, zorder=4)
        ax.text(hi + 0.004, i, f"{_fmt(r['gap'])}   {r['verdict']}", va="center", color=INK, fontsize=8.5)
        labels.append("   " + _label(arms, val))
    ax.set_yticks(range(len(rows)), labels)
    for tick, (kind, _) in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK2 if kind == "head" else INK)
        tick.set_fontweight("bold" if kind == "head" else "normal")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.set_xlim(lo, hi)
    ax.text(RESOLUTION, len(rows) - 0.55, f" ±{RESOLUTION} resolution", color=INK2, fontsize=8,
            va="bottom")
    _grid(ax)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Gap in validation logQ to E0  (← better | worse →)")
    ax.set_title("Gap to E0: seed-averaged with 95 % CI (dot and line); ring = per-seed mean gap",
                 loc="left", color=INK)
    fig.tight_layout()
    return fig


def per_seed(t):
    arms, ps, gaps = t["arms"], t["per_seed"], t["gaps"]
    g = gaps[gaps["block"] == "all"].set_index("arm")
    order = list(arms["arm"])
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(order) + 1.1))
    e0 = ps[ps["arm"] == "E0"]["logQ"]
    ax.axvspan(e0.min(), e0.max(), color="#888780", alpha=0.15, linewidth=0)
    for i, a in enumerate(order):
        c = _colour(arms, a)
        v = ps[ps["arm"] == a]["logQ"]
        ax.scatter(v, np.full(len(v), i), s=22, facecolors="white", edgecolors=c, linewidths=1.3, zorder=3)
        ax.scatter([g.loc[a, "seed_averaged_logQ"]], [i], s=50, marker="D", color=c, edgecolors="white", zorder=4)
    ax.set_yticks(range(len(order)), [_label(arms, a) for a in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _grid(ax)
    ax.set_xlabel("Validation logQ (lower is better)")
    ax.set_title("Each seed (ring) and the seed-averaged prediction (diamond); band = E0's seed range",
                 loc="left", color=INK)
    fig.tight_layout()
    return fig


def per_parameter(t):
    arms, pp = t["arms"], t["per_parameter"]
    pp = pp[pp["block"] == "all"]
    params = t["meta"]["parameters"]
    wide = pp.pivot(index="arm", columns="parameter", values="value").reindex(columns=params)
    order = [a for a in arms["arm"] if a != "E0"]
    diff = wide.loc[order] - wide.loc["E0"]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(order) + 1.4))
    im = ax.imshow(diff.to_numpy(), cmap=DIVERGING, vmin=-0.1, vmax=0.1, aspect="auto")
    for i in range(diff.shape[0]):
        for j in range(diff.shape[1]):
            v = diff.iat[i, j]
            ax.text(j, i, _fmt(v), ha="center", va="center", fontsize=7.5, color="white" if abs(v) > 0.07 else INK)
    ax.set_xticks(range(len(params)), params)
    ax.set_yticks(range(len(order)), [_label(arms, a) for a in order])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("arm − E0 (blue = lower error)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Per-parameter error vs E0: mean |ln(predicted / true)|, seed-averaged, validation",
                 loc="left", color=INK, pad=22)
    fig.tight_layout()
    return fig


def _median_band(ax, df, value, colour, label=None, linestyle="-"):
    w = df.pivot_table(index="epoch", columns="seed", values=value)
    ax.fill_between(w.index, w.min(axis=1), w.max(axis=1), color=colour, alpha=0.15, linewidth=0)
    ax.plot(w.index, w.median(axis=1), color=colour, linewidth=1.6, label=label, linestyle=linestyle)
    return w


LINESTYLES = ("-", "--", ":", "-.")


def training_curves(t):
    arms, cur, ps = t["arms"], t["curves"], t["per_seed"]
    shown = [a for a in arms["arm"] if a in set(cur["arm"])]
    e0_final = ps[ps["arm"] == "E0"]["logQ"].mean()
    ncol = 4
    nrow = int(np.ceil(len(shown) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), sharex=True, sharey=True, squeeze=False)
    for ax, a in zip(axes.flat, shown):
        w = _median_band(ax, cur[cur["arm"] == a], "val_logQ", _colour(arms, a))
        ax.axhline(e0_final, color=INK2, linestyle="--", linewidth=0.8)
        last = w.index.max()
        ax.scatter([last], [w.loc[last].median()], color=_colour(arms, a), s=18, zorder=3)
        ax.set_title(_label(arms, a), loc="left")
        ax.set_ylim(0.74, 1.10)
        _grid(ax, "y")
    for ax in axes.flat[len(shown):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("validation logQ")
    fig.suptitle("Validation logQ by epoch: median of seeds, band = min–max; dot = final epoch (the endpoint); "
                 "dashed = E0's mean final logQ", x=0.01, ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    return fig


def encoder_diagnostics(t):
    arms, enc = t["arms"], t["encoder"]
    panels = [("joint", "encoder_relative_drift", "Encoder drift from start (joint)"),
              ("joint", "z_effective_rank_val", "z effective rank, validation (joint)"),
              ("joint", "z_probe_val_mse", "Linear probe MSE from z (joint)"),
              ("pretraining", "z_effective_rank", "z effective rank (pretraining)"),
              ("pretraining", "z_std_min", "Smallest z standard deviation (pretraining)"),
              ("pretraining", "probe_val_mse", "Linear probe MSE from z (pretraining)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), squeeze=False)
    for ax, (phase, metric, title) in zip(axes.flat, panels):
        sub = enc[(enc["phase"] == phase) & (enc["metric"] == metric)]
        for k, a in enumerate([a for a in arms["arm"] if a in set(sub["arm"])]):
            _median_band(ax, sub[sub["arm"] == a], "value", _colour(arms, a), _label(arms, a),
                         LINESTYLES[k % len(LINESTYLES)])
        if phase == "joint":
            un = enc[(enc["phase"] == "joint") & (enc["metric"] == "unfreeze_epoch")]["value"]
            if not un.empty:
                e = int(un.min())
                ax.axvline(e, color=INK2, linestyle=":", linewidth=1)
                ax.text(e, 1.0, f" encoder unfrozen (epoch {e})", transform=ax.get_xaxis_transform(),
                        color=INK2, fontsize=7.5, va="top")
        if sub.empty:
            ax.text(0.5, 0.5, "no runs yet", transform=ax.transAxes, ha="center", color=INK2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
        _grid(ax, "y")
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Encoder diagnostics: median of seeds, band = min–max", x=0.01, ha="left", color=INK,
                 fontsize=11)
    fig.tight_layout()
    return fig


def _species_mean(err, arm, species):
    s = err[err["arm"] == arm].groupby("species")["abs_error"].mean()
    return s.reindex(species)


def per_species(t, min_class=15, draws=2000, seed=0):
    arms, err, sp, gaps = t["arms"], t["species_errors"], t["species"], t["gaps"]
    best = _best_arm(gaps, arms)
    species = sp["species"].tolist()
    e0, b = _species_mean(err, "E0", species), _species_mean(err, best, species)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    top = float(max(e0.max(), b.max())) * 1.05
    ax.plot([0, top], [0, top], color=AXIS, linewidth=1)
    ax.scatter(e0, b, s=10, color=_colour(arms, best), alpha=0.5, linewidths=0)
    share = float((b < e0).mean())
    ax.text(0.02, 0.97, f"{share:.0%} of species below the diagonal ({_label(arms, best)} lower)",
            transform=ax.transAxes, va="top", color=INK, fontsize=8.5)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xlabel("E0: species mean |ln ratio|")
    ax.set_ylabel(f"{_label(arms, best)}: species mean |ln ratio|")
    ax.set_title("Per species", loc="left")
    _grid(ax, "both")
    ax = axes[1]
    d = (b - e0).rename("diff").to_frame().join(sp.set_index("species")["class"])
    rng = np.random.default_rng(seed)
    rows = []
    for cls, grp in d.groupby("class"):
        v = grp["diff"].dropna().to_numpy()
        if len(v) < min_class:
            continue
        boots = rng.choice(v, (draws, len(v))).mean(axis=1)
        rows.append((cls, len(v), v.mean(), *np.percentile(boots, [2.5, 97.5])))
    rows.sort(key=lambda r: r[2])
    for i, (cls, n, m, lo, hi) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=_colour(arms, best), linewidth=2, solid_capstyle="round")
        ax.scatter([m], [i], color=_colour(arms, best), s=40, edgecolors="white", zorder=3)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(rows)), [f"{r[0]} (n={r[1]})" for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    _grid(ax)
    ax.set_xlabel(f"{_label(arms, best)} − E0, species mean |ln ratio| (← {_label(arms, best)} better)")
    ax.set_title(f"By class (≥ {min_class} validation species), 95 % species bootstrap", loc="left")
    fig.suptitle(f"Where {_label(arms, best)}'s gain comes from. {EXPLORATORY}", x=0.01, ha="left", color=INK,
                 fontsize=11)
    fig.tight_layout()
    return fig


def predicted_vs_true(t):
    arms, err, gaps = t["arms"], t["species_errors"], t["gaps"]
    best = _best_arm(gaps, arms)
    params = t["meta"]["parameters"]
    fig, axes = plt.subplots(3, 3, figsize=(11, 10.5), squeeze=False)
    for ax, p in zip(axes.flat, params):
        sub = err[err["parameter"] == p]
        lo, hi = sub[["log_true", "log_pred"]].min().min(), sub[["log_true", "log_pred"]].max().max()
        ax.plot([lo, hi], [lo, hi], color=AXIS, linewidth=1)
        for a, size in (("E0", 8), (best, 8)):
            s = sub[sub["arm"] == a]
            ax.scatter(s["log_true"], s["log_pred"], s=size, alpha=0.45, linewidths=0, color=_colour(arms, a),
                       label=_label(arms, a))
        ax.set_title(f"ln {p}", loc="left")
        ax.set_aspect("equal", adjustable="datalim")
        _grid(ax, "both")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("ln true")
    for ax in axes[:, 0]:
        ax.set_ylabel("ln predicted (seed-averaged)")
    fig.suptitle(f"Predicted vs true, validation: E0 and {_label(arms, best)}. {EXPLORATORY}", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    return fig


def error_breakdown(t):
    """Best single arm minus E0 within subgroups of validation species (one panel per facet)."""
    arms, bd, meta = t["arms"], t["breakdown"], t["meta"]
    best = _best_arm(t["gaps"], arms)
    facets = list(meta["breakdown"]["facets"])
    sub = bd[bd["arm"] == best]
    sizes = [max(len(sub[sub["facet"] == f]), 1) for f in facets]
    fig, axes = plt.subplots(len(facets), 1, figsize=(8.5, 1.1 + 0.42 * sum(sizes) + 0.5 * len(facets)),
                             gridspec_kw={"height_ratios": sizes}, sharex=True, squeeze=False)
    colour = _colour(arms, best)
    lo = min(sub["ci_low"].min(), 0) - 0.02
    hi = max(sub["ci_high"].max(), 0) + 0.02
    for ax, facet in zip(axes[:, 0], facets):
        rows = sub[sub["facet"] == facet].reset_index(drop=True)
        for i, r in rows.iterrows():
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=colour, linewidth=2, solid_capstyle="round")
            ax.scatter([r["gap"]], [i], color=colour, s=40, edgecolors="white", zorder=3)
            ax.text(hi, i, f"  E0 {r['reference_score']:.2f} → {r['score']:.2f}", va="center", fontsize=8,
                    color=INK2)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_yticks(range(len(rows)), [f"{lv} (n={n})" for lv, n in zip(rows["level"], rows["species"])])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title(meta["breakdown"]["facets"][facet], loc="left")
        _grid(ax)
    axes[-1, 0].set_xlim(lo, hi)
    axes[-1, 0].set_xlabel(f"{_label(arms, best)} − E0, mean over parameters of mean |ln ratio| "
                           f"(← {_label(arms, best)} better); 95 % species bootstrap")
    fig.suptitle(f"Where {_label(arms, best)} gains or loses against E0. {EXPLORATORY}", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    return fig


DRAW = dict(zip(FIGURES, (arm_map, data_overview, gap_forest, per_seed, per_parameter, training_curves,
                          encoder_diagnostics, per_species, predicted_vs_true, error_breakdown)))


def render(bundle_dir, out_dir):
    """Draw every figure into ``out_dir`` (a fresh folder) as PNG and SVG; return the written paths."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError(f"{out_dir} already exists; choose a fresh folder")
    out_dir.mkdir(parents=True)
    t = load(bundle_dir)
    written = []
    for name, draw in DRAW.items():
        fig = draw(t)
        for ext in ("png", "svg"):
            path = out_dir / f"{name}.{ext}"
            fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight", facecolor="white",
                        metadata={"Date": None} if ext == "svg" else None)
            written.append(path)
        plt.close(fig)
    return written
