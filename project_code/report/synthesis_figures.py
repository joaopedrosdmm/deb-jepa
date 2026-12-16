"""Session-synthesis figures for docs/thesis-notes/12-session-synthesis.md (SVG).

    python -m project_code.report.synthesis_figures --bundle results/figures/<date>/bundle \
        --output docs/thesis-notes/figures

The results forest and the closest-relative chart are drawn from a bundle written by
``bundle.build``; the idea map and the timeline are drawn from the constants below, which
restate the ideas ledger and decisions of note 12. Colours reuse ``figures.GROUP_COLOURS``.
"""
import argparse
from pathlib import Path

import numpy as np

from . import figures as F
from .figures import plt

CHANNELS = [
    ("Outside pretraining", ["TFM-tabicl", "TFM-tabpfn", "TFM-tabpfn35", "TFM-mitra", "ST-tabdpt-only"]),
    ("Averages (no training)", ["E0+TabICL", "TabICL+TabPFN-3.5", "TabICL+Taxo1NN", "TabICL+RelMean"]),
    ("Rearranging D0: stacks", ["ST-tabicl", "ST-tabicl-only", "ST-tabicl-corr"]),
    ("Rearranging D0: same-table baselines", ["BL-lightgbm", "BL-realmlp"]),
    ("Rearranging D0: T-JEPA", ["E1", "E1-noreg", "J1", "E1-z", "J1-z"]),
    ("Random-encoder controls", ["E1-rand", "J1-rand", "E1-z-rand", "J1-z-rand"]),
    ("Taxonomy (outside the traits)", ["BL-taxo1nn", "BL-relmean", "TFM-tabicl-taxo"]),
]
XMAX = 0.16
SVG = ("synthesis-forest", "synthesis-taxon-level", "synthesis-idea-map", "synthesis-timeline")


def forest(t, channels=CHANNELS):
    """Gap to E0 with 95 % CI for every arm, grouped by the information channel it uses.

    Every scored arm must belong to a channel: an arm missing from ``channels`` is an error,
    so a new arm is never dropped from the figure silently.
    """
    arms, g = t["arms"], t["gaps"]
    g = g[(g["block"] == "all") & (g["reference"] == "E0") & g["gap"].notna()].set_index("arm")
    listed = {a for _, members in channels for a in members}
    unlisted = sorted(set(g.index) - listed)
    if unlisted:
        raise ValueError(f"arms not in any synthesis channel: {unlisted}; add them to CHANNELS")
    rows = []
    for name, members in channels:
        present = [a for a in members if a in g.index]
        if present:
            rows += [("head", name)] + [("arm", a) for a in present]
    fig, ax = plt.subplots(figsize=(8.2, 0.27 * len(rows) + 1.0))
    ax.axvspan(-F.RESOLUTION, F.RESOLUTION, color="#efefef", zorder=0)
    ax.axvline(0, color=F.AXIS, linewidth=1)
    y, ticks, names = len(rows), [], []
    for kind, v in rows:
        y -= 1
        ticks.append(y)
        names.append(v if kind == "head" else F._label(arms, v))
        if kind == "head":
            continue
        r, c = g.loc[v], F._colour(arms, v)
        hi = min(r["ci_high"], XMAX)
        ax.plot([r["ci_low"], hi], [y, y], color=c, linewidth=2, solid_capstyle="round")
        if r["gap"] <= XMAX:
            ax.plot(r["gap"], y, "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=1)
        else:
            ax.annotate("", xy=(XMAX + 0.004, y), xytext=(XMAX - 0.012, y),
                        arrowprops=dict(arrowstyle="->", color=c, linewidth=2))
        ax.text(XMAX + 0.012, y, f"{F._fmt(r['gap'])} [{F._fmt(r['ci_low'])}, {F._fmt(r['ci_high'])}]  {r['verdict']}",
                ha="left", va="center", color=F.INK2, fontsize=8)
    ax.set_xlim(-0.1, XMAX + 0.012)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks(ticks)
    ax.set_yticklabels(names)
    ax.tick_params(axis="y", length=0)
    for lab, (kind, _) in zip(ax.get_yticklabels(), rows):
        lab.set_fontweight("bold" if kind == "head" else "normal")
        lab.set_color(F.INK2 if kind == "head" else F.INK)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1, 0.15])
    ax.set_xticklabels(["−0.10", "−0.05", "0", "+0.05", "+0.10", "+0.15"])
    ax.set_xlabel("Gap in validation logQ to E0, seed-averaged, 95 % CI  (← better | worse →); grey band ±0.025")
    ax.set_title("Every arm by the information it uses: only outside pretraining beats E0", loc="left")
    F._grid(ax)
    return fig


TAXON_ARMS = ["E0", "TFM-tabicl", "BL-taxo1nn", "BL-relmean", "TFM-tabicl-taxo"]
# Arms of one group share a colour; a hatch tells them apart.
TAXON_HATCH = {"BL-relmean": "///", "TFM-tabicl-taxo": "..."}


def taxon_level(t):
    """Score of E0, TabICL and the tree arms by the closest rank shared with a training species."""
    arms, bd = t["arms"], t["breakdown"]
    bd = bd[bd["facet"] == "taxon_level"]
    levels = list(dict.fromkeys(bd["level"]))
    present = [a for a in TAXON_ARMS if a in set(bd["arm"])]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    width = 0.8 / len(present)
    for i, a in enumerate(present):
        sub = bd[bd["arm"] == a].set_index("level").loc[levels]
        x = np.arange(len(levels)) + (i - (len(present) - 1) / 2) * width
        hatch = TAXON_HATCH.get(a)
        ax.bar(x, sub["score"], width=width * 0.9, color=F._colour(arms, a), label=F._label(arms, a),
               edgecolor="white", linewidth=1, hatch=hatch)
        for xi, v in zip(x, sub["score"]):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=F.INK2)
    n = bd.drop_duplicates("level").set_index("level")["species"]
    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels([f"{lv}\n(n={int(n[lv])})" for lv in levels])
    ax.set_ylabel("Validation logQ (lower is better)")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
    ax.set_ylim(0, max(bd["score"]) * 1.35)
    ax.set_title("By closest relative in training. " + F.EXPLORATORY, loc="left")
    F._grid(ax, "y")
    return fig


# (label, cost 1 = minutes .. 4 = a project, new information 0 = none .. 2 = new data, status)
IDEAS = [
    ("Foundation models", 1, 2, "done"), ("TabDPT (real tables)", 2, 2, "done"),
    ("Masked-parameter prior", 2, 2, "candidate"), ("T-JEPA on outside species", 2, 2, "candidate"),
    ("D1 (3× species)", 3, 2, "candidate"), ("Continued TabICL pretraining", 3, 2, "candidate"),
    ("Growth curves (time axis)", 3, 2, "think first"), ("DEB simulator", 4, 2, "think first"),
    ("Combined T-JEPA", 4, 2, "think first"),
    ("Taxonomic 1-NN", 1, 1, "done"), ("Relative-mean baseline", 1, 1, "done"),
    ("Tree as columns", 1, 1, "done"), ("Graph-JEPA on the tree", 3, 1, "think first"),
    ("Cross-domain encoder", 4, 1, "think first"),
    ("Averages", 1, 0, "done"), ("E1 / J1 (T-JEPA, same table)", 2, 0, "done"), ("Stacking", 2, 0, "done"),
    ("Correction-only head", 2, 0, "done"),
]
STATUS = {"done": (F.GROUP_COLOURS["Reference"], "o"),
          "candidate": (F.GROUP_COLOURS["Outside knowledge (foundation models)"], "s"),
          "think first": (F.GROUP_COLOURS["Same-table T-JEPA"], "D")}
INFO = ["none: rearranges D0", "some: the tree, or\nprocedure only", "yes: new species,\nlabels or data"]


def idea_map():
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    cells = {}
    for label, cost, info, status in IDEAS:
        cells.setdefault((cost, info), []).append((label, status))
    for (cost, info), items in cells.items():
        for k, (label, status) in enumerate(items):
            c, m = STATUS[status]
            y = info + 0.32 - k * 0.2
            x = cost - 0.45
            ax.plot(x + 0.03, y, m, color=c, markersize=6, markeredgecolor="white", markeredgewidth=1)
            ax.text(x + 0.09, y, label, ha="left", va="center", fontsize=7.8, color=F.INK)
    for s, (c, m) in STATUS.items():
        ax.plot([], [], m, color=c, markersize=7, label=s)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
    for b in (1.5, 2.5, 3.5):
        ax.axvline(b, color=F.GRID, linewidth=1)
    for b in (0.5, 1.5):
        ax.axhline(b, color=F.GRID, linewidth=1)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["minutes", "hours", "days", "a project"])
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(INFO)
    ax.tick_params(length=0)
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(-0.5, 2.5)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Ideas by cost to try (columns) and new information for DEB (rows)", loc="left", pad=22)
    return fig


EVENTS = [
    (2, "E0 reproduced on the training PC; T-JEPA pretrained; anti-collapse screen"),
    (3, "E1 (frozen T-JEPA z) ties E0; protocol and verdict rule; meeting"),
    (4, "TabICL and TabPFN beat E0; J1 and E1-z tie; D1 export arrives"),
    (5, "J1-z (LP-FT, z only) ties E0"),
    (6, "E0 + TabICL average: tie with TabICL"),
    (9, "LightGBM and RealMLP tie E0: TabICL's lead is not a recipe effect"),
    (10, "Stacking: traits path drifts to E0; predictions-only keeps TabICL; D1 on hold"),
    (11, "TabPFN-3.5 and TabDPT tie TabICL; thesis notes 00–09"),
    (12, "Average TabICL + TabPFN-3.5 ties; notes 10–12; taxonomic 1-NN worse than E0"),
    (13, "Gradient-flow figure; ml-architecture-figures skill"),
    (15, "Relative mean worse than E0; correction head ties TabICL"),
    (16, "Tree columns for TabICL tie TabICL; leak finding withdrawn"),
]


def timeline():
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axvline(0, color=F.AXIS, linewidth=1.5)
    for i, (day, text) in enumerate(EVENTS):
        y = len(EVENTS) - 1 - i
        ax.plot(0, y, "o", color=F.GROUP_COLOURS["Outside knowledge (foundation models)"], markersize=6,
                markeredgecolor="white")
        ax.text(-0.04, y, f"{day} Dec", ha="right", va="center", fontsize=9, color=F.INK2)
        ax.text(0.04, y, text, ha="left", va="center", fontsize=9, color=F.INK)
    ax.set_xlim(-0.4, 3.0)
    ax.set_ylim(-0.6, len(EVENTS) - 0.4)
    ax.axis("off")
    ax.set_title("The session, 2–16 December 2026", loc="left")
    return fig


def render(bundle_dir, out_dir, channels=CHANNELS):
    t = F.load(bundle_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fig in zip(SVG, (forest(t, channels), taxon_level(t), idea_map(), timeline())):
        path = out / f"{name}.svg"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for p in render(args.bundle, args.output):
        print(p)


if __name__ == "__main__":
    main()
