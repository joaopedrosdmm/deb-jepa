"""Four exploratory insight figures drawn from a figure bundle (validation only). Usage: bundle_dir out_dir."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from project_code.report import figures as F  # style, colours, Agg backend
plt = F.plt
B, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
se = pd.read_csv(B / "species_errors.csv"); arms = pd.read_csv(B / "arms.csv"); gaps = pd.read_csv(B / "gaps.csv")
sp = pd.read_csv(B / "species.csv").set_index("species")
PARAMS = ["p_Am", "kap", "v", "p_M", "E_Hb", "E_Hj", "E_Hp", "k_J", "s_M"]
cube = se.pivot_table(index=["arm", "species"], columns="parameter", values="abs_error")[PARAMS]
label = dict(zip(arms.arm, arms.label)); colour = {a: F.GROUP_COLOURS[g] for a, g in zip(arms.arm, arms.group)}
order = list(arms.arm)
def save(fig, name):
    fig.text(0.01, -0.04, F.EXPLORATORY + " · validation species only", color=F.INK2, fontsize=7.5)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# A. Per-species error correlation between arms
per_sp = pd.DataFrame({a: cube.loc[a].mean(axis=1) for a in order})
C = per_sp.corr()
fig, ax = plt.subplots(figsize=(8.2, 7))
im = ax.imshow(C, cmap=plt.get_cmap("Greys"), vmin=0.8, vmax=1.0)
ax.set_xticks(range(len(order)), [label[a] for a in order], rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(order)), [label[a] for a in order], fontsize=8)
for i in range(len(order)):
    for j in range(len(order)):
        if i != j:
            ax.text(j, i, f"{C.iat[i, j]:.2f}"[1:], ha="center", va="center", fontsize=6.2,
                    color="white" if C.iat[i, j] > 0.92 else F.INK)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
cb.set_label("Pearson r of per-species mean error", color=F.INK2)
off = C.where(~np.eye(len(C), dtype=bool)).stack()
ax.set_title(f"Every arm errs on the same species (mean r = {off.mean():.2f}, lowest {off.min():.2f})", loc="left")
save(fig, "A-shared-species-errors")

# B. Where TabICL's lead over E0 comes from: per-species contributions, sorted, cumulative
e0, ti = cube.loc["E0"], cube.loc["TFM-tabicl"].reindex(cube.loc["E0"].index)
contrib = ((ti - e0) / (9 * e0.notna().sum())).sum(axis=1).sort_values()
cum = contrib.cumsum().to_numpy()
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(1, len(cum) + 1)
ax.plot(x, cum, color=colour["TFM-tabicl"], linewidth=2)
ax.axhline(contrib.sum(), color=F.INK2, linestyle="--", linewidth=0.8)
ax.axhline(0, color=F.AXIS, linewidth=0.8)
n_better = int((contrib < 0).sum())
ax.axvline(n_better, color=F.AXIS, linewidth=0.8)
ax.annotate(f"TabICL better on {n_better} of {len(contrib)} species:\ngains {contrib[contrib < 0].sum():+.3f}",
            (n_better, cum[n_better - 1]), xytext=(n_better - 175, cum[n_better - 1] + 0.012), color=F.INK, fontsize=8.5)
ax.annotate(f"worse on the other {len(contrib) - n_better}: {contrib[contrib > 0].sum():+.3f}", (len(cum), contrib.sum()),
            xytext=(len(cum) - 150, contrib.sum() - 0.022), color=F.INK, fontsize=8.5)
ax.text(5, contrib.sum() + 0.003, f"net gap {contrib.sum():+.4f}", color=F.INK2, fontsize=8)
top = contrib.index[0]
ax.annotate(f"{top.replace('_', ' ')} alone: {contrib.iloc[0]:+.4f}", (1, cum[0]), xytext=(25, cum[0] - 0.006), color=F.INK2, fontsize=8)
F._grid(ax, "y") if hasattr(F, "_grid") else ax.grid(True, axis="y", color=F.GRID)
ax.set_xlabel("Validation species, ordered from largest TabICL gain to largest loss")
ax.set_ylabel("Cumulative contribution to logQ gap (TabICL − E0)")
ax.set_title("TabICL's lead is a net of large gains and losses across species", loc="left")
save(fig, "B-tabicl-gain-by-species")

# C. Seed averaging: per-seed mean vs seed-averaged logQ
g = gaps[gaps.block == "all"].drop_duplicates("arm").set_index("arm").loc[order]
g = g.sort_values("seed_averaged_logQ")
fig, ax = plt.subplots(figsize=(8, 5.6))
y = np.arange(len(g))[::-1]
for yi, (a, r) in zip(y, g.iterrows()):
    ax.plot([r.seed_averaged_logQ, r.per_seed_mean], [yi, yi], color=colour[a], linewidth=2, alpha=0.6)
    ax.scatter([r.per_seed_mean], [yi], s=40, facecolor="white", edgecolor=colour[a], linewidth=1.6, zorder=3)
    ax.scatter([r.seed_averaged_logQ], [yi], s=40, color=colour[a], zorder=3)
    ax.text(r.per_seed_mean + 0.003, yi, f"{r.per_seed_mean - r.seed_averaged_logQ:.3f}", va="center", fontsize=7.5, color=F.INK2)
ax.set_yticks(y, [label[a] for a in g.index])
ax.grid(True, axis="x", color=F.GRID)
ax.set_xlabel("Validation logQ (lower is better)")
ax.set_title("Averaging 5 seeds helps the MLP arms by 0.01–0.06; the foundation models by ~0.001\n"
             "ring = mean of single-seed logQ, dot = logQ of the seed-averaged prediction (the protocol's score)",
             loc="left", fontsize=9.5)
save(fig, "C-seed-averaging")

# D. Where logQ comes from: per-parameter error and skill, E0 vs TabICL
truth = se[se.arm == "E0"].pivot(index="species", columns="parameter", values="log_true")[PARAMS]
const = (truth - truth.median()).abs().mean()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
yy = np.arange(len(PARAMS))[::-1]
for k, (a, off_) in enumerate((("E0", 0.18), ("TFM-tabicl", -0.18))):
    m = cube.loc[a].mean()
    axes[0].barh(yy + off_, m / 9, height=0.34, color=colour[a], label=label[a])
    axes[1].barh(yy + off_, 1 - m / const, height=0.34, color=colour[a])
n = truth.notna().sum()
axes[0].set_yticks(yy, [f"{p}  (n={n[p]})" for p in PARAMS])
axes[0].set_xlabel("Contribution to logQ (parameter mean error / 9)")
axes[1].set_xlabel("Skill = 1 − error / error of a constant (val median)")
axes[0].legend(frameon=False, loc="lower right")
for ax in axes: ax.grid(True, axis="x", color=F.GRID)
axes[0].set_title("E_Hj (117 abj species) carries 27 % of E0's logQ", loc="left")
axes[1].set_title("v, s_M, E_Hj and kap have low skill from the 34 traits", loc="left")
save(fig, "D-parameters")
print("written", sorted(p.name for p in OUT.iterdir()))
