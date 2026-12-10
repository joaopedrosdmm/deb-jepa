"""Exploratory analysis of the committed validation results (bundle). Prints numbers; writes CSVs."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
B = Path(sys.argv[1]); OUT = Path(sys.argv[2]); REPO = Path(sys.argv[3])
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
se = pd.read_csv(B / "species_errors.csv")
gaps = pd.read_csv(B / "gaps.csv"); pw = pd.read_csv(B / "pairwise.csv")
sp = pd.read_csv(B / "species.csv").set_index("species")
arms = pd.read_csv(B / "arms.csv")
PARAMS = ["p_Am", "kap", "v", "p_M", "E_Hb", "E_Hj", "E_Hp", "k_J", "s_M"]
cube = se.pivot_table(index=["arm", "species"], columns="parameter", values="abs_error")[PARAMS]
ARMS = list(arms["arm"]); SPECIES = sorted(se["species"].unique())
E = {a: cube.loc[a].reindex(SPECIES) for a in ARMS}
truth = se[se.arm == "E0"].pivot(index="species", columns="parameter", values="log_true")[PARAMS].reindex(SPECIES)
def logq(df): return df.mean(axis=0).mean()
def head(t): print("\n" + "=" * 8, t)

head("1. Eligible species and share of logQ by parameter (E0, TabICL)")
t = pd.DataFrame({"eligible": truth.notna().sum(), "E0": E["E0"].mean(), "TabICL": E["TFM-tabicl"].mean()})
t["E0_share_of_logQ"] = t["E0"] / t["E0"].sum()
t["TabICL_gain"] = t["TabICL"] - t["E0"]
t["share_of_TabICL_gain"] = t["TabICL_gain"] / t["TabICL_gain"].sum()
print(t.round(3)); t.to_csv(OUT / "param_shares.csv")

head("2. Skill against an oracle constant (median of the validation log targets; optimistic baseline)")
const = (truth - truth.median()).abs()
sk = pd.DataFrame({a: 1 - E[a].mean() / const.mean() for a in ["E0", "TFM-tabicl", "TFM-tabpfn", "BL-lightgbm", "BL-realmlp"]})
sk.loc["logQ"] = [1 - logq(E[a]) / logq(const) for a in sk.columns]
print("constant-predictor logQ:", round(logq(const), 4)); print(sk.round(3)); sk.to_csv(OUT / "skill.csv")

head("3. Concentration: share of E0 summed error carried by the hardest species")
per_sp = {a: E[a].mean(axis=1) for a in ARMS}  # mean over eligible parameters
e0 = per_sp["E0"].sort_values(ascending=False)
for q in (0.05, 0.10, 0.25):
    k = int(round(q * len(e0))); print(f"top {int(q*100)}% species ({k}) carry {e0.iloc[:k].sum()/e0.sum():.1%}")
print("hardest 12 species (E0 mean error, class, model, nn_distance):")
print(pd.concat([e0.head(12).rename("E0"), per_sp["TFM-tabicl"].reindex(e0.head(12).index).rename("TabICL"),
                 sp.loc[e0.head(12).index, ["class", "model", "nn_distance"]]], axis=1).round(3))

head("4. Do arms err on the same species? Pearson r of per-species mean error")
M = pd.DataFrame(per_sp)
C = M.corr()
off = C.where(~np.eye(len(C), dtype=bool)).stack()
print("mean off-diagonal r:", round(off.mean(), 3), " min:", round(off.min(), 3), off.idxmin())
ev = np.linalg.eigvalsh(np.corrcoef(M.to_numpy().T))[::-1]
print("share of between-species variance on first component:", round(ev[0] / ev.sum(), 3))
print(C.loc[["E0", "TFM-tabicl", "BL-lightgbm", "E1", "ST-tabicl"], ["E0", "TFM-tabicl", "TFM-tabpfn", "BL-lightgbm", "BL-realmlp", "E1", "J1"]].round(3))
cells = pd.DataFrame({a: E[a].to_numpy().ravel() for a in ARMS}).dropna()
print("cell-level (species x parameter) mean off-diagonal r:",
      round(cells.corr().where(~np.eye(len(ARMS), dtype=bool)).stack().mean(), 3))
C.to_csv(OUT / "species_error_corr.csv")

head("5. Exploratory oracle bounds (selection on validation; NOT protocol results)")
single = [a for a in ARMS if a != "E0+TabICL"]
stack = np.stack([E[a].to_numpy() for a in single])
print("best single arm logQ:", round(min(logq(E[a]) for a in single), 4))
print("per-cell oracle over all single arms:", round(pd.DataFrame(np.nanmin(stack, 0), columns=PARAMS).mean().mean(), 4))
for b in ["E0", "TFM-tabpfn", "BL-lightgbm", "BL-realmlp", "TFM-mitra"]:
    pair = np.nanmin(np.stack([E["TFM-tabicl"].to_numpy(), E[b].to_numpy()]), 0)
    print(f"oracle TabICL|{b}: {pd.DataFrame(pair, columns=PARAMS).mean().mean():.4f}")
# Average of predictions (exploratory): mean of log predictions of two arms
P = se.pivot_table(index=["arm", "species"], columns="parameter", values="log_pred")[PARAMS]
def avg(*arms_):
    p = sum(P.loc[a].reindex(SPECIES) for a in arms_) / len(arms_)
    return logq((p - truth).abs())
for combo in [("TFM-tabicl", "TFM-tabpfn"), ("TFM-tabicl", "TFM-tabpfn", "TFM-mitra"), ("TFM-tabicl", "BL-realmlp"),
              ("TFM-tabicl", "BL-lightgbm"), ("TFM-tabicl", "TFM-tabpfn", "E0")]:
    print("mean of log predictions", "+".join(combo), round(avg(*combo), 4))

head("6. Shrinkage: slope of log prediction on log truth, and sd(pred)/sd(truth), per parameter")
rows = []
for a in ["E0", "TFM-tabicl", "BL-lightgbm", "BL-realmlp"]:
    p = P.loc[a].reindex(SPECIES)
    for c in PARAMS:
        m = truth[c].notna()
        x, y = truth.loc[m, c], p.loc[m, c]
        slope = np.cov(x, y)[0, 1] / x.var(); r = np.corrcoef(x, y)[0, 1]
        rows.append({"arm": a, "parameter": c, "slope": slope, "r": r, "sd_ratio": y.std() / x.std(),
                     "mean_bias": (y - x).mean()})
sh = pd.DataFrame(rows); print(sh.pivot(index="parameter", columns="arm", values="slope").round(2))
print("r:"); print(sh.pivot(index="parameter", columns="arm", values="r").round(2))
print("mean signed bias (log units):"); print(sh.pivot(index="parameter", columns="arm", values="mean_bias").round(3))
sh.to_csv(OUT / "shrinkage.csv", index=False)

head("7. Targets AmP estimated vs left at a default (estim_* flags in val.csv)")
val = pd.read_csv(REPO / "data/processed/init_net/val.csv", index_col=0).reindex(SPECIES)
rows = []
for c in PARAMS:
    f = val[f"estim_{c}"]
    m = truth[c].notna()
    for flag in sorted(f[m].dropna().unique()):
        s = m & (f == flag)
        rows.append({"parameter": c, "estimated": flag, "species": int(s.sum()),
                     "E0": E["E0"].loc[s, c].mean(), "TabICL": E["TFM-tabicl"].loc[s, c].mean(),
                     "LightGBM": E["BL-lightgbm"].loc[s, c].mean(),
                     "truth_sd": truth.loc[s, c].std()})
es = pd.DataFrame(rows); es["TabICL_gain"] = es["TabICL"] - es["E0"]
print(es.round(3)); es.to_csv(OUT / "estim_flags.csv", index=False)

head("8. Seed averaging: per-seed mean logQ minus seed-averaged logQ (gain from averaging 5 seeds)")
g = gaps[(gaps.block == "all")].drop_duplicates("arm")[["arm", "seed_averaged_logQ", "per_seed_mean", "per_seed_sd"]]
g["averaging_gain"] = g["per_seed_mean"] - g["seed_averaged_logQ"]
print(g.sort_values("seed_averaged_logQ").round(4).to_string(index=False))

head("9. Precision: 95% CI half-widths")
for name, d in (("vs E0", gaps), ("pairwise", pw)):
    d = d[(d.block == "all") & d.ci_low.notna()]
    hw = (d.ci_high - d.ci_low) / 2
    print(name, "half-width median", round(hw.median(), 4), "range", round(hw.min(), 4), "-", round(hw.max(), 4))
    print(pd.DataFrame({"arm": d.arm, "ref": d.reference, "gap": d.gap.round(4), "half": hw.round(4), "verdict": d.verdict}).to_string(index=False))

head("10. Training curves (MLP arms): epoch of best validation logQ vs final epoch (diagnostic only)")
cu = pd.read_csv(B / "curves.csv")
rows = []
for (a, s), d in cu.groupby(["arm", "seed"]):
    d = d.dropna(subset=["val_logQ"])
    if d.empty: continue
    best = d.loc[d.val_logQ.idxmin()]; last = d.iloc[-1]
    rows.append({"arm": a, "seed": s, "best_epoch": int(best.epoch), "last_epoch": int(last.epoch),
                 "best_logQ": best.val_logQ, "last_logQ": last.val_logQ,
                 "last_train_loss": last.train_loss, "last_val_loss": last.val_loss})
tc = pd.DataFrame(rows)
s = tc.groupby("arm").agg(best_epoch=("best_epoch", "median"), last_epoch=("last_epoch", "max"),
                          best=("best_logQ", "mean"), last=("last_logQ", "mean"),
                          train_loss=("last_train_loss", "mean"), val_loss=("last_val_loss", "mean"))
s["cost_of_last_epoch"] = s["last"] - s["best"]
print(s.round(4)); tc.to_csv(OUT / "curves_summary.csv", index=False)

head("11. TabICL gain over E0 by facet (copied from the bundle breakdown)")
bd = pd.read_csv(B / "breakdown.csv")
print(bd[bd.arm == "TFM-tabicl"][["facet", "level", "species", "gap", "ci_low", "ci_high"]].round(3).to_string(index=False))
print("\nE0 score by distance band:", bd[(bd.arm == "E0") & (bd.facet == "distance_band")][["level", "score"]].round(3).to_string(index=False))
r = np.corrcoef(sp.loc[SPECIES, "nn_distance"], per_sp["E0"])[0, 1]
r2 = np.corrcoef(sp.loc[SPECIES, "nn_distance"], per_sp["TFM-tabicl"] - per_sp["E0"])[0, 1]
print(f"r(nn_distance, E0 species error) = {r:.3f};  r(nn_distance, TabICL - E0) = {r2:.3f}")
