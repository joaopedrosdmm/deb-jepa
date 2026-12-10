import sys
from pathlib import Path
import numpy as np, pandas as pd
B = Path(sys.argv[1])
se = pd.read_csv(B / "species_errors.csv"); sp = pd.read_csv(B / "species.csv").set_index("species")
PARAMS = ["p_Am", "kap", "v", "p_M", "E_Hb", "E_Hj", "E_Hp", "k_J", "s_M"]
cube = se.pivot_table(index=["arm", "species"], columns="parameter", values="abs_error")[PARAMS]
e0, ti = cube.loc["E0"], cube.loc["TFM-tabicl"].reindex(cube.loc["E0"].index)
# Per-species contribution to the logQ difference: each parameter's mean is over its eligible species,
# so species s contributes sum_j d_sj / (9 * n_j).
n = e0.notna().sum()
contrib = ((ti - e0) / (9 * n)).sum(axis=1)
print("total gap TabICL-E0 from contributions:", round(contrib.sum(), 4))
print("species where TabICL better (contribution<0):", (contrib < 0).mean().round(3), "of", len(contrib))
s = contrib.sort_values()
k = int(0.1 * len(s))
print("gain from best 10% species:", round(s.iloc[:k].sum(), 4), " from all improved:", round(s[s < 0].sum(), 4),
      " loss from worsened:", round(s[s > 0].sum(), 4))
print("cell level: share of (species,param) cells where TabICL better:", round(((ti - e0) < 0).sum().sum() / e0.notna().sum().sum(), 3))
print("by model type: contribution to gap"); print(contrib.groupby(sp.loc[contrib.index, "model"]).agg(["sum", "count"]).round(4))
print("by class (top)"); print(contrib.groupby(sp.loc[contrib.index, "class"]).agg(["sum", "count"]).sort_values("sum").head(6).round(4))
for a in ["E0", "TFM-tabicl"]:
    err = cube.loc[a]
    print(a, "median abs log error over cells", round(np.nanmedian(err.to_numpy()), 3), " mean", round(np.nanmean(err.to_numpy()), 3),
          " share of cells off by >2x (|ln|>ln2)", round((err > np.log(2)).sum().sum() / err.notna().sum().sum(), 3),
          " >10x", round((err > np.log(10)).sum().sum() / err.notna().sum().sum(), 3))
print("fold factors exp(logQ): E0", round(np.exp(0.8012), 3), "TabICL", round(np.exp(0.7561), 3))
