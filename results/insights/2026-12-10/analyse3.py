import sys
from pathlib import Path
import numpy as np, pandas as pd
B = Path(sys.argv[1])
se = pd.read_csv(B / "species_errors.csv")
PARAMS = ["p_Am", "kap", "v", "p_M", "E_Hb", "E_Hj", "E_Hp", "k_J", "s_M"]
cube = se.pivot_table(index=["arm", "species"], columns="parameter", values="abs_error")[PARAMS]
e0, ti = cube.loc["E0"], cube.loc["TFM-tabicl"].reindex(cube.loc["E0"].index)
lq = lambda d: d.mean().mean()
contrib = ((ti - e0) / (9 * e0.notna().sum())).sum(axis=1).sort_values()
for k in (0, 1, 3, 5, 10):
    keep = contrib.index[k:]
    print(f"without the {k} species with the largest TabICL gain: gap {lq(ti.loc[keep]) - lq(e0.loc[keep]):+.4f}")
rng = np.random.default_rng(0); idx = np.arange(len(e0)); a, b = ti.to_numpy(), e0.to_numpy()
gaps = []
for _ in range(2000):
    s = rng.choice(idx, len(idx)); gaps.append(np.nanmean(a[s], 0).mean() - np.nanmean(b[s], 0).mean())
print("bootstrap check (2000): 95% CI", np.percentile(gaps, [2.5, 97.5]).round(4), " P(gap<0)", round(np.mean(np.array(gaps) < 0), 4))
