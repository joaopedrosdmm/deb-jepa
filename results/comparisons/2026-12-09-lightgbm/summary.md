# Arm comparison on val

Reference E0; seeds 42, 43, 44, 45, 46; commit c1901f15.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8176 ± 0.0048 | — | 0.8012 | — | — | reference |
| BL-lightgbm | 0.8381 ± 0.0040 | 0/5 | 0.8267 | +0.0256 | [-0.0164, +0.0657] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8180 ± 0.0055 | — | 0.8015 | — | — | reference |
| BL-lightgbm | 0.8393 ± 0.0034 | 0/5 | 0.8280 | +0.0265 | [-0.0160, +0.0687] | tie |
