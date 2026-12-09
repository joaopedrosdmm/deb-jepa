# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit c1901f15.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| BL-lightgbm | 0.8381 ± 0.0040 | 0/5 | 0.8267 | +0.0706 | [+0.0408, +0.1010] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| BL-lightgbm | 0.8393 ± 0.0034 | 0/5 | 0.8280 | +0.0716 | [+0.0412, +0.1024] | worse |
