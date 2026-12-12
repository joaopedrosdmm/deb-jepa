# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit 9fbc7162.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| TabICL+TabPFN-3.5 | 0.7498 ± 0.0010 | 5/5 | 0.7495 | -0.0065 | [-0.0147, +0.0016] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| TabICL+TabPFN-3.5 | 0.7500 ± 0.0009 | 5/5 | 0.7498 | -0.0067 | [-0.0147, +0.0014] | tie |
