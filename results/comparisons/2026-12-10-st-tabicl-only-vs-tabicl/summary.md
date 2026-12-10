# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit 83baa32c.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| ST-tabicl-only | 0.7723 ± 0.0071 | 0/5 | 0.7569 | +0.0008 | [-0.0205, +0.0221] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| ST-tabicl-only | 0.7723 ± 0.0063 | 0/5 | 0.7569 | +0.0005 | [-0.0210, +0.0214] | tie |
