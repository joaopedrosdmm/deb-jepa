# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit df2fab17.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| ST-tabicl | 0.8041 ± 0.0082 | 0/5 | 0.7850 | +0.0289 | [+0.0051, +0.0524] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| ST-tabicl | 0.8049 ± 0.0079 | 0/5 | 0.7857 | +0.0292 | [+0.0054, +0.0523] | worse |
