# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit 76228e09.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| TFM-tabicl-taxo | 0.7640 ± 0.0013 | 0/5 | 0.7631 | +0.0070 | [-0.0166, +0.0305] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| TFM-tabicl-taxo | 0.7649 ± 0.0013 | 0/5 | 0.7640 | +0.0076 | [-0.0152, +0.0314] | tie |
