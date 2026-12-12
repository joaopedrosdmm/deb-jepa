# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit 6d71136e.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| BL-taxo1nn | 1.3023 ± 0.0000 | 0/5 | 1.3023 | +0.5462 | [+0.4396, +0.6582] | worse |
| TabICL+Taxo1NN | 0.9017 ± 0.0004 | 0/5 | 0.9016 | +0.1455 | [+0.0903, +0.2038] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| BL-taxo1nn | 1.3037 ± 0.0000 | 0/5 | 1.3037 | +0.5472 | [+0.4405, +0.6574] | worse |
| TabICL+Taxo1NN | 0.9017 ± 0.0005 | 0/5 | 0.9016 | +0.1452 | [+0.0906, +0.2024] | worse |
