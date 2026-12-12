# Arm comparison on val

Reference TFM-tabpfn35; seeds 42, 43, 44, 45, 46; commit 9fbc7162.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabpfn35 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabpfn35 | 0.7521 ± 0.0021 | — | 0.7518 | — | — | reference |
| TabICL+TabPFN-3.5 | 0.7498 ± 0.0010 | 5/5 | 0.7495 | -0.0023 | [-0.0104, +0.0059] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabpfn35 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabpfn35 | 0.7522 ± 0.0021 | — | 0.7519 | — | — | reference |
| TabICL+TabPFN-3.5 | 0.7500 ± 0.0009 | 5/5 | 0.7498 | -0.0022 | [-0.0103, +0.0058] | tie |
