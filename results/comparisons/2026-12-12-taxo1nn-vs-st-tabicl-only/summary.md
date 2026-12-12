# Arm comparison on val

Reference ST-tabicl-only; seeds 42, 43, 44, 45, 46; commit 6d71136e.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to ST-tabicl-only | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| ST-tabicl-only | 0.7723 ± 0.0071 | — | 0.7569 | — | — | reference |
| BL-taxo1nn | 1.3023 ± 0.0000 | 0/5 | 1.3023 | +0.5454 | [+0.4401, +0.6583] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to ST-tabicl-only | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| ST-tabicl-only | 0.7723 ± 0.0063 | — | 0.7569 | — | — | reference |
| BL-taxo1nn | 1.3037 ± 0.0000 | 0/5 | 1.3037 | +0.5468 | [+0.4387, +0.6580] | worse |
