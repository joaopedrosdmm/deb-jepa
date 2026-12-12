# Arm comparison on val

Reference E0; seeds 42, 43, 44, 45, 46; commit 6d71136e.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8176 ± 0.0048 | — | 0.8012 | — | — | reference |
| BL-taxo1nn | 1.3023 ± 0.0000 | 0/5 | 1.3023 | +0.5012 | [+0.3931, +0.6140] | worse |
| TabICL+Taxo1NN | 0.9017 ± 0.0004 | 0/5 | 0.9016 | +0.1004 | [+0.0367, +0.1663] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8180 ± 0.0055 | — | 0.8015 | — | — | reference |
| BL-taxo1nn | 1.3037 ± 0.0000 | 0/5 | 1.3037 | +0.5022 | [+0.3936, +0.6163] | worse |
| TabICL+Taxo1NN | 0.9017 ± 0.0005 | 0/5 | 0.9016 | +0.1001 | [+0.0373, +0.1646] | worse |
