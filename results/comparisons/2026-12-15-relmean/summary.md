# Arm comparison on val

Reference E0; seeds 42, 43, 44, 45, 46; commit ddaf0806.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8176 ± 0.0048 | — | 0.8012 | — | — | reference |
| BL-relmean | 0.9467 ± 0.0000 | 0/5 | 0.9467 | +0.1455 | [+0.0809, +0.2093] | worse |
| TabICL+RelMean | 0.7928 ± 0.0005 | 5/5 | 0.7927 | -0.0084 | [-0.0537, +0.0358] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8180 ± 0.0055 | — | 0.8015 | — | — | reference |
| BL-relmean | 0.9467 ± 0.0000 | 0/5 | 0.9467 | +0.1452 | [+0.0793, +0.2120] | worse |
| TabICL+RelMean | 0.7930 ± 0.0005 | 5/5 | 0.7929 | -0.0086 | [-0.0546, +0.0360] | tie |
