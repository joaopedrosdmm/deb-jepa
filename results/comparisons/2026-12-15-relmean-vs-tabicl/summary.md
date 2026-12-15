# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit ddaf0806.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| BL-relmean | 0.9467 ± 0.0000 | 0/5 | 0.9467 | +0.1906 | [+0.1324, +0.2504] | worse |
| TabICL+RelMean | 0.7928 ± 0.0005 | 0/5 | 0.7927 | +0.0366 | [+0.0056, +0.0681] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| BL-relmean | 0.9467 ± 0.0000 | 0/5 | 0.9467 | +0.1903 | [+0.1309, +0.2522] | worse |
| TabICL+RelMean | 0.7930 ± 0.0005 | 0/5 | 0.7929 | +0.0365 | [+0.0061, +0.0683] | worse |
