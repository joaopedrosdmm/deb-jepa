# Arm comparison on val

Reference TFM-tabicl; seeds 42, 43, 44, 45, 46; commit c1901f15.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7565 ± 0.0012 | — | 0.7561 | — | — | reference |
| BL-realmlp | 0.8330 ± 0.0071 | 0/5 | 0.8238 | +0.0677 | [+0.0399, +0.0948] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to TFM-tabicl | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| TFM-tabicl | 0.7569 ± 0.0012 | — | 0.7564 | — | — | reference |
| BL-realmlp | 0.8341 ± 0.0074 | 0/5 | 0.8251 | +0.0686 | [+0.0418, +0.0951] | worse |
