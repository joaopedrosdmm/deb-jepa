# Arm comparison on val

Reference E0; seeds 42, 43, 44, 45, 46; commit d9cd696e.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8176 ± 0.0048 | — | 0.8012 | — | — | reference |
| E1-z | 0.8695 ± 0.0204 | 0/5 | 0.8232 | +0.0221 | [-0.0130, +0.0552] | tie |
| E1-z-rand | 0.8833 ± 0.0107 | 0/5 | 0.8418 | +0.0406 | [+0.0097, +0.0702] | worse |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8180 ± 0.0055 | — | 0.8015 | — | — | reference |
| E1-z | 0.8697 ± 0.0205 | 0/5 | 0.8242 | +0.0227 | [-0.0129, +0.0554] | tie |
| E1-z-rand | 0.8834 ± 0.0090 | 0/5 | 0.8417 | +0.0402 | [+0.0095, +0.0697] | worse |
