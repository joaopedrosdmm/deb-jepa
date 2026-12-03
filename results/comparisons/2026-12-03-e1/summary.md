# Arm comparison on val

Reference E0; seeds 42, 43, 44, 45, 46; commit 6306e28f.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8176 ± 0.0048 | — | 0.8012 | — | — | reference |
| E1 | 0.8261 ± 0.0068 | 1/5 | 0.8038 | +0.0026 | [-0.0261, +0.0269] | tie |
| E1-noreg | 0.8242 ± 0.0116 | 2/5 | 0.8002 | -0.0009 | [-0.0246, +0.0181] | tie |
| E1-rand | 0.8415 ± 0.0057 | 0/5 | 0.8178 | +0.0166 | [-0.0120, +0.0409] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8180 ± 0.0055 | — | 0.8015 | — | — | reference |
| E1 | 0.8260 ± 0.0069 | 1/5 | 0.8036 | +0.0021 | [-0.0266, +0.0258] | tie |
| E1-noreg | 0.8252 ± 0.0118 | 1/5 | 0.8011 | -0.0004 | [-0.0238, +0.0185] | tie |
| E1-rand | 0.8423 ± 0.0057 | 0/5 | 0.8184 | +0.0169 | [-0.0120, +0.0419] | tie |
