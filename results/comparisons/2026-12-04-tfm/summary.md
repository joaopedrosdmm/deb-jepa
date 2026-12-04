# Arm comparison on val

Reference E0; seeds 42, 43, 44, 45, 46; commit 1117d05c.
Overlap species left out in the second table: Alburnoides_eichwaldii_ZarrinGol, Heteronotia_binoei.

## all

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8176 ± 0.0048 | — | 0.8012 | — | — | reference |
| TFM-tabpfn | 0.7650 ± 0.0016 | 5/5 | 0.7640 | -0.0372 | [-0.0744, -0.0023] | better |
| TFM-tabicl | 0.7565 ± 0.0012 | 5/5 | 0.7561 | -0.0451 | [-0.0816, -0.0104] | better |
| TFM-mitra | 0.8000 ± 0.0063 | 5/5 | 0.7859 | -0.0152 | [-0.0510, +0.0195] | tie |

## without overlap

| Arm | Per-seed logQ (mean ± sd) | Seeds better | Seed-averaged logQ | Gap to E0 | 95 % CI | Verdict |
|---|---|---|---|---|---|---|
| E0 | 0.8180 ± 0.0055 | — | 0.8015 | — | — | reference |
| TFM-tabpfn | 0.7662 ± 0.0016 | 5/5 | 0.7653 | -0.0362 | [-0.0739, -0.0017] | better |
| TFM-tabicl | 0.7569 ± 0.0012 | 5/5 | 0.7564 | -0.0451 | [-0.0811, -0.0116] | better |
| TFM-mitra | 0.8009 ± 0.0064 | 5/5 | 0.7871 | -0.0144 | [-0.0506, +0.0202] | tie |
