# Batch 1: what the evidence shows

Status: analysis note, 5 December 2026. Everything here is on the **validation**
split. Gaps, intervals and verdicts are copied from the committed comparisons
([results log](evaluation-protocol.md#results-log)); everything else (per
parameter, per seed, per species, curves, encoder traces) is **exploratory** and
makes no new verdicts. Source tables: `results/figures/2026-12-04/bundle/`
(built by `python -m project_code.report`, see [figures.md](figures.md)).

## Summary

- Outside knowledge helps: TabICL (−0.045) and TabPFN v2 (−0.037) are "better"
  than E0, with gains on all 9 parameters. Mitra (fine-tuned) ties.
- Same-table T-JEPA does not: E1, E1-noreg and J1 tie with E0.
- Pretrained beats random but not "no encoder": the four pretrained-vs-random
  pairs differ by −0.014 to −0.019, always in the same direction.
- The error is concentrated: E_Hj alone is 27 % of logQ, and the hardest species
  are far from the training data, in rare classes, or abj fish.

## 1. The score

logQ is the mean |ln(pred/true)|, averaged per parameter first and then over the
9 parameters (E0's 0.8012 is exactly the mean of its 9 per-parameter values). So a
typical E0 prediction is off by e^0.80 ≈ 2.2×, a gap of −0.045 shrinks the typical
error factor by about 4.5 %, and the ±0.025 resolution is about 2.5 %. Each
parameter weighs 1/9 regardless of how many species have it.

## 2. Gaps to E0

| Arm | Gap vs E0 [95 % CI] | Verdict |
| --- | --- | --- |
| TabICL | −0.045 [−0.082, −0.010] | better |
| TabPFN v2 | −0.037 [−0.074, −0.002] | better |
| Mitra | −0.015 [−0.051, +0.020] | tie |
| E1-noreg / J1 / E1 | −0.001 / +0.000 / +0.003 | tie |
| E1-rand / J1-rand / E1-z | +0.017 / +0.019 / +0.022 | tie |
| E1-z-rand | +0.041 [+0.010, +0.070] | worse |

Intervals are wide because per-species error is very uneven (E0: median species
0.58, worst 1 % above 3.0), so only gaps of about 0.04 or more separate on 353
species. Removing the two same-binomial overlap species changes every gap by
about 0.001 or less.

## 3. Pretrained against random encoders

| Pair | Difference | Source |
| --- | --- | --- |
| E1 − E1-rand | −0.014 | arithmetic on seed-averaged logQ |
| E1-noreg − E1-rand | −0.018 | arithmetic on seed-averaged logQ |
| J1 − J1-rand | −0.018 [−0.038, +0.001], 5/5 seeds lower | protocol, tie |
| E1-z − E1-z-rand | −0.019 [−0.046, +0.007], 4/5 seeds lower | protocol, tie |

Reading: 64 random features hurt slightly (more inputs to overfit); a pretrained
encoder removes that harm, bringing the arm back to E0, not above it. z is a
function of the same 34 traits, so it cannot add information about the targets.

## 4. Seeds and seed averaging

The protocol averages the 5 seeds' log predictions before scoring (a 5-model
ensemble). Noisy arms gain most:

| Arm | Mean of single seeds | Seed-averaged | Gain |
| --- | --- | --- | --- |
| TabICL | 0.757 | 0.756 | 0.000 |
| E0 | 0.818 | 0.801 | 0.016 |
| J1 | 0.837 | 0.801 | 0.036 |
| E1-z | 0.870 | 0.823 | 0.046 |

Seed by seed, J1 is worse than E0 on 4 of 5 seeds (+0.019 on average); TabICL's
lead is −0.061 per seed.

## 5. Per parameter

| Parameter | E0 logQ | Error factor | Share of logQ | TabICL − E0 |
| --- | --- | --- | --- | --- |
| E_Hj | 1.92 | 6.8× | 27 % | −0.038 |
| E_Hb | 1.01 | 2.7× | 14 % | −0.096 |
| E_Hp | 0.93 | 2.5× | 13 % | −0.072 |
| p_M | 0.87 | 2.4× | 12 % | −0.039 |
| k_J | 0.83 | 2.3× | 11 % | −0.055 |
| p_Am | 0.70 | 2.0× | 10 % | −0.035 |
| s_M | 0.52 | 1.7× | 7 % | −0.051 |
| v | 0.36 | 1.4× | 5 % | −0.016 |
| kap | 0.09 | 1.1× | 1 % | −0.004 |

- Wide-range parameters dominate even when well predicted (E_Hb: R² 0.93 but
  6 log units of spread).
- v, kap and s_M are barely predictable from the traits (slope of prediction on
  truth about 0.37, R² 0.30–0.48): E0 predicts close to the mean.
- E_Hj has the fewest species (544 train, 117 validation) and the largest error.
- Without raw traits (E1-z), E_Hb and E_Hp worsen by about +0.09: mean-pooled z
  blurs exact values such as birth and puberty weight.

## 6. Training curves

| Arm | Best validation epoch (median) | Best | Final (674) |
| --- | --- | --- | --- |
| E0 | 565 | 0.813 | 0.817 |
| E1 | 344 | 0.805 | 0.830 |
| E1-rand | 229 | 0.830 | 0.843 |
| J1 | 201 | 0.813 | 0.844 |

98-input arms overfit with E0's 675-epoch recipe (J1: final training loss 0.15 vs
E0's 0.24, validation loss 0.48 vs 0.44). "Best" is chosen on validation and is
optimistic; a fair fix is early stopping on an inner training split, a recipe
change ("think first").

## 7. Encoder diagnostics

- **Pretraining (E1, E1-noreg):** loss 1.38 → 0.08, but the ridge probe from z to
  the 9 standardized targets barely moved (validation MSE 0.524 → 0.519; 1.0 =
  predicting the mean). Effective rank of z (exp of the entropy of its normalized
  singular values; 64 = all dimensions used) fell from 25 to 11 (E1) and 8
  (E1-noreg): partial collapse.
- **J1 vs J1-rand over training** (median of per-seed differences in validation
  logQ): −0.009 at epoch 100, −0.015 at 336 (end of the frozen phase), −0.019 at
  400, −0.013 at 674. The gap is set in the frozen phase; unfreezing neither
  widens nor closes it. At the start both z carry the same linear information
  (probe 0.516 vs 0.517). After unfreezing both encoders drift about 9–10 % and
  both arms get worse; J1 shows a jump at the switch (0.822 → 0.837 at epoch 337).

## 8. Per species (exploratory)

- Per-species errors correlate 0.86–0.98 across all 11 arms: every model finds the
  same species hard. Within the foundation-model family 0.95–0.97, within the MLP
  family 0.93–0.98, between them about 0.88.
- TabICL is better than E0 on 56 % of species (median −0.033); 5th–95th
  percentile −0.41 to +0.32; the top 10 % of species carry 35 % of the total
  difference. Big classes gain similarly (Aves −0.027, n = 138; Actinopterygii
  −0.051, n = 116).

Why the hard species are hard (E0, 353 species):

| Candidate cause | Evidence | Reading |
| --- | --- | --- |
| Inputs outside the training range | Mean distance to the 5 nearest training species (standardized log inputs) is the strongest correlate: Spearman ρ = +0.28 (p ≈ 7e-8), TabICL +0.29; hardest 10 %: 1.11 against 0.45 for the easiest half | main cause |
| Rare classes in `class_other` | Only 9 classes have a one-hot column; the 13 validation species in `class_other` average 1.45 against 0.70; 25 % of the hardest 10 % are from classes with < 30 training species, against 9 % elsewhere | imbalance plus coarse encoding |
| abj models | abj species 0.88 against std 0.66; worst cases are E_Hb and E_Hj of abj fish, off by 5–7 log units | intrinsically hard parameters |
| Possible data errors | `Alosa_pseudoharengus` `ab` = 0.0034 d; `Ihlea_punctata` `d_V` = 0.0007 (17.8 SD out) | ask Diogo ([open-questions.md](open-questions.md)) |
| Imputed inputs, AmP completeness | ρ = −0.09 and −0.10, not significant | no evidence |

The 4 December export adds many rare-class species (Gastropoda 8 → 93,
Cephalopoda 6 → 95, Insecta 0 → 44, Bivalvia 39 → 143, Branchiopoda 27 → 107,
Malacostraca 23 → 91; counts are all species in the export, training counts are
init_net's training split).
