# 01 — The information principle and the D0 results

Purpose: thesis-ready notes (not final prose) for **ch. 6 Results**: the organising principle, every D0 arm scored on validation, the evaluation method, and the exploratory insights.
Sources: working session 2–11 Dec 2026 (six extraction notes), verified against [evaluation-protocol.md](../evaluation-protocol.md) (pre-registrations, results log), `results/comparisons/*/summary.md` and `per_parameter.csv`, and [insights-2026-12-10.md](../insights-2026-12-10.md). Where the notes and the repo disagree, the repo is used and a note says so. "(estimate)" marks Claude's estimates.

All numbers are **validation** numbers (353 species, D0 = `data/processed/init_net`). Test was never scored.

---

## 1. The information principle

### Why

Eighteen arms were scored on D0. Read one by one they look like a list of ties and a few wins. One principle explains almost all of them and predicts which future ideas can help; it is the spine of ch. 6.

### Statement (from first principles)

A model's prediction for a species is a function of three things only:

1. **Its inputs** for that species (here: the 34 traits).
2. **Its training rows** (the 1,647 labelled training species, or any extra rows).
3. **Its pretraining or prior** (weights or a learned procedure brought from other data, plus the designer's inductive biases).

Anything else the model does — re-encoding the inputs, stacking models, unfreezing an encoder, changing a self-supervised objective — is **routing**: it changes how information that already reached the model is used. Routing cannot raise the ceiling on how well the targets can be predicted.

Formal core: the data-processing inequality. If z = f(x) is computed from the inputs x alone, then I(y; z) ≤ I(y; x) — a function of x cannot carry more information about y than x does. If the MLP already sees x, adding z adds no information, only a different parametrisation.

Two careful qualifications (so the principle is not overstated):

- **Routing can still change finite-sample performance.** With 1,647 rows a learner does not reach the information ceiling; a better parametrisation can make existing information easier to extract (lower variance, better inductive bias). The principle says routing gains are bounded and usually small; it does not say they are zero. Example: seed averaging (a pure variance reduction) lowers E0's logQ by 0.016 without new information (§3.3).
- **Pretraining counts as information only if it was trained on something the model would otherwise not see.** T-JEPA pretrained on the same 1,647 species and the same 34 traits brings no new information; TabICL pretrained on millions of synthetic tables does (a learned prior / learning procedure).

### How each result fits

| Group | Arms | New information route? | Expected under the principle | Observed (verdict vs E0) |
| --- | --- | --- | --- | --- |
| Same-table SSL, frozen | E1, E1-noreg | none (z = f(same 34 traits), pretrained on same rows) | at best a tie | tie, tie |
| Same-table SSL, z only | E1-z | none, and z is a lossy compression | tie or worse | tie (+0.022; worse on E_Hb, E_Hp) |
| Same-table SSL, joint (LP-FT) | J1, J1-z | none | tie | tie, tie |
| Random-encoder controls | E1-rand, E1-z-rand, J1-rand, J1-z-rand | none; adds unstructured inputs | tie or worse | tie, **worse**, tie, tie |
| Pretrained vs random encoder | J1-z vs J1-z-rand etc. | none vs E0, but structure vs noise | pretrained ≥ random, both ≈ E0 | J1-z vs J1-z-rand **better** (−0.022, weak); others tie |
| Same-table strong learners | BL-lightgbm, BL-realmlp | none (better recipe only) | ≈ E0, < TabICL | tie vs E0; **worse** vs TabICL |
| Foundation models (in-context) | TFM-tabicl, TFM-tabpfn, TFM-tabpfn35 | prior from millions of synthetic tables | better than E0 | **better**, **better**, **better** |
| Foundation model, fine-tuned on our rows | TFM-mitra | prior, partly overwritten by 50 fine-tune steps (reading) | between E0 and TabICL | tie (−0.015) |
| Combining E0 and TabICL | E0+TabICL, ST-tabicl, ST-tabicl-only | none beyond TabICL's | ≤ TabICL | tie / **worse** / tie vs TabICL |

Reading: every arm whose only change was routing tied E0 (or did worse); every arm that brought outside information beat E0; every combination of E0 and TabICL at best reproduced TabICL. The ideas left therefore split into *routing* ideas (stacking variants, unfreezing, JEPA retrofits) and *new-information* ideas (D1, outside AmP species, a DEB simulator, other foundation models, phylogeny as input). Remaining gains should be sought in the second group.

Caveat: "no new information" does not mean "useless". J1-z vs J1-z-rand shows pretraining gives the encoder a better start than random weights; it just does not get past "no encoder at all" (E0).

---

## 2. Master table of D0 arms

Seed-averaged logQ = the five seeds' predictions averaged in log space, then scored. Gap = arm − reference (negative = better), 95 % paired species-bootstrap interval. "Seeds better" = seeds on which the arm beats the reference's same seed (vs E0 unless the TabICL column applies). Gap vs TabICL: **scored** comparisons in bold with CI; otherwise the arithmetic difference of seed-averaged logQ (marked *arith.*, no interval, not a verdict).

| Arm | What it is | Per-seed logQ (mean ± sd) | Seed-avg logQ | Gap vs E0 [95 % CI] → verdict | Gap vs TabICL | Seeds better (vs E0) | Comparison folder | Date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | Diogo's DEBNetHC MLP (34 → 128 → 128 → 10 heads, input skip), 675 epochs, batch 1, CPU | 0.8176 ± 0.0048 | 0.8012 | reference | **+0.0451 [+0.0104, +0.0816]** (mirror of TabICL vs E0) | — | [2026-12-03-e1](../../results/comparisons/2026-12-03-e1/summary.md) | run 2 Dec, scored 3 Dec |
| E1 | Frozen T-JEPA z (64, with [REG]) + 34 traits → E0 MLP (98 inputs) | 0.8261 ± 0.0068 | 0.8038 | +0.0026 [−0.0261, +0.0269] tie | +0.048 *arith.* | 1/5 | 2026-12-03-e1 | run 2 Dec, scored 3 Dec |
| E1-noreg | E1 without [REG] (screen winner) | 0.8242 ± 0.0116 | 0.8002 | −0.0009 [−0.0246, +0.0181] tie | +0.044 *arith.* | 2/5 | 2026-12-03-e1 | run 2–3 Dec, scored 3 Dec |
| E1-rand | E1 with untrained encoder | 0.8415 ± 0.0057 | 0.8178 | +0.0166 [−0.0120, +0.0409] tie | +0.062 *arith.* | 0/5 | 2026-12-03-e1 | run 2 Dec, scored 3 Dec |
| E1-z | z only (no-reg encoder, frozen) → E0 MLP (64 inputs) | 0.8695 ± 0.0204 | 0.8232 | +0.0221 [−0.0130, +0.0552] tie | +0.067 *arith.* | 0/5 | [2026-12-04-e1z](../../results/comparisons/2026-12-04-e1z/summary.md) | 4 Dec |
| E1-z-rand | E1-z with untrained encoder | 0.8833 ± 0.0107 | 0.8418 | +0.0406 [+0.0097, +0.0702] **worse** | +0.086 *arith.* | 0/5 | 2026-12-04-e1z | 4 Dec |
| J1 | LP-FT: no-reg encoder frozen epochs 0–336, unfrozen at 337 (lr 1.1e-5); raw + z | 0.8369 ± 0.0170 | 0.8013 | +0.0002 [−0.0359, +0.0318] tie | +0.045 *arith.* | 1/5 | [2026-12-04-j1](../../results/comparisons/2026-12-04-j1/summary.md) | 4 Dec |
| J1-rand | J1 from the encoder's random initial weights (gate arm) | 0.8531 ± 0.0058 | 0.8198 | +0.0186 [−0.0137, +0.0470] tie; gate (≤ +0.025) passed | +0.064 *arith.* | 0/5 | [2026-12-04-j1rand-gate](../../results/comparisons/2026-12-04-j1rand-gate/summary.md) | 4 Dec |
| J1-z | J1's LP-FT with the head on z only | 0.8584 ± 0.0080 | 0.8030 | +0.0018 [−0.0327, +0.0339] tie | +0.047 *arith.* | 0/5 | [2026-12-05-j1z](../../results/comparisons/2026-12-05-j1z/summary.md) | 5 Dec |
| J1-z-rand | J1-z from random initial weights | 0.8658 ± 0.0113 | 0.8250 | +0.0239 [−0.0060, +0.0523] tie | +0.069 *arith.* | 0/5 | 2026-12-05-j1z | 5 Dec |
| TFM-tabpfn | TabPFN v2, in-context, package defaults, per output, GPU | 0.7650 ± 0.0016 | 0.7640 | −0.0372 [−0.0744, −0.0023] **better** | +0.008 *arith.* | 5/5 | [2026-12-04-tfm](../../results/comparisons/2026-12-04-tfm/summary.md) | 4 Dec |
| TFM-tabicl | TabICL v2 (tabicl 2.2.0), in-context, package defaults | 0.7565 ± 0.0012 | 0.7561 | −0.0451 [−0.0816, −0.0104] **better** | reference | 5/5 | 2026-12-04-tfm | 4 Dec |
| TFM-mitra | Mitra (AutoGluon 1.4.0), 50 fine-tune steps by default | 0.8000 ± 0.0063 | 0.7859 | −0.0152 [−0.0510, +0.0195] tie | +0.030 *arith.* | 5/5 | 2026-12-04-tfm | 4 Dec |
| TFM-tabpfn35 | TabPFN-3.5 (`ModelVersion.V3_5`), package defaults | 0.7521 ± 0.0021 | 0.7518 | −0.0493 [−0.0822, −0.0171] **better** | **−0.0043 [−0.0204, +0.0117] tie**, 5/5 | 5/5 | [2026-12-11-tabpfn35](../../results/comparisons/2026-12-11-tabpfn35/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-11-tabpfn35-vs-tabicl/summary.md) | 11 Dec |
| BL-lightgbm | LightGBM per output, 40-draw random search, 5-fold CV inside train | 0.8381 ± 0.0040 | 0.8267 | +0.0256 [−0.0164, +0.0657] tie | **+0.0706 [+0.0408, +0.1010] worse**, 0/5 | 0/5 | [2026-12-09-lightgbm](../../results/comparisons/2026-12-09-lightgbm/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-09-lightgbm-vs-tabicl/summary.md) | 9 Dec |
| BL-realmlp | RealMLP-TD (pytabkit 1.8.0), `n_cv=5` | 0.8330 ± 0.0071 | 0.8238 | +0.0226 [−0.0121, +0.0558] tie | **+0.0677 [+0.0399, +0.0948] worse**, 0/5 | 0/5 | [2026-12-09-realmlp](../../results/comparisons/2026-12-09-realmlp/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-09-realmlp-vs-tabicl/summary.md) | 9 Dec |
| E0+TabICL | Equal-weight log-space average of E0 and TabICL, per seed | 0.7681 ± 0.0035 | 0.7632 | −0.0380 [−0.0572, −0.0201] **better** | **+0.0071 [−0.0100, +0.0249] tie**, 0/5 | 5/5 | [2026-12-06-e0-tabicl](../../results/comparisons/2026-12-06-e0-tabicl/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-06-e0-tabicl-vs-tabicl/summary.md) | 6 Dec |
| ST-tabicl | E0 MLP on 34 traits + 10 out-of-fold TabICL predictions (44 inputs) | 0.8041 ± 0.0082 | 0.7850 | −0.0161 [−0.0493, +0.0149] tie | **+0.0289 [+0.0051, +0.0524] worse**, 0/5 | 5/5 | [2026-12-10-st-tabicl](../../results/comparisons/2026-12-10-st-tabicl/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-10-st-tabicl-vs-tabicl/summary.md) | 10 Dec |
| ST-tabicl-only | E0 MLP on the 10 out-of-fold TabICL predictions only | 0.7723 ± 0.0071 | 0.7569 | −0.0443 [−0.0822, −0.0082] **better** | **+0.0008 [−0.0205, +0.0221] tie**, 0/5 | 5/5 | [2026-12-10-st-tabicl-only](../../results/comparisons/2026-12-10-st-tabicl-only/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-10-st-tabicl-only-vs-tabicl/summary.md) | 10 Dec |
| ST-tabdpt-only | E0 MLP on the 10 out-of-fold TabDPT predictions only | 0.7806 ± 0.0093 | 0.7685 | −0.0326 [−0.0665, −0.0003] better | **+0.0124 [−0.0134, +0.0414] tie** (0/5 seeds) | 5/5 | [2026-12-11-st-tabdpt-only](../../results/comparisons/2026-12-11-st-tabdpt-only/summary.md), `…-vs-tabicl`, `…-vs-st-tabicl-only` | 11 Dec |
| TabICL+TabPFN-3.5 | Equal-weight log-space average of TabICL and TabPFN-3.5, per seed | 0.7498 ± 0.0010 | 0.7495 | −0.0516 [−0.0856, −0.0193] **better** | **−0.0065 [−0.0147, +0.0016] tie**, 5/5 lower | 5/5 | [2026-12-12-tabicl-tabpfn35](../../results/comparisons/2026-12-12-tabicl-tabpfn35/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-12-tabicl-tabpfn35-vs-tabicl/summary.md), [-vs-tabpfn35](../../results/comparisons/2026-12-12-tabicl-tabpfn35-vs-tabpfn35/summary.md) | 12 Dec |

Other pre-registered pairwise readings (not vs E0):

| Comparison | Gap [95 % CI] | Verdict | Seeds better | Folder |
| --- | --- | --- | --- | --- |
| E1-z vs E1-z-rand | −0.0186 [−0.0455, +0.0074] | tie | 4/5 | [2026-12-04-e1z-vs-rand](../../results/comparisons/2026-12-04-e1z-vs-rand/summary.md) |
| J1 vs J1-rand | −0.0184 [−0.0383, +0.0007] | tie | 5/5 | [2026-12-04-j1-vs-rand](../../results/comparisons/2026-12-04-j1-vs-rand/summary.md) |
| J1-z vs J1-z-rand | −0.0220 [−0.0440, −0.0003] | **better** (weak; without overlap −0.0215 [−0.0434, −0.0000]) | 4/5 | [2026-12-05-j1z-vs-rand](../../results/comparisons/2026-12-05-j1z-vs-rand/summary.md) |
| ST-tabicl-only vs ST-tabicl | −0.0281 [−0.0531, −0.0037] | **better** | 5/5 | [2026-12-10-st-tabicl-only-vs-st-tabicl](../../results/comparisons/2026-12-10-st-tabicl-only-vs-st-tabicl/summary.md) |

| BL-taxo1nn | Diogo's taxonomic 1-NN (nearest training species by shared taxonomy + weight, rescaled to body size); weights by 10-fold CV on training (chose 1, 0); deterministic | 1.3023 ± 0.0000 | 1.3023 | +0.5012 [+0.3931, +0.6140] **worse** | **+0.5462 [+0.4396, +0.6582] worse**, 0/5 | 0/5 | [2026-12-12-taxo1nn](../../results/comparisons/2026-12-12-taxo1nn/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-12-taxo1nn-vs-tabicl/summary.md) | 12 Dec |
| TabICL+Taxo1NN | Equal-weight log-space average of TabICL and the taxonomic 1-NN, per seed | 0.9017 ± 0.0004 | 0.9016 | +0.1004 [+0.0367, +0.1663] **worse** | **+0.1455 [+0.0903, +0.2038] worse**, 0/5 | 0/5 | [2026-12-12-taxo1nn](../../results/comparisons/2026-12-12-taxo1nn/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-12-taxo1nn-vs-tabicl/summary.md) | 12 Dec |
| BL-relmean | Relative mean: shrunken mean of training relatives (genus pooled towards family and up, k = 2) with a body-size trend; k and size chosen by 10-fold CV on training; deterministic | 0.9467 ± 0.0000 | 0.9467 | +0.1455 [+0.0809, +0.2093] **worse** | **+0.1906 [+0.1324, +0.2504] worse**, 0/5 | 0/5 | [2026-12-15-relmean](../../results/comparisons/2026-12-15-relmean/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-15-relmean-vs-tabicl/summary.md) | 15 Dec |
| TabICL+RelMean | Equal-weight log-space average of TabICL and the relative mean, per seed (exploratory) | 0.7928 ± 0.0005 | 0.7927 | −0.0084 [−0.0537, +0.0358] tie | **+0.0366 [+0.0056, +0.0681] worse**, 0/5 | 5/5 | [2026-12-15-relmean](../../results/comparisons/2026-12-15-relmean/summary.md), [-vs-tabicl](../../results/comparisons/2026-12-15-relmean-vs-tabicl/summary.md) | 15 Dec |
| ST-tabicl-corr | TabICL's out-of-fold prediction + a zero-initialised MLP correction (10-64-64-10); λ and epochs on an inner 80/20 split; chose one epoch | 0.7565 ± 0.0013 | 0.7559 | −0.0452 [−0.0820, −0.0103] **better** | **−0.0002 [−0.0009, +0.0006] tie**, 3/5 | 5/5 | [2026-12-15-tabicl-corr](../../results/comparisons/2026-12-15-tabicl-corr/summary.md), [-vs-e0](../../results/comparisons/2026-12-16-tabicl-corr-vs-e0/summary.md) | 15–16 Dec |
| TFM-tabicl-taxo | TabICL with 11 tree columns (10 relative means + closest-relative rank); training rows out of fold | 0.7640 ± 0.0013 | 0.7631 | −0.0381 [−0.0789, +0.0010] tie | **+0.0070 [−0.0166, +0.0305] tie**, 0/5 | 5/5 | [2026-12-16-tabicl-taxo](../../results/comparisons/2026-12-16-tabicl-taxo/summary.md), [-vs-e0](../../results/comparisons/2026-12-16-tabicl-taxo-vs-e0/summary.md) | 16 Dec |

Scoreboard: 8 of 26 scored arms beat E0 (TabICL, TabPFN v2, TabPFN-3.5, E0+TabICL, ST-tabicl-only, ST-tabdpt-only, TabICL+TabPFN-3.5, ST-tabicl-corr); none beats TabICL. The taxonomic 1-NN and its average with TabICL (12 Dec) and the relative mean (15 Dec) are worse than E0; the tree as TabICL columns ties TabICL (16 Dec); see [12 §3](12-session-synthesis.md#3-analysis-findings-c5) (F10) and [13](13-tree-arms-and-figures.md). `ST-tabicl-corr` against E0 was scored on 16 Dec for the figures only; its pre-registered comparisons are against TabICL and `ST-tabicl-only`. The TabICL+TabPFN-3.5 average has the lowest logQ (0.7495) and the narrowest interval against TabICL ([−0.0147, +0.0016], inside ±0.025). Without the two same-binomial validation species every verdict above is unchanged (each folder's second table).

Not arms: the 2 Dec pretraining-only anti-collapse screen (7 variants × seeds 42–44, scored inside the training split by a 5-fold ridge probe; `results/E1-screen/`, commit `a77694a5`) only selected the no-reg variant for E1-noreg.

Commits (results / comparisons): E0 `6cf6d5b2`; E1, E1-rand `b45b9e2b`; E1-noreg `a319bba1`; protocol re-score `c6b55a06`; batch 1 `eeed097d`, `497373c8`, `bf5da351`, `d9cd696e`, `2922a9de`; J1 `1b1cb7fc`, `7ba6e68a`; batch 2 `5da86f3e`, `d03592c2`; E0+TabICL `4784dd4f`; baselines `9e8501c0`; ST-tabicl `8c4f5a40`; ST-tabicl-only `83baa32c`, `a81a8833`; TabPFN-3.5 `3d2bd8e5`, `25cdebd7`; BL-relmean `ddaf0806`, `cfa14248`; ST-tabicl-corr `ec83213a`, `9625f7b3`, `4c21eba6`; TFM-tabicl-taxo `76228e09`, `fa55f869`.

---

## 3. Evaluation method from first principles

Full rules: [evaluation-protocol.md](../evaluation-protocol.md); scorer [`compare_arms.py`](../../project_code/evaluate/compare_arms.py).

### 3.1 logQ — definition and scale

**Why.** DEB parameters span orders of magnitude (E_Hb ranges over ~6 log units), so an absolute error is meaningless across species; a ratio error treats "half" and "double" symmetrically.

**How.** The network has 10 outputs, converted by E0's code into 9 DEB parameters (p_Am, kap, v, p_M, E_Hb, E_Hj, E_Hp, k_J, s_M). For each parameter, take the mean of |ln(predicted / true)| over the validation species where that parameter is estimated (`param_mask`); logQ is the unweighted mean of the 9 parameter means.

**Scale.** logQ = d means a typical multiplicative error of e^d:

| logQ | Typical error factor |
| --- | --- |
| 0.09 (kap, E0) | 1.1× |
| 0.69 | 2× (ln 2) |
| 0.756 (TabICL) | 2.1× |
| 0.80 (E0) | 2.2× |
| 1.92 (E_Hj, E0) | 6.8× |

A gap of −0.045 shrinks the typical error factor by about 4.6 % (e^0.045 ≈ 1.046). Consequence of the equal weighting: E_Hj, estimated for only 117 `abj` validation species, weighs as much as p_Am (353 species) and carries 26.6 % of E0's logQ (insights doc, table §5–6).

### 3.2 Endpoint: final epoch

**Why.** Picking each run's best validation epoch would select on validation and make every MLP arm look better than it would on test. Diogo's recipe also has no early stopping.

**How.** Primary endpoint = validation logQ at epoch 675 as recorded by the trainer; the scorer recomputes it from the checkpoint and stops if it differs by > 1e-6. Best-epoch numbers are logged as diagnostics only.

**Consequence.** Arms that overfit late (more inputs, unfrozen encoders) pay for it. Diagnostic cost of the final epoch on smoothed curves (review of 10 Dec, notes-5): E0 ≈ 0, E1 0.0085, J1 0.0186, ST-tabicl 0.0187. (The insights doc's unsmoothed values — E0 0.010, J1 0.033 — overstate it; see §4 corrections.)

### 3.3 Seed averaging vs per-seed reading

**How.** For each arm, the five seeds' predictions are averaged in log-parameter space (a geometric-mean ensemble), then scored. The per-seed mean ± sd and the count of seeds beating the reference are always reported next to it.

**Why averaging lowers MLP scores.** A single network's error = a systematic part (shared by all seeds) + a random part (initialisation, shuffle order, dropout). Averaging cancels the random part. Because |·| is convex, per prediction |mean of seed errors| ≤ mean of |seed errors| (Jensen), so the seed-averaged logQ can never exceed the per-seed mean; equality only if all seeds agree.

**Why foundation models barely move.** TabICL and TabPFN do one forward pass with the training rows as context; the seed only changes the package's internal preprocessing ensemble, so seeds agree (sd ≈ 0.001–0.002) and there is little to cancel. Mitra fine-tunes (seed changes split and initialisation) and gains more.

Observed gain (per-seed mean − seed-averaged; arithmetic from the summaries):

| Arm | Gain | Arm | Gain |
| --- | --- | --- | --- |
| E0 | 0.016 | TFM-tabicl | 0.0004 |
| E1 / E1-noreg / E1-rand | 0.022 / 0.024 / 0.024 | TFM-tabpfn / TFM-tabpfn35 | 0.001 / 0.0003 |
| E1-z / E1-z-rand | 0.046 / 0.042 | TFM-mitra | 0.014 |
| J1 / J1-rand | 0.036 / 0.033 | BL-lightgbm / BL-realmlp | 0.011 / 0.009 |
| J1-z / J1-z-rand | 0.055 / 0.041 | ST-tabicl / ST-tabicl-only | 0.019 / 0.015 |

So averaging lowers the MLP arms by 0.016–0.055 but the in-context foundation models by ≤ 0.001. Single model vs single model, TabICL leads E0 by 0.061 (0.8176 − 0.7565), not 0.045. The encoder arms reach E0 only through the ensemble (e.g. J1-rand loses on all 5 seeds, +0.036 per seed, yet passes the gate averaged). Rule adopted: always show the per-seed table beside the verdict. Limit (protocol): averaging favours arms whose seeds disagree more.

### 3.4 Paired species bootstrap

**Why.** Seeds are not the main source of uncertainty; the 353 species are. Per-species error is very uneven (E0 median species 0.58, worst 1 % above 3.0), so a handful of species move the mean.

**How.** Resample the 353 validation species with replacement, 10,000 draws, generator seed 0; in each draw compute the gap (arm − reference) on the *same* resampled species; the 95 % interval is the 2.5–97.5 percentiles. Pairing matters because every arm errs on the same species (§4.1, r ≈ 0.91): the variance of a paired difference is var(a) + var(b) − 2 cov(a, b), so the shared difficulty cancels.

Limit: the bootstrap treats the five-seed average as fixed (seed variance not included), so intervals are somewhat too narrow for high-variance arms.

### 3.5 Resolution ≈ ±0.025 with 353 species

Back-of-envelope (illustrative estimate): the gap is a mean over ~353 species of per-species differences with sd ≈ 0.2–0.25 (TabICL − E0: 5th–95th percentile −0.41 to +0.32), so its standard error ≈ 0.23/√353 ≈ 0.012 and the 95 % half-width ≈ 0.024. Observed half-widths: 0.019–0.041 against E0 (median 0.033) and ~0.016–0.024 between close arms (shared errors). Hence:

- Gaps under ~0.03 against E0 are **unresolved**, not shown equal. Most planned single-trick arms were expected (estimate) to move logQ by 0.01–0.02 and so would read "tie" regardless.
- Comparisons whose whole interval lies inside ±0.025 (evidence of practical equality): E1-noreg vs E0, E0+TabICL vs TabICL (named in the insights doc), and — newer than that doc — ST-tabicl-only vs TabICL [−0.0205, +0.0221] and TabPFN-3.5 vs TabICL [−0.0204, +0.0117].
- Tighter intervals need more evaluation species (k-fold CV over train + val grouped by binomial, or D1), not more seeds.

### 3.6 Verdict rule (pre-registered)

| Verdict | Condition |
| --- | --- |
| better | seed-averaged gap < 0 and the 95 % interval lies below 0 |
| tie | interval contains 0 → "no evidence of a difference", not "equal" |
| worse | gap > 0 and interval above 0 (reported, not acted on) |

Every arm's design and its interpretation of each outcome were written into the protocol before its run ([pre-registrations](../evaluation-protocol.md#pre-registered-for-the-next-arms); each committed before the arm's results commit); the protocol was confirmed by João on 4 Dec before any batch-1 result (`1117d05c`). Gate: J1 ran only because J1-rand's gap (+0.0186) was ≤ +0.025. No multiplicity correction; all comparisons are listed, and validation has been reused many times, so a thin "better" (TabPFN v2 upper bound −0.0023, J1-z vs J1-z-rand −0.0003) is weak evidence until test.

### 3.7 Same-binomial overlap check

**Why.** Nine training entries share a binomial (genus + species) with held-out entries — 2 in validation (`Alburnoides_eichwaldii_ZarrinGol`, `Heteronotia_binoei`), 3 in test (`Gallus_gallus_IR`, `Heteronotia_binoei_EA6`, `Trichiurus_lepturus`) — a possible leak affecting every arm, E0 included.

**How.** Read-only check (3 Dec) of DEB-output distance within pairs (median |ln ratio|): `Heteronotia_binoei_*` pairs 0.07–0.18 (near-duplicates), Gallus WL–IR 0.32, others 0.45–1.34; references: same genus 0.43, random pair 1.47. IDs in [`configs/same-binomial-overlap.json`](../../configs/same-binomial-overlap.json); every comparison is reported with and without the 2 validation species.

**What.** Leaving them out moves each arm by ≤ ~0.001 and changes no verdict. Test will be reported with and without the 3 test species. Side finding: different species of the same genus are almost as similar as strain pairs, so validation mainly measures filling in species from already-seen genera — fine for AmP's growth pattern, insufficient for claims about new clades.

### 3.8 Devices and reproducibility

E0/E1/J1/ST MLPs train on the training PC's CPU, one thread per run (bit-identical reruns); the scorer refuses to compare checkpoint arms from different devices. Foundation models and baselines run in the separate `deb-tfm` env (GPU, except LightGBM on CPU); TabDPT in `deb-dpt`. Test is locked in both the CLI and the library (`final_test=True` required).

---

## 4. Key exploratory insights

**Status: exploratory, not verdicts.** From [insights-2026-12-10.md](../insights-2026-12-10.md) (17 arms, scripts in `results/insights/2026-12-10/`) and the session notes. A review on 10 Dec found four over-claims in that doc; the dashboard uses corrected wording but **the doc itself is still uncorrected** (checked 11 Dec). Corrections are listed in §4.7.

### 4.1 Shared difficulty

Per-species error (mean over a species' eligible parameters of the seed-averaged |log error|) correlates across all 17 arms at mean r = 0.91 (min 0.82, E0–LightGBM); one principal component carries 91 % of the between-species variance (rechecked without the averaged arm: r 0.905, PC1 0.911). E0–E1 correlate at 0.945, E1–E1-noreg at 0.98. Reading: **the species decides the error, not the method**; arms differ at the margin of a shared difficulty. Limit could be missing information about hard species, or noisy AmP targets (added by the review).

### 4.2 Distance to the training species

Distance = mean Euclidean distance to the 5 nearest training species over the 8 continuous inputs (log-transformed, standardised on train), cut into quartiles.

| Distance quartile | Species | E0 logQ | TabICL − E0 [descriptive CI] |
| --- | --- | --- | --- |
| nearest | 89 | 0.472 | −0.046 [−0.081, +0.021] |
| 2nd | 88 | 0.714 | −0.034 [−0.084, +0.014] |
| 3rd | 88 | 0.757 | −0.071 [−0.122, −0.025] |
| farthest | 88 | 1.020 | −0.081 [−0.183, +0.004] |

E0's error doubles from nearest to farthest; a quarter of the species carry half of E0's summed error. Models interpolate: better architectures lower the curve a little, the far end stays high until data reach that region — the argument for D1. Rank correlation distance–error (5 Dec hard-species analysis): Spearman ρ ≈ +0.28, p ≈ 10⁻⁷. Correction: the doc's "TabICL's gain grows with distance (r = −0.25)" does not hold on ranks (Spearman −0.06), it is driven by a few far species.

### 4.3 The `abj` share

`abj` species (117, a third of validation) have E0 error 0.853 vs `std` 0.663; TabICL's gain is −0.092 on `abj` vs −0.032 on `std`, and `abj` give 61 % of TabICL's lead. Correction: `abj` already carry 54.5 % of E0's logQ (E_Hj and s_M exist only for them), so 61 % is only slightly above what their weight predicts.

### 4.4 E_Hj weighs 27 %

E_Hj is estimated only for the 117 `abj` species but, because logQ weights parameters equally, carries 26.6 % of E0's logQ. Every arm scores ~1.87–2.02 on it (skill 0.27–0.31): it caps what any arm can gain. Question for Diogo (open): is this weighting intended, or should the thesis also report a species-weighted variant?

### 4.5 TabICL's lead is a net of gains and losses

TabICL beats E0 on 194 of 353 species and loses on 159; it gains 0.124 and gives back 0.079 (net 0.045). One far-off monogenean (*Branchotenthes octohamatus*) supplies 18 % of the lead. Removing the 1/3/5/10 species with the largest gain leaves −0.037/−0.028/−0.022/−0.011: five species (1.4 %) bring the lead inside ±0.025. This does not overturn the verdict (the bootstrap already resamples species, and any arm loses its lead when its best species are removed), but the gain is a shift of the error distribution concentrated in unusual species, not a uniform improvement. By parameter, 55 % of the gain comes from E_Hb (24 %), E_Hp (18 %) and k_J (14 %). TabICL is lower than E0 on all 9 parameters (verified in [per_parameter.csv](../../results/comparisons/2026-12-04-tfm/per_parameter.csv)).

### 4.6 Per-parameter predictability

Skill = 1 − error / error of predicting the validation median (an optimistic constant).

| Parameter | E0 error | Share of E0 logQ | Skill E0 / TabICL | Slope pred~truth E0 / TabICL |
| --- | --- | --- | --- | --- |
| E_Hb | 1.008 | 14.0 % | 0.80 / 0.82 | 0.95 / 0.95 |
| E_Hp | 0.927 | 12.9 % | 0.69 / 0.72 | 0.88 / 0.91 |
| v | 0.355 | 4.9 % | 0.15 / 0.19 | 0.37 / 0.37 |
| kap (κ) | 0.091 | 1.3 % | 0.33 / 0.36 | 0.39 / 0.41 |
| s_M | 0.520 | 7.2 % | 0.17 / 0.25 | 0.36 / 0.40 |
| E_Hj | 1.921 | 26.6 % | 0.29 / 0.31 | 0.69 / 0.64 |

Two kinds of difficulty: (a) **wide range** — E_Hb is well explained (R² ≈ 0.93) yet has large absolute log errors; (b) **little signal in the traits** — v, κ and s_M are barely predictable (skill 0.14–0.36 across arms) and predictions are pulled to the mean (slope ~0.37–0.41), the best fallback when inputs say little; they score well only because they vary little. Reading: the 34 traits mostly carry body size and timing; parameters not set by size need other inputs (open question for Diogo: which traits could carry v, κ, s_M?). The review asked to drop the doc's phrase "the traits carry size, not these" as too strong.

### 4.7 Corrections to the insights doc (from the 10 Dec review; added to the doc on 12 Dec)

| Claim in the doc | Correction |
| --- | --- |
| TabICL's gain grows with distance (r = −0.25) | Rank correlation about zero (Spearman 0.03 recomputed on 12 Dec; −0.06 in the review, with the gain's sign flipped); Pearson driven by a few far species |
| `abj` give 61 % of the lead | `abj` already carry 54.5 % of E0's logQ; 61 % is only slightly above expectation |
| Every MLP arm overfits before epoch 675 (E0 cost 0.010) | Mostly epoch-to-epoch noise. Smoothed over 25 epochs (12 Dec): E0 ends 0.004 above its best, E1 0.010, J1 0.022, ST-tabicl 0.020 (the review's smoothing gave ≈0, 0.0085, 0.0186, 0.0187) |
| LightGBM's bias explains much of its deficit | Removing the bias leaves its error almost unchanged |
| TabICL + TabPFN v2 average: no gain (0.7546 vs 0.7561) | 0.0015 better (oracle; not a verdict) |

Resolved on 12 Dec: the doc's r = 0.45 between distance and E0 error is Pearson (0.447) and the 5 Dec analysis's 0.28 is Spearman (0.282), on the same data.

### 4.8 Other exploratory findings worth a sentence in ch. 6

- **Why E1 looked worse at first** (3 Dec investigation): z is 86 % of the MLP's input variance and is recoverable from the raw traits by ridge (R² 0.96–0.97); its 64 columns concentrate on ~3 directions (participation ratio 2.3 vs 5.8 for a random encoder). The final-epoch gap (+0.0085, worse on 4/5 seeds) shrinks to +0.0026 when seeds are averaged: mostly noise.
- **What z loses** (E1-z): worse than E0 on E_Hb (+0.087) and E_Hp (+0.086), slightly better on v; z blurs the exact birth/puberty values those parameters depend on.
- **Pretrained vs random encoder**: all pairs point the same way (E1-z −0.019, J1 −0.018, J1-z −0.022) but only J1-z clears the interval. Honest claim: pretraining beats a random encoder by ~0.02, not "no encoder".
- **J1-z after unfreezing** improves 0.01–0.05 per seed (encoder drift 0 → 0.058, z effective rank 13.6 → 26, probe 0.500 → 0.481); J1 barely moves because the raw traits already hold what z gains.

---

## 5. Notes on number conflicts (notes vs repo)

- notes-2 (10:51, pre-scorer script) gave E1-noreg CI −0.027 to +0.018, E1-rand −0.011 to +0.040 and E1-noreg gap −0.0010; the committed scorer gives [−0.0246, +0.0181], [−0.0120, +0.0409], −0.0009. Repo values used.
- notes-6 left the `--model tabdpt` docs-fix commit hash blank; it is `39b5e150`.
- Insights doc: corrections section added on 12 Dec (see §4.7).
