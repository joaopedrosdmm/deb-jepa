# Evaluation protocol for arms compared with E0

Status: written 3 December 2026, before J1-rand, J1 or the foundation-model
baselines were run. Implemented by
[`project_code/evaluate/compare_arms.py`](../project_code/evaluate/compare_arms.py).
Confirmed by João on 4 December 2026, before any batch-1 result, unchanged.
Diogo is consulted for direction and domain knowledge; his approval is not
required. Anything changed after a result is known is marked as such in the
results log below.

## Why a protocol now

E1 looked worse than E0 by its final-epoch logQ (0.8261 against 0.8176), yet the
investigation of 3 December showed that most of that gap is run-to-run noise:
averaged over the five seeds' predictions, E1 scores 0.8038 and E0 0.8012. With
353 validation species, a paired species bootstrap puts the 95 % interval of such
a gap at about ±0.025. Decisions about the next arms therefore need a fixed
statistic and a fixed rule, chosen before their results exist.

## Splits

| Split | Species | Use |
| --- | --- | --- |
| train | 1,647 | Fitting, and pretraining where an arm pretrains |
| val | 353 | Every comparison and decision in this document |
| test | 353 | Scored once, at the end, for the arms João names (see Test policy) |

The splits are the upstream ones in `data/processed/init_net`; no arm changes them.

## Endpoint

**Primary endpoint:** validation logQ of the model at the last epoch (675), with
no early stopping, as recorded by the trainer. logQ is the mean over the nine
DEB parameters of each parameter's mean |ln(predicted / true)| over the species
where that parameter is estimated (`param_mask`).

For each arm and its seeds 42–46 the scorer reports:

1. **Per seed:** the logQ of each seed, their mean and standard deviation, and on
   how many seeds the arm beats the reference trained with the same seed.
2. **Seed-averaged:** the five seeds' predictions averaged in log-parameter space,
   then scored. This removes most of the epoch-to-epoch and seed-to-seed noise of
   a single network.
3. **Gap and interval:** seed-averaged logQ of the arm minus that of the
   reference, with a 95 % percentile interval from 10,000 paired species
   bootstrap draws (random generator seed 0; both arms use the same resampled
   species in each draw).
4. **Per parameter:** the seed-averaged error of each of the nine parameters.

The scorer recomputes every run's logQ from its checkpoint and stops if it
differs from the recorded value by more than 1e-6.

## Decision rule

| Verdict | Condition |
| --- | --- |
| better | seed-averaged gap < 0 **and** the 95 % interval lies below 0 |
| tie | the interval contains 0 |
| worse | seed-averaged gap > 0 **and** the interval lies above 0 (reported, not acted on) |

The reference is E0 unless stated otherwise. An arm that ties is reported as
"no evidence of a difference", not as "equal".

## Pre-registered for the next arms

- **J1-rand** (joint LP-FT from the randomly initialized no-reg encoder) and
  **J1** (the same from the pretrained no-reg encoder), seeds 42–46, design in
  [joint-vs-frozen-training.md](joint-vs-frozen-training.md).
- **J1 gate:** J1 runs only if J1-rand's seed-averaged gap to E0 is at most
  **+0.025**. A larger gap means joint training itself hurts, and pretraining
  cannot be judged on top of it.
- **Pretraining effect:** J1 against J1-rand, with the same rule (J1-rand as
  reference). Pretraining helps only if J1 is "better" than J1-rand.
- **Foundation-model baselines:** TabPFN v2, TabICL and Mitra with their package
  defaults, each fitted per output on that output's observed training species.
- **E1-z and E1-z-rand** (decided at the 3 December 2026 meeting): the E0 recipe
  on z alone, with the 34 raw traits removed. z comes from E1-noreg's frozen
  encoder (E1-z) or from its initial weights (E1-z-rand), seeds 42–46. Two
  readings, both with the rule above: E1-z against E0 (does z carry the
  parameters by itself?) and E1-z against E1-z-rand (reference E1-z-rand: does
  pretraining add to z when the raw traits are not there to lean on?).
- **J1-z and J1-z-rand** (proposed by João, 5 December 2026, before any run):
  J1's LP-FT recipe with the head on z alone, as in E1-z, from the pretrained
  no-reg encoder (J1-z) or its initial weights (J1-z-rand), seeds 42–46, run
  together with no gate. In J1 the head can lean on the raw traits; here every
  prediction passes through the encoder, so the two arms differ only in the
  encoder's starting weights. Two readings, both with the rule above: J1-z
  against J1-z-rand (reference J1-z-rand: is pretraining a better
  initialization?) and J1-z against E0.
- **E0+TabICL** (proposed 5 December, written 6 December 2026, before the
  scorer could compute it): no new training. For each seed s, the arm's
  prediction is the equal-weight mean, in log-parameter space, of E0's seed-s
  and TabICL's seed-s predictions; weights are fixed at 1/2 and are not tuned.
  Two readings, both with the rule above: E0+TabICL against E0, and E0+TabICL
  against TabICL (reference `TFM-tabicl`: does adding E0 improve on the best
  single arm?). Caveats stated in advance: (1) the pair was not chosen blind,
  since E0's and TabICL's per-species errors were already looked at in the
  exploratory views of 4 December; (2) its seed-averaged prediction pools ten
  predictions against five for a single arm, so part of any gain is ensemble
  size, which the per-seed table (one E0 and one TabICL prediction per seed)
  separates.
- **Same-table baselines: LightGBM and RealMLP** (approved by João and written
  9 December 2026, before any run). Both are fitted per output on that output's
  observed training species, on the same export as the foundation models
  (`results/TFM/data/trainval.npz`), seeds 42–46, through
  `project_code.tfm.run_tfm` (`--model lightgbm` / `--model realmlp`). No
  validation species is used for any choice.
  - *LightGBM (`BL-lightgbm`)*, CPU: a 40-draw random search, seeded per
    seed, over objective (L2 or L1), `num_leaves` 4–63, learning rate
    0.01–0.2 (log), 100–1,500 trees, `min_child_samples` 5–60, row subsample
    0.5–1 (every iteration), column subsample 0.4–1, L2 penalty 10⁻³–10 (log);
    each draw is scored by mean absolute error in the standardized log scale
    over 5 shuffled folds of the training rows (per output this ranks draws
    exactly as logQ's term for that output does), and the best draw is refit
    on all training rows.
  - *RealMLP (`BL-realmlp`)*, GPU: pytabkit 1.8.0's `RealMLP_TD_Regressor`,
    its meta-tuned defaults (Holzmüller et al. 2024), as a 5-fold
    cross-validated ensemble (`n_cv=5`): each member trains on four folds of
    the training rows and keeps its best epoch on the fifth. No search of our
    own, which is the package's recommended use and keeps the cost to minutes.
  - Readings, with the rule above: each against E0 (a tuned tree model and a
    modern MLP on the same 34 traits), and each against TabICL (reference
    `TFM-tabicl`). Interpretation stated in advance: if RealMLP ties with or
    beats TabICL, TabICL's lead is not evidence of outside knowledge, only of a
    stronger recipe than E0's; if RealMLP stays behind TabICL while beating or
    tying E0, the outside-knowledge reading holds.
- **Cross-fitted stacking, TabICL → MLP (`ST-tabicl`)** (approved by João on
  9 December 2026; design written before any run, details in the run record):
  E0's MLP recipe on the 34 traits plus TabICL's out-of-fold predictions for
  the training species (5 folds, each fold's species left out of TabICL's
  context) and TabICL's ordinary predictions for validation species. Reading:
  against TabICL (reference `TFM-tabicl`), since TabICL is the bar to beat. It
  runs after the two baselines.
- **Stacking without the traits, TabICL → MLP (`ST-tabicl-only`)** (approved
  by João; written 10 December 2026, before any run): `ST-tabicl` with the 34
  raw traits removed from the MLP's inputs, so DEBNetHC sees only TabICL's 10
  predictions (the same out-of-fold features, `results/ST/tabicl-oof/seed-<n>`,
  and ordinary predictions for validation species). E0's configuration
  unchanged, nothing chosen on validation species, seeds 42–46, CPU, one
  thread, through `run_stack --inputs predictions` into
  `results/ST/tabicl-only/seed-<n>`. Readings, with the rule above: against
  TabICL (reference `TFM-tabicl`, the main reading), against `ST-tabicl`, and
  against E0. Interpretation stated in advance: if it ties with or beats
  TabICL, the direct path from the traits caused `ST-tabicl`'s loss and the
  MLP can at least keep TabICL's answer; if it is worse than TabICL, the loss
  comes from the MLP recipe or the noisier out-of-fold training features, not
  from the traits. Against `ST-tabicl`, "better" means removing the traits
  helps the stacked MLP, "tie" that they make no measurable difference.
- **Stacking without the traits, TabDPT → MLP (`ST-tabdpt-only`)** (approved
  by João; written 11 December 2026, before any run): `ST-tabicl-only` with
  TabDPT in place of TabICL. TabDPT (Layer 6, `tabdpt` 1.3.2, weights
  `tabdpt1_3.safetensors`) is pretrained on 123 real OpenML tables instead of
  synthetic ones. Package defaults (8-member ensemble, all training species as
  context), except `compile=False`, because torch.compile needs triton, which
  Windows lacks (speed only), and `verbose=False`; the seed is passed to
  `predict`. Amended 11 December 2026 after the first smoke run, before any
  validation prediction: also `use_flash=False`. The default forces the
  FlashAttention kernel under bfloat16, which Windows PyTorch lacks ("No
  available kernel"), so TabDPT runs in float32 with the standard attention
  kernels (same weights; differs from a Linux run by rounding). It runs in the `deb-dpt` env, a clone of `deb-tfm`, because
  `tabdpt` needs huggingface-hub < 2.0. Out-of-fold features through
  `oof --model tabdpt` (5 folds, GPU) into `results/ST/tabdpt-oof/seed-<n>`,
  then E0's MLP on the 10 predictions only through `run_stack --inputs
  predictions` into `results/ST/tabdpt-only/seed-<n>`; nothing chosen on
  validation species, seeds 42–46, CPU, one thread. TabDPT alone is not run
  as an arm (João chose the stacked arm only); its validation predictions stay
  in `oof.csv` unscored. Readings, with the rule above: against TabICL
  (reference `TFM-tabicl`, the main reading: does anything beat the best
  arm?), against `ST-tabicl-only` (the same design on the other foundation
  model), and against E0. Interpretation stated in advance: since
  `ST-tabicl-only` kept its foundation model's answer, this arm mostly
  measures TabDPT itself. Better than TabICL: pretraining on real tables
  brings something TabICL's synthetic pretraining lacks for DEB. Tie: no
  evidence either way. Worse: for DEB, real-table pretraining does not beat
  TabICL's synthetic pretraining.
- **TabPFN-3.5 (`TFM-tabpfn35`)** (approved by João; written 10 December 2026,
  before any run): the same recipe as the other foundation models. tabpfn
  10.3.0's `TabPFNRegressor.create_default_for_version(ModelVersion.V3_5)`,
  package defaults, checkpoint `tabpfn-v3.5-20260909.safetensors` (its sha256
  recorded in each run's report), fitted per output on that output's observed
  training species of `results/TFM/data/trainval.npz`, GPU, seeds 42–46,
  through `project_code.tfm.run_tfm --model tabpfn35`. Nothing is chosen on
  validation species. Readings, with the rule above: against E0, and against
  TabICL (reference `TFM-tabicl`, the best arm so far). Interpretation stated
  in advance: "better" than TabICL means a newer foundation model adds to
  TabICL's lead and becomes the reference for later arms; "tie" means the
  outside-knowledge gain is not specific to TabICL but a newer model does not
  extend it; "worse" means TabICL stays the bar.
- **TabICL + TabPFN-3.5 (`TabICL+TabPFN-3.5`)** (approved by João; written 12
  December 2026, before this average was computed): no new training. For each
  seed s, the equal-weight mean, in log-parameter space, of TabICL's and
  TabPFN-3.5's seed-s predictions (the committed `TFM-tabicl` and
  `TFM-tabpfn35` runs); weights fixed at 1/2, not tuned, as for E0+TabICL.
  Readings, with the rule above: against TabICL (reference `TFM-tabicl`, the
  main reading), against TabPFN-3.5 (reference `TFM-tabpfn35`: does the average
  beat its better-scoring member?) and against E0. Caveats stated in advance:
  (1) not blind: both members' scores and per-parameter errors are known (they
  tie, −0.0043), and the exploratory insights of 10 December found TabICL and
  TabPFN v2 near-duplicates (per-species r = 0.97; their average 0.0015 below
  TabICL, oracle), so the expected result is a tie; (2) pooling two models
  doubles the predictions per seed, but seed averaging changes a foundation
  model's logQ by ≤ 0.001, so ensemble size alone should add little.
  Interpretation stated in advance: "better" than TabICL means the two models'
  errors differ enough to cancel, which motivates a learned combination (an MLP
  on both models' 20 out-of-fold predictions); "tie" means no measurable
  complementarity, and that stack is not run; "worse" would mean averaging
  harms, against expectation, and is reported as found.
- **Taxonomic 1-NN (`BL-taxo1nn`) and TabICL + taxonomic 1-NN
  (`TabICL+Taxo1NN`)** (approved by João; written 12 December 2026, before any
  taxonomic 1-NN prediction on validation species): Diogo's
  `TaxonomicKNNRegressor` (`project_code/algorithms/taxonomic_1nn.py`, 1
  neighbour, scaling relationships on). It predicts a species' parameters from
  its taxonomically nearest training species: a distance of shared genus,
  family, order, class and phylum, plus `ultimate_weight_factor` × |difference
  of log ultimate weight|, plus a large penalty on differing values of
  parameters that are fixed (not estimated) for the query, plus
  `deb_model_factor` × the number of the two species that have metamorphosis.
  The neighbour's parameters are rescaled to the query's body size (p_Am by
  z, maturity levels by z³). It uses no traits other than ultimate weight and
  model type, so it is an almost independent information source: taxonomy.
  Data: `data/processed/taxo1nn/{train,val}.csv`, the same 1,647 / 353
  species as D0; the test file is never read. Hyperparameters: the grid
  `ultimate_weight_factor` ∈ {0.001, 0.01, 0.1, 0.688, 1, 10, 100} ×
  `deb_model_factor` ∈ {0, 0.4}, chosen by the lowest mean logQ of Diogo's
  evaluator (`evaluate_config`, 10-fold CV, `random_state=42`) on the
  training species only. Diogo's values (0.688, 0.4) are in the grid, and
  their CV score is reported; they are not taken as given, because his own
  calibration pooled training and validation species. Before prediction, the
  values of estimated parameters are removed from the validation inputs (the
  model reads only fixed ones). Predictions are mapped to E0's ten outputs
  and written like a foundation-model run through
  `project_code.tfm.run_taxo1nn`, CPU, seeds 42–46. The model is
  deterministic, so the five seeds are identical (seed sd = 0) and this arm
  gains nothing from seed averaging, unlike E0 (−0.016). `TabICL+Taxo1NN`:
  no new training; for each seed, the equal-weight mean in log-parameter
  space of TabICL's and the 1-NN's predictions, weights 1/2 not tuned.
  Readings, with the rule above: `BL-taxo1nn` against E0 (the main reading:
  does taxonomy alone match 34 traits?), against TabICL and against
  `ST-tabicl-only`; `TabICL+Taxo1NN` against TabICL (does the tree add what
  TabICL lacks?) and against E0. Exploratory, not decisive: results by the
  closest rank each validation species shares with a training species
  (genus 174, family 120, order 41, farther 18), and the correlation of the
  two models' residuals. Caveats stated in advance: (1) not blind: a
  leave-one-out check within training species on 12 December found the mean
  of the other congeners' parameters about as accurate as E0 (0.88 against
  E0's 0.80 on validation; different sets), so the 1-NN alone is expected
  near E0 and below TabICL; (2) the average is the cheaper of two possible
  combinations; a stack is not pre-registered here. Interpretation stated in
  advance: the average "better" than TabICL means the tree carries
  information TabICL's inputs lack, and the 1-NN's predictions become an
  input for the correction-only head and tree columns become a priority;
  "tie" means no measurable gain from the tree in this form (a learned
  combination might still help, but is not promised); "worse" means
  averaging with a weaker model harms, which is reported as found.

- **Relative mean (`BL-relmean`), TabICL with tree columns
  (`TFM-tabicl-taxo`) and the correction-only head (`ST-tabicl-corr`)**
  (approved by João on 15 December 2026; written before any of their
  validation predictions). All three use training labels only for fitting and
  selection; validation labels enter only the scorer; the test file is never
  read. Seeds 42–46, the decision rule above.
  - `BL-relmean` (`project_code.tfm.run_relmean`, CPU). Per output, over the
    training species where it is observed, the mean of the relatives at each
    rank is shrunk towards its parent rank's:
    `m_rank = (sum + k·m_parent) / (n + k)`, from the global training mean
    through phylum, class, order and family to genus (a rank is identified by
    its full path, so equal genus names in different families differ). A
    species whose genus has no observed training relative falls back to the
    lowest rank it shares. Labels are E0's standardized log outputs from the
    export (D0's targets, never AmP values); taxonomy and ultimate weight come
    from `data/processed/taxo1nn/{train,val}.csv`. Grid: `k` ∈ {0, 0.5, 1, 2,
    5, 10, 20, 50} × `size` ∈ {off, on} (on: a per-output linear trend on
    standardized log ultimate weight, fitted on training, is removed before
    shrinking and added back). Selection: the scorer's logQ of 10-fold
    out-of-fold predictions on the 1,647 training species (folds from
    `oof.fold_ids`, seed 42; random folds, because D0's validation split is
    random); ties go to the first grid point (size off first, smaller `k`
    first). Deterministic: the five seeds are identical (seed sd 0).
    Readings: against E0 (main: does the pooled tree match 34 traits?) and
    against TabICL; exploratory: by the closest rank shared with training
    (genus 174, family 120, order 41, farther 18). `TabICL+RelMean` (equal
    log-space average, as for the other averages) is exploratory only, against
    TabICL. Not blind: the leave-one-out check of 12 December (note 12, F7)
    found congener means at 0.88 (E0 0.80, different sets), so the arm is
    expected near E0 and far better than `BL-taxo1nn` (1.30). "Worse than E0
    by much more than that" would point at the shrinkage design, not at the
    tree.
  - `TFM-tabicl-taxo` (`project_code.tfm.augment_taxo`, then the unchanged
    `project_code.tfm.run_tfm --model tabicl`, GPU). The export gains 11
    columns: `BL-relmean`'s 10 predictions and the closest shared rank (0
    genus … 5 none). The setting (`k`, `size`) is the one `BL-relmean`'s
    training-only CV chose, read from its reports (all seeds must agree); no
    other choice is made. Training rows get leave-one-out columns (their own
    label and their own presence left out), validation rows use all training
    species. Limits stated in advance: a training species sees one relative
    fewer than a validation species would; with `size` on, the weight trend is
    fitted on all training rows, including the row itself (one of 1,647).
    Readings: against `TFM-tabicl` (main: "better" means the tree carries
    information TabICL's 34 inputs lack; "tie" means they already carry it)
    and against E0. Runs only if the GPU has at least 4 GB free; otherwise it
    waits, and nothing about it changes.
    **Amendment, 15 December 2026, before any `TFM-tabicl-taxo` validation
    prediction (approved by João after review):** training rows get
    *out-of-fold* tree columns instead of leave-one-out ones: the 10 folds of
    `BL-relmean`'s search (`oof.fold_ids`, seed 42); each training row's 10
    means and level use only the other nine folds, with the `size` trend
    refitted per fold. Reason as first stated: on training rows only, a
    leave-one-out genus mean correlated −0.7 to −0.9 with the row's own label
    for 8 of the 10 outputs (within-genus). **Corrected 16 December 2026,
    still before any validation prediction:** that correlation is mechanical
    (within a genus, feature − genus mean = −(label − genus mean)/(n − 1)) and
    survives out-of-fold columns almost unchanged (−0.90 → −0.83, −0.78 →
    −0.74; genera have 2–3 training species, so 10 folds ≈ leave-one-out).
    Row by row, a leave-one-out column is built as at validation ("mean of the
    other known relatives"), so it is not shown to be a leak. Out-of-fold
    columns are kept because they are committed and tested and give nearly the
    same columns; the within-genus pattern is a stated limit. The limits are: a
    training species sees about 10 % fewer relatives than a validation species,
    and no trend uses its own row. Nothing else changes.
  - `ST-tabicl-corr` (`project_code.train.run_correction`, CPU, one thread).
    Output = TabICL's prediction + δ, where δ is an MLP (10 → 64 → 64 → 10,
    ReLU) of TabICL's 10 predictions with its last layer initialised at zero.
    Features: the existing cross-fitted TabICL predictions
    (`results/ST/tabicl-oof/seed-{seed}`, same seed). Loss: masked MSE on the
    observed standardized training outputs + λ·mean(δ²); full-batch Adam, lr
    1e-3. λ ∈ {0, 1e-3, 1e-2, 1e-1, 1} and the epoch count (early stopping on
    the inner masked MSE, patience 50, at most 2,000 epochs) are chosen on an
    inner 80/20 split of the training species (`oof.fold_ids` with 5 folds,
    the run's seed, fold 0 held out); ties go to the smaller λ. The head is
    then refitted on all training species for the chosen number of epochs.
    Readings: against `TFM-tabicl` (main; expected "tie": the instrument keeps
    TabICL's answer) and against `ST-tabicl-only`. "Worse" would point at the
    recipe or at the out-of-fold training features (TabICL fitted on 80 % of
    the species) differing from the full-fit validation features; "better"
    would mean TabICL's 10 outputs carry correctable joint structure.
    **Code change, 16 December 2026, after scoring:** epoch 0 (the untrained
    head, i.e. TabICL's prediction unchanged) is now a selection candidate, and
    ties keep the earlier epoch. The committed runs (seeds 42–46) used the
    original rule (epochs from 1). Under the new rule, seeds 42, 44, 45 and 46
    would choose epoch 0 and seed 43 would keep its one epoch (inner MSE
    0.30170 vs 0.30174 at TabICL). The runs are not redone: the verdict (tie
    with TabICL) cannot change, since the head moved validation predictions by
    0.0045–0.0074 on average. The change applies to any later use of the head.

## Devices

All E0, E1 and J1 arms train on the training PC's CPU, one thread per run; the
scorer refuses to compare checkpoint arms trained on different devices. The
foundation models are a different recipe family (no training of our own; a
fixed pretrained network conditioned on the training rows) and run on the GPU.
Their device is recorded in each report.

## Same-binomial overlap

Nine training entries share a binomial (genus and species) with held-out
entries: two in validation (`Alburnoides_eichwaldii_ZarrinGol`,
`Heteronotia_binoei`) and three in test (`Gallus_gallus_IR`,
`Heteronotia_binoei_EA6`, `Trichiurus_lepturus`), listed in
[`configs/same-binomial-overlap.json`](../configs/same-binomial-overlap.json).
Every comparison is reported for all species and without these. On validation,
leaving them out moved logQ by at most 0.001.

## Test policy

- No run scores test; reports carry `test_scored: false`.
- The scorer scores test only with `--final-test`, writing to a new folder
  directly under `results/final-test/`, and refuses if that folder already holds
  anything. Test is therefore scored once, for the arms João names, at the end.
  The library functions (`run_predictions`, `compare`) refuse test too unless
  called with `final_test=True`, so a script cannot score it by accident.
- Foundation-model runs predict test only when made from a `--final-test`
  export (`results/TFM/data/trainvaltest.npz`) into `results/TFM-final/<model>/seed-<n>`.
  The test scoring reads them with `--arms-config configs/arms-final-test.json`;
  every other arm points at the same runs as in `configs/arms.json`.
- When scoring a foundation-model run, the scorer checks that the data files the
  export was made from (hashes in the run's report) are the ones on disk.
- Test results are reported with and without the three overlap species.

## Limits

- The bootstrap resamples species, not seeds: it treats the five-seed average as
  fixed. The per-seed table shows the seed spread next to it.
- Averaging predictions favours arms whose seeds disagree more (their errors
  cancel more). The per-seed mean is therefore always reported too.
- Validation has been looked at many times during E0 and E1; a small "better"
  result on it is weaker evidence than the same result on test.

## Results log

| Date | Comparison | Output |
| --- | --- | --- |
| 3 Dec 2026 | E1, E1-noreg, E1-rand against E0, seeds 42–46 (re-scored existing checkpoints) | `results/comparisons/2026-12-03-e1/` |
| 4 Dec 2026 | TabPFN v2 −0.0372 [−0.0744, −0.0023] better; TabICL −0.0451 [−0.0816, −0.0104] better; Mitra −0.0152 [−0.0510, +0.0195] tie; against E0, seeds 42–46 | `results/comparisons/2026-12-04-tfm/` |
| 4 Dec 2026 | J1 gate: J1-rand +0.0186 [−0.0137, +0.0470] tie against E0; +0.0186 ≤ +0.025, so the gate passed and J1 ran | `results/comparisons/2026-12-04-j1rand-gate/` |
| 4 Dec 2026 | E1-z +0.0221 [−0.0130, +0.0552] tie; E1-z-rand +0.0406 [+0.0097, +0.0702] worse; against E0 | `results/comparisons/2026-12-04-e1z/` |
| 4 Dec 2026 | E1-z against E1-z-rand: −0.0186 [−0.0455, +0.0074] tie | `results/comparisons/2026-12-04-e1z-vs-rand/` |
| 4 Dec 2026 | Pretraining effect: J1 against J1-rand −0.0184 [−0.0383, +0.0007] tie (5/5 seeds better, interval reaches zero), so "pretraining helps" is not shown | `results/comparisons/2026-12-04-j1-vs-rand/` |
| 4 Dec 2026 | J1 against E0: +0.0002 [−0.0359, +0.0318] tie | `results/comparisons/2026-12-04-j1/` |
| 5 Dec 2026 | Pretraining as initialization: J1-z against J1-z-rand −0.0220 [−0.0440, −0.0003] better (4/5 seeds; without overlap −0.0215 [−0.0434, −0.0000], better). The gap is below the ±0.025 resolution and the interval ends just below zero, so this is weak evidence (see the caveat on repeated use of validation above) | `results/comparisons/2026-12-05-j1z-vs-rand/` |
| 5 Dec 2026 | J1-z +0.0018 [−0.0327, +0.0339] tie; J1-z-rand +0.0239 [−0.0060, +0.0523] tie; against E0 (no seed of either arm beats E0's seed) | `results/comparisons/2026-12-05-j1z/` |
| 6 Dec 2026 | E0+TabICL against E0: −0.0380 [−0.0572, −0.0201] better (5/5 seeds). Its interval is narrower than TabICL's own because half of each prediction is E0's, which the paired bootstrap cancels | `results/comparisons/2026-12-06-e0-tabicl/` |
| 6 Dec 2026 | E0+TabICL against TabICL: +0.0071 [−0.0100, +0.0249] tie (0/5 seeds better; worse on 8 of 9 parameters, better only on E_Hj). Adding E0 does not improve on TabICL alone | `results/comparisons/2026-12-06-e0-tabicl-vs-tabicl/` |
| 9 Dec 2026 | RealMLP (BL-realmlp) against E0: +0.0226 [−0.0121, +0.0558] tie (0/5 seeds); against TabICL: +0.0677 [+0.0399, +0.0948] worse. Pre-registered reading: TabICL's lead is not explained by a stronger MLP recipe | `results/comparisons/2026-12-09-realmlp/`, `…-realmlp-vs-tabicl/` |
| 9 Dec 2026 | LightGBM (BL-lightgbm) against E0: +0.0256 [−0.0164, +0.0657] tie (0/5 seeds); against TabICL: +0.0706 [+0.0408, +0.1010] worse | `results/comparisons/2026-12-09-lightgbm/`, `…-lightgbm-vs-tabicl/` |
| 10 Dec 2026 | Stacking (ST-tabicl) against TabICL: +0.0289 [+0.0051, +0.0524] worse (0/5 seeds; without overlap +0.0292 [+0.0054, +0.0523]); worse on 8 of 9 parameters, equal on kap. Against E0: −0.0161 [−0.0493, +0.0149] tie (5/5 seeds better). Pre-registered reading: stacking hurts; feeding TabICL's predictions to E0's MLP loses part of TabICL's lead, so TabICL carries the gain on its own | `results/comparisons/2026-12-10-st-tabicl-vs-tabicl/`, `…-st-tabicl/` |
| 10 Dec 2026 | Stacking without the traits (ST-tabicl-only) against TabICL: +0.0008 [−0.0205, +0.0221] tie (0/5 seeds; per seed 0.7723 ± 0.0071 against 0.7565, so seed averaging brings it level; without overlap +0.0005 [−0.0210, +0.0214]); within 0.022 of TabICL on every parameter. Against ST-tabicl: −0.0281 [−0.0531, −0.0037] better (5/5 seeds; lower on all 9 parameters). Against E0: −0.0443 [−0.0822, −0.0082] better (5/5 seeds). Pre-registered reading: the direct path from the traits caused ST-tabicl's loss; without it the MLP keeps TabICL's answer but does not add to it | `results/comparisons/2026-12-10-st-tabicl-only-vs-tabicl/`, `…-vs-st-tabicl/`, `…-st-tabicl-only/` |
| 11 Dec 2026 | TabPFN-3.5 (TFM-tabpfn35) against TabICL: −0.0043 [−0.0204, +0.0117] tie (5/5 seeds lower; per seed 0.7521 ± 0.0021 against 0.7565 ± 0.0012; without overlap −0.0045 [−0.0202, +0.0114]); within 0.022 of TabICL on every parameter (largest gain p_Am −0.021). Against E0: −0.0493 [−0.0822, −0.0171] better (5/5 seeds). Pre-registered reading: the outside-knowledge gain is not specific to TabICL, but the newer model does not extend it; TabICL stays the reference | `results/comparisons/2026-12-11-tabpfn35-vs-tabicl/`, `…-tabpfn35/` |
| 11 Dec 2026 | Stacking without the traits on TabDPT (ST-tabdpt-only) against TabICL: +0.0124 [−0.0134, +0.0414] tie (0/5 seeds; per seed 0.7806 ± 0.0093 against 0.7565 ± 0.0012; without overlap +0.0123 [−0.0141, +0.0407]). Against ST-tabicl-only: +0.0116 [−0.0073, +0.0312] tie (1/5 seeds). Against E0: −0.0326 [−0.0665, −0.0003] better (5/5 seeds; without overlap −0.0328 [−0.0674, −0.0012]). Per parameter against TabICL: better on κ, v and E_Hj, worse on the other six (largest E_Hp +0.033, k_J +0.027). Pre-registered reading: no evidence either way on real-table against synthetic pretraining; TabICL stays the reference | `results/comparisons/2026-12-11-st-tabdpt-only-vs-tabicl/`, `…-vs-st-tabicl-only/`, `…-st-tabdpt-only/` |
| 12 Dec 2026 | Average of TabICL and TabPFN-3.5 (TabICL+TabPFN-3.5) against TabICL: −0.0065 [−0.0147, +0.0016] tie (5/5 seeds lower; per seed 0.7498 ± 0.0010 against 0.7565 ± 0.0012; without overlap −0.0067 [−0.0147, +0.0014]); lower on all 9 parameters, by at most 0.014 (p_Am). Against TabPFN-3.5: −0.0023 [−0.0104, +0.0059] tie (5/5 seeds). Against E0: −0.0516 [−0.0856, −0.0193] better (5/5 seeds). The interval against TabICL lies inside ±0.025. Pre-registered reading: no measurable complementarity between the two models; the 20-input stack on both models' predictions is not run | `results/comparisons/2026-12-12-tabicl-tabpfn35-vs-tabicl/`, `…-vs-tabpfn35/`, `…-tabicl-tabpfn35/` |
| 12 Dec 2026 | Taxonomic 1-NN (BL-taxo1nn; CV chose ultimate_weight_factor 1, deb_model_factor 0; deterministic, seed sd 0) against E0: +0.5012 [+0.3931, +0.6140] worse (1.3023 against 0.8012; 0/5 seeds; without overlap +0.5022 [+0.3936, +0.6163]); worse than E0 on all 9 parameters and at every closest shared rank (genus 1.106 against 0.747, 174 species). Against TabICL: +0.5462 [+0.4396, +0.6582] worse; against ST-tabicl-only: +0.5454 [+0.4401, +0.6583] worse. TabICL+Taxo1NN against TabICL: +0.1455 [+0.0903, +0.2038] worse (0.9016; 0/5 seeds; without overlap +0.1452 [+0.0906, +0.2024]); against E0: +0.1004 [+0.0367, +0.1663] worse. Exploratory: signed-residual correlation TabICL–1-NN 0.41 (TabICL–E0 0.89); the 1-NN beats TabICL on 26 % of species. Pre-registered reading: averaging with a much weaker model harms; the expectation that the 1-NN alone would sit near E0 was wrong (a single neighbour is far noisier than the congener mean checked on 12 December). No gain from the tree in this form | `results/comparisons/2026-12-12-taxo1nn/`, `…-taxo1nn-vs-tabicl/`, `…-taxo1nn-vs-st-tabicl-only/` |
| 15 Dec 2026 | Relative mean (BL-relmean; training-only 10-fold CV chose k = 2, size on; deterministic, seed sd 0) against E0: +0.1455 [+0.0809, +0.2093] worse (0.9467 against 0.8012; 0/5 seeds; without overlap +0.1452 [+0.0793, +0.2120]). Against TabICL: +0.1906 [+0.1324, +0.2504] worse. TabICL+RelMean (exploratory) against E0: −0.0084 [−0.0537, +0.0358] tie (0.7927; 5/5 seeds); against TabICL: +0.0366 [+0.0056, +0.0681] worse (0/5 seeds; without overlap +0.0365 [+0.0061, +0.0683]). Reading: pooling relatives removes most of the 1-NN's noise (1.30 → 0.95), but the tree alone stays well below the 34 traits; the pre-registered "near E0" expectation was wrong (the 12 Dec congener check used another metric and only species with congeners). Closest relative on validation, by full lineage: genus 173, family 121, order 41, class 14, phylum 3, none 1 (the pre-registration's 174 / 120 came from genus names; *Psittacula krameri* differs through Diogo's Psittacidae / Psittaculidae spelling) | `results/comparisons/2026-12-15-relmean/`, `…-relmean-vs-tabicl/` |
| 15 Dec 2026 | Correction head on TabICL (ST-tabicl-corr) against TabICL: −0.0002 [−0.0009, +0.0006] tie (0.7559 against 0.7561; 3/5 seeds; without overlap −0.0001 [−0.0009, +0.0006]); against ST-tabicl-only: −0.0010 [−0.0226, +0.0203] tie. Reading: the instrument keeps TabICL's answer, as intended, but it chose to make no correction: in every seed the inner held-out error rose from the first step at every λ (best epoch 1, mean |δ| 0.004–0.007), so λ could not matter. The tie says TabICL's predictions alone carry nothing learnable to correct; it is not a test of a trained head. Review note (P2): epoch 0 is never a selection candidate; to fix before the head is reused for new inputs | `results/comparisons/2026-12-15-tabicl-corr/`, `…-tabicl-corr-vs-st-tabicl-only/` |
| 16 Dec 2026 | Tree columns for TabICL (TFM-tabicl-taxo; out-of-fold training columns, export sha `b5b51975…` rebuilt from a clean tree at `4b0ffda5`) against TabICL: 0.7631 vs 0.7561, gap +0.0070 [−0.0166, +0.0305], better on 0/5 seeds: **tie**. Against E0: −0.0381 [−0.0789, +0.0010], tie. Reading: TabICL's 34 inputs already carry what the tree's relative means hold. The 15 Dec P1 (leave-one-out leak) was withdrawn before any prediction: the within-genus anti-correlation is mechanical and survives out of fold (amendment reason corrected, `4b0ffda5`) | `results/comparisons/2026-12-16-tabicl-taxo`, `-vs-e0` |

Gaps are seed-averaged logQ differences (all validation species) with the 95 %
species-bootstrap interval; the tables without the overlap species are in each
folder's `summary.md`.
