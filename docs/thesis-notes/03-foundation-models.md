# Thesis notes 03 — Tabular foundation models

**Purpose.** Collect, in thesis-ready form, what the project learned about tabular
foundation models (TFMs) during the 2–11 December 2026 working session: what they
are, which ones were run, how, what they scored on D0, and why they win here.

**Thesis chapters.** Chapter 3 (Tabular machine learning: background on in-context
learning and prior-fitted networks) and Chapter 5 (Models: the foundation-model arms
and how they were run).

**Sources.** Session notes from 2–11 December 2026 (six chronological extractions);
[evaluation-protocol.md](../evaluation-protocol.md) (pre-registrations and results
log); [training-readiness.md](../training-readiness.md#foundation-model-baselines--3-december-2026-built-run-4-december-2026-see-batch-1-runs)
(environments, commands, checkpoints); [run_tfm.py](../../project_code/tfm/run_tfm.py);
`results/comparisons/*/summary.md`; the installed packages in the `deb-tfm` and
`deb-dpt` Conda environments; [next-steps.md](../next-steps.md) and
[batch1-analysis.md](../batch1-analysis.md).

**Labels used for each fact.**

| Label | Meaning |
| --- | --- |
| [pkg] | Checked on 11 Dec 2026 in the installed package source or by loading the cached checkpoint |
| [repo] | Checked in committed run reports or `results/comparisons/*/summary.md` |
| [paper] | From the model's paper as read during the session (not re-read for these notes) |
| [unverified] | Read only through a subagent summary or from memory; check before citing |
| (estimate) | Claude's estimate, not a measurement |

---

## 1. What a tabular foundation model is

**Why.** A model trained from scratch on one small table (E0: 1,647 species) has to
learn everything from those rows: which functions are plausible, how smooth they
are, how much to trust each feature. With so few rows most of a good prediction
must come from prior assumptions, and a plain MLP starts with almost none. A
tabular foundation model brings those assumptions with it, learned beforehand
from a very large number of other tables.

**How.** Three ideas, from first principles:

1. **In-context learning (ICL).** The model is not trained on our table. It
   receives the training rows *with their targets* as input (the "context") plus
   the rows to predict (the "queries"), and outputs predictions for the queries in
   one forward pass. No weight changes. Training rows play the role of the
   examples in a language-model prompt; each validation species is the question.
   Attention runs across rows: a query attends to the context rows most useful
   for predicting it, so in effect the model behaves like a learned
   nearest-neighbour regression that has learned *how* to find neighbours and
   combine their values.
2. **Prior-fitted networks (PFNs).** The pretraining task is "given a table,
   predict held-out targets". The tables are drawn from a *prior*: a random
   generator (random structural causal models, random MLPs, random tree
   functions). Trained over millions of such tables, the network approximates the
   Bayesian posterior predictive under that prior. Its knowledge is therefore
   only what the generator can produce: generic behaviour of tables (smoothness,
   sparsity, interactions, heavy tails), not biology or DEB theory.
3. **Fine-tuning is optional.** Most TFMs are used frozen. Some (Mitra by default)
   take a few gradient steps on the user's table before predicting.

**What this means for us.** A TFM replaces the whole E0 network: it sees the same
34 preprocessed traits and needs no head. The gain it brings is about the
*predictor* (a different prior), not the *features*. Its information enters
through the third of the three routes a model can receive information — inputs,
training rows, pretraining — which is exactly the route the same-table T-JEPA
arms lacked (see [batch1-analysis.md](../batch1-analysis.md)).

**One target per fit.** All packages used predict a single target. We fit one
model per output column (10 outputs, scored as 9 DEB parameters), each on the
training species where that output is observed (`m_train[:, j]` in
[run_tfm.py](../../project_code/tfm/run_tfm.py)) [repo]. E0, in contrast, shares one
network across all outputs.

---

## 2. The models used

### 2.1 Overview

| Model | Parameters | Checkpoint (size) | Package | Pretraining data | Generator or data available? | Arm(s) |
| --- | --- | --- | --- | --- | --- | --- |
| TabPFN v2 | 11,091,865 [pkg] | `tabpfn-v2-regressor.ckpt` (44.4 MB) | tabpfn 10.3.0, `ModelVersion.V2` | Synthetic tables from causal-model priors [paper] | No: tabpfn ships inference and fine-tuning only [pkg] | `TFM-tabpfn` |
| TabPFN-3.5 | 218,987,657 [pkg] | `tabpfn-v3.5-20260909.safetensors` (876 MB) | tabpfn 10.3.0, `ModelVersion.V3_5` | Synthetic [unverified] | No [pkg] | `TFM-tabpfn35` |
| TabICL v2 | 28,544,991 [pkg] | `jingang/TabICL` `tabicl-regressor-v2-20260212.ckpt` (114 MB) | tabicl 2.2.0 | Synthetic: graph-SCM, MLP-SCM, tree-SCM priors | Yes: `tabicl.prior` generator and `tabicl.train` loop, BSD-3 [pkg] | `TFM-tabicl`, `ST-tabicl`, `ST-tabicl-only`, `E0+TabICL` |
| Mitra | 75,661,313 [pkg] | `autogluon/mitra-regressor` `model.safetensors` (303 MB) | autogluon.tabular 1.4.0 | Synthetic, mix of causal-graph and tree-based priors [paper] | Pseudocode only; no runnable generator found [unverified] | `TFM-mitra` |
| TabDPT 1.3 | 63,040,624 [pkg]; paper says 78 M (see §8) | `Layer6/TabDPT` `tabdpt1_3.safetensors` (252 MB) | tabdpt 1.3.2 | Real tables: 123 OpenML datasets, ~32 M rows [paper] | Datasets public (CC-BY), separate training repo [paper] | `ST-tabdpt-only` |

All checkpoints are float32 [pkg]. For scale: E0 (DEBNetHC) has about 22.6 k
weights on 34 inputs (138 · n_in + 17,930); the T-JEPA encoder 71 k. The TFMs are
about 490× (TabPFN v2) to about 9,700× (TabPFN-3.5) larger than E0. (The 4 Dec
session quoted "350–2,400×" against the 98-input MLP, ~31 k, and without
TabPFN-3.5.)

Checkpoint SHA-256 prefixes (recorded in every run's `report.json`) [repo]:
TabPFN v2 `2ab5a07d5c41`, TabPFN-3.5 `ece4d67eadfe`, TabICL `0db9cb538f11`,
Mitra `d8e75c62af0b`, TabDPT `97dc3b60bfad`.

### 2.2 TabPFN v2 and TabPFN-3.5 (Prior Labs)

- **Architecture** [paper, as summarised in session]: each cell is a token;
  attention alternates within a row (across features) and within a feature
  (across rows); query rows attend to training rows, never the reverse. Output
  is a distribution over binned target values (5,000 bins); features are
  processed in groups of 2. v2: 12 layers × 192 width, 6 heads (from the
  checkpoint inspection on 4 Dec).
- **Pretraining**: about 130 million synthetic datasets for v2 (from memory,
  [unverified]). No generator is shipped; unofficial re-implementations exist
  (nanoTabPFN, PriorForge).
- **Licence and access**: v2 weights ungated. TabPFN-3.5 needs a Prior Labs
  sign-in and acceptance of `tabpfn-3-5-license-v1.0` (done by João on 9 Dec; the
  package's terminal login needs a TTY and fails on Windows, so a helper reused
  the package's own browser-callback functions). TabPFN 4 open weights were
  expected in January 2027 (João; not checked).
- **Seed**: changes the package's built-in ensemble of preprocessing variants.

### 2.3 TabICL v2 (Soda / Inria)

Architecture, checked against the installed source (`tabicl/_model/tabicl.py`)
and the checkpoint's own config [pkg]:

| Block | Module | Config | Parameters |
| --- | --- | --- | --- |
| 1. Column embedder | `col_embedder` (set transformer with induced points) | 3 blocks, d = 128, 8 heads, 128 inducing points, feature groups of 3, `col_target_aware: True` | 874,992 |
| 2. Row interactor | `row_interactor` | 3 blocks, 8 heads, 4 CLS tokens, RoPE; the 4 CLS outputs form a 512-d row vector | 397,320 |
| 3. ICL predictor | `icl_predictor` (includes the output decoder) | 12 blocks, d = 512, 8 heads; 999-quantile output | 27,272,679 |

How a prediction flows: block 1 looks at each trait down the column (across all
species) and embeds each value relative to its column's distribution; block 2
reads one species' feature embeddings plus 4 CLS tokens (the same shape as our
T-JEPA encoder) and compresses the species into one vector; block 3 lets each
query species attend to the labelled training species and reads off a quantile
distribution, summarised to one value. 96 % of the weights sit in block 3. The
package ensembles 8 variants (column order; normalisation none/power) and
standard-scales y.

**Where the target enters — correction.** On 11 Dec the session said "the target
enters only in the ICL block". The installed code contradicts this: `_train_forward`
passes `y_train` to `col_embedder`, and the v2 checkpoint sets
`col_target_aware: True` [pkg]. So the target enters in block 1 as well as block 3.
This matters for two arguments: (a) it is why cross-fitting is required for any
TabICL feature of a training species (§6), and (b) "one shared model could serve
all 10 parameters" is not free — block 1's output depends on the target, so a
multi-target version would need one block-1 pass per target. Use the corrected
statement in the thesis.

**Pretraining compute** [paper/unverified]: 24.5 H100-days per TabICLv2 run (as
reported in the MegaTabICL paper, not yet peer-reviewed); original TabICL about
2 weeks on 3 A100s (another source: 20 days on 3 A100s). Tables of 1 k–60 k rows.
See [05-compute.md](05-compute.md).

### 2.4 Mitra (Amazon AutoGluon)

- **Architecture** [paper/unverified]: "Tab2D", 12 layers × 512 width, 4 heads,
  with the same two-way (row and column) attention as TabPFN; point regression
  output.
- **Pretraining**: synthetic only, from a mixture of priors (causal-graph like
  TabPFN's plus tree-based). Apache-2.0.
- **Not purely in-context**: `MitraRegressor` defaults to `fine_tune=True` with
  `DEFAULT_FINE_TUNE_STEPS = 50` [pkg], holding out part of the training rows.
  (The package docstring says "default=0"; the constant used is 50.) The seed
  sets the fine-tuning split and initialisation; `run_tfm` also seeds numpy's
  global generator because Mitra draws its split from it [repo].
- Needs Torch ≥ 2.6 (via transformers 5.25.1); see §3.

### 2.5 TabDPT (Layer 6)

- **Pretraining data** [paper, via subagent]: 123 real OpenML tables (93
  classification, 29 regression, 1 without a default target), ~32 M rows, ~2 B
  cells, 1,043 to 10 M rows per table. The mix is very skewed: four tables
  (Airlines_DepDelay_10M 10.0 M, delays_zurich_transport 5.5 M, KDDCup99 4.9 M,
  sf-police-incidents 2.2 M) hold about 70 % of the rows; an even spread would
  be about 0.8 % each.
- **Objective** [paper]: in-context *value prediction* on real tables; any column
  can be the target (columns with > 10 unique values kept as regression with
  probability 0.7, otherwise binned into 2–9 classes). This is how it pretrains
  on real tables without needing labels.
- **Architecture** [paper]: each row is compressed into one token (row = token);
  16 layers; context of 2,048 rows; ≤ 100 features; 600 k steps on an A100 40 GB.
  Retrieval-based context (faiss) for large tables. Package default: 8-member
  ensemble, all training species as context.
- **Why "TabDPT but JEPA" is hard**: with one token per row, a hidden cell has no
  representation of its own to predict; the nearest JEPA version predicts a
  teacher's embedding of the full row from the row with one cell hidden (closer to
  BYOL/data2vec). And a table cell is already a meaningful number, so predicting
  the raw value wastes little capacity — JEPA's edge over reconstruction is small
  here.
- **Leakage check pending**: about half of the 123-dataset list could not be read;
  it must be checked for AmP-derived tables before citing TabDPT results.

---

## 3. How we ran them

**Pipeline** [repo]:

1. `python -m project_code.tfm.export` (in `deb-jepa`) writes E0's preprocessed
   train/validation arrays (same 34 traits, log transform, training-split
   scaler) to `results/TFM/data/trainval.npz`, with data-file hashes. No test
   arrays unless `--final-test`.
2. `python -m project_code.tfm.run_tfm --model <m> --seed <n>` (in `deb-tfm` or
   `deb-dpt`) fits one regressor per output and writes `predictions.npz` and
   `report.json` (checkpoint SHA-256, package versions, seconds per output,
   `test_scored: false`). Package defaults throughout; nothing tuned on
   validation. `HF_HUB_OFFLINE=1` unless `--allow-download`.
3. `python -m project_code.evaluate.compare_arms` (back in `deb-jepa`) converts
   outputs to the 9 parameters with E0's own code and scores them. TFMs lack
   DEBNetHC's final logsigmoid, so bounded outputs are clipped at the same bound;
   1 clip in the 15 batch-1 runs (Mitra seed 43).

**Environments and why there are three.**

| Env | Contents | Why separate |
| --- | --- | --- |
| `deb-jepa` | Python 3.10, Torch 2.5.1+cu124 | E0 and every MLP arm; must not change |
| `deb-tfm` | Python 3.11.18, Torch 2.6.0+cu124, tabpfn 10.3.0, tabicl 2.2.0, autogluon.tabular 1.4.0, pytabkit 1.8.0, huggingface-hub 2.5.0, transformers 5.25.1 [repo] | TFM packages would conflict with the lock; Torch 2.6 because AutoGluon pulled transformers 5.25.1, which disables itself under Torch < 2.6 (`NameError: name 'LRScheduler' is not defined`) — fixed in `3d962fc1` |
| `deb-dpt` | Clone of `deb-tfm` + tabdpt 1.3.2 (huggingface-hub 1.33.0, faiss-cpu 1.12.0) [repo] | tabdpt needs huggingface-hub < 2.0; installing it into `deb-tfm` would downgrade hub 2.5.0 → 1.33.0 and break transformers (Mitra; also `tabicl/train`) |

The TFMs form a separate recipe family from E0/E1/J1, so their Torch version and
GPU device do not enter those comparisons
([evaluation-protocol.md](../evaluation-protocol.md#devices)).

**Windows-specific settings for TabDPT** (`b047fa6f`, `93131b4e`): `compile=False`
(torch.compile needs triton, absent on Windows; speed only) and `use_flash=False`
(the default runs bfloat16 and allows only the FlashAttention kernel, which
Windows PyTorch builds lack: `RuntimeError: No available kernel`). TabDPT
therefore runs in float32 with standard attention: same weights, differs from a
Linux run by rounding. The pre-registration was amended before any validation
prediction.

**Run durations** (GPU, RTX 3090, per seed = 10 output fits) [repo]: TabPFN v2
17.8–20.4 s; TabPFN-3.5 17.3–18.2 s; TabICL 14.0–15.6 s; Mitra 476–505 s
(the 50 fine-tuning steps per output). Out-of-fold features (5 folds + 1 full
fit per output, 60 fits per seed): TabICL 43–51 s, TabDPT 59–74 s.

---

## 4. D0 results (validation, 353 species, seeds 42–46)

Verified against `results/comparisons/*/summary.md` [repo]. Seed-averaged logQ;
gap = arm − reference with the paired species-bootstrap 95 % CI.

| Arm | Per-seed logQ | Seed-averaged | vs E0 (0.8012) | Verdict | vs TabICL (0.7561) | Verdict | Folder |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TFM-tabicl | 0.7565 ± 0.0012 | 0.7561 | −0.0451 [−0.0816, −0.0104] | better | — | reference | `2026-12-04-tfm` |
| TFM-tabpfn (v2) | 0.7650 ± 0.0016 | 0.7640 | −0.0372 [−0.0744, −0.0023] | better | — | — | `2026-12-04-tfm` |
| TFM-tabpfn35 | 0.7521 ± 0.0021 | 0.7518 | −0.0493 [−0.0822, −0.0171] | better | −0.0043 [−0.0204, +0.0117] | tie | `2026-12-11-tabpfn35*` |
| TFM-mitra | 0.8000 ± 0.0063 | 0.7859 | −0.0152 [−0.0510, +0.0195] | tie | — | — | `2026-12-04-tfm` |
| ST-tabdpt-only (TabDPT → MLP, predictions only) | 0.7806 ± 0.0093 | 0.7685 | −0.0326 [−0.0665, −0.0003] | better | +0.0124 [−0.0134, +0.0414] | tie | `2026-12-11-st-tabdpt-only*` |

Readings:

- TabICL is better than E0 on all 9 parameters; the largest gains are E_Hb
  (1.008 → 0.911) and E_Hp (0.927 → 0.856). TabPFN v2 is also lower on all 9.
- TabPFN's interval ends at −0.0023: a thin margin. Three TFMs were tried in
  batch 1 and validation has been reused many times; no multiplicity correction
  was computed, so the test score is the confirmation.
- TabPFN-3.5, about 8× larger than TabICL, ties it (lower on 5/5 seeds, within noise).
  Outside pretraining helps whichever model carries it, but the newer model does
  not extend the lead; TabICL stays the reference (pre-registered reading).
- Mitra, the only fine-tuned one, ties E0 and is about 5× noisier across seeds
  (sd 0.0063 vs 0.0012). Fine-tuning on 1,647 rows may bring back part of the
  small-data problem, but Mitra was never run frozen, so its own weaker prior is
  an equally good explanation.
- TFMs are nearly deterministic, so seed averaging helps them little (TabICL
  0.7565 → 0.7561) and helps E0 a lot (0.8176 → 0.8012). Single model against
  single model, TabICL leads E0 by about 0.061, not 0.045.

---

## 5. Why foundation models beat E0 here

**Why it needs explaining.** TabICL could beat E0 because (a) it brings outside
knowledge, or (b) E0's recipe is simply weak. Only (a) supports a thesis claim.

**How it was tested.** Two strong same-table learners were pre-registered with an
interpretation rule (`c1901f15`): if they match TabICL, (b); if they tie E0 and
lose to TabICL, (a).

| Baseline | vs E0 | vs TabICL | Folder |
| --- | --- | --- | --- |
| BL-lightgbm (per output, 40-draw random search × 5-fold CV inside training) | +0.0256 [−0.0164, +0.0657] tie | +0.0706 [+0.0408, +0.1010] worse | `2026-12-09-lightgbm*` |
| BL-realmlp (pytabkit RealMLP-TD defaults, 5-fold CV ensemble) | +0.0226 [−0.0121, +0.0558] tie | +0.0677 [+0.0399, +0.0948] worse | `2026-12-09-realmlp*` |

**What it shows.** A better recipe on the same 34 traits does not close the gap:
"the recipe changes, the information doesn't". The lead is what the pretraining
prior contributes.

**Mechanism (outside knowledge, first principles).** With 1,647 rows the bias–variance
trade-off is dominated by variance; a learner needs a strong, *correct* prior. A
PFN's prior favours smooth, sparse, low-order relationships — close to what a
careful Bayesian regression would assume by hand — and its ICL procedure
amounts to adaptive, well-regularised neighbour averaging. Allometric DEB
relations are smooth functions of log-traits, which suits that prior. Claude
expects the gap to shrink with many more species (expectation). Evidence from the
exploratory breakdown ([insights-2026-12-10.md](../insights-2026-12-10.md); note its
four over-claims flagged on 10 Dec): the gain concentrates in `abj` species and in
E_Hb/E_Hp; without the 5 best species TabICL's lead is −0.022, inside the
resolution; per-species errors of all arms correlate highly (mean r 0.91), so
hard species stay hard for every method.

---

## 6. Combining foundation models with the MLP

| Arm | What | Result | Reading |
| --- | --- | --- | --- |
| E0+TabICL | Equal-weight average in log space (`b0e707e3`) | vs TabICL +0.0071 [−0.0100, +0.0249] tie | Errors too correlated; averaging cannot beat the better member |
| ST-tabicl | E0's MLP on 34 traits + 10 out-of-fold TabICL predictions (`df2fab17`) | vs TabICL +0.0289 [+0.0051, +0.0524] worse | The traits path lets the MLP drift back to its own weaker answer |
| ST-tabicl-only | E0's MLP on the 10 OOF predictions only (`58c460a5`) | vs TabICL +0.0008 [−0.0205, +0.0221] tie; vs ST-tabicl −0.0281 better | Without traits the MLP keeps TabICL's answer but adds nothing |

**Cross-fitting.** Because TabICL is in-context and its column embedder is
target-aware, its prediction for a training species fitted with that species in
the context already contains the answer; an MLP trained on it would learn to copy
a feature that is too good. So each training species' feature comes from TabICL
fitted on the other 4 of 5 folds (`project_code/tfm/oof.py`), and a 1-NN
"memoriser" test checks that no fold leaks. Validation features use all training
species as context (80 % vs 100 % mismatch, standard for stacking).

**Why TabICL cannot be unfrozen through the stack.** The MLP trains on fixed
out-of-fold predictions. Back-propagating into TabICL would mean recomputing all
those predictions at every step (each needs a fresh forward pass over a 4/5
context) and would put held-out species back into the computation that produced
their own features — leakage. `ST-tabicl-only` is therefore permanently the
"frozen" (linear-probe) phase of an LP-FT scheme; it is a test bench for new
inputs, not a final model (same score as TabICL, more cost).

**TabICL and TabPFN make near-duplicate errors.** Their per-species errors
correlate at r ≈ 0.97 and their plain average is only 0.002 better than TabICL
(exploratory, 10 Dec). A stack of two TFMs can only gain where they disagree and
one is right, so the agreed order is: TabPFN-3.5 alone (done) → free average of
TabICL + TabPFN-3.5 (+ TabDPT), pre-registered → a 20-input stack only if the
average wins. Done 12 Dec: the average ties TabICL, so the stack is not run.

**A different source of errors: the tree (12 Dec).** Diogo's taxonomic 1-NN makes
errors only weakly correlated with TabICL's (signed residuals r = 0.41, against
0.97 between foundation models), but it is far noisier (1.302 against TabICL's
0.756), so the equal average with TabICL is worse than TabICL (+0.1455
[+0.0903, +0.2038]). Different errors only help if both sources are accurate
enough; see [12](12-session-synthesis.md) F5 and F10.

---

## 7. Fine-tuning options (not run)

- **`FinetunedTabICLRegressor`** (tabicl 2.2.0, `tabicl/_finetune/regressor.py`)
  [pkg]: episodic training — each step splits the training rows into context and
  queries (`finetune_ctx_query_ratio` 0.2); early stopping on a 10 % slice of the
  training rows (`validation_split_ratio` 0.1), so our validation set stays
  untouched; `freeze_col` / `freeze_row` / `freeze_icl` flags; defaults
  `epochs` 30, `learning_rate` 1e-5, `weight_decay` 0.01, AMP on. One target per
  fit, so 10 fine-tunes per seed (50 for 5 seeds) — João: "that is awful".
- Ablation ladder recorded in [next-steps.md](../next-steps.md) (T1–T5): T1 frozen
  512-d row vectors → MLP; T2 output layer only; T3 last ICL blocks or LoRA; T4
  LP-FT of the whole model; T5 T-JEPA-style continued pretraining of blocks 1–2
  (~1.3 M weights; block 3 cannot be JEPA-trained). Warning from Mitra:
  fine-tuning on 1,647 rows did worse than frozen TabICL.
- **Correction-only head** (proposed): output = TabICL + MLP(·), correction
  initialised at zero with an L2 penalty; it cannot do worse than TabICL by
  default, so any gain must come from a new input.
- **Retrofitting JEPA into TabICL** was ranked worst payoff for effort: it would
  shift block 2's outputs and unbalance block 3, needs a custom loop, and adds no
  new information unless new rows come with it.

---

## 8. Conflicts and items to verify before citing

| Item | Conflict or gap | Status |
| --- | --- | --- |
| Where the target enters TabICL | Session (11 Dec): "only in block 3"; installed code and checkpoint: `col_target_aware: True`, y passed to block 1 | Code wins [pkg]; correct the statement |
| TabICL block sizes | 4 Dec: ICL 25.7 M + head 1.5 M; 5 Dec: ICL 27.3 M | Both right: `icl_predictor` = 27.27 M including the decoder [pkg] |
| TabDPT size | Paper (via subagent): 78 M params; `tabdpt1_3.safetensors` holds 63.0 M float32 | Unresolved; the paper may describe another version |
| TabPFN-3.5 size | Not stated in the session; checkpoint holds 219.0 M float32 | New [pkg]; check against the technical report |
| TabICL compute | 24.5 H100-days from a non-peer-reviewed paper; original TabICL "2 weeks on 3 A100s" vs "20 days on 3 A100s" | [unverified] |
| TabPFN v2 pretraining scale | "~130 million synthetic datasets" from memory | [unverified] |
| Mitra architecture details | From memory | [unverified] |
| TabDPT dataset list | Half of the 123-dataset list unread; AmP leakage not checked | Open |
| ST-tabdpt-only | Scored 11 Dec (`282ee705`): ties TabICL, beats E0 | Done |
| Mitra `fine_tune_steps` | Docstring says default 0; constant is 50 | Package inconsistency; 50 is what runs [pkg] |
