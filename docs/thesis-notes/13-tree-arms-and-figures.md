# 13. The tree arms, the correction head and figure grammar, 13–16 December 2026

**Purpose.** What the 13–15 December work found and why. It covers three
pre-registered arms on the tree and on TabICL, a "leak" finding that turned out to
be wrong, and a reusable way to draw ML architectures. Note
[12](12-session-synthesis.md) is the map of everything before this; this note
extends it.

**Sources.** Results come from the committed comparisons in
`results/comparisons/2026-12-15-*` (runs at `783fefa6` and `cfa14248`, clean
tree) and the 15 December rows of the
[evaluation protocol's results log](../evaluation-protocol.md#results-log).
The review findings come from the review session of 15 December (local review,
no independent reviewer). Reading rule as in note 12: seed-averaged logQ, 95 %
paired species-bootstrap interval, resolution ±0.025, lower is better.

---

## 1. Summary

| Question | Arm | Answer | Evidence |
|---|---|---|---|
| Does the tree, pooled over relatives, predict DEB parameters on its own? | `BL-relmean` | **Partly.** It is far better than one neighbour (0.947 vs 1.302) but still worse than E0 | +0.1455 [+0.0809, +0.2093] vs E0 |
| Does averaging it with TabICL help? | `TabICL+RelMean` (exploratory) | **No.** It is worse than TabICL alone and ties E0 | +0.0366 [+0.0056, +0.0681] vs TabICL |
| Can a head that starts at TabICL's answer learn a useful correction? | `ST-tabicl-corr` | **No correction to learn.** The head kept one tiny step (mean shift 0.004–0.007), so it ties TabICL; under the epoch-0 rule of 16 December, 4 of 5 seeds would keep TabICL's answer | −0.0002 [−0.0009, +0.0006] vs TabICL |
| Does TabICL gain from tree columns? | `TFM-tabicl-taxo` | **No.** It ties TabICL: the traits already carry what the tree's averages hold | +0.0070 [−0.0166, +0.0305] vs TabICL |

The information principle (note [01](01-principle-and-results.md)) still holds.
The tree *is* information the 34 traits lack, but on its own it carries less
than the traits do, and nothing *on top of* them for TabICL.

## 2. Relative mean (`BL-relmean`)

### What, how, why

| | |
|---|---|
| **What** | Predict each validation species' 10 outputs as the mean of its training relatives, using the closest shared rank and pooling towards the parent rank |
| **How** | Shrinkage per output: `m_rank = (Σy + k·m_parent) / (n + k)`, chained global → phylum → class → order → family → genus. Each rank is keyed by its full lineage. Optional `size` step: remove a per-output linear trend on standardized log wet weight, shrink the residuals, and add the trend back. Grid k ∈ {0, 0.5, 1, 2, 5, 10, 20, 50} × size {off, on}, chosen by 10-fold CV logQ on **training species only** |
| **Why** | The 1-NN lost badly (+0.50), yet on 12 December congener means looked near E0's level (F7, note 12). If one relative is too noisy, averaging several should fix it |
| **Chosen** | k = 2, size on (CV logQ 0.923; k = 0, size off: 0.974). It is deterministic, so all five seeds give the same predictions |
| **Result** | 0.9467: worse than E0 (+0.1455) and TabICL (+0.1906). Leaving out the overlap species changes nothing |

### From first principles: why pooling helps but isn't enough

- **Pooling cuts noise.** One relative's parameters are its true values plus
  its own fitting noise. Averaging n relatives divides that noise variance by
  about n. That is the drop from 1.30 (one neighbour) to 0.95 (shrunk mean).
- **What k means.** With k = 2, a genus with n training species gets weight
  n / (n + 2) and its family the rest. One congener counts for a third and
  four congeners for two thirds. CV chose real pooling, not the raw genus mean
  (k = 0).
- **Why it stays behind the traits.** Relatives share ancestry, not
  necessarily size or life history. The 34 traits measure the species itself,
  and that is more informative than its relatives' average.
- **Why the 12 December check overstated it.** F7 used another error measure
  and only species that *have* congeners. The pre-registered arm scores every
  validation species with the scorer's logQ, including the 180 whose closest
  relative is a family or further away.

### Data notes

- Closest training relative of the 353 validation species, by full lineage:
  genus 173, family 121, order 41, class 14, phylum 3, none 1.
- The pre-registration quoted genus 174 / family 120, from genus *names*.
  *Psittacula krameri* differs because Diogo's taxonomy spells the family both
  Psittacidae and Psittaculidae.
- The same kind of inconsistency (Crocodylidae / Crocodilidae, `Mytilidae`
  with a trailing space) splits *Crocodylus* and *Perna* into separate pools.
  Fixing the spelling in the data is Diogo's call.

## 3. Correction head (`ST-tabicl-corr`)

| | |
|---|---|
| **What** | Output = TabICL's prediction + δ, where δ is a small MLP (10 → 64 → 64 → 10) of TabICL's 10 cross-fitted predictions |
| **How** | The last layer starts at zero, so at step 0 the output *is* TabICL's. Masked MSE plus λ·mean(δ²), λ ∈ {0, 1e-3, 1e-2, 1e-1, 1}. λ and the epoch count are chosen on an inner 80/20 split of training species, then refit on all training species |
| **Why** | `ST-tabicl-only` kept TabICL's answer but had to re-learn it from scratch. A head that starts *at* TabICL's answer can only move away if the data supports it. That makes it the right base for adding new inputs later |
| **Result** | 0.7559, a tie with TabICL (−0.0002) and with `ST-tabicl-only` (−0.0010) |

**What actually happened.** In every seed and for every λ, the held-out error
was lowest after one epoch and rose from there. On seed 42 it was 0.3447 with
TabICL alone, 0.3451 after one epoch and 0.660 after 1,000. Meanwhile the
training loss fell from 0.41 to 0.16. So the run kept one epoch, a correction
of 0.004–0.007 on average.

**Reading.**
- TabICL's predictions alone carry no correction that generalises: every step
  that fits the 1,647 training species fits their noise.
- λ couldn't matter: δ starts at zero, so the penalty is zero at the chosen
  first step.
- The tie therefore says "nothing learnable to correct here". It is **not** a
  test of a trained head.
- **Review note (P2), fixed 16 December:** the early stopping never scored
  epoch 0, the no-correction model. It now does, and ties keep "no
  correction". Under the new rule 4 of the 5 committed seeds (42, 44, 45, 46)
  would have chosen epoch 0; the runs were not redone because the verdict
  cannot change.

## 4. Tree columns for TabICL (`TFM-tabicl-taxo`)

### What, how, why

| | |
|---|---|
| **What** | TabICL with 11 extra columns: the 10 relative-mean predictions (k = 2, size on, from `BL-relmean`'s training-only CV) and the rank of the closest training relative |
| **How** | Validation rows use all training species. Training rows use **out-of-fold** columns: the 10 folds of `BL-relmean`'s search (`oof.fold_ids`, seed 42), size trend refitted per fold. Export `results/TFM/data/trainval-taxo.npz` (sha `b5b51975…`, rebuilt from a clean tree at `4b0ffda5`); `run_tfm --model tabicl`, seeds 42–46, about 12 s each on the RTX 3090 |
| **Why** | The tree is information the 34 traits don't hold directly. If TabICL can use it, this is the cheapest way to give it to the best model |
| **Result** | 0.7631: a **tie** with TabICL (+0.0070 [−0.0166, +0.0305], better on 0/5 seeds) and with E0 (−0.0381 [−0.0789, +0.0010]) |

Per output (exploratory, seed-averaged), the columns help a little where size
and relatives agree (`k_J` 0.770 → 0.745, `p_M` 0.826 → 0.815) and hurt most on
`E_Hj` (1.883 → 1.944), which only abj species have.

**Reading.** TabICL already gets from the 34 traits whatever the tree's
averages carry. Combined with §2, the tree is real information, but it is not
*new* information for a model that already sees the traits.

### A wrong "leak" finding, and what it teaches

The first design gave training rows **leave-one-out** columns (each species'
relatives' mean without itself). The 15 December review flagged this as a
leak, and the pre-registration was amended to out-of-fold columns. A
re-measurement on 16 December showed that the finding was wrong; the amendment's
reason was corrected before any prediction (`4b0ffda5`).

- **The observation.** Within a genus, the leave-one-out column correlates
  −0.7 to −0.9 with the row's own label for 8 of 10 outputs.
- **Why it is mechanical.** With n training species and label sum S,
  LOO_i = (S − y_i)/(n − 1), so LOO_i − mean = −(y_i − mean)/(n − 1). The
  feature moves opposite to the label whatever the split.
- **Why out of fold doesn't remove it.** Genera have 2–3 training species, so a
  10-fold split is almost leave-one-out: the correlations barely move
  (−0.90 → −0.83, −0.78 → −0.74).
- **Why it is not shown to be a leak.** Row by row, a leave-one-out column is
  built as at prediction time: "the mean of the other known relatives". A
  validation species also sees only *other* species. The anti-correlation is a
  property of the group, not a train/validation mismatch.
- **Decision.** Out-of-fold columns were kept (committed, tested, nearly the
  same columns); the within-genus pattern is a stated limit.

**Hinsight.** A correlation computed *within a group* says how a feature moves
across that group's rows, not whether each row's feature is built the way it
will be at prediction time. The leak test is the second: rebuild one row's
feature as if it were unseen and compare. Out of fold is the right cure for
*stacking* (note [02](02-stacking-and-ensembles.md)), where a model's
predictions on its own training rows are too good; a group mean that excludes
the row already is that rebuilt feature.

## 5. Figures with a grammar

### Why

The LoRA explainer João shared draws one model three ways: full fine-tuning,
LoRA, QLoRA. It keeps one layout and changes only what trains. Three arrow
kinds (values forward, gradients back, weight updates) make the difference
visible. Drawn this way, our E0 / E1 / J1 show the information principle at a
glance: every arrow lands on the same 1,647 species × 34 traits.

### What was built

| Item | What | Where |
|---|---|---|
| E0 / E1 / J1 figure v1 | Hand-drawn SVG, LoRA style | deb-jepa `36f89d4e` |
| `ml-architecture-figures` skill | A portable skill for every assistant: visual grammar, a YAML spec → SVG/TikZ renderer, parameter counts from code or checkpoints, a colour-blind palette checker, results-chart guidance | agent-skills `e056937`, merged into `main` and installed for Claude Code, Codex/Copilot and opencode |
| E0 / E1 / J1 figure v2 | Generated from a spec: stage-1 T-JEPA pretraining, tensor shapes, J1's unfreeze as an epoch strip, a parameter panel | deb-jepa `52f60b4d`, `docs/thesis-notes/figures/gradient-flow-e0-e1-j1.{svg,tex}` + `figures/specs/` |

**Parameter counts** (seed 42, from the code and checkpoints): E0 22,622; E1 and
J1 head 31,454; T-JEPA encoder 71,040 (frozen in E1; trained in J1 from epoch
337 at lr 1.1e-5); predictor 21,824.

### Lessons the pilot taught the skill

| Problem | Cause | Fix now in the skill |
|---|---|---|
| Parameter counts too high | Checkpoints also store non-parameters (clamp bounds) | Count `named_parameters()` of the built model, not raw checkpoint tensors |
| TikZ failed in pdfLaTeX | The `⊕` symbol | Map common symbols to LaTeX; refuse any it can't map |
| Trainable blue ≈ frozen grey for colour-blind readers | Default palette | Palette checker gates the defaults |
| Label covering J1's lock; small split-block labels | Renderer layout | Fixed, and added to the checklist |

**Why the skill doesn't use Claude Code's `dataviz`.** `dataviz` ships with
Claude Code only. Codex and the others don't have it, and its reuse terms are
unclear. So the skill carries its own original colour rules and checker.

**Hinsight.** A figure generated from a spec can be checked like code: shapes
and counts come from the model, and gradient arrows from where the code
freezes parameters. A hand-drawn figure is right only on the day it is drawn.

## 6. Other decisions and state

| Item | State |
|---|---|
| D1 email to Diogo | Rewritten in Portuguese in a side session: explains "factor 1.5 vs 2.2" (AmP vs recalibrated labels differ by about half the model's error, in log scale); clearer "well-determined" question on abj `E_Hb` / `E_Hj`; taxonomic-neighbour sentences removed. **Not sent**; the Gmail draft still holds the old text |
| GPU | Held by another program until 16 December; `TFM-tabicl-taxo` ran once it was free |
| Review of 13–15 Dec | 137 tests pass. One P1 (leak, §4; withdrawn on 16 December as mechanical, not a shown leak), two P2 (epoch 0 in the correction head, fixed 16 December; results rows, now added), one P3 (level counts, §2) |

## 7. What next

| # | What | Why | How | Depends on |
|---|---|---|---|---|
| 1 | ~~Run `TFM-tabicl-taxo`~~ | Done 16 December: tie with TabICL (§4) | — | — |
| 2 | ~~Score epoch 0 in the correction head~~ | Done 16 December: epoch 0 is a candidate, with tests | — | — |
| 3 | Correction head with new inputs | Its purpose: it keeps TabICL's answer unless new information justifies a change | Inputs: D1 or prior features (tree columns showed no signal, #1) | #1, #2 |
| 4 | Taxonomy spelling | Psittacidae / Psittaculidae, Crocodylidae / Crocodilidae, `Mytilidae ` split pools | Ask Diogo; don't edit his data | Diogo |
| 5 | ~~D1 email~~ | Sent by João on 16 December; D1 waits on the reply | — | Diogo, Gonçalo |
| 6 | ~~Update notes 01 / 06 / 12 and the dashboard~~ | Done 16 December (§8) | — | — |

## 8. 16 December: closing the tree arms

### What was done

| What | Why | How | Result |
|---|---|---|---|
| Corrected the tree-column amendment | The "leak" reason was disproved by measurement | Text fixed before any prediction (`4b0ffda5`); out-of-fold columns kept | Pre-registration honest; design unchanged |
| Ran `TFM-tabicl-taxo` | Last test of whether the tree adds to the traits | Export rebuilt from a clean tree (same sha `b5b51975…`); 5 TabICL seeds, about 12 s each | Tie with TabICL (§4) |
| Figures and dashboard through 16 Dec | Keep the map current (plan step 7) | Arm descriptions and synthesis channels for the 4 new arms; bundle `results/figures/2026-12-16` (27 arms, self-check 0.0); dashboard artifact republished | All 26 arms against E0 in one figure; tree arms hatched |
| `ST-tabicl-corr` scored against E0 | The gap-to-E0 figure needs every arm against E0 | Extra comparison, for the figures only | −0.0452 [−0.0820, −0.0103], same as TabICL |
| Dashboard wiring bug | The correction head (mode `tfm`) was drawn as a bare foundation model | Stacked arms wired before `tfm` arms; test adjusted (`02b6351d`) | TabICL → head → output |
| Epoch 0 in the correction head | Let the head choose "no correction" honestly | Epoch 0 scored before training; ties keep it (`bf5778c0`); two tests | 4 of 5 committed seeds would now keep TabICL's answer; not rerun, verdict can't change |
| Notes 01, 06, 12, 13 and the protocol | Thesis material and the results log | Master-table rows, results paragraphs, corrected leak text | 8 of 26 arms beat E0; none beats TabICL |

### What it means

- **The tree question is closed on D0.** Alone it is worse than the traits
  (`BL-relmean`, +0.146 vs E0); on top of them it adds nothing for TabICL
  (+0.007, tie). Exploratory: the tree columns are slightly better among
  close relatives (genus 0.68 vs TabICL's 0.70, family 0.80 vs 0.81) and worse
  at order and beyond, so any gain would sit among close
  relatives, which validation already over-represents.
- **The information principle holds for every arm so far.** Only information
  the model can't infer from the 34 traits could move the score; on D0 that
  leaves D1 (sent to Diogo and Gonçalo on 16 Dec) and outside data.

### Lessons for method

| Lesson | Episode | Rule |
|---|---|---|
| A within-group correlation is not a leak test | LOO tree columns: r −0.7 to −0.9 within genus, almost unchanged out of fold | Check that each training row's feature is built as at prediction time; correlations alone mislead |
| Correct the record before running | Amendment reason fixed before any prediction existed | Pre-registration text is part of the result; fix it first, date it |
| A tie verdict that can't change doesn't need a rerun | Epoch-0 fix after scoring | Record the old rule in the protocol; apply the new one to later uses |
| Generated views need tests against real bundles | Wiring test caught the head drawn wrongly | Keep the test that runs the dashboard code over the latest bundle |
| Shared checkout, several sessions | D1 docs session edited notes 00 and 06 at the same time | Stage only own files; wait for the other commit before editing a shared file |
