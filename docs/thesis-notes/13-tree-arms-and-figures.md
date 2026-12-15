# 13. The tree arms, the correction head and figure grammar, 13–15 December 2026

**Purpose.** What the 13–15 December work found and why. It covers three
pre-registered arms on the tree and on TabICL, a label leak caught before it
could bias one of them, and a reusable way to draw ML architectures. Note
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
| Can a head that starts at TabICL's answer learn a useful correction? | `ST-tabicl-corr` | **No correction to learn.** The head chose to change nothing, so it ties TabICL | −0.0002 [−0.0009, +0.0006] vs TabICL |
| Does TabICL gain from tree columns? | `TFM-tabicl-taxo` | **Not run yet.** A label leak was found and fixed in the design first; the GPU is also busy | §4 |

The information principle (note [01](01-principle-and-results.md)) still holds.
The tree *is* information the 34 traits lack, but on its own it carries less
than the traits do. Whether it adds anything *on top of* the traits is the
question `TFM-tabicl-taxo` will answer.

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
- **Review note (P2):** the early stopping never scores epoch 0, the
  no-correction model. That doesn't change this verdict, but it should be
  fixed before the head is reused with new inputs.

## 4. The label leak in the tree columns (`TFM-tabicl-taxo`)

### The design

`TFM-tabicl-taxo` gives TabICL 11 extra columns: the 10 relative-mean
predictions and the rank of the closest relative. Training rows can't use their
own label in their own feature, so the first design used **leave-one-out**:
each training species' column is its relatives' mean *without itself*.
Validation rows use the mean over all training species.

### Why that leaks, from first principles

Take a genus with n training species and label sum S. For species i, the
leave-one-out mean is

  LOO_i = (S − y_i) / (n − 1).

S is fixed within the genus, so **a higher own label gives a lower feature**,
with slope −1/(n − 1). The feature moves exactly opposite to the label, among
congeners. The review measured this on training rows: within-genus correlation
−0.78 to −0.90 for 7 outputs, −0.69 for `k_J`, and −0.27 / −0.07 for `s_Hj_p`
and `E_Hp`.

A validation species' feature is S / n: it doesn't depend on its own label at
all. So TabICL, which predicts from similar training rows, would see a pattern
("lower tree column ⇒ higher value among congeners") that holds in training
and is absent in validation. That pushes the arm towards a false tie or
"worse", and would understate the tree.

### The fix (approved by João, 15 December)

- Build training rows' columns **out of fold**: the 10 folds of `BL-relmean`'s
  search (`oof.fold_ids`, seed 42). Each training row's columns use only the
  other nine folds, with the size trend refitted per fold.
- Within a fold, a row's feature no longer contains its own label, and the
  held-out rows' labels vary independently of it, as in validation.
- Remaining limit: a training species sees about 10 % fewer relatives than a
  validation species. That is far smaller than the leave-one-out effect.

The pre-registration was amended before any `TFM-tabicl-taxo` validation
prediction existed, as with TabDPT. The review session is making the code and
export change.

**Hinsight.** This is the classic target-encoding leak, mirrored. Including a
row's own label makes its feature too *good* (positive leak); leaving out only
that row makes it systematically *wrong* in a learnable direction (negative
leak). Both come from one cause: within a group, the feature is a function of
the row's own label. The cure is the same as for stacking (note
[02](02-stacking-and-ensembles.md)): compute training features out of fold, so
that training rows look like validation rows to the model.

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
| GPU | The RTX 3090 is held by another program (about 23.8 of 24.6 GB). `TFM-tabicl-taxo` needs about 4 GB free and waits; nothing about the arm changes while it waits |
| Review of 13–15 Dec | 137 tests pass. One P1 (leak, §4), two P2 (epoch 0 in the correction head; results rows, now added), one P3 (level counts, §2) |

## 7. What next

| # | What | Why | How | Depends on |
|---|---|---|---|---|
| 1 | Run `TFM-tabicl-taxo` with out-of-fold columns | The only remaining test of whether the tree adds anything on top of the traits | Rebuilt export; 5 TabICL seeds (about 15 s each); score vs TabICL and E0 | Review session's fix; GPU memory |
| 2 | Score epoch 0 in the correction head | Lets the head choose "no correction" honestly; needed before reusing it | Add epoch 0 as a selection candidate; test | Before any new-input head |
| 3 | Correction head with new inputs | Its purpose: it keeps TabICL's answer unless new information justifies a change | Inputs: tree columns (if #1 shows signal), later D1 or prior features | #1, #2 |
| 4 | Taxonomy spelling | Psittacidae / Psittaculidae, Crocodylidae / Crocodilidae, `Mytilidae ` split pools | Ask Diogo; don't edit his data | Diogo |
| 5 | D1 email | D1 remains the main new-information lever | João reviews the rewritten draft and sends it himself | João |
| 6 | Update notes 01 / 06 / 12 and the dashboard | Keep the map current | After #1 is scored | #1 |
