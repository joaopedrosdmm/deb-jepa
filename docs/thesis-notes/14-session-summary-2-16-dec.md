# 14. Session summary, 2–16 December 2026

**Purpose.** One-page review of the whole working session: what was done,
the results, the analyses, the ideas and the lessons. Details and sources
are in notes [01](01-principle-and-results.md)–[13](13-tree-arms-and-figures.md);
note [12](12-session-synthesis.md) covers 2–12 December and note
[13](13-tree-arms-and-figures.md) covers 13–16 December.

**Sources.** Numbers come from the committed `results/comparisons/*/summary.md`
and the master table in note 01. The 16 December review matched all 171
intervals in the notes and protocol against bundle `results/figures/2026-12-16`.
State at the end: 141 commits on `codex/training-readiness` since 2 December,
all pushed; 141 tests pass.

**Bottom line.** Over 2–16 December, 26 arms were scored against E0 on D0
validation: **8 beat E0, none beats TabICL.** Everything that rearranged the
same 1,647 species × 34 traits tied: pretraining on the same table, stacking,
averaging, adding a tree. Only arms that brought in outside knowledge beat E0,
and that knowledge came through foundation models pretrained elsewhere. The
next real lever is D1, the larger 4 December AmP export; João sent that email
on 16 December and it waits on Diogo and Gonçalo's reply.

---

## 1. The question, from first principles

| | |
|---|---|
| **Task** | Predict 9–10 DEB (Dynamic Energy Budget) parameters of a species from 34 traits. D0 has 1,647 training and 353 validation species |
| **Score** | logQ (lower is better), with each arm's 5 seeds (42–46) averaged in log space |
| **Confidence** | 95 % paired bootstrap over species. Differences smaller than about ±0.025 count as ties, with a fixed, pre-registered verdict rule |
| **Discipline** | Every arm is pre-registered before it runs. Only the validation split is used; the test split is scored once, at the end |
| **Information principle** | A model can only use information that reaches it. Rearranging the same table can't add any; only new inputs, new data or outside knowledge can beat the best model |

## 2. Every arm, grouped by where its information comes from

Gaps are to E0 (seed-averaged logQ 0.8012); negative is better. Full rows,
per-seed spreads and comparison folders: note [01 §2](01-principle-and-results.md#2-master-table-of-d0-arms).

| Information channel | Arm | Seed-avg logQ | Gap vs E0 [95 % CI] | Verdict | Gap vs TabICL |
|---|---|---|---|---|---|
| **Outside pretraining** | TabICL | 0.7561 | −0.0451 [−0.0816, −0.0104] | better | reference |
| | TabPFN v2 | 0.7640 | −0.0372 [−0.0744, −0.0023] | better | — |
| | TabPFN-3.5 | 0.7518 | −0.0493 [−0.0822, −0.0171] | better | −0.004, tie |
| | Mitra | 0.7859 | −0.0152 [−0.0510, +0.0195] | tie | — |
| | TabDPT → MLP (TabDPT's predictions only) | 0.7685 | −0.0326 [−0.0665, −0.0003] | better | +0.012, tie |
| **Averages (no training)** | TabICL + TabPFN-3.5 | **0.7495** (lowest) | −0.0516 [−0.0856, −0.0193] | better | −0.0065, tie |
| | E0 + TabICL | 0.7632 | −0.0380 [−0.0572, −0.0201] | better | +0.007, tie |
| | TabICL + taxonomic 1-NN | 0.9016 | +0.1004 | worse | +0.145, worse |
| | TabICL + relative mean | 0.7927 | −0.0084 | tie | +0.037, worse |
| **Stacks on TabICL** | Traits + TabICL predictions → MLP | 0.7850 | −0.0161 | tie | +0.029, worse |
| | TabICL predictions only → MLP | 0.7569 | −0.0443 [−0.0822, −0.0082] | better | +0.0008, tie |
| | Correction head | 0.7559 | −0.0452 [−0.0820, −0.0103] | better | −0.0002, tie |
| **Same-table baselines** | LightGBM / RealMLP | 0.8267 / 0.8238 | +0.026 / +0.023 | tie | +0.071 / +0.068, worse |
| **Same-table T-JEPA** | E1, E1-noreg, J1, E1-z, J1-z | 0.800–0.823 | −0.001 to +0.022 | all tie | — |
| **Random-encoder controls** | E1-rand, J1-rand, J1-z-rand / E1-z-rand | 0.818–0.842 | +0.017 to +0.041 | tie / one worse | — |
| **Taxonomy** | Taxonomic 1-NN (Diogo) | 1.3023 | +0.5012 [+0.3931, +0.6140] | worse | +0.546, worse |
| | Relative mean | 0.9467 | +0.1455 [+0.0809, +0.2093] | worse | +0.191, worse |
| | TabICL + tree columns | 0.7631 | −0.0381 [−0.0789, +0.0010] | tie | +0.007, tie |

The correction head's comparison against E0 was scored on 16 December for the
figures only; its pre-registered comparisons are against TabICL and the
predictions-only stack.

**How to read it.**
- **The channel sets the tier, not the method.** Every arm that beats E0
  contains a foundation model.
- **No stack or average gets past TabICL.** Every one ties it or is worse.
- **T-JEPA:** the only pre-registered sign that its pretraining did anything is
  J1-z beating its random-encoder control (−0.022, a weak "better"). It still
  only ties E0.

## 3. How the work unfolded

| Dates | What | Why | Result |
|---|---|---|---|
| 2 Dec | Set up the Windows training PC; retrained E0 on 5 seeds; pretrained T-JEPA; ran an anti-collapse screen | A reproducible baseline on one machine | E0 reproduces Diogo's checkpoint. The screen chose the no-regulariser variant; collapse wasn't the bottleneck |
| 3 Dec | E1 (frozen T-JEPA embedding z as extra MLP inputs); protocol and verdict rule; meeting | Test whether same-table pretraining helps | E1 ties E0: the gap is noise and z adds no information |
| 4–5 Dec | Foundation models; J1 (encoder unfrozen at epoch 337, LP-FT), E1-z, J1-z; the D1 export arrives | Bring in outside knowledge; train the encoder jointly | TabICL and TabPFN beat E0. The T-JEPA variants tie. J1's dip at epochs 300–400 is the unfreeze |
| 6–9 Dec | E0 + TabICL average; LightGBM and RealMLP | Is TabICL's lead just a better recipe? | No: strong same-table models tie E0 and lose to TabICL |
| 10 Dec | Stacking; meeting | Combine models without leakage | Adding the traits drags the stack back towards E0; predictions alone keep TabICL's answer. D1 put on hold |
| 11–12 Dec | TabPFN-3.5, TabDPT, the TabICL + TabPFN-3.5 average, the taxonomic 1-NN; notes 00–12 | Newer and real-table pretraining; does the tree help? | All tie TabICL; the 1-NN is far worse than E0 |
| 13–16 Dec | Gradient-flow figure and figure skill; relative mean, correction head, tree columns; review and fixes; figures and dashboard | Last D0 tests of the tree; an instrument that keeps TabICL's answer | The tree is real information, but not new for TabICL. Leak finding withdrawn. D1 email sent |

## 4. Analyses (exploratory)

Note [12 §3](12-session-synthesis.md) (F1–F10) and note [13](13-tree-arms-and-figures.md).

| # | Question | Finding |
|---|---|---|
| F1 | Do the arms form groups? | Yes. The information channel sets the tier, not the method |
| F2 | What does seed averaging give? | Averaging an unstable model recovers about a third of TabICL's lead, and the protocol already gives E0 that |
| F3 | Where is TabICL's lead? | Spread across parameters; no single parameter carries it |
| F4 | Which species carry the error? | The abj species (whose metabolism accelerates during development) and their maturity parameters, so report them separately |
| F5 | Do the models make different errors? | Mostly the same, so averaging similar models can't help |
| F6, F9 | Does the closest relative matter? | Species with a congener are easier for every model. Same-name overlap between splits is negligible |
| F7, F10 | Does the tree carry information? | Yes, but only pooled over relatives. One neighbour copies one species' noise |
| F8 | Why did the stacks lose? | They fit fast, then overfit; the last-epoch rule hurts them most |
| 13–16 Dec | Tree arms | Alone the tree is worse than the traits. On top of them it ties TabICL. By closest relative, the tree columns are slightly better among close relatives (genus 0.68 vs TabICL's 0.70, family 0.80 vs 0.81) and worse at order and beyond |

## 5. Ideas discussed, and why each might or might not work

Details in notes [06](06-future-work.md), [10](10-data-structure-and-jepa.md)
and [11](11-sequence-graph-and-bert-lessons.md).

| Idea | Why it might work | Why it might not | Status |
|---|---|---|---|
| D1 (4 Dec AmP export, about 3× the species) | New data: the only lever D0 can't give | Labels differ (AmP vs recalibrated) | Email sent 16 Dec; waiting |
| Masked-parameter prior (JEPA on the outputs) | Learns which parameter combinations are plausible from other species | Needs those species' parameter vectors | Candidate; base it on the correction head |
| T-JEPA on outside species | Adds species the MLP never saw | Their inputs have gaps | Candidate |
| Fine-tuning TabICL (LP-FT) | Adapts the best model to DEB | 10 separate fine-tunes per seed; small data | Candidate |
| Continued TabICL pretraining on synthetic DEB species | DEB-aware prior | Synthetic realism | Think first |
| DEB simulator | Unlimited data with exact labels | A project of its own | Think first |
| Phylogeny: eigenvectors, Graph-JEPA on the tree | Ancestry the traits lack | Taxonomy columns already tie | Low priority after 16 Dec |
| Cross-domain, column-agnostic encoder (LeJEPA) | João's goal: one framework for stocks and sensors too | Teaches how to learn from tables, not DEB content; months of compute | Scope first |
| Time series and graphs | Same storage as tables, different symmetry (order, edges) | Each needs its own inductive bias | Notes 10–11 |
| Lessons from BERT and its variants | Masking schemes and replaced-token detection transfer | Next-sentence prediction doesn't; it was dropped even in text | Note 11 |
| Taxonomy-neighbour baseline (from the Zo-1 post) | Cheap and easy to read | Done: one neighbour is far worse | Done 12 Dec |

## 6. Engineering and tools

Details in note [09](09-engineering-and-reproducibility.md).

- **Pipeline:** a scorer with seed averaging, bootstrap and verdict rule;
  runners for foundation models, out-of-fold features, stacks, the relative
  mean and the correction head. All refuse to overwrite outputs, record
  provenance and have smoke modes.
- **Figures:** `project_code.report` builds a bundle, ten figures and a
  dashboard. Its self-check recomputes every logQ against the committed
  comparisons (difference 0.0). The latest build is
  `results/figures/2026-12-16b`; the dashboard is a private artifact
  (https://claude.ai/artifact/XzvcZuqsGnrv8FbqDUU7Da).
- **Thesis figures:** gradient-flow figure, synthesis figures and architecture
  diagrams in [figures/](figures/).
- **Skill:** `ml-architecture-figures`, merged into agent-skills `main` and
  installed for every assistant.
- **Training PC:** three conda environments (`deb-jepa`, `deb-tfm`,
  `deb-dpt`). E0-style training runs on the CPU; foundation models run on the
  RTX 3090, which another program (a local language-model server) often holds.

## 7. Learnings

**About the science**

| Learning | Evidence |
|---|---|
| Only new information beats the best model | 26 arms; every same-table rearrangement ties |
| "Missing from the table" isn't "new to the model" | The tree helps alone, but TabICL had already inferred it from the traits |
| Pretraining pays off where data is new | E1 and J1 tie; foundation models pretrained on millions of tables win |
| Tables, time series and graphs differ in symmetry, not storage | Notes 10–11; a model should build in the right invariance |
| JEPA saves compute in vision; for tables, value prediction works too | TabDPT; LeJEPA removes the anti-collapse tricks but adds no data |

**About method and process**

| Lesson | Rule |
|---|---|
| Tied seeds hide in noise | Average seeds, bootstrap over species, fix the verdict rule beforehand |
| A within-group correlation isn't a leak test | Check that each row's feature is built as it will be at prediction time |
| The pre-registration text is part of the result | Correct it, with a date, before running |
| A verdict that can't change doesn't need a rerun | Record the old rule and apply the new one from then on |
| Generated views need tests on real data | The wiring test caught the correction head drawn wrongly, twice |
| Several sessions share one checkout | Stage only your own files; wait for the other session's commit before editing a shared file |
| A summary can be wrong where its sources are right | Check every number in a summary by script against the committed results, at full precision; round once, from the raw value, never from an already rounded one |
| One example isn't a trend | "Worse further up" generalised from the order and class levels; family went the other way. Read every row of a breakdown before writing its direction |

*Review on 16 December (after this note was written):* a script checked every
number above against bundle `results/figures/2026-12-16b`; it found three
slips (a rounding, a commit count and the tree columns' level-by-level
direction), fixed in `86173e74`. Its lessons are the last two rows of the
method table in section 7.

## 8. Open items

| Item | Waits on |
|---|---|
| D1: run E0, the foundation models and T-JEPA on the larger export | Diogo and Gonçalo's reply |
| Taxonomy spelling inconsistencies (for example Psittacidae / Psittaculidae) | Diogo; we don't edit his data |
| Correction head with new inputs (D1 or prior features) | D1 |
| Test-split scoring | Once, at the end |
