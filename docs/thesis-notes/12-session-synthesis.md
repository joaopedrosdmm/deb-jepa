# 12. Session synthesis, 2–12 December 2026: every result and idea, from first principles

**Update.** 13–15 December results (relative mean, correction head, tree columns for TabICL) are in note [13](13-tree-arms-and-figures.md).

**Purpose.** One place for everything the 2–12 December session produced: the
principles, every scored arm, every idea with why it might or might not work,
the concepts, the analysis questions and the decisions. Each table answers
**what / how / why**. Notes 00–11 hold the detail; this note is the map.

**Sources.** Results are from the figures bundle `results/figures/2026-12-12c`
(commit `8aaca6bf`; `max_logQ_difference_from_comparisons` = 0.0), which reads
the committed comparisons in `results/comparisons/`. Exploratory analyses (F1–F10)
were run on that bundle on 12 December and are labelled as such. Figures for
this note are in [figures/](figures/); see §7.

**Reading rule.** "Better/tie/worse" is the pre-registered verdict: seed-averaged
prediction (mean of 5 seeds in log space), 95 % paired species-bootstrap
interval, resolution ±0.025 (see [evaluation-protocol.md](../evaluation-protocol.md)).
logQ = mean over 9 parameters of the mean |ln(predicted/true)| over eligible
validation species (353). Lower is better.

---

## 1. First principles (C1)

| Principle | What | How it shows up here | Why it matters for the thesis |
|---|---|---|---|
| **Information channels** | A model can only use information that reaches it through three channels: its **inputs** (the 34 traits), its **training rows** (1,647 species with parameters) and its **pretraining** (whatever its weights already learned elsewhere) | Every arm that beat E0 used pretraining from outside D0 (TabICL, TabPFN, TabDPT); every arm that only rearranged D0 tied | Explains the whole results table in one line, and says where to look next: new information, not new architecture |
| **Rearranging vs adding** | Changing the objective, the architecture or the training schedule on the same data rearranges information; it cannot add any | T-JEPA on the same 1,647 species (E1, J1), stacking on the same traits (`ST-tabicl`), averages of near-duplicates: all ties | A null result for a rearrangement is expected, not a failure of the method |
| **Variance is a separate lever** | Averaging seeds or models reduces variance without adding information | Seed-averaging alone moves E0 from 0.818 (per seed) to 0.801 (F2), a third of TabICL's lead | Some gains are free and should be reported separately from information gains |
| **Resolution** | With 353 validation species, gaps inside about ±0.025 are not distinguishable | Most rearrangement arms land inside ±0.025 of their reference | Fixes what "no effect" means before looking at results |
| **Symmetry of data** | Tables (rows exchangeable), time series (order matters), graphs (edges matter) need different models; the format never decides, the symmetry does | Species are nearly exchangeable but related by the tree, so they sit between a table and a graph | Decides which pretraining tasks can help: hide what the structure predicts |
| **The negatives choose the lesson** | A contrastive or pairing task learns whatever separates positives from negatives | Random negatives teach body size and class (already known); close-relative negatives would teach fine traits | Design rule for any pairing task on species |
| **Foundation-model recipe** | Map many datasets into one shared vocabulary, pretrain on a huge mix, use zero-shot by conditioning | TabICL and TabPFN (synthetic tables), TabDPT (real tables), Chronos/TimesFM (time series) | A model trained across many tables carries information D0 cannot supply |

---

## 2. Results ledger: every scored arm (C2)

All rows: validation, seeds 42–46, against E0 (0.8012 seed-averaged; per seed
0.8176 ± 0.0048) unless stated. "vs TabICL" only where a comparison was
pre-registered.

### 2.1 Outside knowledge (foundation models)

| Arm | What | How | Why (question) | logQ | vs E0 [95 % CI] | vs TabICL [95 % CI] | Reading |
|---|---|---|---|---|---|---|---|
| `TFM-tabicl` TabICL v2 | In-context foundation model | 34 traits in context, per output, package defaults, GPU | Does outside pretraining help? | 0.7561 | −0.0451 [−0.0816, −0.0104] better | reference | Pretraining channel adds information; the bar since 4 Dec |
| `TFM-tabpfn` TabPFN v2 | Same family | Same | Is the gain specific to TabICL? | 0.7640 | −0.0372 [−0.0744, −0.0023] better | — | No: a second synthetic-prior model also beats E0 |
| `TFM-tabpfn35` TabPFN-3.5 | Newer TabPFN | Same | Does a newer model extend the lead? | 0.7518 | −0.0493 [−0.0822, −0.0171] better | −0.0043 [−0.0204, +0.0117] tie | Lowest logQ so far, but ties TabICL |
| `TFM-mitra` Mitra | Foundation model fine-tuned on our split | Same, fine-tuned | Does fine-tuning a foundation model help? | 0.7859 | −0.0152 [−0.0510, +0.0195] tie | — | Fine-tuning on 1,647 rows may erode part of the prior (not tested directly) |
| `ST-tabdpt-only` TabDPT → MLP | Real-table pretraining | Out-of-fold TabDPT predictions → E0's MLP on the 10 predictions only | Does real-table pretraining beat synthetic? | 0.7685 | −0.0326 [−0.0665, −0.0003] better | +0.0124 [−0.0134, +0.0414] tie | No evidence real tables beat synthetic for DEB |

### 2.2 Same-table baselines and taxonomy

| Arm | What | How | Why | logQ | vs E0 | vs TabICL | Reading |
|---|---|---|---|---|---|---|---|
| `E0` | Diogo's MLP | 34 traits, 675 epochs, AdamW, last epoch | Reference | 0.8012 | reference | +0.0451 worse | — |
| `BL-lightgbm` | Gradient-boosted trees | Per output, 40-draw random search, 5-fold CV in training | Is TabICL's lead just a stronger recipe? | 0.8267 | +0.0256 [−0.0164, +0.0657] tie | +0.0706 [+0.0408, +0.1010] worse | No: a strong classical recipe on the same inputs ties E0 |
| `BL-realmlp` | Tuned modern MLP | RealMLP-TD defaults, 5-fold ensemble | Same question | 0.8238 | +0.0226 [−0.0121, +0.0558] tie | +0.0677 [+0.0399, +0.0948] worse | Same answer |
| `BL-taxo1nn` | Diogo's taxonomic 1-NN | Nearest training species by shared genus/family/order/class/phylum + weight; parameters rescaled to body size; 2 weights from a 14-point grid by 10-fold CV on training (chose 1, 0) | Does the tree alone match 34 traits? | 1.3023 | +0.5012 [+0.3931, +0.6140] worse | +0.5462 [+0.4396, +0.6582] worse | No. Worse on all 9 parameters and at every rank; one neighbour is too noisy (see F10) |

### 2.3 Averages of arms (no training)

| Arm | What | How | Why | logQ | vs E0 | vs TabICL | Reading |
|---|---|---|---|---|---|---|---|
| `E0+TabICL` | Equal-weight mean | Mean of log predictions per seed | Are E0 and TabICL complementary? | 0.7632 | −0.0380 [−0.0572, −0.0201] better | +0.0071 [−0.0100, +0.0249] tie | No measurable complementarity |
| `TabICL+TabPFN-3.5` | Equal-weight mean | Same | Are the two best models complementary? | 0.7495 | −0.0516 [−0.0856, −0.0193] better | −0.0065 [−0.0147, +0.0016] tie | No: near-duplicates (residual r 0.976); the 20-input stack is not run |
| `TabICL+Taxo1NN` | Equal-weight mean | Same | Does the tree add what TabICL lacks? | 0.9016 | +0.1004 [+0.0367, +0.1663] worse | +0.1455 [+0.0903, +0.2038] worse | Errors differ (r 0.41) but the 1-NN is so noisy that an equal average harms |

### 2.4 Stacking

| Arm | What | How | Why | logQ | vs E0 | vs TabICL | Reading |
|---|---|---|---|---|---|---|---|
| `ST-tabicl` | Traits + TabICL predictions → MLP | 5-fold cross-fitted TabICL predictions as 10 extra inputs | Can an MLP correct TabICL using the traits? | 0.7850 | −0.0161 [−0.0493, +0.0149] tie | +0.0289 [+0.0051, +0.0524] worse | The traits path lets the MLP drift back to E0; overfits early (best epoch 66) |
| `ST-tabicl-only` | TabICL predictions only → MLP | Same, without traits | Does removing the traits keep TabICL's answer? | 0.7569 | −0.0443 [−0.0822, −0.0082] better | +0.0008 [−0.0205, +0.0221] tie | Yes, it keeps TabICL's answer (better than `ST-tabicl` −0.0281 [−0.0531, −0.0037]) but adds nothing |

### 2.5 Same-table T-JEPA and random-encoder controls

| Arm | What | How | Why | logQ | vs E0 | Reading |
|---|---|---|---|---|---|---|
| `E1` | Traits + frozen T-JEPA z | T-JEPA pretrained on the 1,647 training species (14 tokens), frozen, z concatenated | Does self-supervised pretraining on the same table help? | 0.8038 | +0.0026 [−0.0261, +0.0269] tie | No: z is redundant with the traits |
| `E1-noreg` | Same, no [REG] token | Anti-collapse screen winner | Was collapse the bottleneck? | 0.8002 | −0.0009 [−0.0246, +0.0181] tie | No |
| `E1-rand` | Random frozen encoder | Same, untrained | Control for E1 | 0.8178 | +0.0166 [−0.0120, +0.0409] tie | Pretrained z ≈ random z |
| `E1-z` | z only, no traits | Meeting decision 2 (no skip connection) | What does z carry alone? | 0.8232 | +0.0221 [−0.0130, +0.0552] tie | z carries most of the traits' information, nothing more |
| `E1-z-rand` | Random z only | Control | — | 0.8418 | +0.0406 [+0.0097, +0.0702] worse | The only "worse" T-JEPA arm: random z alone loses information |
| `J1` | Traits + T-JEPA, LP-FT | Frozen for epochs 0–336, encoder unfrozen from epoch 337 at lr 1.1e-5 | Does fine-tuning the encoder help? | 0.8013 | +0.0002 [−0.0359, +0.0318] tie | No; unfreezing at epoch 337 changes nothing measurable (the visible dip at unfreezing is in J1-z's curve) |
| `J1-rand` | Random encoder, LP-FT | Control; gate for J1 (+0.0186 ≤ +0.025 passed) | — | 0.8198 | +0.0186 [−0.0137, +0.0470] tie | — |
| `J1-z` | z only, LP-FT | Head on z only | Can fine-tuning recover the traits' information? | 0.8030 | +0.0018 [−0.0327, +0.0339] tie | Yes, up to E0's level; better than `J1-z-rand` −0.0220 [−0.0440, −0.0003]; its score dips when the encoder is unfrozen, then recovers |
| `J1-z-rand` | Random, z only, LP-FT | Control | — | 0.8250 | +0.0239 [−0.0060, +0.0523] tie | — |

**Summary of the ledger (F1).** Three tiers, nothing separates within a tier:
(1) outside pretraining, 0.750–0.769, all better than E0 and all tied with
TabICL; (2) arms that add no information D0 lacks (plus Mitra), 0.785–0.827, all
tied with E0; (3) worse than E0: the random z alone (`E1-z-rand`, 0.842), the
taxonomic 1-NN (1.302) and its average with TabICL (`TabICL+Taxo1NN`, 0.902).

---

## 3. Analysis findings (C5)

All exploratory except where a pre-registered comparison is cited.

| # | Question | Method | Result | What it means |
|---|---|---|---|---|
| F1 | Do the arms form groups? | Seed-averaged logQ of all 23 arms | Three tiers (above) | The information channel, not the method, sets the tier |
| F2 | How much does seed averaging give? | Per-seed mean vs seed-averaged logQ | E0 0.8176 → 0.8012 (−0.016); TabICL 0.7565 → 0.7561. TabICL's lead: 0.061 per seed, 0.045 seed-averaged | Ensembling an unstable model is a third of TabICL's lead; the protocol's seed averaging already gives E0 this |
| F3 | Where is TabICL's lead, by parameter? | Share of the logQ gap by parameter | E_Hb 24 %, E_Hp 18 %, k_J 14 %, s_M 13 %, p_M 10 %, E_Hj 9 %, p_Am 9 %, v 4 %, kap 1 %; TabICL better on 55 % of species | A broad net gain, not one parameter |
| F4 | Which species carry the error? | Share of logQ by DEB model type | abj: 117 species (33 %) carry 54.5 % of E0's logQ and 61.4 % of TabICL's lead; all 10 hardest species are abj | Report abj separately; the abj maturity levels are where gains are |
| F5 | Do the models make different errors? | Correlation of signed log residuals | TabICL–TabPFN-3.5 0.976, TabICL–TabPFN v2 0.972, E0–E1 0.970, E0–TabICL 0.912 (0.892 seed-averaged), E0–LightGBM 0.847, TabICL–1-NN 0.41 | Averages of similar models cannot help; only a different source (the tree) has different errors |
| F6 | Does TabICL's lead depend on the closest relative? | Facet "closest relative in training" | TabICL − E0: genus −0.035 [−0.081, +0.005] (174), family −0.050 [−0.098, −0.002] (120), order −0.035 (41), class or farther −0.147 (18) | No clear dependence; species with a congener are easier for every model |
| F7 | Does the tree carry information? | Leave-one-out within training (852 species with a congener), mean of the other congeners' parameters | Congener mean 0.877, family mean 0.843, class mean 1.103, global mean 1.775 (mean \|ln ratio\| over 9 parameters) | Averages of relatives are informative, near E0's level (rough comparison: different species sets) |
| F8 | Why did the stacks lose? | Best epoch and final-minus-best | Best epoch `ST-tabicl` 66, `ST-tabicl-only` 207, `ST-tabdpt-only` 252, E0 446; final-minus-best largest for `ST-tabicl` (0.021) and J1 (0.020) | Stacks fit fast, then overfit; the last-epoch rule costs them most |
| F9 | Does the name overlap matter for the tree? | Overlap species by rank | 2 overlap species, both at genus level | Negligible |
| F10 | Why is the 1-NN so much worse than F7? | 1-NN by closest rank; residual correlation | 1-NN vs E0: genus 1.106 vs 0.733, family 1.389 vs 0.859, order 1.585 vs 0.766, farther 1.964 vs 1.164; worse on all 9 parameters | One neighbour copies one species' noise; averaging relatives (F7) removes it. The tree's information needs pooling over relatives, not a single copy |

**Open analysis questions.**

| Question | Method | Status |
|---|---|---|
| Does a mean over relatives (k-NN, family mean) beat E0 on validation? | Pre-register a k-NN or rank-mean arm (k or rank chosen by CV on training) | Not run; suggested by F7 and F10 |
| Can a learned combination use the tree's different errors (r 0.41)? | 1-NN or relative-mean predictions as inputs to the correction-only head, cross-fitted | Not run; needs the correction head first |
| Is TabICL's lead stable on D1? | Repeat the foundation-model arms on D1 | D1 on hold |

---

## 4. Ideas ledger (C3)

Status: **done** (scored), **built** (code exists, not run), **candidate**,
**think first** (needs a design note before code).

### 4.1 Done

| Idea | What | How | Why it might work | Why it might not | Evidence | Status |
|---|---|---|---|---|---|---|
| T-JEPA, frozen z (E1) | Self-supervised encoder on the training species, z added to the MLP | Pretrain 14-token T-JEPA, freeze, concatenate | Pretraining can find structure supervised training misses | Same 1,647 species and 34 traits: no new information | Tie (+0.0026) | done |
| Anti-collapse screen | 7 variants × 3 seeds, ridge probe | Pre-registered gate | Collapse could hide useful z | Collapse was not the bottleneck | Only no-reg qualified; E1-noreg tie | done |
| z only (E1-z) | Remove the traits path | MLP on z | Shows what z carries | z is a compression of the traits | Tie; random z alone worse | done |
| LP-FT (J1, J1-z) | Unfreeze the encoder after the head trains | lr 10× lower for the encoder | Adapts features to the task | Same data; fine-tuning only reshapes | Ties; dip at unfreezing | done |
| Foundation models | TabICL, TabPFN v2, TabPFN-3.5, Mitra | Package defaults | Pretraining on millions of tables | Prior may not fit DEB | 3 of 4 better than E0 | done |
| Same-table baselines | LightGBM, RealMLP | Tuned in training | Checks TabICL's lead is not a recipe effect | — | Both tie E0, worse than TabICL | done |
| Averages | E0+TabICL, TabICL+TabPFN-3.5, TabICL+1-NN | Equal weights, log space | Cancel independent errors | Errors are nearly the same | Ties; the 1-NN average is worse | done |
| Stacking | TabICL predictions (± traits) → MLP | 5-fold cross-fitting | Correct TabICL's systematic errors | MLP on 1,647 rows overfits; traits pull back to E0 | `ST-tabicl` worse than TabICL; `-only` ties | done |
| Real-table pretraining | TabDPT stack | `ST-tabdpt-only` | Real data may carry biology | DEB-like tables rare in OpenML | Tie with TabICL | done |
| Taxonomic 1-NN | Diogo's model as an arm | Train-only CV | The tree is information the traits lack | One neighbour is noisy | Worse (+0.50) | done |

### 4.2 Candidates (cheap, D0)

| Idea | What | How | Why it might work | Why it might not | Evidence so far | Cost |
|---|---|---|---|---|---|---|
| Relative-mean baseline | Predict from the mean of training relatives, pooled towards the parent rank | Shrinkage chain, k and size trend chosen by 10-fold CV on training | F7: congener mean looked near E0 | Validation species with no close relative fall back to coarse means | **Done 15 Dec** (`BL-relmean`): 0.947, worse than E0 (+0.146); far better than the 1-NN. See [13](13-tree-arms-and-figures.md) | done |
| Correction-only head | Small head that adds a correction to TabICL's prediction, starting from zero | Cross-fitted TabICL predictions; zero-initialised residual output | Keeps TabICL's answer unless evidence says otherwise | Nothing learnable in TabICL's predictions alone | **Done 15 Dec** (`ST-tabicl-corr`): ties TabICL; the head kept one tiny step (mean shift 0.004–0.007; under the 16 Dec epoch-0 rule 4 of 5 seeds would keep TabICL's answer). Reuse it for new inputs. See [13](13-tree-arms-and-figures.md) | done |
| Tree as plain columns | Taxonomy (genus/family/order) or phylogenetic eigenvectors as TabICL inputs | Target or frequency encoding inside training | The tree is outside the 34 traits | High-cardinality categories are hard for TabICL; F10 suggests pooling is needed | F7 | Minutes, GPU |
| Relative means as features (tree columns) | Relative-mean predictions + closest-relative rank as TabICL columns | Out of fold on training rows (see [13](13-tree-arms-and-figures.md) §4) | Brings the pooled tree signal to the best model | May duplicate what TabICL already infers from the traits | **Done 16 Dec** (`TFM-tabicl-taxo`): ties TabICL, +0.0070 [−0.0166, +0.0305] | Minutes, GPU |
| Separate abj reporting | Report logQ for abj and std species separately | Facet already in the bundle | abj carries 55 % of the error | Reporting only | F4 | Done in the dashboard; add to the protocol |
| Per-parameter models | Choose the best model per parameter | Pre-register by training CV | Models differ by parameter | Small gaps, multiple-testing risk | Per-parameter table | Low |

### 4.3 Candidates (new information)

| Idea | What | How | Why it might work | Why it might not | Evidence | Cost |
|---|---|---|---|---|---|---|
| **D1** | 4 Dec AmP export: ~5,250 training species, AmP labels | `docs/d1-plan.md`: E0 → foundation models → T-JEPA | 3× the species: the largest new-information lever | New labels (AmP, not recalibrated) change the task; on hold | — | Days, CPU |
| Masked-parameter prior ("JEPA on the outputs") | Learn which parameter combinations are plausible from outside species, as the head's prior | Hide parameters, predict from the rest; LP-FT | Makes the 10 guesses jointly consistent with DEB rules | Outside species carry AmP values (different calibration from D0); fits D1 better | — | CPU, small |
| T-JEPA on outside species → TabICL | z from an encoder pretrained on 1,647 + ~3,200 outside species | Mask missing inputs; add z as TabICL columns | New rows enter through pretraining | Traits-only species may add little beyond the 34 traits | E1 tie on same data | GPU, hours |
| Continued pretraining of TabICL | Adapt TabICL to species tables before use ("don't stop pretraining") | Self-supervised steps on D1 + outside species, then fine-tune with warm-up and low lr | BERT lesson: domain adaptation of a large model helps | TabICL's training code and loss must be reproduced; small domain corpus | Note 11 §4 | GPU, days |
| Fine-tuning TabICL | `FinetunedTabICLRegressor` | One output at a time (10 fine-tunes per seed) | Uses the 1,647 labels to adapt the prior | Mitra's fine-tune tied; overfitting risk | Mitra | GPU, hours |
| Phylogeny / Graph-JEPA | Tree as a graph axis | Message passing on the tree; hide a species, predict from relatives | The tree carries information (F7) | Needs pooling (F10); one tree, one domain | F7, F10 | Build |
| Growth curves (time axis) | Length/weight-at-age data from AmP | Latent next-window prediction | The data parameters are fitted from | Export availability unknown; ask Diogo | — | Ask first |
| Pairing task with close-relative negatives | "Sister or cousin?" | Contrastive, negatives from the same genus/family | Forces fine-trait learning | One bit per pair; sparse signal | NSP lesson | Medium |
| Replaced-cell detection (ELECTRA-style) | Detect which parameter was swapped from another species | Discriminator on parameter vectors | Signal on every cell | Same information as the masked prior | Note 11 | Small |

### 4.4 Think first (larger projects)

| Idea | What | Why it might work | Why it might not | Next step |
|---|---|---|---|---|
| Combined T-JEPA (rows, time, tree) | One model with three attention axes; masking follows each axis | Brings all three information sources together | Each axis pays only if its data exists | Design note after the cheap tree tests |
| Cross-domain column-agnostic encoder | Tables, sensors, stocks with LeJEPA's loss | João's broader goal; LeJEPA makes it cheap to try | Competes with TabICL and Chronos, which had far more compute | Scope note; agree with Diogo |
| DEB simulator | Generate species from DEB theory with exact labels | Unlimited labelled data carrying the theory | Realism of simulated species; a project of its own | After D1 |
| JEPA inside TabICL | Replace or add a latent-prediction objective in TabICL's pretraining | Combines in-context learning with JEPA | Months of compute for TabICL-scale pretraining | Not planned |
| LeJEPA / SIGReg | One-term anti-collapse loss, no stop-gradient or teacher | Simpler, fewer hyperparameters | Collapse was not our bottleneck | Use in any future JEPA build |

---

## 5. Concepts (C4)

| Concept | What | How | Why it matters here | Note |
|---|---|---|---|---|
| JEPA | Predict the representation of a hidden part from a visible part | Context encoder, target encoder, predictor; loss in latent space | Avoids spending capacity on unpredictable detail | [04](04-jepa.md) |
| Collapse | All inputs map to the same representation | Prevented by stop-gradient + EMA teacher, VICReg, or SIGReg | Screened on 2 Dec; not our bottleneck | [04](04-jepa.md) |
| SIGReg (LeJEPA) | Push embeddings towards an isotropic Gaussian | One regulariser on random 1-D projections | Removes stop-gradient and teacher | [04](04-jepa.md) |
| LP-FT | Train the head with the backbone frozen, then fine-tune gently | Two phases, low backbone lr | Explains the dip in J1-z's score when the encoder is unfrozen at epoch 337 | [04](04-jepa.md) |
| Cross-fitting | Predictions for training rows come from models that never saw them | 5 folds | Lets a stack learn from honest predictions | [02](02-stacking-and-ensembles.md) |
| In-context learning | The model reads training rows as context and predicts without gradient steps | One forward pass | How TabICL/TabPFN use our 1,647 species | [03](03-foundation-models.md) |
| Synthetic priors | Pretraining on tables drawn from random causal models | Millions of tables | Where TabICL's outside information comes from | [03](03-foundation-models.md) |
| Time-series foundation models | Chronos (value tokens), TimesFM (patches, decoder), MOMENT (masked patches), Moirai (any-variate, distributions) | Token type × what is hidden | Template for a time axis | [11](11-sequence-graph-and-bert-lessons.md) |
| BERT lessons | More data beats a cleverer objective; dense signal (ELECTRA); group masking (SpanBERT); fine-tuning needs care; continued pretraining helps | — | Sets the priority on new data and on adapting TabICL | [11](11-sequence-graph-and-bert-lessons.md) |
| Compute estimate | FLOPs ≈ 6 × parameters × tokens, corrected by a fixed per-step overhead | Two-number timing model: time per step = a + b × work | Small models are overhead-bound: measure | [05](05-compute.md) |

---

## 6. Decisions and open questions (C6)

| Item | Decided by | When | Why | Pending |
|---|---|---|---|---|
| Stay on Windows; one machine and device per comparison | João | 2 Dec | Comparable numbers | — |
| Retrain E0 on seeds 42–46, last epoch | Claude proposed, João approved | 2 Dec | Same code and machine as every arm | — |
| Verdict rule (seed-averaged, paired bootstrap, ±0.025) | Claude proposed, João confirmed | 3–4 Dec | Pre-registration before results | — |
| Test scored only once, at the end | Claude proposed, João accepted | 3 Dec | Keep test honest | Which arms go to test |
| Diogo gives direction and domain knowledge, not approval | João | 4 Dec | — | — |
| D1 = 4 Dec export with AmP labels; on hold | Diogo (labels); meeting (hold) | 4 and 10 Dec | More D0 experiments first | Which D0 experiments come first; email to Diogo unsent |
| Stacking without skip connection, predictions only | João | 10–11 Dec | `ST-tabicl` drifted back to E0 | — |
| TabDPT in its own env (`deb-dpt`), float32 | João approved install | 11 Dec | Dependency conflict; no FlashAttention on Windows | — |
| 20-input stack not run | Pre-registered rule | 12 Dec | TabICL+TabPFN-3.5 tied | — |
| Taxonomic 1-NN as an arm, train-only CV | João | 12 Dec | Diogo's CV pooled train and validation | Relative-mean arm (F10) |

---

## 7. Figures

| File | What |
|---|---|
| [figures/synthesis-forest.svg](figures/synthesis-forest.svg) | Every arm's gap to E0 with 95 % CI, grouped by information channel |
| [figures/synthesis-taxon-level.svg](figures/synthesis-taxon-level.svg) | E0, TabICL and the 1-NN by closest relative in training |
| [figures/synthesis-idea-map.svg](figures/synthesis-idea-map.svg) | Ideas by cost and by whether they bring new information, marked by status |
| [figures/synthesis-timeline.svg](figures/synthesis-timeline.svg) | The session, 2–12 December |
| [figures/principle.svg](figures/principle.svg) | The three information channels |
| [figures/e1-j1-lpft.svg](figures/e1-j1-lpft.svg) | E1 (frozen z) and J1 (LP-FT) |
| [figures/gradient-flow-e0-e1-j1.svg](figures/gradient-flow-e0-e1-j1.svg) (TikZ: [.tex](figures/gradient-flow-e0-e1-j1.tex)) | E0 vs E1 vs J1: stage 1 T-JEPA pretraining, then values, gradients and weight updates per arm; J1's unfreeze at epoch 337 as a time strip; parameter counts from the seed-42 checkpoints; the same 1,647 × 34 table under all three. Generated from [specs/gradient-flow-e0-e1-j1.yaml](figures/specs/gradient-flow-e0-e1-j1.yaml) with the `ml-architecture-figures` skill; counts in `figures/specs/counts/` |
| [figures/stacking.svg](figures/stacking.svg) | Cross-fitted stacking, with and without the traits path |
| [figures/correction-prior.svg](figures/correction-prior.svg) | Correction-only head with the masked-parameter prior |
| [figures/combined-tjepa.svg](figures/combined-tjepa.svg) | Combined T-JEPA with row, time and tree axes |

Data charts are rendered from the bundle by `python -m project_code.report.synthesis_figures`.

**Hinsight.** The taxonomic 1-NN is the session's clearest illustration of the
difference between *having* information and *using* it. The tree carries
information about DEB parameters (F7: congener means near E0's level), yet a
model that copies one relative scores 0.50 worse than E0, because one species'
parameters are mostly that species' own noise. Information has to be pooled
before it can be used: means over relatives, or a learned weighting, are the
next test, not a bigger model.
