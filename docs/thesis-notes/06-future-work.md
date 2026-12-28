# Future work: what is left, why, and in what order

**Purpose.** Thesis-ready notes on the directions that were proposed but not run
during the working session of 2–11 December 2026, each argued from first
principles (Why), with a concrete procedure (How) and the expected outcome and
decision it settles (What). Ends with the ordered recommendations of 11 December.

**Thesis chapter.** Chapter 7, Conclusions and future work. Some items (D1,
fine-tuning) also feed Chapter 4 (data and protocol) and Chapter 6 (discussion).

**Sources.** Session transcript of 2–11 December 2026 (extraction notes 1–6 and
the session's results log, outside the repo); [next-steps.md](../next-steps.md),
[open-questions.md](../open-questions.md), [d1-plan.md](../d1-plan.md),
[evaluation-protocol.md](../evaluation-protocol.md) (pre-registrations and
results log), [pretraining-data-options.md](../pretraining-data-options.md),
[insights-2026-12-10.md](../insights-2026-12-10.md) (exploratory), commit log of
branch `codex/training-readiness` up to `39b5e150`. References:
[references.md](references.md). Decisions: [07-decisions-log.md](07-decisions-log.md).

**Status of everything below.** Proposed, not pre-registered, not run, unless
stated. João decides; Diogo gives direction and domain knowledge. Numbers are
validation numbers on D0 (353 species); the test split has never been scored.
Labels used: **[measured]** a protocol result in the results log;
**[exploratory]** a descriptive analysis without a verdict; **[estimate]** a
guess made in the session, not measured.

---

## 0. The principle that organises this chapter

A model can only use information that reaches it by three routes: its **inputs**,
its **training rows** (with their labels), or its **pretraining**. Rearranging a
model (stacking, unfreezing, a different self-supervised objective on the same
table) changes how existing information is used; it cannot add any. The D0
evidence fits this reading:

| Kind of change | Arms on D0 | Result against E0 (seed-averaged gap, 95 % CI) |
| --- | --- | --- |
| Same table, re-encoded (T-JEPA z) | E1, E1-noreg, E1-z, J1, J1-z | All tie (−0.001 to +0.022) [measured] |
| Same table, stronger recipe | LightGBM, RealMLP | Tie with E0 (+0.026, +0.023), worse than TabICL [measured] |
| Routing of a foundation model's output | ST-tabicl, ST-tabicl-only, E0+TabICL | Never better than TabICL (+0.029 worse; +0.001 tie; +0.007 tie) [measured] |
| Outside information (pretraining on millions of synthetic tables) | TabICL, TabPFN v2, TabPFN-3.5 | Better: −0.045, −0.037, −0.049 [measured] |

Remaining gains should therefore come from **new information**: more species
(D1), new kinds of input (phylogeny), labels of other species (a parameter
prior), or knowledge encoded in a simulator. "Routing" ideas are still worth
running when they are nearly free or when they build the instrument that new
information is tested with. Two further constraints shape every item:

- **Resolution.** With 353 validation species, the paired species bootstrap
  separates only gaps above about ±0.025 (median CI half-width 0.033
  [exploratory]). Most single-trick ideas were expected to move logQ by
  0.01–0.02 [estimate]; they would read "tie" whatever their real effect. D1's
  ~1,100 validation species would bring this to about ±0.017 [estimate].
- **Shared difficulty.** Per-species errors of all 17 scored arms correlate at
  mean r ≈ 0.91 (first principal component 91 %) [exploratory]: the species
  decides most of the error, not the method. Far-from-training species and the
  abj maturity parameters dominate E0's error.

---

## 1. Free average of TabICL and TabPFN-3.5 (and possibly TabDPT)

**Done 12 Dec:** pre-registered (`9fbc7162`) and scored (`e37d3e4e`). The average ties TabICL
(−0.0065 [−0.0147, +0.0016], lower on all 9 parameters, 5/5 seeds), so the 20-input stack
is not run. The reasoning below is kept as written before the result.

**Why.** An average of two models can only gain where their errors point in
opposite directions. Because logQ is a mean of |log error|, the triangle
inequality gives |(a + b)/2| ≤ (|a| + |b|)/2 for every species and parameter:
the averaged arm scores at least as well as the midpoint of the two arms, and
better only through cancellation. On D0, E0+TabICL scored 0.763 against a
midpoint of 0.779 (cancellation 0.016), not enough to beat TabICL (it needed
0.023) [measured]. TabPFN-3.5 ties TabICL (−0.0043 [−0.0204, +0.0117]) and is
the newest foundation model run. The average is the cheapest test of whether the
two foundation models make different mistakes. The prior expectation is low:
TabICL's and TabPFN v2's per-species errors correlate at 0.97, and their average
was only 0.002 better than TabICL [exploratory].

**How.** No training. Per seed s, the arm's prediction is the equal-weight mean,
in log-parameter space, of TabICL's and TabPFN-3.5's seed-s predictions (weights
fixed at ½, not tuned), exactly as `E0+TabICL` is defined in
[`configs/arms.json`](../../configs/arms.json) (`{"average": [...]}` in
[`compare_arms.py`](../../project_code/evaluate/compare_arms.py)). Pre-register
before scoring, with TabICL as the reference. TabDPT is a separate question: João
chose to run TabDPT only as the stacked arm `ST-tabdpt-only`, so its validation
predictions sit unscored in `results/ST/tabdpt-oof/seed-*/oof.csv`. Adding it to
the average needs an explicit decision first (and a TabDPT arm definition).

**What.** Minutes of CPU. If the average is not better than TabICL, a
20-input stack (both models' predictions into the MLP) has nothing to learn and is
not run; this was the order agreed on 11 December (TabPFN-3.5 alone, then the
average, then a stack only if the average wins). If it is better, it becomes the
reference for later arms.

---

## 2. Correction-only head on TabICL

**Why.** Two stacking arms showed what an MLP does with a strong model's
predictions. With the 34 traits as well (`ST-tabicl`, 44 inputs), it partly
re-learned its own weaker, E0-like answer and ended worse than TabICL (+0.0289
[+0.0051, +0.0524]). Without the traits (`ST-tabicl-only`, 10 inputs) it can
only copy TabICL, and it ties it (+0.0008 [−0.0205, +0.0221]) [measured]. A
stack is therefore an instrument, not an improvement. To test any new input
(a parameter prior, z from outside species, phylogeny) fairly, the instrument
must not be able to lose TabICL's answer. A head that predicts only a small
correction has that property by construction.

**How.** Output = TabICL's out-of-fold prediction + δ(inputs), where δ is a small
MLP whose last layer starts at zero and carries an L2 penalty pulling δ towards
zero. Inputs: TabICL's 10 predictions, plus the candidate new input in later
arms. Training features are the existing cross-fitted predictions
(`results/ST/tabicl-oof/seed-*`), so no TabICL refit is needed. The penalty
weight and any early stopping are chosen on an inner split of the 1,647 training
species, never on validation. This is Claude's reading of João's "should we try
reg?" (11 December): the T-JEPA regulariser has nothing to act on inside TabICL,
so "reg" became a regularised head. About 1 h on CPU for 5 seeds [estimate].

**What.** On its own the head should tie TabICL; that confirms the instrument.
"Worse" would point at the MLP recipe or the noisier out-of-fold training
features (they come from TabICL fitted on 80 % of the training species, while
validation features use 100 %). The head is the base for item 3.

**Result (15–16 December, note [13](13-tree-arms-and-figures.md) §3).**
`ST-tabicl-corr` ties TabICL (−0.0002 [−0.0009, +0.0006]) and beats E0
(−0.0452 [−0.0820, −0.0103], scored for the figures). Held-out error was lowest
after one epoch for every λ, so the head barely moved: TabICL's predictions alone
hold no learnable correction. Since 16 December, epoch 0 (no correction) is a
selection candidate; under that rule 4 of the 5 committed seeds would have kept
TabICL's answer unchanged.

---

## 3. Masked-parameter prior ("JEPA on the outputs"), used with LP-FT

**Why.** TabICL fits each of the 10 outputs separately, so nothing forces its
10 guesses for one species to be mutually consistent. DEB parameters are not
independent: body-size scaling, the κ-rule and the maturity levels of abj species
constrain which combinations occur. That joint structure lives in the parameter
vectors of other species, which the 34 traits do not carry. The ~3,211 AmP
species outside `init_net` (3,117 of them with model types std/abj/stx) have
fitted parameters, so with the 1,647 training species about 4,700 parameter
vectors are available. This is new information of the "labels of other species"
kind. Its error target is also where the error is: abj species carry 54.5 % of
E0's logQ, and E_Hj alone 27 % [exploratory].

**How.**
1. Pretrain a small network on parameter vectors only (no traits): hide some of
   the 10 parameters and predict them from the rest, as T-JEPA does with trait
   tokens. A latent-target variant (predict an embedding of the hidden
   parameters, decode later) was folded into the same idea; it may ignore AmP
   fitting noise better than predicting raw values.
2. Use it as the head on TabICL's 10 out-of-fold predictions, on top of the
   correction-only head of item 2, with LP-FT: frozen first, then unfrozen at a
   low learning rate. João accepted LP-FT for any future unfreezing on
   11 December ("seems reasonable"): a fresh head sends large random gradients
   into pretrained weights unless it is trained first (Kumar et al. 2022).
3. Leakage: exclude validation and test species by name, binomial, hybrid and
   synonym before pretraining, with a frozen exclusion list
   ([pretraining-data-options.md §2](../pretraining-data-options.md)).
4. Compare with the correction head alone and with TabICL; a second comparison
   arm, "outside species as extra TabICL context", answers the same question by
   a different route.

**Caveats.** (1) Label shift: the outside species carry AmP's own values, while
D0's targets were recalibrated in Diogo's article. Scored against D0's targets,
AmP's values reach logQ 0.374 (training) / 0.383 (validation), up to 0.68 on
E_Hj [measured locally, see [d1-plan.md](../d1-plan.md)]. A prior learned from
AmP values may pull D0 predictions towards AmP's calibration. This argues for
running the prior on D1, where labels are AmP values for every species.
(2) Targets are partly missing (E_Hj only for abj; s_M missing for some abj).

**What.** CPU, low effort. Expected at best a small gain concentrated on
parameters that TabICL gets wrong together (abj maturity levels); a tie means
TabICL's guesses are already consistent, which is also informative.

---

## 4. Fine-tuning TabICL

**Why.** TabICL is the bar on D0. It is used frozen: it reads the training
species as context and predicts in one forward pass, with no weight updates.
Fine-tuning would adapt its weights to DEB data, but by the principle of §0 it
adds no information beyond the same 1,647 labelled rows; it can only use them
differently. One warning: 28.5 M weights against 1,647 species overfit easily.
Mitra, the one foundation model that fine-tunes by default (50 steps), tied E0
and was five times noisier across seeds than TabICL (seed sd 0.0063 against
0.0012) [measured], but we never ran it frozen, so this does not show that
fine-tuning caused either (corrected 28 December).

**How.** tabicl 2.2.0 ships `FinetunedTabICLRegressor` (`tabicl/_finetune`, read
in the session): episodic training where each split of the training rows uses
80 % as context and 20 % as queries (`finetune_ctx_query_ratio` 0.2), early
stopping on 10 % of the training rows (`validation_split_ratio` 0.1, so our
validation species stay untouched), switches to freeze the column, row and
in-context blocks (`freeze_col`, `freeze_row`, `freeze_icl`), defaults
`epochs` 30 and `lr` 1e-5. It fits one output at a time, so one arm is 10
fine-tunes per seed, 50 in all (João: "that is awful"). That limit belongs to the
wrapper, not the model: one shared set of weights could serve all outputs, but
the target also enters the column block, so each output needs its own forward
pass ([03](03-foundation-models.md); corrected 28 December). A runner and a draft
pre-registration for D1 exist since 28 December
([d1-plan.md](../d1-plan.md#draft-not-approved-tabicl-read-at-its-median-and-fine-tuned)).
Ablations planned in [next-steps.md](../next-steps.md):

| Ablation | What is trained | Question |
| --- | --- | --- |
| T1 | Nothing in TabICL; its 512-d row vectors feed our MLP | Is its representation useful to our head? (needs cross-fitting: the column embedding is target-aware) |
| T2 | Decoder only | Cheapest adaptation |
| T3 | Last in-context blocks, or LoRA adapters | Partial fine-tuning |
| T4 | Frozen, then all weights at a low learning rate (LP-FT) | Full two-stage fine-tuning (arm `TFM-tabicl-ft` with package defaults is the simplest version) |
| T5 | T-JEPA-style continued pretraining of the column and row stages (~1.3 M weights) with an EMA target, in-context stage frozen; then T1–T4 | Does self-supervised domain adaptation help a foundation model? |

A stack on a fine-tuned TabICL (option C of 10 December) only if T4 beats TabICL.
T5 ranked last of five ideas on 11 December: it shifts the row stage's outputs
and unbalances the in-context stage (LP-FT again), adds rows but not new
features, and needs a custom training loop (days of work).

**What.** GPU, medium effort. Expected tie or worse on D0; the case is stronger
on D1, where 3× more labelled species make adaptation less risky.

---

## 5. D1: the 4 December AmP export (on hold)

**Why.** Every D0 result points at data, not architecture: E0's error doubles
from the validation quartile nearest the training species to the farthest one
(0.47 → 1.02) [exploratory], and only outside information beats E0. D1 has about
3× as many species, brings neighbours to far validation species (indicative 5-NN
distance of the farthest quartile 1.22 → 0.88 [exploratory]) and adds taxa D0
under-represents (2,057 fish, 1,233 mammals among the new species).

**How (design in [d1-plan.md](../d1-plan.md), decided 11 December).**
- D1 is the export on its own (7,473 rows), with **AmP's own parameter values as
  labels for every species**, old D0 species included (Diogo's email of
  4 December). D0 and D1 results are not comparable; E0 is rerun on D1.
- Keep DEB model types std, abj, stx; drop 15 exact duplicates (renamed old
  species) and 2 empty old-validation rows.
- Old species keep their D0 split; new species are split 70/15/15, grouped by
  binomial and synonym, stratified by class × DEB model, with strata under 7
  species pooled per model type; the split is committed once before any D1 run.
- Inputs: T-JEPA is mask-aware (a missing input is a hidden token, never in the
  context or a target, left out of z); LightGBM and the foundation models take
  NaN natively; E0's MLP gets imputed values plus missingness indicators.
  s_M is masked for the 382 abj species without a metamorphosis prediction.
- Endpoints pre-registered: primary, all D1 validation species (~1,100);
  secondary old validation, new validation, and the far quartile of old
  validation species (fixed now, ~88 species).
- Arms in order: D1-E0-old, D1-E0 (the new reference), D1-TFM, D1-c (T-JEPA
  pretrained on all D1 inputs, head on old labels only), D1-d (pretraining plus
  all labels). D1-d against D1-E0 is the key thesis comparison: once labels are
  plentiful, does T-JEPA add anything?

**What.** On hold from the 10 December meeting until more D0 experiments were
done; they are (the tree arms and correction head of 15–16 December, note 13;
none beats TabICL). João sent the email with the D1 questions (10–14 in
[open-questions.md](../open-questions.md)) on 16 December 2026; D1 starts after
the reply from Diogo and Gonçalo.

---

## 6. Phylogeny as input

See also [10-data-structure-and-jepa.md](10-data-structure-and-jepa.md) (12 Dec): species
sit between a table and a graph; the tree as plain columns for TabICL is the cheapest test
before a tree-aware T-JEPA. A pairing task ("sister or cousin?") with close-relative
negatives is a cheap tree-based pretraining task
([11 §5](11-sequence-graph-and-bert-lessons.md)).

**Why.** The 34 traits say nothing about ancestry, and ancestry carries much of
the signal: different species of one genus are almost as similar in their DEB
parameters (median |ln ratio| 0.43) as strains of one species, against 1.47 for
random pairs [exploratory, overlap check of 3 December]. Only 9 classes have
their own one-hot column; the 13 validation species in `class_other` average
error 1.45 against 0.70 [exploratory]. An encoding of the phylogeny is new input
information, and Diogo was asked for a recommended encoding (question 3).

**How, cheapest first.**
1. Taxonomy columns (phylum, class, order, family) from AmPtool's Catalogue of
   Life / ITIS / WoRMS identifiers.
2. Phylogenetic eigenvectors: principal components of a phylogenetic distance
   matrix between species (the source tree is not yet chosen).
3. Graph-JEPA on the tree (Skenderi et al.): species as leaves, shared ancestry
   as edges; predict the embedding of a hidden subtree from a visible one. Later,
   only if 1–2 help.
Test through the correction head (item 2) or as extra TabICL columns.

**Result for step 1 (15–16 December, note [13](13-tree-arms-and-figures.md)).**
The pooled relatives' mean alone (`BL-relmean`) is worse than E0 (+0.1455
[+0.0809, +0.2093]); as 11 extra TabICL columns (`TFM-tabicl-taxo`) it ties
TabICL (+0.0070 [−0.0166, +0.0305]). The tree is information, but not new
information for a model that sees the 34 traits. Steps 2–3 would need a reason
to expect more than taxonomy columns give, for example far species or rare
classes under a genus-grouped split.

**What.** Expected gains on rare classes and far species. Risk to report: D0's
validation mostly measures filling in species from genera already seen in
training, so taxonomy may raise validation scores more than it would help on new
clades. Report per class and consider genus-grouped splits.

---

## 7. Trait-only species from outside databases as unlabelled data

**Why.** JEPA-style pretraining earns its keep when unlabelled rows far
outnumber labelled ones. Within AmP every species is labelled (it has fitted
DEB parameters), so the truly unlabelled rows are species in trait databases
without a DEB fit: AnAge, the Amniote life-history database, PanTHERIA,
AmphiBIO, ReptTraits, AVONET, FishBase and SeaLifeBase, about 100–150 k unique
species in all [estimate from [pretraining-data-options.md §1.3](../pretraining-data-options.md)].

**How.** Mask-aware T-JEPA pretraining
([pretraining-data-options.md §3](../pretraining-data-options.md)): each table
fills 3–6 of the 14 tokens, none gives `Wwp`, `d_V` or Köppen climate, so those
tokens are always hidden. Resolve names to accepted taxon ids, freeze the
exclusion list of validation and test species, transform with the E0 scaler.
Licences differ (FishBase is CC BY-NC).

**What.** Gated: the research note recommends going to external tables only if
pretraining on more AmP species first shows a gain. Two limits: the trait
definitions differ from AmP's (maximum longevity against AmP's `am`), so the
rows come from a shifted distribution; and ~10⁶ tokens support only small
encoders by the ~20 tokens-per-parameter rule of thumb (order of magnitude only
for tables) [estimate]. The literature on tabular SSL gives weak, indirect
support for gains at this scale.

---

## 8. Cross-domain, column-agnostic encoder with LeJEPA

Stocks and sensors are time series, not exchangeable tables: the encoder needs a time axis
(or lag features) and forward-in-time splits. Design sketch with one attention axis per
structure in [10-data-structure-and-jepa.md](10-data-structure-and-jepa.md). Existing
time-series foundation models (Chronos, TimesFM, MOMENT, Moirai) and design lessons from
BERT (separate value from column identity; dense per-cell signal) are in
[11-sequence-graph-and-bert-lessons.md](11-sequence-graph-and-bert-lessons.md).

**Why.** João's goal (11 December): a pretraining framework useful beyond
species, for stock prices, machine sensors or genetic data. What can transfer
across such domains is **procedure** (skew, heavy tails, monotone relations,
interactions, missingness), not content. TabICL already brings a strong
procedure; that is its 0.045 lead. Our T-JEPA cannot transfer at all: it has 14
fixed tokens with per-column embeddings. LeJEPA (Balestriero & LeCun 2025)
replaces the EMA teacher, stop-gradient and predictor with one regulariser,
SIGReg (λ = 0.05; Epps–Pulley tests on random 1-D projections; by Cramér–Wold, if
every projection is Gaussian the embedding distribution is an isotropic
Gaussian, so it can neither collapse nor shrink to a few dimensions). One knob
instead of many makes pretraining cheaper to tune.

**How.**
- Column-agnostic encoder: each cell is a token carrying its value and its column
  identity (a name embedding or value statistics), as TabICL and TabDPT do.
- Corpus: a subset of OpenML (João: "we can use a percentage of" TabDPT's 123
  datasets; four tables hold ~70 % of its ~32 M rows, so sample by table, not by
  row), T4 (~3–4 M tables), possibly TabLib (627 M tables, 69 TiB, access needs
  permission). Check the corpus for AmP-derived tables first (about half of
  TabDPT's list was not readable in the session).
- Views for LeJEPA on tables would be column subsets: untested; LeJEPA's
  evidence is on images only.
- Evaluate on DEB and 2–3 other domains against TabICL and TabDPT.
- Compute: tokens per epoch × ~8 × parameters gives FLOPs; a two-number timing
  model (time per step ≈ a + b × work) fitted from 2–3 one-minute runs on the
  3090 replaces throughput guesses. A ~10 M-parameter encoder on ~30 M tokens
  for 50 epochs is ~1.2 × 10¹⁷ FLOPs, 3–10 h [estimate]; TabICL-scale
  pretraining would take 120–370 days on the 3090 [estimate].

**Risks.** It competes with well-funded teams and will likely still lose to
TabICL on DEB. Used as a frozen z from our 34 traits it would hit E1's wall; it
pays off only with in-context learning from labelled rows, which TabICL already
does. On D0, SIGReg restored the effective rank of z (~28) but the probe got
worse (0.505 against 0.483) [measured in the pretraining screen]: fixing collapse
is not the same as adding information. The publishable question is "does
LeJEPA-style pretraining across tables give an encoder that transfers, and
where?".

**What.** Scope as a possible second part of the thesis, agreed with Diogo,
after D0 and D1. A research note first.

---

## 9. DEB species simulator (simulation-based inference)

**Why.** Real data are limited (D1 ~5,250 training species); a simulator gives
unlimited species whose parameters and traits obey DEB theory exactly. That is
the only route to pretraining data at a useful scale that carries DEB knowledge.
Because simulated species come with exact labels, the natural objective is
supervised (learn traits → parameters, i.e. simulation-based inference), not
self-supervised. The risk moves from data volume to **realism**.

**How.** Draw parameter vectors from realistic distributions (AmP fits per class
and model type, with their correlations); compute `ab`, `am`, `Wwb`, `Wwp`,
`Wwi`, `Ri` with the DEB equations AmP uses for implied properties; add
measurement noise; draw climate, habitat and food from observed class-conditional
distributions. The forward model lives in DEBtool (MATLAB), which is not on the
PC; porting or bridging it is weeks of work. Generating 40 M species would take
hours on 16 cores [estimate].

**What.** "Think first" since the 3 December meeting. A design note after D1;
build only if D1 hits AmP's noise ceiling (fitting noise in the labels).
Validate on real D1 species to measure the sim-to-real gap.

---

## 10. Continued pretraining of TabICL with synthetic DEB species

**Why.** A foundation model knows only what its pretraining generator can
produce. TabICL, TabPFN and Mitra were all pretrained on synthetic tables made on
the fly by a prior (random causal graphs, random MLPs, tree functions); none was
trained on a downloadable dataset, and their priors know nothing of allometric
scaling or the κ-rule. TabICL is the one that ships its generator
(`tabicl.prior`: graph-SCM, MLP-SCM, tree-SCM) and its training loop
(`tabicl.train`), under BSD-3. Adding a DEB simulator (item 9) to that mixture
would teach the in-context learner DEB structure without changing how it is
used.

**How.** Continue pretraining from the released checkpoint on a mixture of
TabICL's own prior and simulated DEB tables (the mixture limits forgetting of
the general prior); evaluate frozen, as now, against TabICL. TabPFN has no
public generator (unofficial: nanoTabPFN, PriorForge); Mitra has none runnable.

**What.** Depends on item 9. Compute is the main uncertainty: TabICL's own
pretraining took about 24.5 H100-days (MegaTabICL paper, not peer-reviewed) or
about 20 days on 3 A100s (original paper), so only a short continuation is
feasible on the 3090. Risks: forgetting the general prior, and the simulator's
realism gap.

---

## Other items noted in the session (lower priority)

- **TabPFN 4** on D0 and D1 once its open weights are released (João expected
  January; not verified).
- **TabICL + z**: 34 traits against 34 traits + 64 z as TabICL columns; seconds on
  the GPU on D0, mainly meaningful after pretraining on D1.
- **T-JEPA masking screen** (`block`, `weighted` targets;
  [e1-masking-screen.md](../e1-masking-screen.md), commit `802fc051`): designed,
  not run; the design itself predicts effects below resolution.
- **Keeping exact trait values in z** (reconstruction loss next to the JEPA
  loss; numeric embeddings; [REG]-token pooling): for D1 pretraining.
- **k-fold CV by species** (grouped by binomial, test untouched): the only way to
  tighten the ±0.025 resolution on D0 (~4–5 h compute per arm [estimate]).
- **Early stopping on an inner training split** for 98-input arms: a recipe
  change to decide before new runs.

---

## 11. Recommendations (11 December 2026, latest session summary)

Ordered as in the session's final recommendations table. Status on 11 December:
`TFM-tabpfn35` scored (ties TabICL, beats E0); `ST-tabdpt-only` scored (ties TabICL
and `ST-tabicl-only`, beats E0). Step 1 is done. Step 2 done 12 Dec: the TabICL+TabPFN-3.5
average ties TabICL (−0.0065 [−0.0147, +0.0016]), so the 20-input stack is not run.
12 Dec: Diogo's taxonomic 1-NN scored as an arm (worse than E0, +0.5012); the
next tree test is a relative-mean baseline (pooling over relatives). The full
ideas ledger with why each might or might not work is in
[12-session-synthesis.md §4](12-session-synthesis.md#4-ideas-ledger-c3).

| # | What | Why | How |
| --- | --- | --- | --- |
| 1 | Finish and score TabDPT (`ST-tabdpt-only`) and TabPFN-3.5 | Close the arms already pre-registered: does real-table (TabDPT) or newer synthetic (TabPFN-3.5) pretraining beat TabICL? | Score against TabICL, `ST-tabicl-only` and E0 with the fixed rule; results-log rows; rebuild figures and dashboard |
| 2 | Free average TabICL + TabPFN-3.5 (+ TabDPT) | Costs nothing; tests whether two foundation models make different errors before building any stack | Equal ½ weights in log space per seed, pre-registered before scoring, reference TabICL (§1) |
| 3 | Correction-only head | Builds the instrument that cannot lose TabICL's answer, so new inputs can be judged | TabICL OOF prediction + zero-initialised, L2-penalised MLP correction; inner-split choices; CPU (§2) |
| 4 | Masked-parameter prior on top of the correction head (LP-FT) | Brings new information (other species' parameter vectors) to make TabICL's 10 separate guesses consistent | Pretrain on parameter vectors with masking; frozen then unfrozen head; leakage exclusion (§3) |
| 5 | Decide which D0 experiments precede D1 (**done** 16 Dec: tree arms and correction head, note 13) | The 10 December meeting put D1 on hold until "more D0 experiments", without naming them | Record the list in [next-steps.md](../next-steps.md); link [d1-plan.md](../d1-plan.md) there and in [evaluation-protocol.md](../evaluation-protocol.md) |
| 6 | Run D1 | The step that can add information D0 cannot; tests "data, not encoder" | Email sent by João on 16 Dec; after the reply: D1-E0-old → D1-E0 → D1-TFM → D1-c → D1-d (§5) |
| 7 | Phylogeny as input | New input information that the 34 traits lack; Diogo's question 3 | Taxonomy columns, then phylogenetic eigenvectors; Graph-JEPA later (§6) |
| 8 | Scope the cross-domain encoder | João's goal of a framework for other domains; a possible second thesis part | Research note; agree scope with Diogo; LeJEPA, column-agnostic encoder, OpenML subset (§8) |
| 9 | DEB simulator "think first" note | Only route to large, DEB-aware pretraining data; realism is the risk | After D1; design the sampler and the DEBtool bridge before building (§9, §10) |

**Principle behind the order** (synthesis of the session's stated rules: "ordered
by information per hour", 3 December; "each step sets the bar for the next",
9 December; "routing versus new information", 11 December):

1. **Finish what is running before starting anything new**, so every later
   reading is against a settled reference (step 1).
2. **Free and cheap checks before builds.** An average costs no training; a stack
   is built only if the average shows the models disagree (step 2).
3. **Build the instrument before the experiment.** The correction head comes
   before the prior so that a tie or gain of the prior can be read cleanly
   (steps 3–4).
4. **New information over new routing.** Routing ideas sit early only because
   they are nearly free on D0 and close it; the remaining expected gains come
   from new information, in order of cost and risk: other species' labels
   (step 4), more species (step 6), new inputs (step 7), outside corpora
   (step 8), a simulator (step 9).
5. **Decisions before commitments.** D0's close-out list is written down (step 5)
   before D1 starts, and D1 runs before the long research bets (steps 8–9),
   whose payoff depends on what D1 shows.
