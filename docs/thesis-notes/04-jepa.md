# Thesis notes 04 — JEPA: self-supervision, our T-JEPA arms and what they taught us

**Purpose.** From first principles, everything about joint-embedding predictive architectures
(JEPA) the thesis needs: the idea, our tabular version (T-JEPA), the D0 arms, why they did not
beat the MLP baseline, collapse, fine-tuning (LP-FT), related literature, and open JEPA ideas for
the foundation-model stack. Each topic answers **Why / How / What**.

**Thesis chapters.** Ch. 3 (Tabular ML / self-supervision: §1, §6–8); ch. 5 (Models: §2, §4,
§5); Discussion (§3, §9, §10).

**Sources.** Working session of 2–11 December 2026 on the training PC (branch
`codex/training-readiness`). Numbers checked against [evaluation-protocol.md](../evaluation-protocol.md)
and the `summary.md` files in [`results/comparisons/`](../../results/comparisons/); encoder
diagnostics from the J arms' `joint-traces.csv`. Linked, not copied:
[e1-tjepa-design.md](../e1-tjepa-design.md), [e1-anticollapse-research.md](../e1-anticollapse-research.md),
[e1-masking-screen.md](../e1-masking-screen.md), [joint-vs-frozen-training.md](../joint-vs-frozen-training.md),
[pretraining-data-options.md](../pretraining-data-options.md), [`configs/j1_lpft.json`](../../configs/j1_lpft.json).

**Conventions.** logQ = mean over the 9 DEB parameters of mean |ln(predicted/true)| (lower is
better; 0.80 ≈ typical error factor e^0.8 ≈ 2.2); 10 network outputs convert into 9 parameters.
Seeds 42–46; "seed-averaged" = the five seeds' predictions averaged in log space, then scored.
Verdict *better* only if the 95 % paired species-bootstrap interval (10,000 draws, 353 validation
species) lies below zero; *tie* if it contains zero; one split resolves about ±0.025. Marks:
**[est.]** estimate, **[unverified]** not checked in the primary source, **[memory]** stated from
memory in the session.

---

## 1. Self-supervised learning and JEPA

### Why
Learning to predict DEB parameters splits into two jobs: *describing the inputs* (which traits
co-vary, what a typical species looks like) and *mapping that description to the outputs*. The
first job needs no labels. If unlabelled rows far outnumber labelled ones, the description can be
learned from the unlabelled rows, and the scarce labels are spent only on the mapping. That is
the whole promise of self-supervised learning (SSL): **label efficiency**. Its power comes from
information the labelled set does not contain — more rows, other tables, other domains.

### How: three families of SSL
| Family | Learning signal | Weakness |
|---|---|---|
| Reconstruction (MAE; TabDPT's masked-value objective) | Hide part of the input, predict its **raw values** | Spends capacity on unpredictable detail (pixel noise) |
| Contrastive / self-distillation (SimCLR, DINO, BYOL) | Two augmented views of one sample must agree | Needs hand-made augmentations and many views |
| **JEPA** (LeCun 2022; I-JEPA, Assran et al. 2023) | Hide part of the input, predict the **representation** of the hidden part from the visible part, in a learned latent space | Both sides are learned, so a trivial solution (collapse) exists — section 4 |

**Predicting representations vs values.** A JEPA predictor never outputs a pixel or a trait
value: a *target encoder* turns the hidden part into a vector, and the predictor must match it.
Because the target is learned, the model can drop what is unpredictable and keep what the context
determines. **Why it was invented for images:** a pixel carries little meaning and much noise, so
reconstructing pixels wastes capacity on texture. Predicting in latent space lets I-JEPA learn
semantic features without augmentations: ViT-H on ImageNet in under 72 h on 16 A100s, strong with
1 % of labels ([Assran et al. 2023](https://arxiv.org/abs/2301.08243)) **[memory]**. The family
has since spread to video (V-JEPA, V-JEPA 2), audio, graphs (section 8), tables (T-JEPA,
section 6) and language (LLM-JEPA, 2025).

### What JEPA is good for — and what it is not
- **Label efficiency:** it makes few labels go further when unlabelled data ≫ labelled data.
- **Compute efficiency vs other SSL:** a constant factor (one view instead of many augmented ones;
  maybe 2–10× **[est.]**). **Not data efficiency:** JEPA does not learn from *less* data; scaling
  still applies (section 3).
- **Its edge over reconstruction shrinks on tables:** a cell is already one meaningful number, not
  a noisy pixel, so predicting the value loses little.

### Labelled vs unlabelled in tables
"Labelled" only means a row has a value for the column being predicted; **any column can be the
label**. This is how TabICL and TabDPT pretrain without curated labels. For this thesis:
D0/D1 species are labelled (they have fitted DEB parameters); the 3,211 AmP species outside
`init_net` are also labelled but miss inputs; species from trait databases (AnAge, AVONET, …)
without DEB fits are truly unlabelled — the rows JEPA is designed for. A consequence (Levin et al.
2023 **[memory]**): when labels exist, supervised pretraining usually beats self-supervised.

---

## 2. Our T-JEPA (E1)

### Why
Test whether a self-supervised T-JEPA representation of the 34 traits, added to Diogo's MLP
(DEBNetHC, E0), improves validation logQ. Everything except the input representation is kept as
in E0, so a difference can be attributed to the representation. Full design:
[e1-tjepa-design.md](../e1-tjepa-design.md).

### How
- **Tokens.** The 34 inputs become **14 tokens**: `ab`, `am`, `Wwb`, `Wwp`, `Wwi`, `Ri` (log,
  standardised), `T_typical`, `d_V`, `metamorphosis`, `migrate_T`, plus grouped `class` (one-hot,
  10), `climate` (5), `habitat` (4), `food` (5). Grouping means a mask hides "the climate" as a
  whole, not one column that siblings would give away. Each token has its own linear layer and a
  learned feature-index embedding.
- **Encoders.** Pre-norm transformer, width 64, 2 layers, 4 heads, feed-forward 128, final
  LayerNorm; bidirectional attention across one species' traits, never across species. One
  **[REG]** token is prepended, never masked and dropped from outputs (the paper's semantics; the
  official code differs, [anti-collapse note §2.2](../e1-anticollapse-research.md)).
- **Target encoder:** an **EMA copy** of the context encoder with stop-gradient, momentum
  0.996 → 1.0 (linear); sees all 14 tokens. **Predictor:** width 32, 2 layers, 4 heads, mask
  tokens + learned positions; discarded after pretraining.
- **Masking** (official launch script): context 13.6–36.8 % of the tokens (2–5); 4 target masks
  of 15.6–62.2 % (2–9 tokens) of the rest, never overlapping the context. Loss: MSE between
  predicted and target-encoder token representations.
- **Pretraining data:** the **1,647 training species' 34 traits only** (no DEB targets, no
  validation or test rows). AdamW lr 3.6587e-4, batch 256, 300 epochs = 2,100 updates, ~5
  CPU-minutes; loss 1.41 → 0.07.
- **Downstream:** encoder **frozen**; z = mean of the target encoder's 14 output tokens
  (**64 dims**), standardised, **concatenated to the 34 raw traits** (98 inputs); DEBNetHC trained
  with the unchanged E0 recipe (batch 1, 675 epochs, CPU).
- **Controls:** E1-rand = z from the *untrained* encoder E1 seed *s* starts from (differs only in
  pretraining); E1-noreg = E1 without [REG] (screen winner, section 4).
- Size: encoder 71,104 parameters, predictor 21,824 (92,928); DEBNetHC on 98 inputs 31,454.
  Code `7c738d7d` (`project_code/jepa/`, `project_code/train/run_e1.py`); results `b45b9e2b`,
  E1-noreg `a319bba1`; protocol re-score `c6b55a06`.

### What
From [`2026-12-03-e1/summary.md`](../../results/comparisons/2026-12-03-e1/summary.md):

| Arm | MLP inputs | Per-seed logQ | Seeds better than E0 | Seed-averaged | Gap to E0 [95 % CI] | Verdict |
|---|---|---|---|---|---|---|
| E0 | 34 raw | 0.8176 ± 0.0048 | — | 0.8012 | — | reference |
| E1 | raw + T-JEPA z | 0.8261 ± 0.0068 | 1/5 | 0.8038 | +0.0026 [−0.0261, +0.0269] | tie |
| E1-noreg | raw + z, no [REG] | 0.8242 ± 0.0116 | 2/5 | 0.8002 | −0.0009 [−0.0246, +0.0181] | tie |
| E1-rand | raw + untrained z | 0.8415 ± 0.0057 | 0/5 | 0.8178 | +0.0166 [−0.0120, +0.0409] | tie |

Reading: **E1 does not beat E0.** The final-epoch gap (+0.0085, worse on 4/5 seeds) shrinks to
+0.0026 once seeds are averaged, well inside the interval. E1 beats E1-rand on every seed
(−0.0154 per seed), so pretraining is not useless — the trained z harms the MLP less than random
z — but it does not beat the raw traits alone. E1-rand fits training data better (train loss
0.206 vs 0.240) yet validates worse: 64 unstructured inputs let the MLP overfit. Removing the
two binomial-overlap validation species changes no verdict.

---

## 3. Why E1 did not help

### Why it matters
A null result is only useful if it is explained. Six mechanisms were identified in the
investigation of 3 December (scratch scripts `why_*.py`; findings summarised in the
[protocol's motivation](../evaluation-protocol.md#why-a-protocol-now)).

### How / What, mechanism by mechanism
1. **Data-processing inequality.** z = f(x) is a deterministic function of the same 34 traits
   the MLP already sees. For the chain y → x → z, I(y; z) ≤ I(y; x): z cannot carry more
   information about the DEB parameters than the traits do. Its only possible benefit is making
   existing information *easier to use* — valuable for a weak learner, not for a flexible MLP.
   And the encoder was pretrained on the same 1,647 species, so it brought no new rows either.
2. **z is redundant.** A ridge regression from the raw traits recovers z with **R² 0.96–0.97**;
   conversely z reconstructs the traits linearly with error 0.009 (standardised). Trained z
   concentrates on about 3 directions (top-3 share 93.5 % vs 64 % for random z; participation
   ratio 2.3 vs 5.8).
3. **z dominates the input.** Each z column is standardised to unit variance, so z makes up
   **86 % of the MLP's input variance**, through 8,192 extra first-layer weights, under a recipe
   tuned for 34 inputs and one species per update. Training becomes noisier: epoch-to-epoch
   jitter 0.0086 (E1) vs 0.0053 (E0); E1's val loss bottoms at epochs 100–150 and then drifts up.
4. **The final-epoch endpoint lands on noise.** E1 − E0 by endpoint: final epoch +0.0085
   (t 2.5), mean of last 100 epochs +0.0037 (t 0.9), mean of epochs 200–400 −0.0002 (t −0.07).
   Seed-averaging gains 0.0223 for E1 vs 0.0164 for E0, which explains about 70 % of the gap.
5. **The linear probe flatters z.** On the screen, a ridge probe from raw + z scored 0.483 vs
   0.495 for raw alone — a "gain" — while downstream E1 lost (0.826 vs 0.818 per seed). A linear
   probe on log-standardised traits expresses only power laws; z, out of attention, GELU and
   LayerNorm, hands it ready-made nonlinear features that the MLP learns itself. Judge a
   representation with the learner that will use it: a probe is a gate, not a forecast.
6. **Far too little data.** With Chinchilla's ~20 tokens per parameter
   ([Hoffmann et al. 2022](https://arxiv.org/abs/2203.15556)): 1,647 × 14 = 23,058 tokens for
   92,928 parameters = 0.25 tokens/parameter, **about 80× short** (supports ~1,150 parameters).
   Repeated data is worth about as much as new data only up to ~4 epochs
   ([Muennighoff et al. 2023](https://arxiv.org/abs/2305.16264)); E1 ran 300. With the 3,211
   outside species: 68,012 tokens, ~27× short. **[est.]**: a language-model rule, orders of
   magnitude only. (The 11 Dec compute notes sometimes counted 34 tokens per species; 14 matches
   the model.)

**Two-sided conclusion.** The information view: the same table cannot add facts. The scaling
view: too little data even for practice. Both point to new data, not new objectives. Claim to
defend: *pretraining beats a random encoder by about 0.015–0.022 but does not beat no encoder.*

---

## 4. Collapse and the anti-collapse screen

### Why
Both sides of the JEPA game are learned, so the loss has a trivial minimum: map every species to
the same vector and the predictor outputs it with zero error (**complete collapse**). Milder,
**dimensional collapse** keeps species apart but in a few directions (64 numbers that are mostly
rescaled copies of ~3). A falling loss proves nothing, since collapse also drives it to zero.
The seed-42 check showed dimensional collapse (effective rank 23.5 → 9.4) and no probe gain, so
the question was whether collapse, [REG] or context share limits z. Mechanisms and literature:
[e1-anticollapse-research.md](../e1-anticollapse-research.md).

### How
- **Diagnostics:** per-dimension spread of z; **effective rank** (RankMe: exp of the entropy of
  the normalised singular values; 64 = all dimensions used equally, 1 = a line); a masked ridge
  probe to the DEB targets; z → inputs reconstruction. References: raw inputs and an untrained
  encoder (a random transformer already mixes traits nonlinearly, so pretraining must beat it).
- **Screen:** 7 variants × seeds 42–44, pretraining only, **training split only** (5-fold probes;
  `validation_used: False`), commit `c140d939`, results `a77694a5`. Variants: `untrained`,
  `default`, `no-reg`, `context-30-70`, `residual-pred` (diagonal attention bias 10 in the
  predictor), `vicreg` (variance 1.0 + covariance 0.04), `sigreg` (LeJEPA-style: no EMA,
  0.95 × prediction + 0.05 × SIGReg, 256 slices, no final LayerNorm).
- **Selection rule, fixed before any result:** score = probe from raw ⊕ z; a variant earns a
  5-seed arm only if it beats `untrained` by more than twice the larger seed sd; only the best.

### What
From [e1-tjepa-design.md, screen results](../e1-tjepa-design.md#screen-results--2-december-2026)
(raw traits alone: 0.4948):

| Variant | Probe raw ⊕ z (selection) | Probe z alone | Effective rank (pooled z) |
|---|---|---|---|
| untrained | 0.4980 ± 0.0035 | 0.5302 | 24.9 |
| default (E1) | 0.4834 ± 0.0041 | 0.5071 | 11.2 |
| **no-reg** | **0.4799 ± 0.0018** | 0.5087 | 8.2 |
| context-30-70 | 0.4852 ± 0.0003 | 0.5101 | 14.1 |
| residual-pred | 0.4852 ± 0.0020 | 0.5189 | 9.3 |
| vicreg | 0.4895 ± 0.0037 | 0.5558 | 28.7 |
| sigreg | 0.5045 ± 0.0036 | 0.6050 | 27.6 |

- **Trained z uses 9–12 of 64 dimensions** (E1 on validation; 8 for no-reg), against 23–26 for
  the untrained encoder.
- **VICReg and SIGReg restore the rank (~28) but probe worse.** Rank is not what limits z.
  With ~1,650 species whose 34 traits are dominated by body size, "fixing collapse" mostly forces
  z to spread over directions the data cannot fill. Collapse squeezes variance, not all
  information (z still rebuilds the inputs).
- **Collapse is not the bottleneck; it even limits the damage**: collapsed z adds few effective
  inputs to the MLP, while random z spreads over more directions for the MLP to overfit.
- **[REG] has no effect.** Removing it gives the same or a slightly better probe (lead over
  default 0.0035, within one seed sd). Downstream, E1-noreg ties E1 (table in section 2). The
  paper's claim that [REG] is "critical" rests on one training-loss figure on one dataset
  ([anti-collapse note, Summary 3](../e1-anticollapse-research.md#summary)).
- **Masking** was later redesigned (`block`, `weighted`) but not run; masking only changes which
  functions of the same traits z encodes, so its predicted effect on E1 is below resolution:
  [e1-masking-screen.md](../e1-masking-screen.md).

---

## 5. Removing the raw traits (E1-z) and fine-tuning the encoder (J1, J1-z)

### Why
Two challenges from João and the 3 December meeting: (a) *why feed raw traits at all* — if z is
good, the MLP should work on z alone (E1-z); (b) *why freeze the encoder* — most tabular SSL
methods (SCARF, SAINT, Rubachev et al.) fine-tune end to end
([joint-vs-frozen-training.md](../joint-vs-frozen-training.md)). In J1 the head can lean on the
raw traits and ignore z; **J1-z** (João, 5 Dec) removes that escape, so pretrained and random
arms differ only in the encoder's starting weights — the cleanest test of "pretraining as a
better initialisation". All arms reuse the no-reg encoder, so the full design is a 2 × 2 × 2:
pretrained vs random × frozen (E) vs LP-FT (J) × raw + z vs z only.

### How: LP-FT
**LP-FT** (linear probe, then fine-tune; [Kumar et al., ICLR 2022](https://arxiv.org/abs/2202.10054)):
train the head on frozen features, then unfreeze the backbone at a small learning rate, because a
fresh head sends large random gradients back that distort pretrained features. (Kumar et al.:
~+1 % in distribution, ~+10 % out of distribution over full fine-tuning, on vision shift
benchmarks — a different setting; [joint-vs-frozen §1.5](../joint-vs-frozen-training.md#15-lp-ft-and-feature-distortion).)

| Stage | Epochs | Trains | Learning rate |
|---|---|---|---|
| SSL pretraining (separate run) | 300 | encoder only, no labels | 3.66e-4 |
| LP phase | 0–336 | MLP head; encoder frozen | 1.1e-4 |
| FT phase | **337–674** | head + encoder (new AdamW group, fresh state) | head 1.1e-4, **encoder 1.1e-5**, encoder wd 0 |

Config [`configs/j1_lpft.json`](../../configs/j1_lpft.json) (`unfreeze_epoch` 337,
`encoder_learning_rate` 1.1e-05; J1-z adds `"z_only": true`). The 10× smaller encoder rate
answers the update-count problem (~557k supervised updates after unfreeze vs 2,100 pretraining
updates). Frozen J1 reproduces E1-noreg to ~1e-7. Code `ad155ad2` (J1), `14090f5d` (E1-z),
`8da27863` (J1-z); ~2 h per J run on one CPU thread.

### What
| Comparison | Per-seed logQ (arm) | Seeds better | Gap [95 % CI] | Verdict | Source |
|---|---|---|---|---|---|
| E1-z vs E0 | 0.8695 ± 0.0204 | 0/5 | +0.0221 [−0.0130, +0.0552] | tie | `2026-12-04-e1z` |
| E1-z-rand vs E0 | 0.8833 ± 0.0107 | 0/5 | +0.0406 [+0.0097, +0.0702] | **worse** | `2026-12-04-e1z` |
| E1-z vs E1-z-rand | — | 4/5 | −0.0186 [−0.0455, +0.0074] | tie | `2026-12-04-e1z-vs-rand` |
| J1-rand vs E0 (gate ≤ +0.025) | 0.8531 ± 0.0058 | 0/5 | +0.0186 [−0.0137, +0.0470] | tie, gate passed | `2026-12-04-j1rand-gate` |
| J1 vs J1-rand | 0.8369 ± 0.0170 | 5/5 | −0.0184 [−0.0383, +0.0007] | tie | `2026-12-04-j1-vs-rand` |
| J1 vs E0 | 0.8369 ± 0.0170 | 1/5 | +0.0002 [−0.0359, +0.0318] | tie | `2026-12-04-j1` |
| **J1-z vs J1-z-rand** | 0.8584 ± 0.0080 | 4/5 | **−0.0220 [−0.0440, −0.0003]** | **better** | `2026-12-05-j1z-vs-rand` |
| J1-z vs E0 | 0.8584 ± 0.0080 | 0/5 | +0.0018 [−0.0327, +0.0339] | tie | `2026-12-05-j1z` |
| J1-z-rand vs E0 | 0.8658 ± 0.0113 | 0/5 | +0.0239 [−0.0060, +0.0523] | tie | `2026-12-05-j1z` |

Seed-averaged logQ: E1-z 0.8232, J1-rand 0.8198, J1 0.8013, J1-z 0.8030, J1-z-rand 0.8250
(E0 0.8012). All folders are under [`results/comparisons/`](../../results/comparisons/).

- **E1-z:** z alone loses mainly on E_Hb and E_Hp (+0.087 each), which depend almost directly on
  exact birth and puberty weights; mean pooling over 14 tokens blurs exact values. Pretraining
  learned something real, but nothing the 34 traits lack.
- **J1-z vs J1-z-rand is "better" but within resolution.** It is the first pretrained-vs-random
  pair to clear the rule; the gap (−0.022) is below the ±0.025 resolution, the interval ends just
  below zero (−0.0000 without overlap species), and validation has been looked at many times.
  Weak evidence. All three pretrained-vs-random pairs point the same way (−0.018, −0.019, −0.022);
  only J1-z clears the interval. No seed of J1-z or J1-z-rand beats E0's matching seed.
- **Why J1 ≈ J1-rand:** the gap is set before unfreezing (frozen J1 ≈ E1-noreg, frozen J1-rand ≈
  E1-rand) and stays −0.013 to −0.020 after; the head sees the raw traits in both and does most
  of the work. **Per seed vs averaged:** J1-rand passed the gate averaged but loses on all 5 seeds
  (+0.036); J1 gains 0.036 from averaging, E0 0.016. Show per-seed tables next to verdicts.

### The dip at epochs 300–400, explained
João spotted a dip in the training curves around epochs 300–400. It is the LP-FT unfreeze at
epoch 337. Validation logQ averaged over 25-epoch windows (epochs 300–325 frozen → 425–450
fine-tuned):

| Seed | J1-z | J1 |
|---|---|---|
| 42 | 0.860 → 0.849 | 0.824 → 0.835 |
| 43 | 0.863 → 0.849 | 0.827 → 0.829 |
| 44 | 0.864 → 0.838 | 0.824 → 0.832 |
| 45 | 0.908 → 0.853 | 0.819 → 0.809 |
| 46 | 0.862 → 0.850 | 0.826 → 0.822 |

- **J1-z improves** by 0.01–0.05 on every seed: a better z goes straight into its score. J1-z
  seed 42 (`results/J1-z/seed-42/joint-traces.csv`): relative weight drift **0 → 0.058** by epoch
  450, effective rank of z **13.6 → 26**, ridge probe on z **0.500 → 0.481** — supervised
  fine-tuning spreads z over more useful dimensions, repairing the collapse.
- **J1 stays flat** (slightly worse on 3/5 seeds): the traits already hold what z gains. J1's
  *encoder* changes just as much (seed 42, epoch 450: drift 0.047, rank 27.0, probe 0.479); the
  score is what does not move. The spike at epochs 337–345 is the switch itself: the head, tuned
  for frozen z, re-adapts (seeds 42–44 jump 0.02–0.05, recover within a few epochs).
- At epoch 675 all four J arms have drift 0.086–0.119 and rank 29–37; per-seed logQ J1-z 0.858,
  J1 0.837 vs E0 0.818. **Fine-tuning repairs a weak representation; it adds no information.**

---

## 6. The T-JEPA paper and how our results compare

### Why
Our E1 follows Thimonier et al., *T-JEPA: Augmentation-Free Self-Supervised Learning for Tabular
Data*, ICLR 2025 ([arXiv 2410.05016](https://arxiv.org/abs/2410.05016); code
[jose-melo/t-jepa](https://github.com/jose-melo/t-jepa)). The thesis must say where our setting
differs from theirs before reading our null as a verdict on the method.

### How the paper works
T-JEPA pretrains a fresh transformer on **each dataset's own training rows**, without labels,
then trains a downstream model (MLP, ResNet, …) on the frozen embeddings of the same dataset. It
is **not transfer learning**: no foundation model, no second domain. The official code has no
fine-tuning path and publishes no checkpoints (only a download script for adult, aloi,
california, helena, higgs and jannis). Even if checkpoints existed, the tokenizer learns one
weight vector per column of its own table, so nothing would map to `ab` or `Wwb`.

### What
| Aspect | T-JEPA paper | This thesis (E1) |
|---|---|---|
| Datasets | standard tabular benchmarks, ~20,000 (California Housing) to ~581,000 rows (Covertype) **[memory; counts approximate]** | 1,647 training species |
| Smallest dataset vs ours | California Housing ~13,200 training rows ≈ 8× ours; ~165k tokens ≈ 7× ours | — |
| Downstream | frozen embeddings into several models | frozen z into DEBNetHC (raw + z or z only); also LP-FT |
| Reported gain | average rank 2.6 (ResNet + T-JEPA) and 3.9 (MLP + T-JEPA) vs 9.4–10.4 without; Adult 0.865 vs XGBoost 0.872 **[unverified]** | no gain over E0 in any arm |
| Foundation models compared | **none** (no TabPFN/TabICL) | TabICL, TabPFN v2/3.5 beat E0 by 0.037–0.049 |
| Hyperparameters | Bayesian optimisation per dataset; many final values only in the launch script | launch-script values, untuned |
| Cost | 1 A100 40 GB, batch 512, **0.3–4.8 GPU-hours per dataset** on 20k–108k rows; parameters and epochs not reported — read from the appendix via a subagent summary, **[unverified; check the PDF]** | 300 epochs, ~5 CPU-minutes |

- Dataset count is inconsistent in what was read (7 listed vs a claim of 77) **[unverified]**.
- Replicating the paper's scale is affordable: roughly 1–10 h per dataset on the RTX 3090
  **[est.]**. Compute is not what stops us; rows are. "First direct comparison of T-JEPA with
  tabular foundation models" holds only *as far as we know* (no exhaustive search).

---

## 7. LeJEPA

### Why
João asked whether newer variants could cut cost or fix collapse ("maybe with LeJEPA we can
reduce this"). LeJEPA (Balestriero & LeCun, Nov 2025, [arXiv 2511.08544](https://arxiv.org/abs/2511.08544))
is the most principled recent answer to collapse; its regulariser SIGReg was already in our screen.

### How
- **Architecture.** One encoder for all views (2 large global crops + several small local crops);
  gradients flow through every branch; in the recommended setup **no stop-gradient, no EMA teacher
  and no predictor**.
- **Loss.** L = (1 − λ) · L_pred + λ · SIGReg, **λ = 0.05** (the only hyperparameter); L_pred
  pulls each view's embedding towards the **mean of the global-view embeddings**.
- **SIGReg** (Sketched Isotropic Gaussian Regularisation): project the batch of embeddings onto
  random 1-D directions (**256 in the code default; 1,024 recommended in the paper**), apply the
  **Epps–Pulley** normality test (a characteristic-function statistic) to each projection against
  **N(0, 1)**, and average.
- **Why it prevents collapse.** A collapsed encoder puts every sample at one point — a spike, not
  a bell curve, on any projection. By the **Cramér–Wold theorem** a distribution is fixed by its
  1-D projections, so if every projection is N(0, 1) the embedding is N(0, I): it can neither
  collapse to a point nor squeeze into a few dimensions — exactly E1/J1's effective-rank problem.
- **Cost.** Linear in batch size and slices; per step ~⅓ less compute than an EMA setup (no
  teacher forward) **[est.]**. The big saving is project-wide: one knob replaces a hyperparameter
  search. **The data needed is unchanged.**

### What
- **Galaxy10** (§6.3): small in-domain LeJEPA pretraining beat transfer from DINOv2/v3 — relevant
  when a domain is far from a foundation model's pretraining **[unverified in detail]**.
  **Images only:** no tabular or time-series experiments found; tabular "views" (column subsets)
  are untested.
- **Link to our screen.** `sigreg` (no EMA, 0.95 × prediction + 0.05 × SIGReg, 256 slices, no
  final LayerNorm) did what LeJEPA promises — rank 27.6 vs 11.2, mean cosine 0.00 — and gave the
  **worst** probe (0.5045, worse than `untrained`). The bottleneck was information, not collapse:
  LeJEPA would make a cross-table encoder cheaper to tune but would not change the E1 conclusion.

---

## 8. Graph-JEPA, relatives and the phylogeny connection

### Why
Species are not independent rows: they sit on a phylogenetic tree. The 34 traits carry
taxonomy only as a 10-class one-hot (9 classes have their own column). An embedding of the tree
would be genuinely **new information**, which is the only route that section 3 leaves open. It
also answers Diogo's question on phylogenetic encoding
([open-questions.md](../open-questions.md)).

### How
- **Graph-JEPA** (Skenderi et al., TMLR 2025, [arXiv 2309.16014](https://arxiv.org/abs/2309.16014)):
  split a graph into subgraphs, encode a context subgraph, predict the embeddings of target
  subgraphs; no negatives, no augmentations; up to 1.45× faster than GraphMAE, 8× than MVGRL
  **[authors' claim]**.
- Relatives named but not read in detail: HP-JEPA ([2608.00491](https://arxiv.org/pdf/2608.00491)),
  *Predict, Cluster, Refine* ([2502.01684](https://arxiv.org/pdf/2502.01684v4)), spiking JEPA for
  dynamic graphs ([2607.18412](https://arxiv.org/pdf/2607.18412)); and a caution that healthy probe
  and rank can coexist with representations carrying no instance information (Rabby & Auer 2026,
  [2608.20516](https://arxiv.org/abs/2608.20516), abstract only).
- **Phylogeny as a graph:** species are leaves, shared ancestry gives the edges; a Graph-JEPA over
  the tree would embed each species from its relatives.

### What (proposal, not run)
Start simpler: taxonomy columns or **phylogenetic eigenvectors** as inputs, Graph-JEPA only if
they help. Validation already mostly measures "filling in species from known genera" (same-genus
pairs differ by median |ln ratio| 0.43 vs 1.47 for random pairs), so a phylogeny signal could be
strong — and leakage across splits must be handled by binomial or genus.

---

## 9. JEPA ideas for the foundation-model stack

**Why.** By 11 December the best arms were foundation models (TabICL −0.045, TabPFN-3.5 −0.049
vs E0), and the predictions-only stack `ST-tabicl-only` tied TabICL (+0.0008 [−0.0205, +0.0221]).
João asked how T-JEPA ideas could help on top (stacking and foundation models: notes 02, 03).
**How / What — three ideas:**
**Idea 1 — masked-parameter prior (recommended).** JEPA on the **outputs**, not the inputs.
- *Pretrain:* take DEB parameter vectors only — the ~3,200 outside AmP species (3,211; 3,117 of
  them std/abj/stx) plus the training species, about 4,700 vectors; no traits needed. Hide some
  of the 10 parameters and predict them from the rest (in value or latent space). The model learns
  which parameter combinations are plausible (size scaling, the κ-rule).
- *Use:* put it as the MLP head after TabICL. TabICL fits each parameter separately, so nothing
  forces its 10 guesses to agree; the prior pulls them into a self-consistent set. Train it
  **LP-FT**: frozen first, then unfrozen at a small learning rate (João: "seems reasonable").
- *Diagram (two phases, as shown on 11 Dec):* **left panel, pretraining** — parameter vectors of
  outside species → some entries masked → small network → fills in the hidden entries.
  **Right panel, use** — 34 traits → TabICL (frozen, out-of-fold for training species) →
  10 predictions → prior network (frozen, then unfrozen) → 10 consistent parameters.
- *Expected:* at best a small gain, concentrated where TabICL errs on several parameters together
  (abj maturity levels E_Hb/E_Hj/E_Hp, which carry most of the error); a tie if TabICL's guesses
  are already consistent — also informative. It brings **new labels** (outside species'
  parameters), which is why it can work where E1 could not. Planned on top of a correction-only
  head (output = TabICL + small MLP correction initialised at zero) so it cannot do worse than
  TabICL by default. CPU, low effort. Not pre-registered yet.

**Idea 2 — z from outside species into TabICL.** Pretrain T-JEPA mask-aware on 1,647 + 3,211
species (missing tokens never in context or targets, padded out of the target encoder and the
pooled z; design in [pretraining-data-options.md §3](../pretraining-data-options.md)); add z as
extra TabICL columns; then the predictions-only MLP. Adds new **traits** only, not labels;
requires re-running out-of-fold TabICL; GPU, medium effort. The key D1-era comparison:
TabICL with traits vs TabICL with traits + z.

**Idea 3 — retrofit JEPA into TabICL or TabDPT. Not easy, ranked last.**
- TabICL: column embedder, row interactor (features as tokens + 4 CLS tokens, shaped like our
  encoder) and in-context predictor (27.3 M of 28.5 M weights, ~96 %). Only the first two
  (~1.3 M) could be JEPA-trained; changing their outputs knocks the predictor off balance (LP-FT
  again), a few thousand species are "a small push" against millions of synthetic tables, and it
  needs a custom PyTorch loop (days).
- TabDPT compresses each row into **one token**, so a hidden cell has no representation to
  predict; the nearest version predicts the teacher's embedding of the full row from the row with
  one cell hidden (closer to BYOL/data2vec). Repeating 600k steps on 78 M parameters on one 3090:
  months **[est.]**.
- External caution: adding a JEPA latent term to a tabular-foundation-model prior first collapsed
  the encoder, and once stabilised trailed the value-only arm on 147 datasets (Jeon et al. 2026,
  [arXiv 2609.25541](https://arxiv.org/abs/2609.25541), abstract only). And E1's lesson applies:
  self-supervision helps only with new information.

---

## 10. The lesson

**Why.** Every JEPA result here reads through one principle; the Discussion should state it
plainly. **How.** A model can use only information that reaches it through its **inputs**, its
**training rows** or its **pretraining**. Rearranging a model — freezing or unfreezing, another
self-supervised objective, anti-collapse regularisers, masks, stacking — changes **how
efficiently** information is extracted, never **how much** exists. **What:**

| Idea type | Examples | Outcome on D0 |
|---|---|---|
| Routing (same information, new arrangement) | E1, E1-noreg, E1-z, J1, J1-z, VICReg/SIGReg, [REG], stacking | T-JEPA arms tie E0; stacks at best tie the model they wrap |
| New information | TabICL/TabPFN (a procedure learned from millions of synthetic tables) | the source of every arm that beats E0 |
| New information, not yet tested | outside species / D1 with labels, masked-parameter prior, phylogeny, DEB simulator | open |

- E1's z re-encodes the same 34 traits, so it could at best tie — and it did. Pretraining does
  beat a *random* encoder (−0.018 to −0.022, one pair past the rule): the objective shapes a
  useful representation, with nothing to add over the raw traits.
- JEPA's real value — labels going further when unlabelled rows vastly outnumber them — was never
  available on D0 (1,647 rows pretraining for the same 1,647; ~80× short **[est.]**). For future
  JEPA work ask first not "which objective?" but "**what new data does it bring?**"

---

## References

- Assran et al., *I-JEPA*, CVPR 2023 — https://arxiv.org/abs/2301.08243 **[memory]**
- Thimonier et al., *T-JEPA*, ICLR 2025 — https://arxiv.org/abs/2410.05016 ; code https://github.com/jose-melo/t-jepa
- Balestriero & LeCun, *LeJEPA*, 2025 — https://arxiv.org/abs/2511.08544
- Skenderi et al., *Graph-JEPA*, TMLR 2025 — https://arxiv.org/abs/2309.16014
- Kumar et al., *Fine-Tuning can Distort Pretrained Features* (LP-FT), ICLR 2022 — https://arxiv.org/abs/2202.10054
- Hoffmann et al. 2022 (Chinchilla) — https://arxiv.org/abs/2203.15556
- Muennighoff et al. 2023 (data-constrained scaling) — https://arxiv.org/abs/2305.16264
- Jing et al., dimensional collapse, ICLR 2022 — https://arxiv.org/abs/2110.09348
- Jeon et al. 2026, JEPA recipe for tabular foundation models — https://arxiv.org/abs/2609.25541 (abstract)
- Time-series and graph foundation models, BERT-family lessons and next-sentence-prediction
  analogues: [11-sequence-graph-and-bert-lessons.md](11-sequence-graph-and-bert-lessons.md).
- Further collapse literature (VICReg, RankMe, Drive vs. Decay, ResidualPred, Var-JEPA): see
  [e1-anticollapse-research.md, Sources](../e1-anticollapse-research.md#sources).
