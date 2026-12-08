# E1 — T-JEPA encoder for HC-InitNet: design proposal

Status: **implemented and run with the proposed defaults** (2 December 2026).
João chose to run E1 with the defaults below (14 tokens, training split only,
frozen encoder, arms E1 and E1-rand, validation logQ); Diogo's review of these
choices is pending. Code: `project_code/jepa/`, `project_code/train/run_e1.py`,
`configs/e1_tjepa.json`.

### As implemented (where it differs from the proposal below)

Hyperparameters follow the official code's launch script where the paper is
silent, after checking [jose-melo/t-jepa](https://github.com/jose-melo/t-jepa):

- EMA momentum ramps **linearly** 0.996 → 1.0 over all steps (the official
  schedule), not cosine.
- Masks: batch-shared sizes drawn per step; context covers 13.6–36.8 % of the
  14 tokens (2–5 tokens), each of 4 target masks 15.6–62.2 % (2–9 tokens) of
  the tokens outside the context. Targets may overlap each other, never the
  context. [REG] is prepended, never masked, and dropped from outputs.
- Optimization: AdamW, lr 3.6587e-4 with 10 warm-up epochs then cosine to 0,
  weight decay 0, batch 256, 300 epochs (7 steps per epoch, 2,100 updates),
  gradient clipping at 1.0, CPU (about 1 s per epoch).
- Predictor: width 32, 2 layers, 4 heads, feed-forward 64. Encoders: h = 64,
  2 layers, 4 heads, feed-forward 128, pre-norm, final LayerNorm, dropout 0.
- **z comes from the target (EMA) encoder**, as in the official linear probe,
  mean-pooled over the 14 tokens; the [REG] output is excluded.
- Each seed pretrains its own encoder with the same seed as its downstream
  run, so the seed spread includes pretraining variance. E1-rand for seed *s*
  uses exactly the initial weights that E1 seed *s* starts from.
- Diagnostics every 10 epochs (`pretrain/traces.csv`): per-dimension standard
  deviation of z on train (mean and min), effective rank (RankMe), and a
  masked ridge probe (alpha 1) from standardized z to the transformed DEB
  targets, validation MSE, next to the same probe on the raw inputs. They are
  monitored only; nothing is selected on them.
- The derived dataset (`<run>/init_net/`, raw columns plus `z_0..z_63` as
  standardized inputs) is ignored by git and reproducible from
  `pretrain/encoder.pt`.

E1 asks one question: does a self-supervised T-JEPA representation of the 34
species inputs improve HC-InitNet's DEB parameter predictions over E0, the
re-trained MLP baseline? Everything except the input representation stays as
in E0, so a difference can be attributed to the representation.

Method reference: Thimonier et al., *T-JEPA: Augmentation-Free Self-Supervised
Learning for Tabular Data*, ICLR 2025 ([arXiv 2410.05016](https://arxiv.org/abs/2410.05016),
official code [jose-melo/t-jepa](https://github.com/jose-melo/t-jepa)). Final
hyperparameters are mostly not stated in the paper; the code must be checked
before implementation.

## What E1 keeps from E0

- Data: `data/processed/init_net`, the same 1,647 / 353 / 353 split. Test is not
  scored until the final comparison.
- Downstream model: `DEBNetHC` with E0's architecture, `MaskedMSELoss`, AdamW
  settings, batch size 1, 675 epochs, no early stopping, CPU.
- Evaluation: the upstream validation metrics (logQ, sMAPE, MAPE, DEB Loss).
- Seeds 42–46, one run per seed, `run_full`-style provenance and outputs.

## Inputs as tokens

The 34 input columns form 14 semantic features, one token each:

| Token | Columns | Encoding |
| --- | --- | --- |
| `ab`, `am`, `Wwb`, `Wwp`, `Wwi`, `Ri` | 1 each | log, then standardized (as E0) |
| `T_typical` | 1 | standardized |
| `d_V` | 1 | raw, as in E0 (18 distinct values) |
| `metamorphosis`, `migrate_T` | 1 each | binary |
| `class` | 10 | one-hot (exactly one per species) |
| `climate` | 5 | multi-hot (1–5 per species) |
| `habitat` | 4 | multi-hot (1–3) |
| `food` | 5 | multi-hot (1–3) |

As in the paper, each token has its own `Linear(e_j, h)` (e_j = 1 for scalars,
the group width otherwise), plus a learned feature-index embedding. Grouping the
one-hot and multi-hot columns means a mask hides "the climate" as a whole
rather than leaking it through sibling columns. Scalers are fitted on the
training split only, as in E0.

## Pretraining (self-supervised, no DEB targets)

The context encoder learns by predicting the target encoder's representations
of tokens it cannot see; the target encoder only follows it by EMA:

```mermaid
flowchart TD
  T["14 input tokens + [REG]"] -->|"context mask: visible tokens"| CE["Context encoder f_θ"]
  T -->|"all tokens"| TE["Target encoder"]
  CE --> P["Predictor g_φ, with mask tokens"]
  P -->|"predicted target tokens"| L["Loss: squared L2 per target token"]
  TE -->|"4 target masks, stop-gradient"| L
  CE -.->|"EMA of weights"| TE
```

- **Context encoder** f_θ: a small transformer encoder over the visible tokens.
  Proposed start: h = 64, 2 layers, 4 heads, feed-forward 128, dropout 0.
- **Target encoder**: same architecture; weights are an EMA of f_θ with
  stop-gradient. It sees all 14 tokens; target masks select from its output.
  EMA decay ramps from 0.996 to 1.0 (cosine), within the paper's searched range.
- **Predictor** g_φ: a 2-layer transformer at width 32, fed the context outputs
  plus learned mask tokens with the target positions' index embeddings.
- **Masks** per sample: one context mask and 4 target masks (the paper's number),
  never overlapping the context. With 14 tokens: context keeps 30–70 % of the
  tokens; each target mask covers 1–3 of the remaining tokens.
- **Anti-collapse**: one regularization token [REG] appended on both paths and
  never masked, dropped before the loss and for downstream use. The paper
  found it critical to escape collapse with EMA alone.
- **Loss**: mean squared L2 distance between predicted and target-encoder
  representations of each target token (paper Eq. 5).
- **Optimization**: AdamW, cosine learning-rate decay, batch 256, about 300
  epochs (about 7 steps per epoch on 1,647 rows); GPU or CPU after a timing probe.
- **Data**: training-split species only. Validation and test species are never
  seen, not even without labels.
- **Collapse monitoring**, logged per epoch: per-dimension standard deviation and
  effective rank of target representations, and a ridge linear probe from the
  pooled representation to the transformed DEB targets, scored on validation
  (the paper selects hyperparameters with a linear probe).

## Downstream arms

The pretrained context encoder is frozen and run once over all species with no
masking. Mean-pooling the 14 output tokens gives z ∈ ℝ^h. Because the encoder is
frozen, z can be precomputed and the downstream training is the E0 recipe on new
input columns, on CPU, at E0 speed.

| Arm | DEBNetHC input | Isolates |
| --- | --- | --- |
| E0 (done) | raw 34 inputs | baseline |
| **E1** | raw 34 inputs ⊕ z | added value of the T-JEPA representation |
| E1-rand | raw 34 inputs ⊕ z from an untrained, randomly initialized encoder | extra input width without pretraining |
| E1-z (optional) | z only | whether z alone carries the information, as in the paper |

E1-rand is the matched control: if E1 beats E0 but not E1-rand, the gain comes
from the extra inputs, not from self-supervision. `z` columns are standardized
with training-split statistics. The skip connection carries the full input, as
in E0.

## Comparison and success criterion

Primary endpoint: final-epoch validation logQ, mean ± standard deviation over
seeds 42–46, E1 against E0 and E1-rand. A difference smaller than the seed
spread is not a result. Secondary: sMAPE, DEB Loss and per-parameter logQ. Test
metrics are computed once, for the arms chosen at the end. Biological
feasibility and calibration remain separate, later endpoints.

## Risks

- **Data size.** The paper's smallest dataset has about 20,000 rows; ours has
  1,647. Pretraining may overfit or learn little, and E1 may match E0. That is a
  valid finding; E1-rand and the linear probe will show which.
- **Few tokens.** 14 tokens leave little room for masks; the mask ranges above
  may need tuning.
- **Tuning budget.** The paper tunes by Bayesian optimization. Proposed here: a
  small grid (h ∈ {32, 64}, layers ∈ {1, 2}, context share, learning rate)
  scored by the validation linear probe only, so the E1 downstream runs stay
  untuned against validation logQ.

## Decisions needed (João, Diogo)

1. Approve the 14-token grouping, or use one token per column (34 tokens).
2. Pretraining data: training split only (proposed), or also species from
   `data/species` (5,626 AmP folders) outside `init_net`. These would need their
   inputs extracted with the MATLAB pipeline, and must exclude validation and
   test species.
3. Frozen encoder (proposed) or fine-tuning during the downstream training.
4. Arms: E1 and E1-rand (proposed); add E1-z?
5. Primary endpoint: validation logQ (proposed), or another metric.

## E1 results — 2 December 2026

Commit `7c738d7d` (clean tree), CPU, 1 thread per run, 10 runs in parallel
(plus the screen from 21:59), Windows 11 training PC. Every downstream run made
1,111,725 optimizer updates (675 epochs, as E0); test was not scored. Outputs in
`results/E1/{tjepa,rand}-seed-{42..46}/` (`pretrain/` and `downstream/`).
Durations (about 2 h per run) reflect CPU contention, not the method.

Final-epoch validation metrics, mean ± sample sd over seeds 42–46:

| Arm | logQ | sMAPE | MAPE | DEB Loss | val loss | train loss |
| --- | --- | --- | --- | --- | --- | --- |
| E0 (raw 34 inputs) | **0.8176 ± 0.0048** | 31.49 ± 0.26 | 3.07 ± 0.76 | 0.2368 ± 0.0026 | 0.4528 ± 0.0148 | 0.2399 ± 0.0042 |
| E1-rand (raw ⊕ untrained z) | 0.8415 ± 0.0057 | 32.37 ± 0.12 | 5.08 ± 0.87 | 0.2469 ± 0.0014 | 0.4813 ± 0.0114 | 0.2057 ± 0.0057 |
| E1 (raw ⊕ T-JEPA z) | 0.8261 ± 0.0068 | 32.02 ± 0.29 | 4.03 ± 1.27 | 0.2425 ± 0.0027 | 0.4670 ± 0.0137 | 0.2415 ± 0.0039 |

Validation logQ per seed:

| Seed | E0 | E1-rand | E1 |
| --- | --- | --- | --- |
| 42 | 0.8175 | 0.8460 | 0.8307 |
| 43 | 0.8119 | 0.8370 | 0.8158 |
| 44 | 0.8252 | 0.8341 | 0.8223 |
| 45 | 0.8166 | 0.8434 | 0.8319 |
| 46 | 0.8165 | 0.8471 | 0.8296 |

Paired by seed: E1 − E0 = +0.0085 ± 0.0077 (E1 worse on 4 of 5 seeds);
E1 − E1-rand = −0.0154 ± 0.0040 (E1 better on 5 of 5).

Reading:

- **E1 does not improve on E0.** Adding the T-JEPA representation leaves
  validation logQ slightly worse; the difference is about one seed spread.
- **Adding 64 inputs by itself hurts.** E1-rand is clearly worse than E0 and
  fits the training set better (train loss 0.206 vs 0.240): the extra random
  features let the MLP overfit.
- **Pretraining is not useless.** E1 beats E1-rand on every seed: the T-JEPA z
  harms the MLP much less than untrained z, so it carries less noise or more
  relevant structure — but not enough to beat the raw inputs alone.
- Pretraining diagnostics (validation probe, monitoring only): T-JEPA z has
  effective rank 9–12 against 23–26 untrained (dimensional collapse) and a
  ridge probe of 0.48–0.52 against 0.497 for the raw inputs.

## Pretraining screen (anti-collapse variants)

Added 2 December 2026, after the seed-42 check showed dimensional collapse
(effective rank 23.5 → 9.4) and no probe gain. Variants follow
[the anti-collapse note](e1-anticollapse-research.md) §3.2; each changes one
thing relative to the E1 default. Runner: `project_code/train/run_e1_screen.py`.

| Variant | Change |
| --- | --- |
| `untrained` | no pretraining (the E1-rand encoder); the reference to beat |
| `default` | E1 as run |
| `no-reg` | no [REG] token |
| `context-30-70` | context share 30–70 % instead of 13.6–36.8 % |
| `residual-pred` | learned diagonal attention bias in the predictor, initial value 10 |
| `vicreg` | + 1.0 × variance hinge + 0.04 × covariance penalty on the pooled context-encoder output |
| `sigreg` | no EMA teacher: target from the context encoder with gradient, 0.95 × prediction + 0.05 × SIGReg on pooled z, no final LayerNorm |

Seeds 42–44, 300 epochs each, CPU. Everything uses the **training split only**:
probes are 5-fold ridge regressions (alpha 1) inside it; the validation split is
not read. Diagnostics every 25 epochs: per-dimension spread of pooled z,
per-token spread, effective rank of pooled z and of all 14 tokens, mean cosine
similarity, and three probes — z → DEB targets, raw inputs ⊕ z → DEB targets,
z → raw inputs.

**Selection rule, fixed before any screen result:** the primary score is the
5-fold probe error from raw inputs ⊕ z to the transformed DEB targets
(`probe_raw_z`), because that is what DEBNetHC receives. A variant earns a
5-seed downstream arm only if its mean over seeds 42–44 is below the
`untrained` mean by more than twice the larger of the two seed standard
deviations. If several qualify, only the lowest goes forward. The other
diagnostics are reported, not used for selection.

### Screen results — 2 December 2026

Commit `c140d939` (clean tree), 21 runs, all exit 0, 5 in parallel next to the
E1 runs. Outputs in `results/E1-screen/<variant>-seed-<n>/` (`report.json`,
`traces.csv`; `encoder.pt` ignored, reproducible). Mean ± sd over seeds 42–44,
final epoch, training split only (5-fold probes, lower is better). The probe on
the raw inputs alone scores 0.4948.

| Variant | raw ⊕ z → DEB (selection) | z → DEB | z → inputs | rank pooled z | rank all tokens | mean cosine |
| --- | --- | --- | --- | --- | --- | --- |
| untrained | 0.4980 ± 0.0035 | 0.5302 | 0.0070 | 24.9 | 84 | 0.85 |
| default | 0.4834 ± 0.0041 | 0.5071 | 0.0090 | 11.2 | 59 | 0.77 |
| no-reg | **0.4799 ± 0.0018** | 0.5087 | 0.0119 | 8.2 | 47 | 0.68 |
| context-30-70 | 0.4852 ± 0.0003 | 0.5101 | 0.0095 | 14.1 | 72 | 0.80 |
| residual-pred | 0.4852 ± 0.0020 | 0.5189 | 0.0146 | 9.3 | 55 | 0.50 |
| vicreg | 0.4895 ± 0.0037 | 0.5558 | 0.0195 | 28.7 | 164 | 0.13 |
| sigreg | 0.5045 ± 0.0036 | 0.6050 | 0.0234 | 27.6 | 104 | 0.00 |

Under the pre-registered rule, every variant except `sigreg` beats `untrained`
by more than twice the seed sd; the lowest is `no-reg`, so `no-reg` is the
variant that earns a downstream arm. Its margin over `default` (0.0035) is
within one seed sd.

Reading:

- **[REG] does not help here.** Removing it gives the same or a slightly better
  probe, with a lower rank.
- **Fixing the collapse does not help the probe.** VICReg and SIGReg raise the
  effective rank to about 28 and remove the high cosine similarity, but their
  probes are worse than the collapsed default. Rank is not what limits z here.
- **The probe ranks E1 against E1-rand correctly but not against E0.** Default
  beats untrained on the probe (0.483 vs 0.498) and downstream (0.826 vs
  0.842), but it also beats the raw inputs on the probe (0.483 vs 0.495) while
  losing to E0 downstream (0.826 vs 0.818). A linear probe cannot see what the
  nonlinear MLP already extracts from the raw inputs, so it overstates z.

A follow-up screen of mask schemes (whole trait blocks as targets, weighted
targets) is designed in [e1-masking-screen.md](e1-masking-screen.md) (3 December
2026, not run).

### No-[REG] downstream arm — 3 December 2026

The screen winner (`configs/e1_tjepa_noreg.json`, E1 without [REG]) ran on seeds
42–46, commit `db66a90a` (clean tree), CPU, 5 runs in parallel, 1,111,725 updates
each. Outputs: `results/E1/noreg-seed-{42..46}/`.

| Seed | E0 | E1 | E1-noreg |
| --- | --- | --- | --- |
| 42 | 0.8175 | 0.8307 | 0.8171 |
| 43 | 0.8119 | 0.8158 | 0.8289 |
| 44 | 0.8252 | 0.8223 | 0.8401 |
| 45 | 0.8166 | 0.8319 | 0.8097 |
| 46 | 0.8165 | 0.8296 | 0.8253 |
| **Mean ± sd** | **0.8176 ± 0.0048** | 0.8261 ± 0.0068 | 0.8242 ± 0.0116 |

Paired by seed: E1-noreg − E0 = +0.0067; E1-noreg − E1 = −0.0018. E1-noreg ties
E1 and stays behind E0, with a larger seed spread (better than E0 on 2 of 5
seeds). Other validation metrics: sMAPE 31.99 ± 0.32, DEB Loss 0.2430 ± 0.0030,
val loss 0.4572 ± 0.0056, train loss 0.2487 ± 0.0068. Removing [REG] does not
change the E1 conclusion.
