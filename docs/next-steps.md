# Next steps after batch 1

Status: planning note, 5 December 2026. Nothing here is decided unless marked;
João chooses arms and seeds. Evidence behind it: [batch1-analysis.md](batch1-analysis.md).
Questions for Diogo and João's own pending actions: [open-questions.md](open-questions.md).

## Roadmap

| # | Step | Why | Status / depends on |
| --- | --- | --- | --- |
| 1 | J1-z and J1-z-rand (seeds 42–46), scored against each other and against E0 | Cleanest test of pretraining as an initialization: the head sees z only | **Done** 5 Dec: J1-z better than J1-z-rand (−0.0220 [−0.0440, −0.0003]), below the ±0.025 resolution; both tie with E0 |
| 2 | E0 + TabICL average; per-class, abj/std and distance-from-training scores in the dashboard | No training; shows where each model fails and whether two models with different errors combine | **Done** 6 Dec: E0+TabICL better than E0 (−0.0380) but ties with TabICL (+0.0071, 0/5 seeds), so E0 adds nothing to TabICL. Breakdown (exploratory): error doubles from the nearest to the farthest distance quartile (E0 0.47 → 1.02); TabICL's gain is largest on abj species and Actinopterygii. Figure 10 and the dashboard's "Where models fail" |
| 3 | New baselines: LightGBM and RealMLP tuned inside the training split; TabPFN-3.5; cross-fitted TabICL → MLP stacking | Examiners expect tree baselines; RealMLP tests whether TabICL's lead is only a better recipe; the tested foundation models are not the newest | **Done** 9–11 Dec (CatBoost dropped by João). Baselines: LightGBM +0.0256 tie and RealMLP +0.0226 tie against E0; both worse than TabICL (+0.0706, +0.0677), so TabICL's lead is not a recipe effect. Stacking: ST-tabicl (traits + TabICL predictions) worse than TabICL (+0.0289); ST-tabicl-only (predictions only) ties TabICL (+0.0008). Newer foundation models: TabPFN-3.5 ties TabICL (−0.0043); ST-tabdpt-only (TabDPT, real-table pretraining) ties TabICL (+0.0124). No arm beats TabICL. Results log in [evaluation-protocol.md](evaluation-protocol.md). TabPFN 4: run on D0 and D1 once its open weights are released |
| 4 | Discuss [open-questions.md](open-questions.md) with Diogo | Data errors, abj, taxonomy, how to use the new export | João |
| 5 | Bigger dataset (4 December export) | The step that can add information the same table cannot | **Waiting on Diogo and Gonçalo.** The D0 experiments the 10 Dec meeting asked for are done (through 16 Dec: tree arms, correction head; none beats TabICL), and João sent the D1 email on 16 Dec. D1 starts after their reply. Plan: [d1-plan.md](d1-plan.md) |
| 6 | Fine-tuning ablations for TabICL; TabICL + z; improved E0; final test scoring once | Later gains and closing the thesis | After 1–5 |

## Ablation ideas

### TabICL + T-JEPA z

TabICL with 34 traits against 34 traits + 64 z. With today's encoders z adds no
new information, so little is expected (seconds on the GPU as a check). The main
version comes after pretraining on the bigger dataset: if z then helps TabICL,
our pretraining carries domain information the foundation model's prior lacks.

### Fine-tuning TabICL (several ablations; design note first)

TabICL (v2 regressor, 28.5 M parameters) has four stages: column embedding (set
transformer, 3 blocks, about 0.9 M), row interaction (3 blocks, 4 CLS tokens →
512-d row vector, about 0.4 M), in-context learning (12 blocks, about 27.3 M, 96 %
of the weights) and a decoder to 999 quantiles.

| Ablation | What is trained | Question |
| --- | --- | --- |
| T1 | Nothing in TabICL; its 512-d row vectors feed our MLP (like E1) | Is its representation useful to our head? |
| T2 | Only the decoder | Cheapest adaptation |
| T3 | Last ICL blocks, or LoRA adapters inside them | Partial fine-tuning |
| T4 | Frozen then all weights at a low learning rate (LP-FT, like J1) | Full two-stage fine-tuning |
| T5 | T-JEPA-style continued pretraining of the column and row stages on unlabelled AmP rows (mask cells, predict their representation with an EMA target), ICL frozen; then T1–T4 | Does self-supervised domain adaptation help a foundation model? |

Constraints: supervised fine-tuning must be episodic (split the training species
into context and query sets each step); early stopping on an inner training
split, never validation. Warning sign: 28.5 M weights on 1,647 species overfit
easily. Mitra, the one fine-tuned foundation model, did worse than frozen TabICL,
but it was never run frozen, so that says nothing about fine-tuning itself. T5
trains only the small encoder stages, because the JEPA loss has no signal for the
ICL predictor, and risks eroding the prior that makes TabICL good.
The runner for T4 in its simplest form (`run_tfm --model tabicl-ft`) is built, not
run; its draft pre-registration is in
[d1-plan.md](d1-plan.md#draft-not-approved-tabicl-read-at-its-median-and-fine-tuned).
TabPFN's fine-tuning code exists too.

### Keeping exact trait values in z (for the bigger-dataset pretraining)

1. Every future arm keeps the raw traits next to z (E1/J1 already do).
2. Add a small reconstruction loss (predict the raw values of masked traits) to the
   JEPA loss; choose its weight on pretraining-only checks, not validation.
3. Numeric embeddings for continuous traits (Gorishniy et al. 2022), also a
   candidate for E0.
4. Pooling: take z from the existing [REG] token instead of the mean of 14 tokens
   (cheap check); learned attention pooling only in joint training.

If J1-z ties with J1-z-rand, the starting point does not matter and effort should
go to 2 and to the new data rather than pooling.

### Hard species

- Inputs out of range: more species (bigger dataset); flag species far from
  training (nearest-neighbour distance, TabICL quantile spread) and report errors
  by distance band.
- Rare classes: encode phylum plus full class instead of 9 one-hots plus "other";
  per-class reporting; class weighting only with care (1–2 species per class
  would be memorized).
- abj: report E_Hb and E_Hj of abj species separately (question 2 for Diogo).
- Data checks before training on the bigger dataset: flag inputs more than 4 SD
  from the training mean.

### Improving E0 later

If tuned RealMLP approaches TabICL, move its ingredients into DEBNetHC as an
improved E0 arm: robust scaling and smooth clipping of inputs, numeric
embeddings, tuned defaults, cheap built-in ensembles (TabM).

## Terms and the 2 × 2 × 2 design

- **Head**: the trainable part on top of a frozen encoder; ours is the DEBNetHC
  MLP. **LP** (linear probing) is the paper's name for training only the head;
  **FT** fine-tunes head and encoder (Kumar et al., 2022). An **adapter** is a
  small trainable module inserted inside a frozen network (bottleneck, LoRA); we
  use none yet.
- Pipeline: self-supervised pretraining (300 epochs, no labels, lr 3.7e-4) → LP
  (epochs 0–336, head only, lr 1.1e-4) → FT (epochs 337–674, head 1.1e-4,
  encoder 1.1e-5).

| | Encoder frozen throughout | Frozen, then fine-tuned at epoch 337 |
| --- | --- | --- |
| Pretrained, raw + z | E1 / E1-noreg | J1 |
| Random, raw + z | E1-rand | J1-rand |
| Pretrained, z only | E1-z | J1-z |
| Random, z only | E1-z-rand | J1-z-rand |

In files: `report.json` records `mode` (`full` or `joint`), `unfreeze_epoch` and
`z_only`; `joint-traces.csv` has an `encoder_trainable` column.

## Model research — 5 December 2026

Desk research by a subagent from TabArena's regression leaderboard (data commit
v0.1.9.26, about 1–2 December 2026; 13 regression datasets, wide Elo intervals,
so the top group cannot be separated) and vendor sources. Checked here: `tabpfn`
10.3.0 (latest on PyPI) and LightGBM 4.7 are already in `deb-tfm`; `pytabkit`
1.8.0 exists on PyPI. Other figures are **unverified** until re-checked.

| Model | Type | Licence (weights) | Runs in `deb-tfm` (Torch 2.6) | Reported regression Elo | Priority |
| --- | --- | --- | --- | --- | --- |
| TabPFN-3.5 | Foundation model | Non-commercial | Yes (`tabpfn` 10.3.0; licence acceptance needed) | about 2164 | High |
| CatBoost / LightGBM / XGBoost, tuned | Boosted trees | Open | Yes (CatBoost to install) | about 1500 | High |
| RealMLP, tuned + ensembled (`pytabkit`) | Deep tabular | Open | Yes | about 1660 | High |
| Kumo-Tabular-L (NVIDIA) | Foundation model | Commercial allowed | No (Torch ≥ 2.7) | about 2424 | Medium–high |
| LimiX-2 / Causilo 1.5 | Foundation models; LimiX-2 imputes | Non-commercial | No (new environment) | about 2426 / 2537 | Medium (bigger-dataset stage) |
| Mitra-v2 | Foundation model, fine-tuned | Open | No (Torch ≥ 2.10) | about 1991 (we tested v1) | Medium |
| TabICL v2 / TabPFN v2 (tested) | Foundation models | Open / non-commercial | Yes | about 1694 / 1200–1336 | — |

Multi-output or missing-target models (Lattice-MT, TabPFN-MT, LimiX-2 imputation)
are ideas for the bigger dataset; their weights and handling of partly observed
targets are unverified. Sources: [TabArena leaderboard](https://huggingface.co/spaces/TabArena/leaderboard),
[TabPFN](https://github.com/PriorLabs/TabPFN), [Kumo-Tabular](https://huggingface.co/nvidia/kumo-tabular),
[LimiX-2](https://huggingface.co/stable-ai/LimiX-2), [Causilo](https://github.com/nums-ai/causilo),
[Mitra-v2](https://huggingface.co/autogluon/mitra-regressor-2),
[pytabkit](https://github.com/dholzmueller/pytabkit), [TabICL](https://github.com/soda-inria/tabicl).

Tuned baselines must be tuned by cross-validation inside the training split.
Non-commercial licences are fine for the thesis but forbid commercial use of the
outputs.
