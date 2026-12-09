# Joint or separate training of the T-JEPA encoder and DEBNetHC

Status: research note, 3 December 2026. No code was changed and nothing was
trained for it, apart from a 30-second single-thread timing probe (§3.3). It
answers João's question *"devemos treinar o MLP e o transformer juntos ou
separado?"* and proposes arms for him and Diogo to choose from.

Update, 3 December 2026: J1 (LP-FT, no-reg encoder) and J1-rand are
implemented in `project_code/jepa/joint.py` and `project_code/train/run_joint.py`
([training-readiness.md](training-readiness.md#j1-runner--3-december-2026-built-run-4-december-2026-see-batch-1-runs));
they are compared with E0 by [evaluation-protocol.md](evaluation-protocol.md).

Update, 4 December 2026: both ran (seeds 42–46). J1 against J1-rand −0.0184
[−0.0383, +0.0007], tie (5/5 seeds lower); J1 against E0 +0.0002, tie
([results log](evaluation-protocol.md#results-log)). The J1 − J1-rand gap is
already about −0.015 at the end of the frozen phase and stays between −0.013
and −0.020 after unfreezing; both arms' validation logQ rises after unfreezing.

Update, 5 December 2026: J1-z / J1-z-rand (the same LP-FT with the head on z
only) are built and ran the same day
([training-readiness.md](training-readiness.md#j1-z--5-december-2026-built-run-5-december-2026-see-batch-2-runs)).
J1-z against J1-z-rand −0.0220 [−0.0440, −0.0003], better (4/5 seeds), but below
the ±0.025 resolution; J1-z against E0 +0.0018, tie.

Evidence labels: **[paper]** read in the paper (section given; *abstract* when
only the abstract was checked), **[code]** read in code, statically unless
stated, **[measured]** run on the training PC, **[inference]** our reasoning,
not tested.

## Summary

- **Separate (E1) is what T-JEPA itself does.** The paper trains downstream
  models on precomputed embeddings and reports no fine-tuning (§4.1) [paper];
  the official code has no fine-tuning path [code]. E1 already reproduces that
  protocol, and it did not beat E0.
- **Joint training is the usual next step when frozen features fall short.**
  SCARF, SAINT and Rubachev et al. all fine-tune end to end [paper]. Their gains
  are classification results, about +1 AUROC point or less for SAINT at
  50–500 labels and none with all labels. Rubachev's larger gains come from
  tables of 6,000+ training rows and only MLP variants were tested. No paper we
  checked tests SSL plus fine-tuning on a regression task as small as ours.
- **Fine-tuning does not test the same thing as E1.** Once the encoder is
  trained on the DEB loss, it becomes a second, supervised feature extractor
  over the same 34 inputs. Whether *pretraining* helps is then only answered by
  comparing against the same fine-tuning started from an untrained encoder
  [inference]. That control is mandatory.
- **Main risk: overfitting.** E1-rand showed that 64 extra inputs alone make
  DEBNetHC overfit; unfreezing a 71 k-parameter encoder (the MLP has 31 k) on
  1,647 rows adds capacity on top of that [measured parameter counts;
  inference].
- **Main practical issue: the update count.** E0 makes 1.1 M batch-1 updates.
  Pretraining made 2,100. At any ordinary fine-tuning learning rate the
  supervised phase will overwrite the pretrained weights long before epoch 675,
  so the encoder needs a much smaller learning rate, no weight decay towards
  zero, or a late unfreeze [inference].
- **Cost:** a joint step at batch 1 is about 3.2× an E0 step on one CPU thread
  (10.7 ms vs 3.3 ms) [measured]; a full joint run is about 2.6 h alone, about
  3 h with five seeds in parallel, against 53 min for E0.
- **Recommendation:** one pair of arms first, both LP-FT style (frozen for the
  first half, then unfrozen with a 10× smaller encoder learning rate), from the
  pretrained encoder (J1) and from the untrained one (J1-rand), seeds 42–46,
  same endpoint as E0. About 2 h per run, both arms in one night. Full
  fine-tuning from the start, a supervised-from-scratch transformer and the
  JEPA + DEB multi-task loss only if J1 shows a signal. Before any of this, see
  whether E2 (more pretraining data) is the better use of the PC: the
  literature's case for SSL is mostly *more unlabelled data than labelled*,
  which E1 did not have.

## 1. The options

| Option | What trains on the DEB loss | Pretraining used as | Evidence it helps | Fit to our data |
| --- | --- | --- | --- | --- |
| **Frozen encoder, MLP head** (E1) | MLP only; z precomputed | fixed features | T-JEPA's own protocol [paper] | done: E1 beats E1-rand, not E0 |
| **Frozen encoder, linear head** (linear probe) | one linear map per target | fixed features | standard SSL *evaluation*, not a model [paper: I-JEPA, MAE] | our ridge probes; a linear head is weaker than DEBNetHC on the raw inputs |
| **Full fine-tuning** | encoder + MLP | initialisation | usually best in-distribution [paper: Kumar et al.; MAE] | 3× cost; overfitting and forgetting risk |
| **Partial / low-lr fine-tuning** | MLP + some encoder layers, or encoder at a small lr | initialisation, kept close | discriminative lrs (ULMFiT), surgical FT, L2-SP [paper] | the knob that matters most here |
| **LP-FT** | MLP first, then both | initialisation, protected from a random head | Kumar et al. 2022 [paper] | stage 1 is E1 as run |
| **Transformer from scratch, supervised** | encoder + MLP, random init | none | FT-Transformer, ExcelFormer [paper] | the control that isolates pretraining |
| **Multi-task (JEPA + DEB loss)** | encoder + MLP + predictor | auxiliary regulariser | S4L in vision [paper]; little tabular evidence | new loss weight, mixes batch 256 and batch 1 |

### 1.1 Frozen encoder (separate training)

What E1 did: pretrain on the training split, freeze the target encoder, embed
every species once, append the mean-pooled z (64 columns, standardized with
training statistics) to the raw inputs, run the E0 recipe
(`run_e1.py`, lines 108–139) [code]. Advantages: the downstream recipe is E0's,
at E0 speed; the representation cannot overfit the labels; pretraining and
downstream are attributable separately. Limit: the encoder never learns what
the DEB targets need. The screen showed z carries some target-relevant
structure (E1 beats E1-rand on every seed) but not enough beyond what the MLP
already gets from the raw inputs.

### 1.2 Linear probe vs MLP head

The linear probe is how SSL papers *measure* a representation, because it
cannot add features of its own. I-JEPA reports it with a frozen encoder next to
fine-tuning, and its 1 % ImageNet low-shot result is fine-tuned, not frozen
(App. A) [paper]. T-JEPA uses a linear probe only to select pretraining
hyperparameters (§4.1) [paper]. MAE finds linear-probe and fine-tuning
accuracy "largely uncorrelated" (§4.3) [paper]. It is not a candidate model for us: E0 is a nonlinear MLP on the raw
inputs and already beats a ridge probe on them. Our screen showed the
consequence: the probe ranks z against untrained z correctly but overstates z
against the raw inputs (e1-tjepa-design.md, screen reading) [measured]. The
MLP head (E1) is the right frozen-encoder arm; the linear probe stays a cheap
diagnostic.

### 1.3 Full fine-tuning

Unfreeze the encoder and train encoder + DEBNetHC on `MaskedMSELoss`.
Typically best in-distribution: Kumar et al. report full fine-tuning about 2 %
above linear probing in-distribution on their 10 shift datasets; MAE ViT-L goes
from 73.5 % (linear probe) to about 84.9 % (full fine-tuning) (§4.3, Fig. 9)
[paper]. Both are vision results. Our
validation split is in-distribution (random species split), so the
out-of-distribution argument against plain fine-tuning matters less here than
in Kumar et al. [inference]. The specific risks here are (a) overfitting with
1,647 rows and (b) the encoder drifting so far from its initialisation in
1.1 M updates that pretraining becomes irrelevant (§3.1).

### 1.4 Partial fine-tuning and per-module learning rates

Options, from most to least conservative: unfreeze only the last encoder
layer and final LayerNorm (MAE: tuning only the last ViT-L block reaches
81.0 % against 73.5 % for the linear probe and 84.9 % for full fine-tuning,
§4.3 [paper]); unfreeze all with an encoder lr 10–100× below the MLP's
(discriminative fine-tuning: ULMFiT divides the lr by 2.6 per layer going down,
and unfreezes gradually from the top [paper]); add an L2 penalty towards the
pretrained weights instead of towards zero (L2-SP, Li et al., ICML 2018,
[arXiv 1802.01483](https://arxiv.org/abs/1802.01483): an explicit bias towards
the initial model improves fine-tuning over plain weight decay [paper,
abstract]). Surgical fine-tuning (Lee et al. 2023) reports that tuning a subset
of layers can match or beat full fine-tuning under shift [paper]. With a
2-layer encoder there is little to choose between layers; the learning-rate
ratio and the weight-decay target are the real choices [inference].

### 1.5 LP-FT and feature distortion

Kumar et al. (ICLR 2022) show that fine-tuning with a randomly initialised
head can distort pretrained features: while the head is still being learned,
the lower layers change, in-distribution directions get updated and others do
not, so fine-tuning can lose to linear probing out of distribution (about 7 %
worse OOD, about 2 % better ID, on 10 vision shift datasets; proved for
two-layer linear networks). LP-FT trains a linear probe first, then fine-tunes
everything from it: about +1 % ID and +10 % OOD over full fine-tuning (Table 1
ID averages: FT 85.1, LP 82.9, LP-FT 85.7) [paper]. The setting is
distribution shift in vision, not small tabular data. Our mapping: **stage 1 = E1** (MLP on raw ⊕ frozen
z), **stage 2 = unfreeze**. In our network the skip connection lets the head
rely on the raw inputs, so the head is never "random" with respect to the
targets after stage 1 [inference].

A cheaper variant with the same intent, not in the literature we checked: a
learned scalar gate on z initialised at zero, so the joint model starts as an
MLP that ignores z and gradients reach the encoder only as the gate opens
[inference; analogous to zero-initialised residual branches].

### 1.6 Transformer from scratch (supervised)

Train the same encoder from random initialisation together with DEBNetHC. This
is an FT-Transformer-style supervised hybrid (feature tokens, transformer,
pooled output to an MLP), not FT-Transformer itself (which reads out a [CLS]
token through a linear head and uses no raw-input skip) [paper; inference for our hybrid].
It answers a different question — does a transformer branch help at all? — and
it is the right control for any fine-tuning arm: fine-tuned pretrained vs
fine-tuned untrained, same schedule.

### 1.7 Multi-task: JEPA loss plus DEB loss

Train encoder, predictor and MLP together on DEB loss + λ · JEPA loss, with
the EMA target updated as in pretraining. S4L (Zhai et al., ICCV 2019) trains
one objective, supervised loss + w · self-supervised loss (w = 1 worked best),
for semi-supervised image classification [paper]. We found no tabular paper
that tests this with a JEPA loss. For us: a new hyperparameter λ that we
would have to tune on validation, two batch regimes (JEPA masks need a batch
for its statistics and EMA; E0 runs batch 1), and the JEPA signal itself did
not add information beyond the raw inputs in the screen [measured]. Its most
plausible role is as a regulariser *if* fine-tuning overfits [inference].

## 2. What the literature does downstream

All papers were read in full text (arXiv HTML/ar5iv; VIME from the NeurIPS PDF
and official code; TabPFN v2 from the Nature page) on 2–3 December 2026.

| Work | Pretraining | Downstream: encoder | Head | Task, smallest data | Finding relevant here |
| --- | --- | --- | --- | --- | --- |
| **T-JEPA** (Thimonier et al., ICLR 2025) | JEPA, EMA target | **frozen**, embeddings precomputed; a projection layer is trained with each downstream model | MLP, ResNet, DCNv2, AutoInt, FT-Transformer | classification + one regression; smallest California Housing, 20,640 rows | no fine-tuning reported or discussed; linear probe only for hyperparameter selection (§4.1); representations suit transformer-like downstream models best (limitations) [paper] |
| T-JEPA official code (jose-melo/t-jepa, commit `98dda99`) | as above | **frozen**: `OnlineDataset` runs the encoder, `detach()` to NumPy, then trains a separate model | flattened tokens → linear projection (`linear_flatten`), [REG] kept | — | no fine-tuning path; the probe uses the **target** encoder (`src/train.py`), while the paper says the **context** encoder (§4.1) [code; paper] |
| **VIME** (Yoon et al., NeurIPS 2020) | mask + feature reconstruction | **frozen** (`encoder.predict`, only predictor variables optimised) | MLP | classification | joint training mentioned as possible when the task is known, not done (§3.1, Eq. 7) [paper; code] |
| **SubTab** (Ucar et al., NeurIPS 2021) | subset reconstruction + contrastive | **frozen** | logistic regression | classification | linear evaluation only (§3.2) [paper] |
| **SCARF** (Bahri et al., ICLR 2022) | contrastive with feature corruption | **fine-tuned end to end** | MLP head | 69 OpenML-CC18 classification sets; fully labelled, 25 % labelled, 30 % label noise | contrasts itself with VIME's head-only tuning (§3, Fig. 1) [paper] |
| **SAINT** (Somepalli et al., 2021 preprint) | contrastive + denoising | **fine-tuned end to end** | MLP | 14 binary classification sets, 50/200/500/all labels | mean AUROC with vs without pretraining: 86.91 vs 85.78 (50), 88.69 vs 87.66 (200), 89.22 vs 89.12 (500), 92.99 vs 93.13 (all) (Table 3); authors: no appreciable contribution with all labels [paper] |
| **Rubachev et al.** (2022 preprint) | masking, contrastive, target-aware | **fine-tuned end to end** | MLP variants (MLP, MLP-PLR, MLP-T-LR) | 11 datasets, smallest 6,318 training rows | pretraining beats tuned from-scratch baselines even fully labelled; target-aware objectives best; largest gains for plain MLP (California RMSE 0.506 → ≈ 0.434) [paper] |
| **Levin et al.** (ICLR 2023) | mostly **supervised** upstream; SSL compared | frozen and fine-tuned, both tested | linear and MLP heads | MetaMIMIC, 4–200 downstream samples | MLP head works with frozen or trainable extractor for all models; supervised upstream pretraining transfers better than SSL [paper] |
| **FT-Transformer** (Gorishniy et al., NeurIPS 2021) | none (pretraining explicitly excluded) | trained from scratch | linear on [CLS] | smallest California Housing (13,209 train rows) | AdamW, lr 1e-4, wd 1e-5 (0 for tokenizer, LayerNorm, biases), batch 256–1,024 [paper] |
| **ExcelFormer** (Chen et al., arXiv 2301.02819) | none | from scratch | — | 96 datasets under 10,000 rows | targets the data hunger of tabular transformers with Feat-Mix/Hid-Mix augmentation; claims to beat GBDTs on small data [paper] |
| **TabPFN v2** (Hollmann et al., Nature 2025) | synthetic-data prior | no training on the target set (in-context) | — | up to 10,000 rows, 500 features, regression supported | multi-output not stated; would need one fit per target [paper] |
| **Grinsztajn et al.** (NeurIPS 2022) | — | — | — | training sets capped at 10,000; sets under 3,000 rows excluded | trees still beat deep models on medium data [paper] |

### What this means at our size

- **Frozen use is the norm in the JEPA line, fine-tuning in the tabular
  contrastive line.** T-JEPA, VIME and SubTab freeze; SCARF, SAINT and Rubachev
  fine-tune [paper]. There is no head-to-head frozen vs fine-tuned comparison
  for a JEPA tabular encoder in what we read.
- **1,647 rows is below every SSL paper's smallest dataset** except SAINT's
  50–500-label runs (classification, about +1 AUROC point, inconsistent at 500)
  and Levin's very-low-data runs (where supervised upstream data, not SSL, is
  what helps) [paper]. Nothing here predicts a gain for us; nothing rules it
  out.
- **Where SSL helps most, it has more unlabelled than labelled data**
  (SAINT's and SCARF's partially labelled settings, S4L) [paper]. E1 pretrained
  on exactly the labelled rows. Rubachev is the exception: gains with full
  labels, but from 6,000+ rows and with target-aware objectives [paper].
- **The supervised-transformer evidence also starts at 13,000+ rows**
  (FT-Transformer) or needs augmentation built for small data (ExcelFormer)
  [paper]. A from-scratch transformer branch on 1,647 rows should be expected to
  overfit unless strongly regularised [inference].
- **Readout.** The official code feeds downstream models the full token
  sequence (flattened), not a mean over tokens as E1 does [code]. That is a
  cheaper change to the frozen arm than joint training and is worth noting as
  an alternative, but it is outside this question.
- **TabPFN v2** is the strongest published method at our size and needs no
  training on our data; it is a different baseline, not an answer to the
  joint-vs-frozen question [paper; inference].

## 3. Fit to our setup

### 3.1 What a joint model would look like

The joint model wires the encoder into DEBNetHC as below. In LP-FT no gradient
reaches the encoder until the unfreeze epoch:

```mermaid
flowchart TD
  X["34 standardized inputs"] --> ENC["Target encoder, E1 weights"]
  ENC --> Z["Mean-pool, fixed affine: z"]
  X --> CAT["34 inputs ⊕ z: 98 columns"]
  Z --> CAT
  CAT --> NET["DEBNetHC"]
  NET --> LOSS["MaskedMSELoss on DEB targets"]
  LOSS -.->|"after unfreeze, lower lr"| ENC
```

Today the encoder's output enters DEBNetHC only as 64 extra columns in a
derived CSV (`write_derived_dataset`, `run_e1.py` lines 40–54), and
`train_neural_network` builds a plain DEBNetHC over the dataset's input
columns (`train_pytorch_model.py` lines 74–84) [code]. A joint model needs:

1. **A wrapper module** (new file, e.g. `project_code/jepa/joint.py`):
   standardized 34 inputs → target encoder (no masking, [REG] dropped,
   `Encoder.forward`, `model.py` lines 92–99) → mean-pool → fixed affine with the
   training-split mean and sd of z at initialisation (so step 0 matches E1's
   inputs exactly) → concatenate with the 34 inputs → DEBNetHC with 98 inputs.
   It needs `input_transformer`/`output_transformer` attributes, because
   `DEBNetHC.predict` and `run_full` call `model.input_transformer.transform`
   (`neural_networks.py` lines 66–73; `run_full.py` line 109) [code].
   Batch-norm-style normalisation of z is not possible at batch 1; LayerNorm
   would change E1's inputs at step 0 [inference].
2. **Encoder weights from E1, not re-pretrained.** `run_e1.py` saves the target
   encoder for both arms (`pretrain/encoder.pt`, lines 114–121), and the `rand`
   arm's file holds exactly the initial weights of the `tjepa` arm of the same
   seed [code]. Joint arms can load `results/E1/{tjepa,rand,noreg}-seed-s`
   read-only: pretraining and its seed pairing come for free. The file also
   holds the context encoder (lines 116–118). E1 embeds with the target encoder,
   as the official code's probe does; the T-JEPA paper says it uses the context
   encoder (§4.1) [code; paper]. Fine-tune the target encoder to stay continuous
   with E1.
3. **Per-module optimizer.** `train_neural_network` creates one
   `AdamW(model.parameters(), lr, weight_decay)` (line 97) [code]. Joint
   training needs parameter groups: MLP at E0's lr 1.1e-4 and weight decay
   0.0317; encoder at a lower lr and weight decay 0 (decay towards zero pulls
   away from the pretrained weights; L2-SP is the alternative).
4. **An unfreeze hook** for LP-FT: freeze encoder parameters until epoch k,
   then enable them, inside the epoch loop (line 115). AdamW state for the
   encoder starts at zero at that point.
5. **Runner and checkpoint.** `run_full` hard-codes `DEBNetHC`
   (line 101) and `restore_checkpoint` rebuilds through `make_model`
   (`run_baseline.py` lines 96–98, 111) [code]; a joint runner needs its own
   model factory and checkpoint payload. Smallest change that keeps CPU
   behaviour of E0 identical: optional `model_factory` and
   `optimizer_factory`/`on_epoch_start` arguments to `train_neural_network`
   that default to today's behaviour, plus a new `run_joint.py`. A unit test
   should assert that the default path still reproduces the E0 smoke exactly
   [inference; per CLAUDE.md].

Note on pairing: `torch.manual_seed(seed)` runs at the start of
`train_neural_network` (line 53) and the training loader shuffles with the
global generator [code]. Building the wrapper consumes no random numbers if the
encoder is loaded from a file, but DEBNetHC's first layer is wider (98 inputs),
as in E1. Seeds pair arms by seed, not by identical dropout draws [inference].

### 3.2 Learning rates and the update-count problem

Pretraining: 2,100 AdamW updates at batch 256, peak lr 3.66e-4, cosine to 0
(e1-tjepa-design.md) [code/config]. E0: 1,111,725 updates at batch 1, constant
lr 1.1e-4 [code/config]. Adam's step size per parameter is roughly the learning
rate regardless of gradient scale, so at an encoder lr of 1.1e-5 the encoder
can move about 500× its whole pretraining displacement budget over a full run
[inference, order of magnitude]. With batch-1 gradients the noise is also far
larger than in pretraining. The pretrained initialisation is then likely to be
forgotten, and FT-pretrained would converge to FT-rand. Ways to keep it:

- encoder lr 1e-6 to 1.1e-5 (0.01–0.1 × MLP), weight decay 0 on the encoder;
- unfreeze late (LP-FT), so fewer updates reach it;
- L2-SP penalty towards the pretrained weights;
- dropout on z or on the encoder (pretraining used dropout 0).

These are hyperparameters, and tuning them on validation logQ would bias the
comparison with E0, which was not tuned again here. Proposal: fix one setting a
priori (below) and treat any tuning as a separate, labelled exploration.

A useful diagnostic, cheap to log: relative distance of the encoder weights
from their initialisation, and the linear probe and effective rank of z, every
25 epochs. If FT-pretrained and FT-rand end at the same distance and the same
probe, pretraining did not survive fine-tuning [inference].

### 3.3 Batch size, device and cost

Timing probe, 3 December 2026, one CPU thread, while the five `noreg` runs were
training (so absolute numbers are slightly pessimistic): optimizer step
(forward, backward, AdamW) with E0-shaped MLP heads, encoder h = 64, 2 layers,
[REG] on, synthetic inputs. Script:
a session scratch script, not in the repo (it reuses `Encoder` from `project_code/jepa/model.py`) [measured].

| Model | Batch | ms per step | ms per sample |
| --- | --- | --- | --- |
| DEBNetHC-shaped MLP, 34 inputs | 1 | 3.31 | 3.31 |
| same, 98 inputs (E1 shape) | 1 | 3.44 | 3.44 |
| encoder + MLP, joint, two parameter groups | 1 | 10.71 | 10.71 |
| encoder + MLP, joint | 16 | 14.62 | 0.91 |
| encoder + MLP, joint | 64 | 25.43 | 0.40 |
| MLP only | 16 / 64 | 3.47 / 3.82 | 0.22 / 0.06 |

Parameters: encoder 71,104; MLP with 98 inputs 31,454.

At batch 1 the overhead per step dominates, so the joint step costs 3.2× the
MLP step, not the ~45× its arithmetic would suggest. Projections from E0's
measured 48 min alone / 53 min with five in parallel
(training-readiness.md):

| Arm type | Alone | 5 seeds in parallel | 10 runs in parallel (two arms) |
| --- | --- | --- | --- |
| E0 / E1 (frozen, z precomputed) | 48 min | 53 min | ≈ 2 h (E1 as run) |
| Full joint, 675 epochs, batch 1 | ≈ 2.6 h | ≈ 2.9 h | ≈ 6–7 h |
| LP-FT, frozen half + joint half | ≈ 1.7 h | ≈ 1.9 h | ≈ 4–4.5 h |

LP-FT assumes z is cached during the frozen half; without caching the frozen
half still runs the encoder forward (cheaper than forward + backward, not
measured). The 10-run column scales by E1's observed slowdown (2.0 h at about
10 parallel runs against 53 min at five) [measured E1; inference for joint].

**GPU:** for E0 at batch 1 the RTX 3090 was 2.2× slower than one CPU thread
(training-readiness.md) [measured]. A joint step launches many more small
kernels; at batch 1 the GPU is unlikely to win, though this was not measured
[inference]. Do not mix devices within one comparison (CLAUDE.md).

**Larger batches** would make joint training cheap (batch 16: 1.5 s per epoch
against E0's 4.3 s) but change the recipe: 16× fewer updates, a different
effective learning rate, and E0's settings were tuned at batch 1. Any batch
change needs its own E0 control at that batch (E0-b16) and retuning, which is a
different experiment. Recommendation: keep batch 1 [inference].

### 3.4 Overfitting with 1,647 rows

- E1-rand: 64 extra uninformative columns lowered training loss (0.206 vs
  0.240) and raised validation logQ (0.842 vs 0.818) [measured]. Fine-tuning
  turns those columns into 64 *learned* features with 71 k parameters behind
  them: more capacity on the same 1,647 rows [inference].
- E0's validation logQ reaches its minimum between epochs 379 and 621 and
  drifts up afterwards, with no early stopping [measured]. Joint models will
  likely peak earlier; reporting the final epoch, as for E0, is correct for
  fairness, but log the minimum and its epoch too.
- Ten targets with partial masks: per-target sample sizes are smaller than
  1,647 for some targets [code: `MaskedMSELoss`]; the encoder is shared across
  all of them, which regularises somewhat [inference].

### 3.5 Keeping the comparison with E0 fair

- Same data and split, `MaskedMSELoss`, output scaler and clamp, AdamW at
  lr 1.1e-4 / weight decay 0.0317 for DEBNetHC, batch 1, 675 epochs in total
  (frozen + unfrozen), no early stopping, CPU, one thread per run, seeds 42–46.
- Primary endpoint: final-epoch validation logQ, mean ± sd and paired by seed
  against E0, E1 and the matched control. Test is not scored.
- Encoder hyperparameters fixed before the runs and written here; no tuning on
  validation logQ for the confirmatory arms.
- Pretrained encoders loaded from E1's saved files of the same seed, so
  pretraining variance stays inside the seed spread, as in E1.

## 4. Recommendation

**First decide whether this is the right next experiment.** E1 says the
T-JEPA z, learned from the same 1,647 species, holds little beyond the raw
inputs. Fine-tuning can only change how that information is used; more
pretraining data (E2) changes the information itself. If the PC has one night,
E2 is the stronger bet; joint training is the right test of the "frozen
features are the bottleneck" explanation [inference].

If joint training is run, in this order:

| Step | Arm | Encoder start | Schedule | Question | Runs | Wall-clock (5 parallel) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | — | — | wait for `noreg` | choose the encoder (`tjepa` or `noreg`) on validation logQ of E1 vs E1-noreg | 0 | — |
| 1 | **J1** (LP-FT) | pretrained, same seed | frozen epochs 1–337, then encoder lr 1.1e-5, wd 0 | does adapting the encoder help? | 5 | ≈ 1.9 h |
| 1 | **J1-rand** | E1-rand weights, same seed | identical | does *pretraining* help once the encoder adapts? | 5 | ≈ 1.9 h |
| 2 (if J1 < E0) | J2 / J2-rand | as above | unfrozen from epoch 1, encoder lr 1.1e-5 | is the LP stage needed? | 10 | ≈ 3 h per arm |
| 3 (optional) | Scratch | random | encoder at MLP lr, from epoch 1 | does a supervised transformer branch help at all? | 5 | ≈ 3 h |
| 4 (only if J1 overfits) | J1 + JEPA aux | pretrained | J1 + λ · JEPA loss | does SSL as regulariser help? | ≥ 5 + λ choice | ≥ 3 h |

Step 1 runs both arms together: ten runs, about 4–4.5 h in one night, or two
batches of five at about 1.9 h each.

Reading rules, fixed now. Each comparison answers one question:

```mermaid
flowchart LR
  J1["J1"] ---|"does pretraining help?"| JR["J1-rand"]
  J1 ---|"thesis result"| E0["E0"]
  J1 ---|"did unfreezing help?"| E1["E1"]
```

- **J1 vs J1-rand** isolates pretraining under fine-tuning (the analogue of
  E1 vs E1-rand). **J1 vs E0** is the result that matters for the thesis. **J1
  vs E1** says whether unfreezing helped.
- As in E1, a difference smaller than the seed spread is not a result. Report
  paired differences by seed and the count of seeds in each direction.
- Log encoder drift and the z probe/rank every 25 epochs (§3.2); if J1 and
  J1-rand end at the same place, pretraining was forgotten, whatever logQ says.

Expected outcome, as a prior and not a result: J1 between E1 and E0, J1-rand
close to E1-rand or slightly better; a gain over E0 larger than one seed sd
would be a surprise given the screen [inference].

Code needed (not done): §3.1 items 1–5, about one wrapper module, an optional
hook in `train_neural_network`, a `run_joint.py` runner and tests that the E0
path is unchanged. To be reviewed with Diogo before implementation, since it
edits upstream training code.

## Sources

Papers (full text read unless marked):

- Thimonier, De Melo Costa, Popineau, Rimmel, Doan. *T-JEPA: Augmentation-Free
  Self-Supervised Learning for Tabular Data.* ICLR 2025.
  [arXiv 2410.05016](https://arxiv.org/abs/2410.05016). Code:
  [jose-melo/t-jepa](https://github.com/jose-melo/t-jepa), commit `98dda991`
  (local clone, read statically).
- Kumar, Raghunathan, Jones, Ma, Liang. *Fine-Tuning can Distort Pretrained
  Features and Underperform Out-of-Distribution.* ICLR 2022.
  [arXiv 2202.10054](https://arxiv.org/abs/2202.10054).
- Bahri, Jiang, Tay, Metzler. *SCARF.* ICLR 2022.
  [arXiv 2106.15147](https://arxiv.org/abs/2106.15147).
- Yoon, Zhang, Jordon, van der Schaar. *VIME.* NeurIPS 2020 (proceedings PDF;
  code [jsyoon0823/VIME](https://github.com/jsyoon0823/VIME)).
- Somepalli, Goldblum, Schwarzschild, Bruss, Goldstein. *SAINT.*
  [arXiv 2106.01342](https://arxiv.org/abs/2106.01342) (preprint).
- Ucar, Hajiramezanali, Edwards. *SubTab.* NeurIPS 2021.
  [arXiv 2110.04361](https://arxiv.org/abs/2110.04361).
- Gorishniy, Rubachev, Khrulkov, Babenko. *Revisiting Deep Learning Models for
  Tabular Data* (FT-Transformer). NeurIPS 2021.
  [arXiv 2106.11959](https://arxiv.org/abs/2106.11959).
- Rubachev, Alekberov, Gorishniy, Babenko. *Revisiting Pretraining Objectives
  for Tabular Deep Learning.* [arXiv 2207.03208](https://arxiv.org/abs/2207.03208)
  (preprint).
- Levin et al. *Transfer Learning with Deep Tabular Models.* ICLR 2023.
  [arXiv 2206.15306](https://arxiv.org/abs/2206.15306).
- Chen, Yan, Chen, Chen, Wu, Sun. *ExcelFormer.*
  [arXiv 2301.02819](https://arxiv.org/abs/2301.02819) v8 (venue not checked).
- Hollmann et al. *Accurate predictions on small data with a tabular foundation
  model.* Nature 637, 319–326 (2025); TabPFN v1
  [arXiv 2207.01848](https://arxiv.org/abs/2207.01848).
- Grinsztajn, Oyallon, Varoquaux. *Why do tree-based models still outperform
  deep learning on typical tabular data?* NeurIPS 2022 Datasets and Benchmarks.
  [arXiv 2207.08815](https://arxiv.org/abs/2207.08815).
- Lee et al. *Surgical Fine-Tuning Improves Adaptation to Distribution Shifts.*
  ICLR 2023. [arXiv 2210.11466](https://arxiv.org/abs/2210.11466).
- Howard, Ruder. *Universal Language Model Fine-tuning for Text
  Classification* (ULMFiT). ACL 2018.
  [arXiv 1801.06146](https://arxiv.org/abs/1801.06146).
- Li, Grandvalet, Davoine. *Explicit Inductive Bias for Transfer Learning with
  Convolutional Networks* (L2-SP). ICML 2018.
  [arXiv 1802.01483](https://arxiv.org/abs/1802.01483) (abstract only).
- Zhai, Oliver, Kolesnikov, Beyer. *S4L: Self-Supervised Semi-Supervised
  Learning.* ICCV 2019. [arXiv 1905.03670](https://arxiv.org/abs/1905.03670).
- Assran et al. *I-JEPA.* CVPR 2023.
  [arXiv 2301.08243](https://arxiv.org/abs/2301.08243).
- He et al. *Masked Autoencoders Are Scalable Vision Learners.* CVPR 2022.
  [arXiv 2111.06377](https://arxiv.org/abs/2111.06377).

Repository (read statically): `project_code/train/run_e1.py`,
`project_code/jepa/model.py`, `project_code/train/train_pytorch_model.py`,
`project_code/algorithms/neural_networks.py`, `project_code/train/run_full.py`,
`project_code/train/run_baseline.py`, `configs/hc_initnet.json`,
`configs/e1_tjepa.json`; results quoted from `docs/e1-tjepa-design.md` and
`docs/training-readiness.md`.
