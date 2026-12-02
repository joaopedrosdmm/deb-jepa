# E1 — anti-collapse mechanisms and the T-JEPA [REG] token: research note

Status: **research note, nothing implemented, nothing decided** (2 December 2026).
It supports the open anti-collapse point of the E1 proposal
([e1-tjepa-design.md](e1-tjepa-design.md)) and is input for João's and Diogo's
decision. Literature searched up to 2 December 2026.

Evidence labels used below:

- **[paper]** stated in the cited paper (section given); **[code]** read in the
  cited repository at the given commit; **[code, checked]** also confirmed by
  running the repository's own modules on one toy batch (§2.2);
- **[inference]** my reasoning from those sources, not stated by them;
- **[hypothesis]** a proposed explanation that no cited source tests;
- **[not verified]** taken from an abstract, search summary or memory and not
  checked in the full text.

Relationships between methods are graded with the claim-strength ladder of
João's skill library (rung 1 = identity … 5 = shared mechanism, 6 = empirical
analogy, 7 = metaphor).

## Summary

1. **Two kinds of collapse.** *Complete* collapse maps every input to the same
   vector; *dimensional* collapse keeps samples apart but in a low-dimensional
   subspace ([Jing et al., ICLR 2022](https://arxiv.org/abs/2110.09348)). The
   JEPA loss is minimised by a constant encoder, so every JEPA needs something
   that makes that solution unreachable or unstable
   ([Var-JEPA, ICML 2026, §1](https://arxiv.org/abs/2603.20111)).
2. **Mechanisms fall into three families**: *dynamics* (EMA target, stop-gradient,
   predictor design and initialisation, frozen teacher), *explicit regularisers*
   on the embedding distribution (VICReg, Barlow Twins, whitening, DINO
   centering/sharpening, SIGReg and its 2026 descendants), and
   *architecture tokens* (registers, T-JEPA's [REG]). Only the second family
   targets dimensional collapse directly.
3. **The [REG] evidence is thin.** T-JEPA's claim that [REG] is "critical"
   rests on one training-loss figure on one dataset (Jannis, Fig. 4) with no
   reported seeds and no downstream comparison. No follow-up paper analyses
   [REG]; the newest tabular-JEPA collapse study, by four of T-JEPA's five authors
   ([Drive vs. Decay, NeurIPS 2026](https://arxiv.org/abs/2610.02344)), does not
   mention it, and its T-JEPA runs collapse in some configurations although its
   code defaults to one [REG]/[CLS] token [inference].
4. **The official code does not do what the paper describes.** In
   `jose-melo/t-jepa` the [REG] token is the `[CLS]` token of the tokenizer,
   prepended at position 0, while masks are drawn from feature indices
   `0 … d−1` over a sequence of length `d+1`. So the token can be masked and can
   be a prediction target, the last feature is never in a context or target
   mask, and the token's output is kept for downstream models [code, checked].
   The paper says [REG] is never masked, dropped before the predictor
   and discarded downstream (§3, App. H). Whichever version produced Fig. 4, the
   ablation over the number of [REG] tokens may be confounded with these
   changes.
5. **Recommendation for E1.** Keep the T-JEPA mechanism as the first
   configuration (EMA + stop-gradient + one [REG] with the *paper's* semantics),
   but treat it as a hypothesis to test, not a guarantee: gate pretraining on
   collapse diagnostics, run a cheap pretraining-only ablation (no [REG],
   ResidualPred predictor, VICReg variance–covariance, SIGReg without EMA), and
   pre-register the fallback order. Details in
   [Recommendation for E1](#recommendation-for-e1).

## 1. Mechanisms: comparison

"Cost" is the extra cost per training step relative to a plain JEPA step. B is
the batch size, K the embedding width.

| Mechanism (primary source) | How it works | Collapse it targets | Evidence | Cost | Known failure modes | Fit to E1 |
| --- | --- | --- | --- | --- | --- | --- |
| **EMA target + stop-gradient** (BYOL, [Grill et al. 2020](https://arxiv.org/abs/2006.07733); I-JEPA, [Assran et al. 2023](https://arxiv.org/abs/2301.08243); V-JEPA, [Bardes et al. 2024](https://arxiv.org/abs/2404.08471); [V-JEPA 2](https://arxiv.org/abs/2506.09985)) | Target encoder is a slow EMA of the online/context encoder; no gradient flows into it | Complete collapse, via training dynamics only; the constant solution stays a minimum of the loss ([Var-JEPA §1](https://arxiv.org/abs/2603.20111)) | Large-scale vision and video. BYOL: removing either the predictor or the target network collapses (Table 5b) [paper] | One extra forward pass of the target encoder | Early collapse reported by T-JEPA (§5.2) and in its I-JEPA rerun at batch 16; [C-JEPA](https://arxiv.org/abs/2410.19560) argues EMA does not prevent "entire collapse"; Drive vs. Decay: EMA only sets the timescale and cannot by itself decide whether a mode escapes collapse (§5, Mechanism 3) [paper] | Already in the E1 proposal; necessary, probably not sufficient |
| **Stop-gradient without EMA** (SimSiam, [Chen & He 2020](https://arxiv.org/abs/2011.10566)) | Same, target branch is the online encoder itself | Complete collapse | "Without stop-gradient it degenerates immediately" [paper] | None | Relies on the predictor; theory in [Tian et al. 2021](https://arxiv.org/abs/2102.06810) | Not needed if EMA is kept |
| **Predictor design** (BYOL; DirectPred, [Tian et al. 2021](https://arxiv.org/abs/2102.06810); I-JEPA narrow predictor; **ResidualPred**, [Drive vs. Decay 2026](https://arxiv.org/abs/2610.02344)) | Asymmetric predictor on the online branch. Drive vs. Decay: a per-mode ratio μ = drive/decay decides early escape; μ ∝ 1/α for predictor init scale α; ResidualPred adds a diagonal attention bias β_init ≈ 10 so the predictor starts near identity | Complete and dimensional: the count of modes with μ > 1 bounds the emerging rank (rank budget) | Linear theory + > 800 tabular-JEPA configurations on aloi, helena, jannis (65k–108k rows); ResidualPred improves T-JEPA on jannis/helena and I-JEPA on CIFAR/STL/ImageNet pilots (Table 4, §6.2) [paper]. One group; partial, seed-dependent escape at deeply subcritical settings (§7) | ≈ 0 (one bias term) | Theory is linear; uniform attention at init (A ≈ 11ᵀ/N) is the collapsing regime; frozen ResidualPred predictor collapses (App. I.8) | **High**: tabular, T-JEPA-specific evidence, no new loss weight |
| **Variance–covariance regulariser** (VICReg, [Bardes et al. ICLR 2022](https://arxiv.org/abs/2105.04906); C-JEPA, [Mo & Tong 2024](https://arxiv.org/abs/2410.19560)) | Hinge keeps each dimension's batch std above a threshold; covariance term decorrelates dimensions | Variance term: complete collapse; covariance term: dimensional ("Without variance regularization the representations immediately collapse", VICReg ablation) [paper] | ImageNet; C-JEPA adds it to I-JEPA and reports faster, better convergence [paper, abstract-level for C-JEPA results] | O(B·K²) per branch; trivial at K = 64 | Batch statistics; extra weights to tune; acts on what it is applied to (projector vs backbone mismatch, [λ-JEPA 2026](https://arxiv.org/abs/2609.35288)) | **Medium–high** as an ablation; simple |
| **Redundancy reduction** (Barlow Twins, [Zbontar et al. ICML 2021](https://arxiv.org/abs/2103.03230)) | Cross-correlation of two branches' embeddings driven to identity | Complete + dimensional | ImageNet; works at small batch, benefits from very wide projectors (8192) [paper] | O(B·K²) | Needs two symmetric views of one sample; in a masked-prediction JEPA there is no natural pair of full embeddings | Low |
| **Whitening** (W-MSE, [Ermolov et al. ICML 2021](https://arxiv.org/abs/2007.06346)) | Batch whitening (Cholesky) before an MSE between views | Complete + dimensional by construction | CIFAR/ImageNet-100 scale [paper] | O(K³) per sub-batch | Needs sub-batches larger than K; instability for larger K (§ on batch slicing) [paper] | Low (B = 256, K = 64 is feasible but noisy) |
| **Centering + sharpening** (DINO, [Caron et al. 2021](https://arxiv.org/abs/2104.14294); Sinkhorn-Knopp centering and KoLeo in DINOv2, [Oquab et al. 2023](https://arxiv.org/abs/2304.07193)) | Teacher softmax outputs over prototypes are centred (running mean) and sharpened (low temperature) | Centering stops one dimension dominating but pushes to uniform; sharpening does the opposite; both needed (ablation on their complementarity) [paper] | Large-scale vision | Prototype head + softmax | Needs a classification-style head, not latent regression | Low |
| **Register tokens** ([Darcet et al. ICLR 2024](https://arxiv.org/abs/2309.16588); test-time registers, [Jiang et al. NeurIPS 2025](https://arxiv.org/abs/2506.08010)) | Extra learnable input tokens, discarded at the output | **Not an anti-collapse method.** They absorb high-norm "artifact" tokens used for global computation | Artifacts appear in models ≥ ViT-L and only after about a third of DINOv2 training; one register gives most of the benefit [paper] | +1 token | — | Indirect: the inspiration for [REG] |
| **[REG] token** (T-JEPA, [Thimonier et al. ICLR 2025](https://arxiv.org/abs/2410.05016)) | One learnable constant token on both encoder paths | Claimed: escape from the initial (complete) collapse | One dataset, training-loss curves (Fig. 4) — see §2 | +1 token | Not sufficient on its own in Drive vs. Decay's T-JEPA runs [inference]; Var-JEPA reports T-JEPA collapsing on Covertype and MNIST-as-tabular [paper; whether [REG] was used there is not stated] | Default in the E1 proposal |
| **SIGReg / LeJEPA** ([Balestriero & LeCun 2025](https://arxiv.org/abs/2511.08544)) | Project embeddings on random directions; an Epps–Pulley characteristic-function test pushes each 1-D projection towards N(0,1), so the embedding distribution tends to an isotropic Gaussian (Def. 2, §4.2) | Complete + dimensional (targets the whole distribution) | 10+ datasets, 60+ architectures; one trade-off λ (recommended default 0.05); competitive from batch 128 and bias minimal "even for minibatches as small as 16"; in-domain small-data pretraining beats frontier transfer (Galaxy10, §6.3) [paper]; [Mine-JEPA 2026](https://arxiv.org/abs/2604.00383): 1,170 unlabeled sonar images [abstract] | O(B · slices), linear in B | Isotropic Gaussian is in tension with low-dimensional data manifolds ([UR-JEPA 2026](https://arxiv.org/abs/2606.01443)); an encoder ending in LayerNorm saturated to one direction in a tabular toy (ROC-AUC 0.29 vs 0.87 without) — single toy result in [jepa-od README](https://github.com/kishordgupta/jepa-od) [not peer-reviewed] | **High** as an ablation; changes the method (no EMA) |
| **SIGReg descendants** (KerJEPA, [Zimmermann et al. 2025](https://arxiv.org/abs/2512.19605); λ-JEPA/SACReg, [Demirel et al. 2026](https://arxiv.org/abs/2609.35288); UR-JEPA) | Kernel discrepancies to a prior; spectral λ-balance across layers; rectifiable-measure target | Dimensional, including in the backbone (λ-JEPA) | Vision, ImageNet-scale [abstract-level, not verified in full text] | Varies | Young, single-group results | Low for now |
| **Frozen teacher** (SALT, [Li et al., ICLR 2026](https://arxiv.org/abs/2509.24317)) | Stage 1: teacher trained by masked reconstruction; stage 2: frozen teacher's latents are the targets | Complete: a fixed target cannot co-collapse | Video; student beats V-JEPA 2 at matched FLOPs; student robust to teacher quality [abstract] | Two stages | Not a T-JEPA anymore | Possible later arm; masked-feature reconstruction is easy on tabular data |
| **Variational objective** (Var-JEPA / Var-T-JEPA, [Gögl & Yau, ICML 2026](https://arxiv.org/abs/2603.20111)) | ELBO with decoders and KL terms; JEPA as a deterministic special case | Complete (removing reconstruction terms collapses, Table 1) | Tabular: Adult, Covertype, Electricity, Credit Card, Bank Marketing; improves over T-JEPA [paper] | Decoders | Heavier; different method | Out of scope for E1 |
| **Orthogonality regularisation** ([He et al., NeurIPS 2024](https://arxiv.org/abs/2411.00392)) | Penalises non-orthogonal weight matrices in the encoder | Dimensional (weights, features) | Vision [abstract] | Small | — | Low |

Graded relationships:

- SIGReg ↔ VICReg: **rung 4 (limit equivalence)** for one choice of test.
  LeJEPA states that with the moment test T = mean² + (std − 1)², SIGReg recovers
  VICReg's variance/mean constraints in the limit of many slices (§ related work,
  derivation in App. B.14) [paper; derivation not re-checked]. With the
  Epps–Pulley test used in practice, the relation is **rung 5** (both constrain
  the batch embedding distribution; SIGReg matches all moments, VICReg the
  first two).
- KerJEPA ↔ SIGReg: **rung 2/4** claimed by KerJEPA (SIGReg's Epps–Pulley
  approximates a sliced MMD with Gaussian kernel and prior) [abstract only].
- Drive vs. Decay ↔ seven mechanisms (weight decay, SIGReg, VICReg hinge,
  mimetic init, identity predictor, predictor scale, EMA): each written as a
  "dose" on μ **in the linear model** (Table 3, App. J) — rung 5 for real
  networks; the authors themselves limit the quantitative claim to tabular data
  and linear theory (§7).
- [REG] ↔ register tokens: **rung 7 (metaphor), at most rung 5**. Same
  ingredient (an extra learned input token discarded at the output), but a
  different claimed function, scale and training phase (see §2.4).

### Small-data evidence

No source tests JEPA collapse at ~1.6k tabular rows. The smallest tabular sets
in the JEPA papers read here are Adult (~49k rows, Var-JEPA) and helena (65k,
Drive vs. Decay); T-JEPA's smallest is about 20k. The small-data evidence that
exists is for SIGReg in vision (Galaxy10 per-class subsets in LeJEPA §6.3;
Mine-JEPA with 1,170 images). One 2026 tabular result is a caution against
expecting gains at all: in a tabular-foundation-model prior, the JEPA latent
term first collapsed the encoder to a constant map, and once stabilised (EMA
difference target) the JEPA arm trailed the value-only arm on 147 datasets
([Jeon et al. 2026](https://arxiv.org/abs/2609.25541)) [abstract]. Another
warns that healthy linear-probe accuracy and effective rank can coexist with a
representation that carries no instance information
([Rabby & Auer 2026](https://arxiv.org/abs/2608.20516)) [abstract], which is
why the diagnostics below include an input-reconstruction probe.

## 2. The [REG] token in T-JEPA

Sources: paper [arXiv 2410.05016v3](https://arxiv.org/abs/2410.05016) (ICLR
2025, [OpenReview](https://openreview.net/forum?id=gx3LMRB15C)); code
[jose-melo/t-jepa](https://github.com/jose-melo/t-jepa) at commit
`98dda991` (28 September 2024, the only and latest push; the repository has no
other branch). The repository's three open issues do not discuss [REG].

### 2.1 What the paper says

- **§3 (Regularizing Token)** [paper]: one [REG] token, "inspired from the
  register token" of Darcet et al., with its own learned embedding, appended to
  the embedded sample. "In both context and target masking, the regularizing
  token is never masked." It is "only used to train T-JEPA and is discarded when
  training supervised classifiers".
- **App. H (Fig. 7)** [paper]: the context path concatenates the masked feature
  embeddings and [REG] (l_mc + 1 tokens); the target path the full sample and
  [REG] (d + 1 tokens). The target mask drops [REG] from the targets; [REG] is
  dropped from the context output before the predictor. So [REG] influences
  learning only through attention inside the two encoders. All main
  experiments use one [REG].
- **§5.2 (Representation Collapse)** [paper]: JEPA training shows an *initial
  collapse* — the loss falls near 0 within a few iterations — which the authors
  attribute to the EMA coupling. They report the same regime when re-training
  I-JEPA on ImageNet-1K with the official code but batch size 16 (Fig. 3).
  Fig. 4: on Jannis without [REG] the loss stays in the collapsed regime; with
  "one or more" tokens it escapes. **This is the entire evidence for [REG]**:
  one dataset, training loss only, no seed count, no downstream accuracy with
  vs without [REG], no other dataset. The paper presents the effect as
  observed, not explained ("we empirically uncover", §1).
- **App. D** [paper]: two earlier pipelines (fixed-length masking with mask
  indicators, and a modified predictor) were discarded because they collapsed.

### 2.2 What the code does

Read at commit `98dda991`. Points 1–4 were then confirmed on 2 December 2026 by
running the repository's own `Encoder`, `MaskCollator`, `apply_masks_from_idx`
and `Predictors` (CPU, `deb-jepa` environment, no training) on a toy
all-numerical table with d = 6 features and a batch of 512, identifying each
gathered token by exact equality with the unmasked sequence:

| | `n_cls_tokens = 1` | `n_cls_tokens = 2` |
| --- | --- | --- |
| Mask indices drawn | 0–5 | 0–5 |
| Token sequence length | 7 ([REG] at 0, features at 1–6) | 8 ([REG] at 0–1, features at 2–7) |
| Mask index = sequence position, every context token | yes | yes |
| [REG] in the context | 35.7 % of samples | 30.9 % / 34.0 % |
| [REG] as a prediction target | 48.0 % of target masks | 52.0 % / 48.8 % |
| Last feature(s) in context or targets | 0 % (feature 5) | 0 % (features 4 and 5) |
| Downstream embedding shape | (512, 7, 8): [REG] kept | (512, 8, 8): [REG] kept |

The predictor's output and the target had the same shape, so the loss runs
silently with this indexing. On Windows the collator's masks are `int32`
(`np.arange` default there) and the encoder's `torch.gather` rejects them; the
check cast them to `int64`, as they are on Linux. The official code therefore
does not run unmodified on the training PC [code, checked].

1. **[REG] is the tokenizer's `[CLS]` token.** `Tokenizer.forward`
   (`src/encoder.py`) prepends `n_cls_tokens` columns of ones, so the token is a
   learned weight row plus the sinusoidal position code of position 0 (its bias
   is zero) — a constant, sample-independent input. `--n_cls_tokens` defaults to
   1 (`src/configs.py`); `scripts/launch_tjepa.sh` sets `N_CLS_TOKENS=1`.
2. **Masks ignore the extra token.** `MaskCollator` (`src/mask.py`) is built with
   `dataset.D` (`run.py`) and draws context and target indices from
   `np.arange(n_features)`, `n_features = len(batch[0]) = D`. Those indices are
   applied by `apply_masks_from_idx` (`src/utils/train_utils.py`, a `gather` on
   dimension 1) to the token sequence of length `D + n_cls_tokens`, both to the
   context encoder input (`Encoder.in_embbed_sample`) and to the target encoder
   output (`Trainer.train`, `src/train.py`). Consequences [code, checked]:
   - index 0 is [REG], so [REG] is *in* the context only when index 0 is drawn,
     and is a *prediction target* when index 0 falls in a target mask;
   - token `D` (the last feature) is never in any context or target mask: the
     context encoder never sees it and it is never predicted, though the target
     encoder attends to it;
   - with `n_cls_tokens = k`, the last k features are excluded the same way, so
     changing the number of [REG] tokens also changes which features take part
     in the task. If Fig. 4 was produced with this code, its "0 vs ≥ 1 [REG]"
     comparison is confounded [inference].
3. **The predictor uses the same index space.** `TransformerPredictor`
   (`src/predictors.py`) has fixed sinusoidal position embeddings for `D`
   positions indexed by the same masks, and its mask token is initialised with
   std 0.02. [REG] reaches the predictor whenever it is in the context mask;
   nothing drops it.
4. **[REG] is kept downstream.** `OnlineDataset.load` encodes the full sequence
   with the target encoder; downstream models set
   `input_dim = D + extra_cls` (`extra_cls = 1` in `mlp.py`, `resnet.py`,
   `fttransformer.py`; `n_cls_tokens` in `linear_probing.py`).
5. **Other paper–code differences relevant to E1**: position information is a
   fixed sinusoidal code (`PositionalEncoding`, base 100); the learned
   feature-index embedding is off in the launch script and, as written, adds a
   `D`-row tensor to the masked sequence, which looks shape-incompatible with
   masking [inference]. The EMA momentum rises *linearly* from 0.996 to 1
   (`run.py`), not by a cosine. The Jannis launch script uses a 16-layer
   encoder, a 16-layer predictor of width 16, and a context share of 14–37 %.
6. **Same code in the follow-up.** The
   [drive-vs-decay](https://github.com/jose-melo/drive-vs-decay) repository
   (pushed 1 October 2026) reuses the tokenizer and mask collator unchanged
   (`tabular/src/encoder.py`, `tabular/src/mask.py`; `n_cls_tokens` default 1)
   [code, diff against T-JEPA].

### 2.3 Follow-up work

Searched 2 December 2026 (web search plus arXiv metadata for each hit).

- **No paper analyses [REG]** specifically.
- **Drive vs. Decay** ([De Melo Costa et al., NeurIPS 2026](https://arxiv.org/abs/2610.02344);
  four of its five authors are T-JEPA authors, and the first is the owner of the
  T-JEPA repository) studies T-JEPA collapse in depth and never
  mentions [REG]. Its T-JEPA runs on Jannis collapse (effective rank ≈ 4.6,
  linear-probe accuracy 0.464 = class prior) at low context ratio with medium or
  high predictor scale (Table 1, App. I.3) [paper]. Since its code defaults to
  one [CLS]/[REG] token, [REG] was presumably present in those runs [inference].
- **Var-JEPA** ([ICML 2026](https://arxiv.org/abs/2603.20111)) reports the T-JEPA
  baseline collapsing to near-random accuracy on Covertype and MNIST-as-tabular
  (§ results) [paper]; it does not say whether [REG] was used.
- **jepa-od** ([GitHub](https://github.com/kishordgupta/jepa-od), not
  peer-reviewed) re-implements T-JEPA with EMA + [REG] from the paper and code
  defaults, but uses SIGReg by default in its own detectors.

### 2.4 Why might [REG] work? Explanations, separated by evidence

| # | Explanation | Status | Evidence for / against | Test that would separate it |
| --- | --- | --- | --- | --- |
| H1 | **Attention sink / no-op slot.** A constant token gives each softmax head somewhere to put attention mass, so a token can keep its own state (near-identity update through the residual) instead of averaging all tokens. Uniform attention (A ≈ 11ᵀ/N) is exactly the regime Drive vs. Decay identifies as collapsing μ in a transformer predictor (§6.1), and an identity-biased attention (ResidualPred) is its fix | [hypothesis] | For: sinks act like key biases storing "extra attention scores" that need not contribute to values ([Gu et al., ICLR 2025](https://arxiv.org/abs/2410.10781)); massive activations act as fixed biases ([Sun et al. 2024](https://arxiv.org/abs/2402.17762)); sinks exist even in small LMs; a dedicated sink token helps in [StreamingLLM](https://arxiv.org/abs/2309.17453). Against: in T-JEPA's *paper* semantics [REG] never enters the predictor, where Drive vs. Decay locates the problem; its role would have to be in the encoders | Log attention mass on [REG] per layer/head; compare [REG] with ResidualPred, or with an attention bias and no extra token (as in [Jiang et al. 2025](https://arxiv.org/abs/2506.08010)) |
| H2 | **Register effect as in Darcet et al.** (absorbing high-norm global-computation tokens) | [hypothesis], weak | Against: registers fix artifacts that appear in ≥ ViT-L models after about a third of training; T-JEPA's effect is in small models in the first iterations | Check token norms early in training |
| H3 | **Implementation side effects** (official-code semantics): [REG] as a predictable "global summary" target (it attends to all tokens in the target encoder), and one feature permanently hidden from the context | [inference] from §2.2; effect on collapse untested | The index mismatch is in the public code (checked on a toy batch); whether Fig. 4 used it is unknown | Re-run the Fig. 4 ablation with corrected indices (paper semantics) vs code semantics |
| H4 | **Marginal shift of a near-critical system.** Escape from the collapsed fixed point depends on μ ≈ 1 locally; any small change (one more token, different init) can tip a borderline configuration | [hypothesis] | For: Drive vs. Decay finds escape partial and seed-dependent near the boundary (§7); Fig. 4 is one run per setting on one dataset. Against: none found | Several seeds × several datasets × 0/1 [REG], at configurations on both sides of μ = 1 |

What can be said with evidence: on one dataset, under the authors' setup, the
training loss left the collapsed regime when one or more [REG] tokens were
added. Why, how general it is, and whether it changes downstream accuracy are
open.

## 3. Recommendation for E1

E1's setting: 1,647 training species, 14 tokens, h = 64, about 7 steps per
epoch (≈ 2,100 steps in 300 epochs), frozen encoder, z = mean of 14 output
tokens fed to the E0 MLP. With EMA momentum 0.996 the target's time constant is
about 1/(1 − 0.996) = 250 steps, roughly 36 epochs [inference].

### 3.1 First configuration (the E1 arm)

Keep T-JEPA's mechanism, because E1 tests T-JEPA:

- EMA target + stop-gradient as proposed (0.996 → 1; note the official code
  ramps linearly, the proposal says cosine — pick one and record it);
- **one [REG] with the paper's semantics** (never masked, dropped before the
  predictor and before pooling z). Do *not* copy the official code's indexing;
  the E1 proposal already describes the paper's version;
- small predictor initialisation (the code's std 0.02) and the proposal's
  context share of 30–70 %, which is higher than the Jannis script's 14–37 %.
  Drive vs. Decay ties low context ratio and large predictor scale to collapse
  in T-JEPA (Table 1), so the proposal's direction is the safer one [inference].

**Gate**: accept a pretrained encoder for the downstream arms only if the
diagnostics in §3.3 show no collapse relative to the E1-rand encoder and the raw
inputs. If it fails, use the first fallback below as the E1 arm and report the
failure — itself a result about T-JEPA at this data size.

### 3.2 Ablations (pretraining only, cheap)

Pretraining on 1,647 rows is short (timing probe still pending), so a screen of
mechanisms × 3 pretraining seeds costs little; only the selected encoder goes
through the 5-seed downstream recipe (~53 min per seed on CPU).

| ID | Mechanism | Question it answers | Fallback order |
| --- | --- | --- | --- |
| P0 | EMA + SG, no [REG] | Does [REG] matter at all here? | — |
| P1 | EMA + SG + [REG] (paper semantics) | The E1 default | default |
| P2 | P1 + ResidualPred (diagonal attention bias β_init = 10 in the predictor) | Tabular-JEPA-specific fix, no loss weight | 1st |
| P3 | P1 + VICReg variance–covariance on the pooled context-encoder output (C-JEPA style) | Does an explicit spread term help? | 3rd |
| P4 | SIGReg (λ = 0.05 start), shared encoder, no EMA (LeJEPA style); apply it to pooled z before any final LayerNorm, or remove that LayerNorm | Does a distribution-level regulariser beat the EMA dynamics? | 2nd |
| P5 (optional) | P1 with the official code's [REG] semantics | Is the reference implementation's behaviour different? | — |

Fallback order rationale: P2 has tabular T-JEPA evidence and no extra loss
weight; P4 has the broadest and the only small-data evidence but changes the
method's identity; P3 adds two weights to tune. If a non-default configuration
is clearly better on the selection probe, add it as one extra downstream arm
rather than replacing E1.

Selection must not use validation logQ. Prefer a **5-fold ridge probe inside
the training split** to the validation probe in the current proposal, so the
validation split stays untouched until the downstream comparison (open
question 2).

### 3.3 Collapse diagnostics to log

Computed every few epochs on all training species, encoders in eval mode, no
masking, [REG] excluded unless stated:

1. **Per-dimension standard deviation** of pooled z across species: minimum,
   median, and the number of dimensions below 1 % of the largest (complete
   collapse drives all to 0). The target encoder ends in LayerNorm, so per-sample
   norms are fixed and only across-sample spread is informative.
2. **Per-token spread**: for each of the 14 tokens, the mean over dimensions of
   the across-species std — catches tokens that became constant, which pooling
   can hide.
3. **Effective rank** (RankMe, [Garrido et al. 2023](https://arxiv.org/abs/2210.02885);
   the definition used by Drive vs. Decay, App. H) of pooled z (≤ 64) and of the
   concatenated 14 × 64 representation. Report it next to two references: the
   standardised raw inputs and the E1-rand encoder. Drive vs. Decay found fresh
   encoders already low (1.3–1.9 on helena vs 8.8 for raw features, Fig. 13), so
   absolute thresholds are not portable.
4. **Mean pairwise cosine similarity** of pooled z (→ 1 under complete collapse).
5. **Loss with target spread**: prediction loss divided by the target
   representations' variance. A loss near 0 is not success — "near-zero MSE can
   accompany degenerate embeddings" (Drive vs. Decay §6.2).
6. **Probes**, ridge, fitted on training species with 5-fold CV:
   (a) pooled z → transformed DEB targets, per target on observed rows only (the
   targets are partially missing, as E0's `MaskedMSELoss` reflects);
   (b) pooled z → the 34 raw inputs (input-information probe; guards against a
   representation that looks healthy on rank and task probe but lost instance
   information, as in Rabby & Auer 2026);
   (c) the same probes on raw inputs and on E1-rand, as references.
7. **Attention mass on [REG]** per layer and head (tests H1; cheap).
8. **EMA momentum and learning rate** per epoch, so collapse onsets can be
   aligned with the schedules.

LiDAR ([Thilak et al. 2023](https://arxiv.org/abs/2312.04000)) needs surrogate
classes from the SSL task and is less natural here; the KL/Euclidean metrics in
T-JEPA's code compare two random samples at a time and are weaker than 1–6.

## 4. Open questions

1. **Which [REG] semantics?** Paper (recommended) or official code. The
   difference could be confirmed with the authors; contacting them is João's
   call.
2. **Selection data**: train-split cross-validated probe (recommended) or the
   validation probe of the current proposal.
3. **Gate thresholds**: relative to E1-rand and raw inputs, as above, or fixed
   numbers agreed before running.
4. **Whether to screen P0–P4 at all** or run only P1 and fall back on failure.
   The screen is cheap and makes a null E1 interpretable.
5. **Expected benefit**: no source shows JEPA pretraining helping at ~1.6k
   tabular rows; one 2026 tabular study found the JEPA term slightly hurting.
   A null result needs E1-rand and the probes to be interpretable.

## Sources

Primary sources read for this note (full text unless marked):

- Thimonier et al., *T-JEPA*, ICLR 2025, [arXiv 2410.05016v3](https://arxiv.org/abs/2410.05016) — §3, §5.2, App. D, H; code [jose-melo/t-jepa](https://github.com/jose-melo/t-jepa) @ `98dda991`.
- De Melo Costa et al., *Drive vs. Decay: On the Training Dynamics of JEPAs*, NeurIPS 2026, [arXiv 2610.02344](https://arxiv.org/abs/2610.02344); code [jose-melo/drive-vs-decay](https://github.com/jose-melo/drive-vs-decay).
- Balestriero & LeCun, *LeJEPA*, [arXiv 2511.08544v3](https://arxiv.org/abs/2511.08544) — §4.2, §5, §6.3.
- Gögl & Yau, *Var-JEPA*, ICML 2026, [arXiv 2603.20111v2](https://arxiv.org/abs/2603.20111).
- Grill et al., *BYOL*, [arXiv 2006.07733](https://arxiv.org/abs/2006.07733).
- Chen & He, *SimSiam*, [arXiv 2011.10566](https://arxiv.org/abs/2011.10566).
- Caron et al., *DINO*, [arXiv 2104.14294](https://arxiv.org/abs/2104.14294).
- Oquab et al., *DINOv2*, [arXiv 2304.07193](https://arxiv.org/abs/2304.07193).
- Bardes et al., *VICReg*, ICLR 2022, [arXiv 2105.04906](https://arxiv.org/abs/2105.04906).
- Zbontar et al., *Barlow Twins*, ICML 2021, [arXiv 2103.03230](https://arxiv.org/abs/2103.03230).
- Ermolov et al., *W-MSE*, ICML 2021, [arXiv 2007.06346](https://arxiv.org/abs/2007.06346).
- Assran et al., *I-JEPA*, ICCV 2023, [arXiv 2301.08243](https://arxiv.org/abs/2301.08243).
- Darcet et al., *Vision Transformers Need Registers*, ICLR 2024, [arXiv 2309.16588](https://arxiv.org/abs/2309.16588).
- Mo & Tong, *C-JEPA*, [arXiv 2410.19560](https://arxiv.org/abs/2410.19560) (abstract and introduction).

Abstract-level only (arXiv metadata checked; results not verified in full text):

- Tian, Chen & Ganguli, *DirectPred*, [arXiv 2102.06810](https://arxiv.org/abs/2102.06810); Jing et al., *Dimensional collapse*, ICLR 2022, [arXiv 2110.09348](https://arxiv.org/abs/2110.09348); Garrido et al., *RankMe*, [arXiv 2210.02885](https://arxiv.org/abs/2210.02885); Thilak et al., *LiDAR*, [arXiv 2312.04000](https://arxiv.org/abs/2312.04000); Littwin et al., *How JEPA avoids noisy features*, [arXiv 2407.03475](https://arxiv.org/abs/2407.03475).
- Bardes et al., *V-JEPA*, [arXiv 2404.08471](https://arxiv.org/abs/2404.08471); Assran et al., *V-JEPA 2*, [arXiv 2506.09985](https://arxiv.org/abs/2506.09985); Siméoni et al., *DINOv3*, [arXiv 2508.10104](https://arxiv.org/abs/2508.10104).
- Li et al., *SALT / Rethinking JEPA*, ICLR 2026, [arXiv 2509.24317](https://arxiv.org/abs/2509.24317); Zimmermann et al., *KerJEPA*, [arXiv 2512.19605](https://arxiv.org/abs/2512.19605); Demirel et al., *λ-JEPA*, [arXiv 2609.35288](https://arxiv.org/abs/2609.35288); Le, *UR-JEPA*, [arXiv 2606.01443](https://arxiv.org/abs/2606.01443); Terver et al., *EB-JEPA library*, [arXiv 2602.03604](https://arxiv.org/abs/2602.03604); Balestriero et al., *Gaussian Embeddings / JEPA-SCORE*, [arXiv 2510.05949](https://arxiv.org/abs/2510.05949); He et al., *Orthogonality regularisation*, NeurIPS 2024, [arXiv 2411.00392](https://arxiv.org/abs/2411.00392).
- Kwon et al., *Mine-JEPA*, CVPR 2026 workshop, [arXiv 2604.00383](https://arxiv.org/abs/2604.00383); Jeon et al., *A JEPA Recipe for Tabular Foundation Models*, [arXiv 2609.25541](https://arxiv.org/abs/2609.25541); Rabby & Auer, *Graph-JEPA category-conditional collapse*, [arXiv 2608.20516](https://arxiv.org/abs/2608.20516).
- Jiang et al., *Vision Transformers Don't Need Trained Registers*, NeurIPS 2025, [arXiv 2506.08010](https://arxiv.org/abs/2506.08010); Xiao et al., *Attention Sinks / StreamingLLM*, ICLR 2024, [arXiv 2309.17453](https://arxiv.org/abs/2309.17453); Gu et al., *When Attention Sink Emerges*, ICLR 2025, [arXiv 2410.10781](https://arxiv.org/abs/2410.10781); Sun et al., *Massive Activations*, COLM 2024, [arXiv 2402.17762](https://arxiv.org/abs/2402.17762).

Not peer-reviewed: [kishordgupta/jepa-od](https://github.com/kishordgupta/jepa-od) README (LayerNorm + SIGReg toy result).

Not verified: C-JEPA's venue (often cited as NeurIPS 2024); VICReg's default loss weights; the exact datasets and seed counts behind T-JEPA Fig. 4.
