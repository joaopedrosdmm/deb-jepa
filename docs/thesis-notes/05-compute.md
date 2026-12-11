# Thesis notes 05 — Compute

**Purpose.** Record the compute facts of the 2–11 December 2026 session (measured
run times on the training PC, published pretraining costs of the foundation
models and of T-JEPA) and a method to estimate the cost of a new run before
launching it, from first principles.

**Thesis chapters.** Chapter 5 (Models: training cost of each arm) and an
appendix on compute (estimation method, hardware, measured durations).

**Sources.** Session notes from 2–11 December 2026; run reports in `results/*/`
(`duration_seconds`, checked 11 Dec 2026);
[training-readiness.md](../training-readiness.md) (run records, timing probes);
[joint-vs-frozen-training.md](../joint-vs-frozen-training.md#33-batch-size-device-and-cost)
(joint-model timing probe); [pretraining-data-options.md](../pretraining-data-options.md);
[03-foundation-models.md](03-foundation-models.md) (model sizes).

**Labels.** [repo] checked in committed run reports or docs; [measured] measured
in the session but not re-checked here; [paper] from a paper as read in the
session; [unverified] read only through a subagent summary or from memory;
(estimate) Claude's estimate, not a measurement.

---

## 1. Hardware and run conventions

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 7 3700X, 8 physical cores (16 threads) |
| RAM | 48 GB |
| GPU | NVIDIA RTX 3090, 24 GB; driver 610.88, CUDA 13.3 |
| OS | Windows 11 |
| MLP arms | `deb-jepa`, Torch 2.5.1+cu124, CPU, **one thread per run**, up to 7 runs in parallel |
| Foundation models | `deb-tfm` / `deb-dpt`, Torch 2.6.0+cu124, GPU, one process at a time |

**Why one thread per run on CPU.** Single-thread runs are bit-reproducible
regardless of load (seed 42 one-epoch logQ 1.3945189790758552, three times)
[measured], and several seeds run side by side. CPU and GPU give different numbers
for the same seed (1.3945 vs 1.3518 after one epoch), so devices are never mixed
inside one comparison ([evaluation-protocol.md](../evaluation-protocol.md#devices)).

**Oversubscription costs more than it looks.** With 15 processes on 8 physical
cores everything ran at about half speed: E1's downstream runs took ~2 h instead
of the estimated ~70 min [measured]. Three parallel one-epoch runs took 7.0 s each
against 6.4 s alone (memory and cache contention). Hence the cap of 7 concurrent
CPU jobs from batch 1 on.

---

## 2. Measured run durations

### 2.1 MLP-family arms (CPU, 675 epochs, batch 1, 1,111,725 optimizer updates)

| Arm | Duration per seed | Conditions | Source |
| --- | --- | --- | --- |
| E0 | 3,213 s (seed 42; ~53 min) | 5 seeds in parallel; alone ≈ 48 min projected (4.3 s/epoch) | [repo] `results/E0/seed-42/report.json`, `6cf6d5b2` |
| E1, E1-rand (downstream) | ~2 h | 15 processes on 8 cores (oversubscribed) | [measured] `b45b9e2b` |
| E1-noreg (downstream) | ~3,105 s | CPU otherwise free | [measured] `a319bba1` |
| E1-z | 3,455–3,474 s (seeds 42–43) | 7 jobs in parallel | [measured] `bf5da351` |
| J1, J1-rand | 7,406 s (J1 seed 42); ~7,410 s each | 5–7 in parallel; frozen epoch 6.1 s, unfrozen 13.9 s alone | [repo] `1b1cb7fc` |
| J1-z, J1-z-rand | 7,136–7,595 s | 7 in parallel | [measured] `5da86f3e` |
| ST-tabicl (MLP stage) | 3,116–3,134 s | 5 in parallel | [repo] `8c4f5a40` |
| ST-tabicl-only (MLP stage) | 3,016–3,030 s | 5 in parallel | [repo] `83baa32c` |

Joint (J) arms cost about 2.3× E0 because the encoder runs inside every batch-1
step; once unfrozen it also receives gradients (13.9 vs 6.1 s per epoch).

### 2.2 Pretraining and same-table baselines

| Run | Duration | Source |
| --- | --- | --- |
| T-JEPA pretraining (E1), 300 epochs, batch 256, 2,100 steps | 5.2 min alone; ~8 min with 10 runs sharing the CPU | [measured] |
| Pretraining screen, one variant | ~25 min under heavy load | [measured] |
| BL-lightgbm (40-draw × 5-fold search per output, CPU) | 450–762 s per seed | [repo] `9e8501c0` |
| BL-realmlp (5-fold ensemble per output, GPU) | 108–110 s per seed | [repo] `9e8501c0` |

### 2.3 Foundation models (GPU; one seed = 10 output fits)

| Model | Per seed | Source |
| --- | --- | --- |
| TabICL v2 | 14.0–15.6 s | [repo] |
| TabPFN v2 | 17.8–20.4 s | [repo] |
| TabPFN-3.5 | 17.3–18.2 s | [repo] `3d2bd8e5` |
| Mitra (50 fine-tuning steps per output) | 476–505 s | [repo] |
| TabICL out-of-fold features (60 fits) | 43–51 s | [repo] `8c4f5a40` |
| TabDPT out-of-fold features (60 fits, float32, no FlashAttention) | 59–74 s | [repo] `75ac084c` |

**What this means.** The best arm, TabICL, costs about 15 GPU-seconds per seed;
E0 costs about 53 CPU-minutes per seed. The in-context models move all the
expensive work into their authors' pretraining (§3).

### 2.4 GPU slower than CPU at batch size 1

**Why it happens.** One E0 step processes one species through a 34 → 128 → 128
MLP with 10 heads: about 22.6 k weights, so roughly 6 × 22.6 k ≈ 1.4 × 10⁵ FLOPs
for forward plus backward. That is microseconds of arithmetic. Each step,
however, launches dozens of GPU kernels (forward, loss, backward, one AdamW
update per weight tensor, 10 separate heads), each with a fixed launch cost of
microseconds, and `loss.item()` forces a CPU–GPU synchronisation every step
(1,647 per epoch).

**What was measured** [measured, 2 Dec]:

| Probe | CPU (1 thread) | GPU (RTX 3090) | GPU / CPU |
| --- | --- | --- | --- |
| 10 epochs (16,470 steps) | 45.4 s | 99.9 s | 2.2× slower |
| Per step | ~2.6 ms | ~6 ms | ~2.3× slower |

At 2.6 ms per step the CPU achieves about 1.4 × 10⁵ / 2.6 × 10⁻³ ≈ 5 × 10⁷ FLOP/s
(estimate), a tiny fraction of its peak: the run is *latency-bound*, not
compute-bound. The GPU only wins with large batches or large models (a
transformer encoder, the foundation models). Diogo's recipe uses batch 1, so all
MLP arms run on CPU.

---

## 3. Pretraining costs of the foundation models and of T-JEPA

| Model | Published cost | Status |
| --- | --- | --- |
| TabICL v2 | 24.5 H100-days per run (MegaTabICL paper, NeurIPS 2026, not yet peer-reviewed) | [paper], [unverified] |
| TabICL (original) | about 2 weeks on 3 A100s; another source says 20 days on 3 A100s (≈ 42–60 A100-days) | [paper], sources disagree |
| TabDPT | 600 k steps on one A100 40 GB; 78 M parameters (the 1.3 checkpoint holds 63 M) | [paper] |
| TabPFN v2 / 3.5, Mitra | not recorded in the session | — |
| T-JEPA (Thimonier et al., ICLR 2025) | one A100 40 GB, batch 512, 0.3–4.8 GPU-hours per dataset on 20 k–108 k rows; parameters and epochs not reported | [unverified]: appendix read only via a subagent summary, and the range in its table and in its text did not agree |
| I-JEPA (for scale) | ViT-H on ImageNet in < 72 h on 16 A100s | [paper] |
| Our T-JEPA (E1) | 5.2 CPU-minutes, 93 k parameters | [measured] |

**Converting TabICL's budget to our GPU** (estimate). An H100 SXM peaks at
~990 TFLOPS dense bf16; at 35–40 % utilisation that is ~350–400 TFLOPS.
24.5 days × 86,400 s × 3.5 × 10¹⁴ FLOP/s ≈ **7 × 10²⁰ FLOPs**. An RTX 3090 peaks at
~71 TFLOPS bf16 (with FP32 accumulation) and ~35 TFLOPS TF32; at ~35 % it
delivers ~25 TFLOPS, so it is 5–15× slower than an H100 and one TabICL-scale
pretraining would take **120–370 days** on the 3090. (An earlier session figure of
"4–5 months" assumed only a 5× gap and was corrected on 11 Dec.) Repeating
TabDPT's 600 k steps on the 3090 would also take months (estimate).

**What it shows.** TabICL's 24.5 H100-days paid for the *amount of data
processed* — millions of synthetic tables, learning "how to learn from any
table" — not for model size: 28.5 M parameters would train in minutes on one
table. This is outside our budget, which is why the foundation models are used,
not reproduced.

---

## 4. How to estimate the cost of a run

### 4.1 Counting FLOPs

**Why.** Before launching a pretraining run we want an order-of-magnitude time,
to decide whether it is minutes (just run it), hours (run overnight) or months
(out of scope).

**How.** For a transformer, each parameter is used in one multiply-add per token
in the forward pass (2 FLOPs), and the backward pass costs about twice the
forward. Hence the standard rule:

- FLOPs per token for training ≈ **6 × parameters** (forward + backward);
- a JEPA with an EMA teacher adds one teacher forward pass (2 × parameters), so
  **≈ 8 × parameters** per token;
- **tokens per epoch = rows × columns** (T-JEPA uses one token per column; our
  implementation groups the 34 columns into 14 tokens, so rows × 34 overstates
  our token count by 2.4×);
- **total FLOPs ≈ 8 × parameters × tokens per epoch × epochs**;
- **time ≈ total FLOPs ÷ achieved throughput**, where small models reach only
  ~5–30 % of the 3090's ~35 TFLOPS TF32 peak (estimate).

Attention's quadratic term is ignored; with 14–50 tokens per row it is small.

### 4.2 Why small models are latency-bound

Total time = steps × time per step. When the arithmetic per step is tiny (E0:
~10⁵ FLOPs), the time per step is set by fixed costs — Python overhead, kernel
launches, optimizer bookkeeping per tensor, host–device synchronisation, moving
the batch — not by FLOPs. The FLOP count then underestimates the time by orders
of magnitude (§2.4). The fix is larger batches: up to the point where the
arithmetic dominates, a larger batch is nearly free per step and cuts the
number of steps.

### 4.3 The middle ground: a two-number timing model

**Why.** The FLOP rule is right for large, compute-bound runs; a pure
measurement is right only for the configuration measured. A two-number model
covers both regimes.

**How.** Model the time per step as

> t_step ≈ a + b · work_per_step

where *a* is the fixed overhead per step (Python, kernel launches, batch
movement) and *b* the inverse of the achieved throughput (seconds per unit of
work: per row, per token or per FLOP).

1. Run 2–3 short timing runs (about one minute each) at different work per step
   (batch sizes or model sizes).
2. Fit *a* and *b* (two points determine them; a third checks them).
3. Predict: total time = number of steps × (a + b · work_per_step).
4. Check on a third configuration; expect the prediction within ~20–30 % (Claude's
   rule of thumb). If *a* dominates, larger batches are nearly free.

**Worked check on data already measured** (joint-model probe in
[joint-vs-frozen-training.md](../joint-vs-frozen-training.md); fit computed for
these notes). Joint encoder + MLP, ms per step: batch 16 → 14.62, batch 64 →
25.43. Fit: b = (25.43 − 14.62) / 48 ≈ 0.225 ms per row, a ≈ 14.62 − 16 × 0.225 ≈
11.0 ms. Prediction for batch 1: 11.2 ms; measured 10.71 ms (within 5 %). For the
plain MLP (batch 16 → 3.47 ms, batch 64 → 3.82 ms): a ≈ 3.35 ms, b ≈ 0.007 ms per
row; predicted batch 1 3.36 ms against 3.31 ms measured. In both cases *a* is
almost all of the time at batch 1: 64× more work per step costs only 1.15–2.4×
more time.

### 4.4 Worked table

| Case | Rows × columns | Tokens per epoch | Parameters | Epochs | FLOPs (8 · P · T · E) | Time |
| --- | --- | --- | --- | --- | --- | --- |
| E1 on D0 (done) | 1,647 × 34 | ~56 k (23 k with our 14 tokens) | 93 k | 300 | ~1.3 × 10¹³ | 5.2 CPU-minutes [measured] |
| E1-style on D1 | ~5,250 × 34 | ~180 k | 93 k | 300 | ~4 × 10¹³ | minutes; ~16 CPU-minutes by scaling E1's 0.15 s per batch-256 step to 3.2× the steps (estimate) |
| T-JEPA paper scale | ~100 k × 30–50 | ~4 M | not reported | not reported | — | 1–10 h on the 3090 (estimate) |
| 28 M-parameter JEPA encoder on D1 | ~7,000 × ~15 tokens | ~10⁵ | 28 M | 300 | ~7 × 10¹⁵ | ~1 s per epoch ideal, 5–20 s realistic; 30 min–2 h (estimate) |
| Cross-domain encoder | 1 M × 30 | 30 M | 10 M | 50 | **≈ 1.2 × 10¹⁷** | **≈ 3–10 h** on the 3090 at ~10–30 % utilisation; ~19 h at 5 % (estimate) |
| TabICL-scale pretraining | millions of synthetic tables | — | 28.5 M | — | ≈ 7 × 10²⁰ | 120–370 days on the 3090 (estimate) |

The arithmetic for the cross-domain row: 8 × 10⁷ × 3 × 10⁷ × 50 = 1.2 × 10¹⁷ FLOPs;
at 3.5–10.5 TFLOPS achieved this is 3.2–9.5 h. Simulated DEB species give a
similar order: a 28 M encoder on 6 × 10⁸ tokens ≈ 1.3 × 10¹⁷ FLOPs ≈ 5–15 h
(estimate), but building the simulator is weeks of work.

---

## 5. Data, not compute, is the limit

**Why it matters.** Section 4 shows that every pretraining run we could
justify fits in minutes to hours on the 3090. If more compute were the answer, we
could buy it cheaply. It is not.

**How to see it — the data-to-parameter rule of thumb.** Compute-optimal
language models use about **20 training tokens per parameter** (Hoffmann et al.,
2022, "Chinchilla"); repeating data is worth about as much as new data for up to
~4 epochs and decays quickly after (Muennighoff et al., 2023). Both are rules for
language; a table cell carries less information than a word, so read them as
orders of magnitude only.

| Model size | Tokens needed (×20) | Rows needed (~15 tokens per row) |
| --- | --- | --- |
| 93 k (our T-JEPA) | ~2 × 10⁶ | ~100–125 k species |
| 1 M | ~2 × 10⁷ | ~1.3 M rows |
| 28 M (TabICL size) | ~6 × 10⁸ | ~40 M rows |

**What we have.**

| Data | Unique tokens | Tokens per parameter (93 k model) | Gap to 20 |
| --- | --- | --- | --- |
| D0 training split (1,647 × 14) | 23,058 | 0.25 | ~80× short; supports ~1,150 parameters |
| D0 + 3,211 outside AmP species (masked) | 68,012 | 0.73 | ~27× short |
| D1 (~5,250 training species) | ~10⁵ per epoch | ~1 | ~4 useful passes support only tens of thousands of parameters |

**What it shows.** E1 used 5 CPU-minutes while the GPU sat idle; a thousand times
more compute would only repeat the same 23 k tokens, and repeated data stops
helping after a few passes. Independently, z is a function of the same 34 traits
the MLP already sees, so on the same table pretraining cannot add information
(see [batch1-analysis.md](../batch1-analysis.md)). Both arguments point the same
way: the next gain needs new rows (D1, outside species, a DEB simulator) or
outside knowledge (foundation models), not more GPU hours.

---

## 6. What LeJEPA would change in cost

**Why consider it.** João asked whether LeJEPA (Balestriero & LeCun, Nov 2025)
would make JEPA pretraining cheap enough to scale.

**How it differs** [paper, partly via summary]: one encoder for all views, no EMA
teacher, no stop-gradient and, in the recommended setup, no predictor; collapse is
prevented by one regulariser, SIGReg (an Epps–Pulley normality test on random
1-D projections; 256 in code, 1,024 recommended), weighted λ = 0.05. Its cost is
linear in batch size.

**What it saves.**

| Cost | Effect | Size |
| --- | --- | --- |
| Per step | No teacher forward: 8 → 6 × parameters per token | ~25 % fewer FLOPs per token (the session said "about a third"; 2/8 = 25 %, or 33 % if counted relative to 6) (estimate) |
| Per step | Several views per sample (2 large + several small crops in vision) each pass the encoder | Adds cost back; for tables the "views" would be column subsets, untested |
| Per project | One hyperparameter (λ) instead of EMA schedule, predictor size, masking ratios | Largest saving: fewer tuning runs (estimate) |
| Data needed | Unchanged | — |

So LeJEPA makes each run a little cheaper and the search for a working
configuration much cheaper, but it does not change §5: data, not compute, limits
us. On D0 the SIGReg variant was already screened (2 Dec): it restored effective
rank (~28) but probed worse (0.505 vs 0.483 for default), consistent with
collapse not being the bottleneck.

---

## 7. Conflicts and items to verify

| Item | Issue |
| --- | --- |
| T-JEPA paper cost | 0.3–4.8 A100-hours per dataset read only via a summary; table and text ranges disagree; parameters and epochs not reported |
| TabICL cost | 24.5 H100-days from a non-peer-reviewed paper; original TabICL "2 weeks" vs "20 days" on 3 A100s |
| TabDPT size | Paper 78 M vs 63.0 M in `tabdpt1_3.safetensors` |
| Tokens per row | The session mixed 34 (columns) and ~14–15 (our tokens) in different estimates; the table above states which one each row uses |
| LeJEPA saving | "About a third" vs 25 % depends on the base used |
| 3090 throughput | Peak figures (35 TFLOPS TF32, 71 TFLOPS bf16) and utilisation ranges are session estimates, not benchmarks; a 10-minute benchmark of a 28 M encoder would replace them |
| E0 timing history | Estimates ranged 45–80 min per seed before the run; actual 53 min with 5 in parallel |
