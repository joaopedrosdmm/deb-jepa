# 02 — Ensembles and stacking on top of the foundation models

Purpose: thesis-ready notes (not final prose) on combining E0 and the tabular foundation models: averaging, cross-fitted stacking, the no-traits stacks, TabPFN-3.5 and TabDPT, and the next step (correction-only head).
Thesis chapters: **ch. 5 Models** (designs, cross-fitting) and **ch. 6 Results** (numbers, readings).
Sources: session notes 6–11 Dec 2026, verified against [evaluation-protocol.md](../evaluation-protocol.md), `results/comparisons/*/summary.md` and `per_parameter.csv`, [training-readiness.md](../training-readiness.md#stacking-tabicl--mlp-st-tabicl--10-december-2026-built). "(estimate)" marks Claude's estimates. Validation only (353 species); test never scored.

Companion file: [01-principle-and-results.md](01-principle-and-results.md) (master table, evaluation method).

---

## 1. Why combine models at all

### Why

On 4 Dec TabICL beat E0 by 0.045 (seed-averaged). João's question: can E0's MLP (multi-output, trained on our species) and TabICL (outside prior, one output at a time) be combined into something better than either? There are two ways to combine finished models:

| Option | What | Trained? | Can it beat the better member? |
| --- | --- | --- | --- |
| A — average | fixed-weight mean of the members' predictions | no | only where members' errors point in opposite directions |
| B — stacking | a second model (the "combiner") takes the members' predictions (± the raw inputs) and learns the final answer | yes | yes in principle: it can learn where each member is reliable and correct systematic errors, including across outputs |

### First principles

- **Averaging.** For one prediction with log-errors a (E0) and b (TabICL), the averaged prediction has error (a + b)/2. Since |(a + b)/2| ≤ (|a| + |b|)/2 (triangle inequality), the average always scores at least as well as the midpoint of the two members' scores; it is better than the midpoint only where a and b have opposite signs (cancellation). To beat the *better* member, cancellation must exceed half the gap between them. If errors are highly correlated (§01 §4.1: r ≈ 0.9 across arms), there is little to cancel.
- **Stacking.** A combiner can do more than average (re-weight per region, recalibrate, use cross-output correlations: TabICL fits each output separately, the MLP predicts all 10 jointly). But it must be trained on member predictions that look like the ones it will receive at validation/test time. That is the role of cross-fitting (§3).
- **Information principle.** Neither option adds information beyond what the members already hold (§01 §1). The most a combination can do is use the existing information better; the expectation, stated before the runs, was a small effect at best.

---

## 2. Option A — E0+TabICL average

### Why
Cheapest possible test of "do E0 and TabICL make different mistakes?" — no training, minutes to score.

### How
- Pre-registered 6 Dec (written 5–6 Dec, before the scorer could compute it; commit `b0e707e3`). For each seed s: ln ŷ = ½ ln ŷ_E0,s + ½ ln ŷ_TabICL,s (geometric mean); weights fixed at ½, not tuned.
- Scorer extension: `compare_arms.py` accepts `{"average": [arms]}` arms (checks distinct members, matching seeds, comparability); `configs/arms.json` entry `"E0+TabICL": {"average": ["E0", "TFM-tabicl"]}`.
- Two readings with the protocol rule: vs E0, and vs TabICL (the informative one).
- Caveats written in advance: (1) the pair was not chosen blind (per-species errors of E0 and TabICL had been viewed on 4 Dec); (2) the seed-averaged arm pools 10 predictions against 5 for a single arm, so part of any gain is ensemble size (the per-seed table separates it).

### What

| Comparison | Seed-avg logQ | Gap [95 % CI] | Verdict | Seeds better |
| --- | --- | --- | --- | --- |
| E0+TabICL vs E0 | 0.7632 vs 0.8012 | −0.0380 [−0.0572, −0.0201] | better | 5/5 |
| E0+TabICL vs TabICL | 0.7632 vs 0.7561 | +0.0071 [−0.0100, +0.0249] | tie | 0/5 |

Folders: [2026-12-06-e0-tabicl](../../results/comparisons/2026-12-06-e0-tabicl/summary.md), [2026-12-06-e0-tabicl-vs-tabicl](../../results/comparisons/2026-12-06-e0-tabicl-vs-tabicl/summary.md); comparisons commit `4784dd4f`. Per parameter vs TabICL: worse on 8 of 9, better only on E_Hj (1.874 vs 1.883).

### Reading
- Arithmetic: midpoint of E0 (0.8012) and TabICL (0.7561) = 0.7787; measured 0.7632, so cancellation gained ~0.016; beating TabICL needed > 0.023. Errors are too correlated.
- "Better than E0" is near-automatic for an arm that contains E0: half of each prediction is E0's, which the paired bootstrap cancels, hence the narrow interval. The informative comparison is against the stronger member.
- The interval vs TabICL lies inside ±0.025: practical equality, not just "no evidence".

---

## 3. Out-of-fold cross-fitting, from first principles

### The leakage problem
TabICL (like TabPFN, TabDPT) is an in-context learner: to predict a species it reads the training species *with their labels* as context. If we ask it to predict a training species that is itself in the context, it can effectively look up its own answer (its column embedding is also target-aware). The feature is then "too good" on training rows. A combiner trained on such features learns "copy the feature", and at validation — where the feature is a genuine prediction with genuine error — it over-trusts it. This is label leakage: the combiner's training inputs contain the label.

### The fix
Cross-fitting (as in stacked generalisation / double ML):
1. Split the 1,647 training species into K = 5 folds by a seeded shuffle (seed = run seed).
2. For each fold k, fit TabICL per output on the observed rows of the other 4 folds and predict fold k. Every training species gets an **out-of-fold (OOF)** prediction made without its own label.
3. Validation (and later test) species get the ordinary prediction from TabICL fitted on all 1,647 training species — identical to the `TFM-tabicl` arm (measured: within 7.2e-7, three seeds exactly equal; GPU non-determinism).
4. The combiner trains on OOF features → its training inputs have the same kind of error as its validation inputs.

### Residual mismatch (kept as designed)
Training features come from TabICL fitted on 80 % of the training species, validation features from 100 %, so validation features are slightly more accurate than those the combiner learned from. This is standard for stacking. The run record says it "slightly favours the arm"; after the ST-tabicl result it was also offered as one possible reason the MLP under-trusted TabICL (hypothesis, see §5).

### How it is guarded
- [`project_code/tfm/oof.py`](../../project_code/tfm/oof.py) (env `deb-tfm`, GPU) writes `oof.csv` (species, split, fold, `st_0..st_9` in E0's standardised log scale, `%.17g`) and `report.json` (fold sizes, `oof_sha256`, data-file hashes, `reference_agreement` with `TFM-tabicl`). Every fold keeps ≥ 423 observed rows per output.
- [`project_code/train/run_stack.py`](../../project_code/train/run_stack.py) (env `deb-jepa`, CPU) refuses features whose mode, model, seed, data-file hashes, `oof.csv` hash, columns or species sets differ from the dataset.
- Leak test with a memoriser (`tests/test_stack.py`): a 1-nearest-neighbour stand-in that copies any label it saw; perturbing one training species' label must not change that species' OOF feature; a stricter test checks each fold was fitted on exactly the observed labels of the other folds.
- Test split: the train/val export holds no test inputs, so test rows carry a placeholder (0) and a `placeholder-splits.json` marker; the scorer refuses that split even with `--final-test`. The one test scoring goes through `results/ST-final/` with `--trainval-oof`, whose train/val features must match the validated run within 1e-5.

### Why TabICL cannot be unfrozen inside the stack
Back-propagating through TabICL while training the MLP would require recomputing all OOF predictions at every step (infeasible) and would break the fold separation (leak). So a stack is permanently the "frozen / linear-probe" phase of LP-FT; fine-tuning TabICL would be a separate arm (`TFM-tabicl-ft`, proposed only).

---

## 4. ST-tabicl — stacking with the traits (passthrough)

### Why
Option B: answer João's "why not sequential, TabICL then E0's MLP?" with evidence. The MLP is multi-output and could exploit cross-parameter structure TabICL ignores.

### How
- Pre-registered 9 Dec (approved by João), against TabICL (reference `TFM-tabicl`): beats TabICL → the MLP adds something; tie → TabICL carries the gain alone; worse → stacking hurts. Also scored vs E0.
- Inputs: 34 traits + 10 OOF TabICL predictions (`st_0..st_9`, the 10 network outputs) = 44, standardised with training statistics; the traits route is scikit-learn's `passthrough=True` (João later called it a "skip connection"). Rationale: let the MLP learn where TabICL is reliable and correct it from the traits.
- MLP: E0's configuration unchanged (`configs/hc_initnet.json`: DEBNetHC, AdamW lr 1.1e-4, wd 0.0317, dropout 0.24, batch 1, 675 epochs), CPU, one thread, seeds 42–46.
- Commands (from [training-readiness.md](../training-readiness.md)):
  ```bash
  conda run -n deb-tfm python -m project_code.tfm.oof --seed 42 --output results/ST/tabicl-oof/seed-42 --reference results/TFM/tabicl/seed-42
  conda run -n deb-jepa python -m project_code.train.run_stack --oof results/ST/tabicl-oof/seed-42 --seed 42 --output results/ST/tabicl/seed-42 --timeout-hours 3
  ```
- Independent review before launch (no blocker; one P2 — the final-test path must equal the validated arm — and P3s fixed: `oof.csv` hash, model check, stricter fitted-labels test). Code `df2fab17`; overnight run 10 Dec 01:05–02:02: OOF 43–51 s per seed (GPU), MLPs 3,116–3,134 s each, all exit 0. Results `8c4f5a40`, docs `6958c516`.

### What

| Comparison | Seed-avg logQ | Gap [95 % CI] | Verdict | Seeds better |
| --- | --- | --- | --- | --- |
| ST-tabicl vs TabICL | 0.7850 vs 0.7561 | +0.0289 [+0.0051, +0.0524] | **worse** | 0/5 |
| ST-tabicl vs E0 | 0.7850 vs 0.8012 | −0.0161 [−0.0493, +0.0149] | tie | 5/5 |

Per seed: 0.8133, 0.7937, 0.8098, 0.8060, 0.7980 (0.8041 ± 0.0082). Without the overlap species vs TabICL +0.0292 [+0.0054, +0.0523]. Per parameter vs TabICL: worse on 8 of 9, about equal on κ (0.0877 vs 0.0872); largest losses k_J +0.053, E_Hb +0.048, s_M +0.045 ([per_parameter.csv](../../results/comparisons/2026-12-10-st-tabicl-vs-tabicl/per_parameter.csv)). Folders: [2026-12-10-st-tabicl-vs-tabicl](../../results/comparisons/2026-12-10-st-tabicl-vs-tabicl/summary.md), [2026-12-10-st-tabicl](../../results/comparisons/2026-12-10-st-tabicl/summary.md).

### Reading (pre-registered)
Stacking hurts: feeding TabICL's predictions to E0's MLP loses part of TabICL's lead; TabICL carries the gain on its own. Consistent with the E0+TabICL average not beating TabICL.

---

## 5. Why the traits path made the MLP drift back to E0

Arithmetic: ST-tabicl (0.7850) sits 0.0289 above TabICL out of the 0.0451 between TabICL and E0 — it gave back about 64 % of TabICL's lead. The MLP did not "add to" TabICL; it moved toward its own E0 answer.

Mechanisms (hypotheses; the last one was then tested):

1. **Two routes to the same targets.** With 44 inputs the MLP can either copy the 10 TabICL columns or relearn a trait → parameter map. Training with batch 1 for 675 epochs on 1,647 species, it fits both; the trait route is exactly what produced E0, so part of the output reverts to an E0-like function.
2. **Noisier training features.** OOF features come from 80 % context (§3), so on training rows TabICL looks a bit less reliable than it is at validation; the MLP learns to trust it less and the traits more (offered after the result; the reviewer agreed it "may explain part").
3. **Regularisation and overfitting.** E0's dropout (0.24) and weight decay act on the TabICL columns too, so copying them exactly is penalised; the stacked MLP's best validation epoch is very early (median 57, diagnostic) and the fixed final epoch costs it ~0.019 per seed on smoothed curves (§01 §3.2).
4. **The losses sit where E0 is weak.** The largest per-parameter losses (k_J, E_Hb, s_M) are parameters where TabICL's gain over E0 was large — what one expects if the MLP blends toward E0.

Test of mechanism 1: remove the traits (ST-tabicl-only, §6). If the stack then ties TabICL, the traits path was the cause; if it is still worse, the recipe or the noisier features are. Result: tie → **the traits path caused the loss**. Mechanisms 2–3 can still explain the residual per-seed shortfall of ST-tabicl-only (§6).

---

## 6. ST-tabicl-only — stacking without the traits

### Why
João (10 Dec): "TabICL → MLP shouldn't have a skip connection". The diagram matched what was run, so a no-skip stack had to be a new, pre-registered arm. It isolates mechanism 1 of §5.

### How
- Pre-registered 10 Dec before any run (`c25a4b4b`; code `58c460a5`, both pushed before launch). Readings with the protocol rule: vs TabICL (main), vs ST-tabicl, vs E0. Interpretation stated in advance: tie or better vs TabICL → the traits path caused ST-tabicl's loss and the MLP can at least keep TabICL's answer; worse → loss comes from the MLP recipe or noisier OOF features. Vs ST-tabicl: better = removing the traits helps.
- `run_stack --inputs predictions` drops the 34 raw input columns, reusing E1-z's `write_z_only_dataset`; DEBNetHC sees only `st_0..st_9` (10 inputs). `stack.json` records `inputs` and `removed_inputs`. Same OOF features as ST-tabicl (`results/ST/tabicl-oof/seed-<n>`); E0 configuration unchanged; seeds 42–46, CPU, one thread, parallel.
  ```bash
  conda run -n deb-jepa python -m project_code.train.run_stack --oof results/ST/tabicl-oof/seed-42 --inputs predictions --seed 42 --output results/ST/tabicl-only/seed-42 --timeout-hours 3
  ```
- Smoke (2 epochs, ~15 s, 10 inputs, 34 removed) passed; runs 10 Dec 15:27–16:17, ~3,016–3,030 s each, 675 epochs, 1,111,725 updates, all exit 0. Results `83baa32c`, comparisons + results-log row `a81a8833`, dashboard `92685250`, figures `c7671ec6` (`results/figures/2026-12-10b`).

### What

| Comparison | Seed-avg logQ | Gap [95 % CI] | Verdict | Seeds better |
| --- | --- | --- | --- | --- |
| vs TabICL (main) | 0.7569 vs 0.7561 | +0.0008 [−0.0205, +0.0221] | tie | 0/5 |
| vs ST-tabicl | 0.7569 vs 0.7850 | −0.0281 [−0.0531, −0.0037] | **better** | 5/5 |
| vs E0 | 0.7569 vs 0.8012 | −0.0443 [−0.0822, −0.0082] | **better** | 5/5 |

Per seed: 0.7756, 0.7604, 0.7767, 0.7711, 0.7777 (0.7723 ± 0.0071) vs TabICL 0.7565 ± 0.0012. Without overlap vs TabICL +0.0005 [−0.0210, +0.0214]. Within 0.022 of TabICL on every parameter (largest: E_Hj −0.022, p_Am +0.010, s_M +0.011). Lower than ST-tabicl on all 9 parameters. Folders: [-vs-tabicl](../../results/comparisons/2026-12-10-st-tabicl-only-vs-tabicl/summary.md), [-vs-st-tabicl](../../results/comparisons/2026-12-10-st-tabicl-only-vs-st-tabicl/summary.md), [vs E0](../../results/comparisons/2026-12-10-st-tabicl-only/summary.md).

### Reading
- Pre-registered reading: the direct path from the traits caused ST-tabicl's loss; without it the MLP keeps TabICL's answer but does not add to it.
- The interval vs TabICL lies inside ±0.025: practical equality.
- A single stacked MLP is still worse than TabICL by ~0.016 per seed; it ties only after 5-seed averaging. So it is not a better final model (same score, more cost: 5 × ~50 min CPU vs 5 × ~15 s GPU).
- What it is good for: a **test bench**. Because it reproduces its foundation model faithfully, any new input or prior added on top of it can be credited for any change. Hence the next-step designs (§9) and ST-tabdpt-only (§8).

---

## 7. TabPFN-3.5 vs TabICL, and the "free average" idea

### Why
Does a newer foundation model extend TabICL's lead? And before stacking a second foundation model, is there anything to gain from combining two of them?

### How
- `TFM-tabpfn35` pre-registered 10 Dec (`2b0e823a`), same recipe as the other foundation models: tabpfn 10.3.0, `ModelVersion.V3_5`, package defaults, checkpoint `tabpfn-v3.5-20260909.safetensors` (876 MB, licence accepted by João's own sign-in), per output, GPU, seeds 42–46. Readings vs E0 and vs TabICL; "better" would make TabPFN-3.5 the new reference. Claude also wrote down beforehand that it would probably look similar to TabICL.
- Run 11 Dec after João's download OK; ~18 s per seed. Results `3d2bd8e5`, comparisons `25cdebd7`.

### What

| Comparison | Seed-avg logQ | Gap [95 % CI] | Verdict | Seeds better |
| --- | --- | --- | --- | --- |
| TabPFN-3.5 vs TabICL | 0.7518 vs 0.7561 | −0.0043 [−0.0204, +0.0117] | tie | 5/5 |
| TabPFN-3.5 vs E0 | 0.7518 vs 0.8012 | −0.0493 [−0.0822, −0.0171] | **better** | 5/5 |

Per seed 0.7521 ± 0.0021 vs 0.7565 ± 0.0012. Per parameter within 0.022 of TabICL: largest gain p_Am −0.021 (0.642 vs 0.663), largest loss E_Hb +0.012 ([per_parameter.csv](../../results/comparisons/2026-12-11-tabpfn35-vs-tabicl/per_parameter.csv)). Pre-registered reading: the outside-knowledge gain is not specific to TabICL, but the newer model does not extend it; **TabICL stays the reference**. Interval inside ±0.025: practical equality.

### The free average idea
A predictions-only stack can at best reproduce its inputs' information; it gains only where two foundation models disagree and one is right. A plain average of their predictions is the free test of whether such disagreement exists:
- TabICL and TabPFN v2: per-species errors correlate at r = 0.97; their average scores 0.7546 vs TabICL 0.7561 (≈ 0.002 better; exploratory/oracle in [insights-2026-12-10.md](../insights-2026-12-10.md), not pre-registered).
- Proposed order (11 Dec, Claude; João approved the TabPFN-3.5 run first): (1) `TFM-tabpfn35` alone — done; (2) free average TabICL + TabPFN-3.5 (+ TabDPT), **pre-registered before scoring**; (3) a 20-input predictions-only stack only if the average beats TabICL. Expected (estimate): little gain, since the models are near-duplicates.
- Status: (2) not yet pre-registered or computed.

---

## 8. ST-tabdpt-only — TabDPT → MLP, predictions only

### Why
TabICL and TabPFN were pretrained on synthetic tables; TabDPT (Layer 6, NeurIPS 2025) on 123 real OpenML tables (~32 M rows). Does real-table pretraining bring something DEB prediction needs that TabICL's synthetic prior lacks? João chose to test it only as a stacked arm without traits (11 Dec: "we now test only with stack and no skip connection"); since ST-tabicl-only reproduced its foundation model, this arm mostly measures TabDPT itself and also checks that the ST-tabicl-only pattern replicates.

### How
- **Pre-registration** 11 Dec before any run (`d9616aae`; code `b047fa6f`): `ST-tabicl-only` with TabDPT in place of TabICL; package defaults (8-member ensemble, all training species as context) except `compile=False` (torch.compile needs triton, absent on Windows; speed only) and `verbose=False`; seed passed to `predict`. Readings with the protocol rule: vs TabICL (main: does anything beat the best arm?), vs ST-tabicl-only (same design, other foundation model), vs E0. Interpretation: better than TabICL → real-table pretraining brings something synthetic pretraining lacks for DEB; tie → no evidence either way; worse → real-table pretraining does not beat TabICL's synthetic prior for DEB. TabDPT alone is not scored as an arm; its validation predictions stay unscored in `oof.csv`.
- **Environment `deb-dpt`.** A dry run showed `tabdpt` 1.3.2 needs huggingface-hub < 2.0, which would downgrade `deb-tfm`'s 2.5.0 and break transformers 5.25.1 (used by Mitra and TabICL's training code). So `deb-dpt` is a clone of `deb-tfm` (same torch 2.6.0+cu124, numpy, scikit-learn) with only `tabdpt` added; `deb-tfm` untouched:
  ```bash
  conda create -n deb-dpt --clone deb-tfm
  pip install tabdpt==1.3.2   # inside deb-dpt
  ```
  Weights `tabdpt1_3.safetensors` (252,233,296 bytes, Hugging Face `Layer6/TabDPT`), fetched once with `--allow-download`.
- **`use_flash=False` amendment** (`93131b4e`, before any validation prediction). The first smoke failed with `RuntimeError: No available kernel` in `F.scaled_dot_product_attention`: TabDPT's default runs bfloat16 and allows only the FlashAttention kernel, which Windows PyTorch builds lack. With `use_flash=False` it runs float32 with the standard attention kernels — same weights, differs from a Linux run only by rounding. Smoke then passed in 3.8 s offline.
- **Runs.**
  ```bash
  conda run -n deb-dpt python -m project_code.tfm.oof --model tabdpt --seed 42 --output results/ST/tabdpt-oof/seed-42
  conda run -n deb-jepa python -m project_code.train.run_stack --oof results/ST/tabdpt-oof/seed-42 --model tabdpt --inputs predictions --seed 42 --output results/ST/tabdpt-only/seed-42 --timeout-hours 3
  ```
  OOF features seeds 42–46 on GPU, 59–74 s each, all exit 0 (`75ac084c`).
- **`--model tabdpt` fix.** The first five `run_stack` launches failed at once with `ValueError: … features from tabdpt, expected tabicl`: `run_stack --model` defaults to `tabicl` and the documented command omitted the flag. The provenance check worked as designed. Docs fixed (`39b5e150`); the five MLP runs relaunched 11 Dec 15:48 (CPU, one thread each, ~50 min expected (estimate)) and all passed the feature check.

### What

Results committed in `282ee705`; all five runs exit 0, 675 epochs, 3,105–3,127 s each.

| Comparison | Seed-avg logQ (arm / reference) | Gap [95 % CI] | Verdict | Seeds better | Folder |
| --- | --- | --- | --- | --- | --- |
| vs TabICL (main) | 0.7685 / 0.7561 | +0.0124 [−0.0134, +0.0414] | tie | 0/5 | [2026-12-11-st-tabdpt-only-vs-tabicl](../../results/comparisons/2026-12-11-st-tabdpt-only-vs-tabicl/summary.md) |
| vs ST-tabicl-only | 0.7685 / 0.7569 | +0.0116 [−0.0073, +0.0312] | tie | 1/5 | [2026-12-11-st-tabdpt-only-vs-st-tabicl-only](../../results/comparisons/2026-12-11-st-tabdpt-only-vs-st-tabicl-only/summary.md) |
| vs E0 | 0.7685 / 0.8012 | −0.0326 [−0.0665, −0.0003] | better | 5/5 | [2026-12-11-st-tabdpt-only](../../results/comparisons/2026-12-11-st-tabdpt-only/summary.md) |

Per seed 0.7806 ± 0.0093 (TabICL 0.7565 ± 0.0012). Without the overlap species
the readings are unchanged (vs TabICL +0.0123 [−0.0141, +0.0407]; vs E0 −0.0328
[−0.0674, −0.0012]). Per parameter against TabICL it is better on κ, v and E_Hj
and worse on the other six (largest: E_Hp +0.033, k_J +0.027, E_Hb +0.026).

**Reading (pre-registered).** A tie with TabICL: no evidence either way that
pretraining on real tables beats TabICL's synthetic pretraining for DEB. The
point estimate leans towards TabICL (0/5 seeds better), but within resolution.
The E0 verdict's interval only just excludes zero. TabICL stays the reference.
Open check before citing: TabDPT's 123 OpenML pretraining tables have not been
fully checked for AmP-derived data (about half of the list was unreadable).

Prior expectation (estimate): close to TabICL, since TabDPT's published regression benchmark scores are similar to TabPFN v2 (CTR23 R² 0.742 vs 0.740) and the foundation models so far are near-duplicates on DEB.

---

## 9. Next step: a correction-only head

### Why
Both stacks show the MLP either drifts away from TabICL (with traits) or merely copies it (without). A head that **starts at TabICL's answer and can only move away when the data justify it** makes TabICL a floor rather than something to re-learn. This is also how Claude read João's "should we try reg?" — regularise the MLP, since the T-JEPA regulariser has nothing to act on inside TabICL.

### How (proposal; not pre-registered)
- Output = TabICL's OOF prediction + Δ(inputs), with Δ an MLP whose last layer is initialised at zero, so at step 0 the model is exactly TabICL; an L2 penalty on Δ (or on its weights) pulls corrections toward zero.
- Inputs to Δ: TabICL's 10 predictions, optionally the traits, later a new information source (outside AmP species as labelled rows, a masked-parameter prior, taxonomy/phylogeny). By construction it cannot do much worse than TabICL, so any gain must come from the added input — the test-bench role of §6 made explicit.
- Cost (estimate): CPU, ~1 h for 5 seeds. Readings to fix before running: vs TabICL (main) and vs ST-tabicl-only.

### Related ideas, ranked (11 Dec, Claude; none pre-registered)
1. Outside AmP species as labelled rows for the head or as extra TabICL context (new labels; low effort).
2. Masked-parameter prior: pretrain a small network on DEB parameter vectors only (hide some of the 10, predict from the rest), then use it as the head on TabICL's 10 predictions under LP-FT, to make TabICL's separately fitted outputs mutually consistent. Expected: small gain at best, concentrated where TabICL errs jointly (e.g. `abj` maturity levels); a tie is also informative.
3. Free average TabICL + TabPFN-3.5 (§7), then a 20-input stack only if it wins.
4. T-JEPA z from outside species as extra TabICL columns (medium effort; new traits only).
5. `TFM-tabicl-ft` (fine-tune TabICL, 10 fine-tunes per seed) and a stack on it — cost not measured; Mitra's fine-tuned result (tie, 5× noisier than TabICL) is a weak warning, since it was never run frozen.

Under the information principle, 1, 2 and 4 bring new information; 3 and 5 are routing.

---

## 10. Summary of combination arms

| Arm | Inputs to the combiner | vs TabICL | vs E0 | One-line reading |
| --- | --- | --- | --- | --- |
| E0+TabICL | none (fixed ½–½ average) | +0.0071 tie | −0.0380 better | errors too correlated to cancel |
| ST-tabicl | 34 traits + 10 OOF TabICL preds | +0.0289 **worse** | −0.0161 tie | traits path pulls the MLP back toward E0 |
| ST-tabicl-only | 10 OOF TabICL preds | +0.0008 tie | −0.0443 better | MLP copies TabICL, adds nothing; useful test bench |
| TFM-tabpfn35 (not a combination; context) | — | −0.0043 tie | −0.0493 better | newer FM ≈ TabICL |
| ST-tabdpt-only | 10 OOF TabDPT preds | +0.0124 tie | −0.0326 better | real-table prior ≈ TabICL; no gain |
| TabICL+TabPFN-3.5 | none (fixed ½–½ average) | −0.0065 tie | −0.0516 better | lower on all 9 parameters but within resolution; no measurable complementarity, so the 20-input stack is not run |
| correction-only head | TabICL + Δ(·) | not run | not run | proposed next |

No combination of the models we have beats TabICL. That is what the information principle predicts: combining reroutes information the members already hold.
