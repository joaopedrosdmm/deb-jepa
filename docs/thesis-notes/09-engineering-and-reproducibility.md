# 09 — Engineering and reproducibility

**Purpose.** Thesis-ready notes on the machine, software environments, code
fixes, run discipline, scoring and figure pipeline behind every result of the
2–11 December 2026 session, and on what failed and how it was fixed.

**Thesis chapters.** Ch. 5 (Methods: experimental setup) and the
reproducibility appendix.

**Sources.** Session of 2–11 December 2026 (six transcript extractions and the
git log); [`../../CLAUDE.md`](../../CLAUDE.md),
[`../training-readiness.md`](../training-readiness.md),
[`../evaluation-protocol.md`](../evaluation-protocol.md),
[`../figures.md`](../figures.md). Commit hashes are on branch
`codex/training-readiness` of `joaopedrosdmm/deb-jepa`.

**Evidence labels.** **[repo]** in a committed file; **[session]** measured or
stated in the session; **[estimate]**; **[gap]** a reproducibility weakness
found while writing these notes.

---

## 1. The training PC

| Item | Value |
| --- | --- |
| OS | Windows 11 Pro (stays on Windows: João, 2 Dec) |
| GPU | NVIDIA RTX 3090, 24 GB; driver 610.88 (reports CUDA 13.3) |
| CPU / RAM | AMD Ryzen 7 3700X, 8 physical cores (16 logical); 48 GB |
| Disk | 246.7 GB free after cleanup (2 Dec); 213 GB free (11 Dec) |
| Python stack | existing Anaconda (conda 24.5.0) at `C:\Users\joaop\anaconda3`, not on PATH; Python only via `conda run -n <env>` |
| Checkout | `C:\Users\joaop\OneDrive\Documentos\Tese\deb-jepa`; OneDrive is **not** installed (leftover local folder), so nothing syncs |

**Why one machine.** Every arm compared with E0 runs on the same OS, driver and
Torch build, so a gap between arms cannot come from the platform. Since 2 Dec
the PC is the main development machine as well; rules in
[`../../CLAUDE.md`](../../CLAUDE.md): `git pull` first, never force-push,
rebase or switch branches, unit tests before every commit, commit types
`feat:`/`fix:`/`docs:`/`results:`, state commit, command, seed, output and
expected duration before every run, stop and show the full error on failure.

---

## 2. Conda environments

| Env | Python / Torch | Key packages | Used for |
| --- | --- | --- | --- |
| `deb-jepa` | 3.10.22 / `2.5.1+cu124` | `requirements-lock.txt` (Mac lock, packaging pinned), Ray imported not started | E0, T-JEPA (E1/J1/E1-z/J1-z), stacking MLPs, scorer, figures |
| `deb-tfm` | 3.11.18 / `2.6.0+cu124` | tabpfn 10.3.0, tabicl 2.2.0, autogluon.tabular 1.4.0, transformers 5.25.1, huggingface-hub 2.5.0, lightgbm 4.7.0, pytabkit 1.8.0 | TabPFN v2/3.5, TabICL, Mitra, LightGBM, RealMLP, out-of-fold TabICL features |
| `deb-dpt` | clone of `deb-tfm` + `tabdpt` 1.3.2 (huggingface-hub 1.33.0) | as `deb-tfm` | TabDPT out-of-fold features only |

**Why three.** (1) `deb-jepa` must stay byte-for-byte what E0 ran on; its
`pip freeze` was compared before and after creating `deb-tfm` [session].
(2) Foundation models need newer packages; they run in `deb-tfm`, and only
`.npz` arrays cross the boundary (`project_code/tfm/export.py` in `deb-jepa`
writes them, `run_tfm.py` in `deb-tfm` imports only numpy at module level,
scoring returns to `deb-jepa`). (3) `deb-tfm` moved to Torch 2.6 (3 Dec,
João's go-ahead) because AutoGluon pulled transformers 5.25.1, which disables
itself under Torch < 2.6, so Mitra failed to import. (4) `tabdpt` needs
huggingface-hub < 2.0, which would break transformers (Mitra, TabICL's training
module) in `deb-tfm`; a pip dry run showed the downgrade, the install was
stopped and `deb-dpt` was cloned instead (11 Dec) [session].

**Why the Torch difference does not matter.** Foundation models are a
separate recipe family (a fixed pretrained network conditioned on the training
rows, no training of our own); they are compared with E0 as finished
predictors, never mixed into a checkpoint comparison
([`../evaluation-protocol.md#devices`](../evaluation-protocol.md#devices)).

**Lock files (fixed 12 Dec).** `requirements-tfm-lock.txt` was last written at
`3d962fc1` (3 Dec) and lacked pytabkit; it was refreshed from the live env on
12 Dec, and `requirements-dpt-lock.txt` now records `deb-dpt`. Each run's
`report.json` also records its package versions, so the runs themselves were
traceable throughout.

---

## 3. Code changes made on the PC

Upstream edits were kept minimal and documented in
[`../training-readiness.md`](../training-readiness.md); CPU behaviour was proven
unchanged after each.

| Change | Why | How proven unchanged | Commit |
| --- | --- | --- | --- |
| Lock line `packaging @ file:///…` → `packaging==26.3` | `pip freeze` wrote a conda build path; env creation failed on any other machine | Env recreated; 23 tests | `fd0caaa6` |
| `signal.SIGALRM` deadline → `threading.Timer` + `_thread.interrupt_main()` fallback | Windows has no SIGALRM; runner could not start even in dry-run (tests never called `main()`) | 2 new tests; smoke 3,294 updates | `fd0caaa6` |
| Scaler statistics follow the device (`prepare_data_tensors`) | Upstream had never run on CUDA | CPU logQ 1.3945189790758552 before = after | `2692a1f1` |
| Evaluation moves targets, predictions, mask to CPU (`evaluate_parameter_predictions_on_data`) | pandas/numpy cannot read CUDA tensors | Same; CUDA-only test vs CPU at rtol 1e-4 | `2692a1f1` |
| New runner `project_code/train/run_full.py` | Versioned entry point for full training, CPU or CUDA | Smoke reproduces earlier metrics exactly | `2692a1f1`, hardened `49f20fa9` |
| Optional `optimizer_factory`, `on_epoch_start` hooks in `train_neural_network` | J1 needs a second param group and an unfreeze step | One-epoch run before/after: 26/26 tensors identical, logQ identical | `f12c15a2` |

**`run_full` behaviour** (after the review of `49f20fa9`): claims the output
directory before training (a duplicate run fails at once, not after 48 min) and
removes it if empty on failure; records commit, clean-tree flag and source
hashes **at launch**; validates `--timeout-hours`; checks the checkpoint reloads
(exact on CPU, rtol 1e-4 on CUDA); writes `checkpoint.pt`, `traces.csv`,
`data-manifest.json`, `report.json`; prints one final JSON line; never scores
test [repo]. Later runners (`run_e1`, `run_e1z`, `run_joint`, `run_stack`) reuse
it for the downstream MLP.

---

## 4. Why training runs on CPU

**Measured** (2 Dec, `2692a1f1`, seed 42, 10 epochs, 16,470 updates): CPU one
thread 45.4 s (≈ 4.3 s/epoch, ≈ 48 min for 675 epochs); RTX 3090 99.9 s
(≈ 9.9 s/epoch, ≈ 1.9 h). **The GPU is ≈ 2.2× slower** [repo].

**Why, from first principles.** Diogo's recipe uses batch size 1: each step
pushes one species through a tiny network (34 → 128 → 128 → 10 heads, tens of
thousands of multiply-adds). On a GPU the fixed cost of launching each kernel
(microseconds) dominates, and a step has dozens of kernels (forward, loss,
backward, AdamW per weight tensor, ten separate heads). `loss.item()` each step
forces a CPU–GPU sync 1,647 times per epoch. Measured: ~2.6 ms/step on CPU,
~6 ms on GPU. The GPU wins only with large batches or large models — which is
why foundation models and out-of-fold features run on the GPU [session].

**Parallelism.** One thread per run, five seeds in parallel. Three parallel
one-epoch runs took 7.0 s each against 6.4 s alone; five E0 seeds took
≈ 53.4 min each (≈ 4.75 s/epoch) [repo]. Lesson from 2 Dec: 15 processes on 8
physical cores ran at roughly half speed (E1 took ~2 h instead of ~70 min), so
later batches used a global cap of **7 concurrent CPU jobs** [session].
Single-thread CPU runs are reproducible regardless of load.

**Determinism.** CPU runs with one seed are bit-identical (validation logQ
1.3945189790758552 three times). CPU and CUDA give different values for one seed
(1.3945 vs 1.3518: dropout draws from another generator), so devices are never
mixed in a comparison; the scorer refuses mixed-device checkpoint arms. GPU
foundation-model predictions repeat only to ~5e-7 (TabICL seed 43: 4.8e-7; max
7.2e-7), hence a 1e-5 tolerance for final-test feature checks [session].

---

## 5. Reproducibility rules

| Rule | How it is enforced | Where |
| --- | --- | --- |
| Same OS, driver, Torch build for compared arms | Policy; device recorded; scorer refuses mixed devices | `CLAUDE.md`, `compare_arms.py` |
| Fixed seeds 42–46; bootstrap generator seed 0 | Configs and CLI | `evaluation-protocol.md` |
| Fresh output directory per run | Runners refuse an existing directory | `run_full.py` and wrappers |
| Provenance at launch | `report.json`: commit, `working_tree_clean`, source hashes, config, package versions, step counts, reload difference, `test_scored: false`; dirty-tree runs are verification only | `run_full.py` |
| No tracked-file commits while runs train | Policy (protects the recorded commit) | batch 1/2 plans |
| Data identity | Per-file sha256 in `data-manifest.json`; compared per entry across machines (whole-file hash differs: absolute path, CRLF) | every run |
| Export and feature identity | TFM export records its own sha256 and data-file hashes; scorer refuses mismatching data files; `oof.csv` sha256, model, seed checked by `run_stack`; checkpoint sha256 for every foundation model | `tfm/export.py`, `run_tfm.py`, `run_stack.py` |
| Test-split lock | CLI and library refuse test without `final_test=True`; output only into an empty `results/final-test/…`; placeholder test rows refused even then | `compare_arms.py` (`9483eddd`) |
| Pre-registration before runs | Readings written and pushed before any run (e.g. `1117d05c`, `c25a4b4b`, `d9616aae`) | `evaluation-protocol.md` |
| Amendments before validation predictions | Marked as amendments with date and reason (TabDPT `use_flash=False`, `93131b4e`) | same |
| Upstream edits proven inert | Before/after one-epoch bit-identity checks | §3 |
| Offline model weights | `HF_HUB_OFFLINE=1` unless `--allow-download`; downloads need João's OK | `run_tfm.py` |
| LF line endings | Clone with `core.autocrlf=false`; JSON reports written with LF | `training-readiness.md` |
| Rebuildable artefacts not committed | `results/readiness/`, derived `init_net/`, encoders ignored | `.gitignore` |

---

## 6. Scorer: `compare_arms`

[`project_code/evaluate/compare_arms.py`](../../project_code/evaluate/compare_arms.py),
built 3 Dec (`330c88b6`), protocol in
[`../evaluation-protocol.md`](../evaluation-protocol.md).

- **Rebuilds** every run's validation predictions (modes `full`, `joint`, `tfm`,
  and `{"average": [...]}` arms) and **stops if a recomputed logQ differs from
  the recorded one by more than 1e-6**.
- Checks identical species IDs and true values across arms; checks column types
  of joint checkpoints; checks data-file hashes of foundation-model runs.
- Seed-averages predictions in log space; paired species bootstrap (10,000
  draws, seed 0, percentile interval); verdict better / tie / worse; per-seed
  table and direction counts; per-parameter errors; results with and without
  the overlap species.
- Clips foundation-model outputs at DEBNetHC's bound and counts clips.
- **Refuses test** unless `--final-test`, refuses an existing output folder.
- Writes `comparison.json`, `summary.md`, `per_parameter.csv` under
  `results/comparisons/<date>-<name>/`. Arm locations: `configs/arms.json`
  (validation) and `configs/arms-final-test.json` (refit runs for test).

---

## 7. Figures and dashboard

`python -m project_code.report --output results/figures/<date>` (built 4 Dec,
`58bdcbe6`) writes `bundle/` (tidy CSVs, `manifest.json`, `bundle.js`),
`figures/` (10 figures, PNG 300 dpi + SVG) and `dashboard/` (static
`index.html` + `bundle.js`) ([`../figures.md`](../figures.md)). Design rules:
protocol numbers are **copied** from `comparison.json`, never recomputed;
per-species views are rebuilt and must match the committed seed-averaged logQ
within 1e-9 (achieved 0.0); validation only; refuses an existing folder. Adding
an arm needs two config entries and a rerun. Builds: `2026-12-04` (24 s,
14.9 MB), `-05` (18 MB), `-06` (19 MB), `-09`, `-10`, `-10b` (18 arms). The
dashboard is also published as a private claude.ai artifact; sharing it is
João's step. Visual checks used a local `http.server` on port 8765 via a
`launch.json` that must sit in `Tese/.claude/`, outside the repo [session].

---

## 8. Review loops and test growth

Every feature commit was preceded by the full unit suite
(`python -m unittest discover -s tests`). Reviews:

| Date | Review | Findings → fix |
| --- | --- | --- |
| 2 Dec | Local review of `run_full` | 3 issues (late dir claim, late commit record, unvalidated timeout) → `49f20fa9` |
| 3 Dec | Local review `d1110832..3d962fc1` | P2 test lock only in CLI; P3 TFM test path, J1 column-type check, export provenance → `9483eddd` |
| 3 Dec | Second local review | P2 E1-z derived datasets not git-ignored (~70 MB) → `26b3dbc8` |
| 4 Dec | Independent agent review of the batch-1 plan | 5 issues (separate gate calls, PowerShell null ExitCode, commit protocol first, dirty-tree risk, `$args` clash) → fixed before launch |
| 10 Dec | Independent review of stacking | P2 final-test features must equal validated ones; P3 hash/model checks, stricter leak test → `df2fab17` |
| 10 Dec | Remediation loop, 3 cycles, fresh reviewer + tester in detached worktrees | P2 `--trainval-oof` reference could be a test run; P3 figure overlap, tautological test, wording → `cb99e659`, `83f6ce23` |
| 10 Dec | Reviews of insights doc and dashboard | Four over-claims and wording findings; dashboard corrected; doc corrected on 12 Dec |

| Tests | Milestone | Commit |
| --- | --- | --- |
| 21 | Readiness suite at session start | (3 Nov) |
| 23 | Windows lock/SIGALRM fixes | `fd0caaa6` |
| 29 | `run_full` + review | `49f20fa9` |
| 37 / 42 | E1 / pretraining screen | `7c738d7d` / `c140d939` |
| 53 | Scorer (11 tests) | `330c88b6` |
| 65 / 70 | TFM + J1 code / review fixes + E1-z | `3d962fc1` / `14090f5d` |
| 77 / 80 | Figures + unfreeze fix / J1-z | `11a1a267` / `8da27863` |
| 87 / 89 | Averaged arms / baselines | `b0e707e3` / `c1901f15` |
| 97 / 98 / 99 / 100 | Stacking / TabPFN-3.5 / remediation / dashboard wiring | `df2fab17` … `cbd778f7` |
| 102 / 103 | `ST-tabicl-only` / TabDPT | `58c460a5` / `b047fa6f` |

---

## 9. Failures and fixes

| Date | Error | Cause | Fix |
| --- | --- | --- | --- |
| 2 Dec | `conda env create`: `OSError … C:\home\conda\feedstock_root\…` | `packaging @ file://` line in pip lock | Pin `packaging==26.3` (`fd0caaa6`) |
| 2 Dec | `AttributeError: module 'signal' has no attribute 'SIGALRM'` | Unix-only deadline | Timer fallback (`fd0caaa6`) |
| 2 Dec | Manifest hash differs from Mac | Absolute path + CRLF | Compare per-file hashes |
| 2 Dec | `RuntimeError: Expected all tensors to be on the same device` | Scalers on CPU | Move to device (`2692a1f1`) |
| 2 Dec | `TypeError: can't convert cuda:0 device type tensor to numpy` | pandas in evaluation | Move to CPU at eval entry (`2692a1f1`) |
| 2 Dec | `git push`: `Invalid username or token` | Credential Manager cannot show UI from agent shell | João signs in from his own PowerShell |
| 2 Dec | E1 ~2 h instead of ~70 min | 15 processes on 8 cores | Cap 7 concurrent jobs later |
| 3 Dec | `NameError: name 'LRScheduler' is not defined` (Mitra) | transformers 5.25.1 needs Torch ≥ 2.6 | `deb-tfm` → Torch 2.6.0+cu124 (`3d962fc1`) |
| 3 Dec | `NotADirectoryError` (WinError 267) in test teardown | `np.load` keeps `.npz` open on Windows | Context managers |
| 3 Dec | Building the encoder shifts the global RNG vs E1 | Encoder init consumes random numbers | Build head first, encoder in `torch.random.fork_rng` |
| 3 Dec | J1-rand from E1-rand weights would mismatch J1 | E1-rand used [REG]; J1 no-reg | Rebuild initial no-reg encoder by recipe; test |
| 4 Dec | Unfreeze line drawn at epoch 350 | Joint traces logged every 25 epochs | Read `unfreeze_epoch` from report (`11a1a267`) |
| 4 Dec | PowerShell: null `ExitCode`, `$args` clash, `git push` exit 255 | PS 5.1 semantics; stderr as error | `$null=$p.Handle`; rename `$pyArgs`; verify sync |
| 6 Dec | Commit message split into pathspecs | PowerShell here-string quoting | `git commit -F <file>` |
| 9 Dec | TabPFN licence login fails on Windows | Package login needs a TTY and `select()` on stdin | Helper reusing tabpfn's callback server; João signs in; token never printed (run 3 of 3 succeeded) |
| 10 Dec | Hash check failed in tests | `write_text(read_text())` converts line endings | `write_bytes(read_bytes())` |
| 10 Dec | Remediation-loop helper fails | Imports `fcntl` (Unix-only) | Manual detached git worktrees |
| 10 Dec | Dashboard drew a T-JEPA encoder for stacking | No stacking case in `wiring()` | Wiring fix + Node test (`cbd778f7`) |
| 11 Dec | `tabdpt` install would downgrade huggingface-hub 2.5.0 → 1.33.0 | Dependency conflict with transformers | Dry run, stop, clone `deb-dpt` |
| 11 Dec | `torch.compile` unusable | No triton on Windows | `compile=False` (speed only) |
| 11 Dec | `RuntimeError: No available kernel. Aborting execution.` (TabDPT) | `use_flash=True` forces FlashAttention under bf16; absent in Windows PyTorch | `use_flash=False` (float32, standard attention), amendment before any validation prediction (`93131b4e`) |
| 11 Dec | 5 `ST-tabdpt-only` runs: `features from tabdpt, expected tabicl` | `run_stack --model` defaults to tabicl; documented command omitted the flag | Safety check worked; doc fix (`39b5e150`), rerun |

---

## 10. Key commands

```bash
# Full training, one seed (CPU, one thread)
conda run -n deb-jepa python -m project_code.train.run_full --device cpu --seed 42 --output results/E0/seed-42
# Joint LP-FT (J1 / J1-rand; add --config configs/j1z_lpft.json for J1-z)
conda run -n deb-jepa python -m project_code.train.run_joint --arm pretrained --seed 42 --output results/J1/seed-42 --timeout-hours 5
# Foundation model (GPU, deb-tfm)
conda run -n deb-tfm python -m project_code.tfm.run_tfm --model tabicl --seed 42 --output results/TFM/tabicl/seed-42
# Stacking: out-of-fold features, then the MLP on predictions only
conda run -n deb-tfm python -m project_code.tfm.oof --seed 42 --output results/ST/tabicl-oof/seed-42 --reference results/TFM/tabicl/seed-42
conda run -n deb-jepa python -m project_code.train.run_stack --oof results/ST/tabicl-oof/seed-42 --inputs predictions --seed 42 --output results/ST/tabicl-only/seed-42 --timeout-hours 3
# Score (validation only)
conda run -n deb-jepa python -m project_code.evaluate.compare_arms --reference E0 --arms E1 E1-noreg E1-rand --seeds 42 43 44 45 46 --overlap configs/same-binomial-overlap.json --output results/comparisons/2026-12-03-e1
# Figures and dashboard
conda run -n deb-jepa python -m project_code.report --output results/figures/2026-12-10b
# Tests before every commit
conda run -n deb-jepa python -m unittest discover -s tests
```

On the PC, `conda` means `C:\Users\joaop\anaconda3\Scripts\conda.exe`;
`conda run` rejects multi-line `python -c`, so scripts go in files. Full
command records with final JSON lines: [`../training-readiness.md`](../training-readiness.md).

---

## 11. Open points

- Lock files: fixed on 12 Dec (`requirements-tfm-lock.txt` refreshed with
  pytabkit; `requirements-dpt-lock.txt` added).
- `ST-tabdpt-only` MLP runs were still running at the end of the session; no
  result recorded here.
- Final test scoring (once, arms named by João) is built but not run; the
  foundation-model and stacking arms need their `--final-test` refits first.
- The insights doc has a corrections section (12 Dec); dashboard wording findings
  partly open.
- Throughput figures for TabICL-scale pretraining on the 3090 (120–370 days)
  are estimates; a 10-minute benchmark would replace them.
- CPU count: sources say "8 cores" and "16 CPU cores"; the 3700X has 8 physical
  cores and 16 threads.
