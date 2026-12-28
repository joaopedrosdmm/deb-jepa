# Supervised training readiness

The two-epoch CPU smoke and the three-finding remediation passed on 3 November 2026. This verifies data preparation,
training mechanics and checkpoint reload. Full 675-epoch reproduction, JEPA
benefit and biological feasibility/calibration are not established.

## Reference and configuration

Upstream: https://github.com/diogo-f-oliveira/DEB_ML_Init

The acquired commit is `be4494174931406f5b2a9beddd7da918df0f19dd`, identical to the
previously inspected reference. Local ref `baseline/upstream-be449417` preserves it.
Dataset originals remain unchanged in `data/processed/init_net`; observed counts
are 1,647 training, 353 validation and 353 test species (2,353 total).

The upstream trainer example cannot construct its empty-shared-layer setting.
The retained `logQ_81327e-01_MLP.pth` checkpoint instead has two shared layers of
width 128, dropout 0.24, ten linear heads and an input skip connection. Our
configuration reconstructs that architecture; strict state loading and exact
forward comparison against the trusted source checkpoint pass. No architecture
patch was made to upstream source. The optimizer settings come from the upstream
trainer example; this combination is evidenced for setup, not proven to be the
complete author-used training configuration. See `baseline-evidence.json`.

The runner calls the original data preparation, DEBNetHC, MaskedMSELoss through
the upstream training loop, AdamW and validation evaluators. The loop now has
optional step/epoch accounting; its default model/metrics return contract and
optimization behavior are preserved. Output targets
are transformed fitted DEB estimates, with original eligibility rules. Test CSV
integrity is checked but test prediction performance is never evaluated by this
runner. Upstream validation's reported DEB Loss is its prediction diagnostic,
not a new mechanistic calibration run.

## Environment

Use Conda environment `deb-jepa`, Python 3.10.22 on this Apple Silicon host.
`environment.yml` uses conda-forge and `requirements-lock.txt` records installed
packages, including upstream Torch 2.5.1. The trainer imports Ray's train/tune
modules, so PyArrow 17.0.0 and tensorboardX are additional runtime dependencies.
No Ray cluster or tuning service is started. Recreating this environment on other
platforms may require a separately tested lock.

From the checkout root, this creates the named environment from its specification:

```bash
/opt/miniconda3/bin/conda env create -f environment.yml
```

Do not recreate an existing environment blindly. The current environment has
passed dependency consistency and runtime checks.

## Verified commands

These commands assume the checkout root as the working directory. Use fresh
output directories; the runner refuses to overwrite an existing run.

Run data/model preparation without optimizer updates:

```bash
/opt/miniconda3/envs/deb-jepa/bin/python -m project_code.train.run_baseline --mode dry-run --output results/readiness/dry-run-next
```

Run the bounded supervised smoke with seed 42, two epochs, CPU, validation only,
a 600-second deadline and a 100 MB output ceiling:

```bash
/opt/miniconda3/envs/deb-jepa/bin/python -m project_code.train.run_baseline --mode smoke --output results/readiness/smoke-next
```

Run the focused checks for data integrity, preprocessing, loss, source-model
compatibility, checkpoint metadata, dataset routing and optimizer accounting:

```bash
/opt/miniconda3/envs/deb-jepa/bin/python -m unittest discover -s tests -v
```

The smoke performed 3,294 optimizer steps; all checked gradients and metrics were
finite, weights changed, and reloaded validation predictions were bit-identical.
The post-remediation smoke took approximately 4.29 seconds and wrote 175,238 bytes. These
are local mechanical results, not performance comparisons. Detailed source hashes,
package versions, data manifest and checkpoint are retained in ignored
`results/readiness/smoke-remediation-20261103`. The original
`smoke-20261103` evidence is retained as history. A compact result is versioned in this directory.
New checkpoints store tensors and primitive metadata and load with
`weights_only=True`. Reload reconstructs the scalers from saved column metadata
and statistics, and rejects mismatching model settings, preprocessing or column
order. Earlier readiness checkpoints lacking full metadata are rejected with a
regeneration instruction; they remain historical evidence. Only the explicitly
trusted upstream checkpoint is loaded as
a whole-object pickle in the architecture compatibility test.

## Training PC — verified 2 December 2026

João's training machine is a Windows PC with an NVIDIA RTX 3090 (24 GB), an
AMD Ryzen 7 3700X (8 cores) and 48 GB of RAM. On 2 December João decided it
stays on Windows: E0 and every arm compared with it run there, so no move to
Linux is planned. Code, data and versioned results travel through this fork on
`codex/training-readiness`; `results/readiness/` and `tune/` stay ignored.
Cloning the public fork needs no sign-in. The first `git push` from the PC opens
Git Credential Manager for João's GitHub sign-in. The checkout lives in
`C:\Users\joaop\OneDrive\Documentos\Tese\deb-jepa`; despite the name, OneDrive
is not installed and that folder is plain local storage left over from an old
Documents redirect, so nothing is synced. Later on 2 December the PC session
became the main development machine as well; the rules are in
[CLAUDE.md](../CLAUDE.md).

The PC session set the machine up on 2 December, on Windows 11 with the
existing Anaconda install (conda 24.5.0) rather than Miniconda, and repeated the
checks after the two fixes below. The final state is commit `84fe7733`:

| Check | PC result |
| --- | --- |
| LF clone, data sizes | `train.csv` 914,204 bytes and `val.csv` 196,388 bytes, as on the Mac |
| Environment | Python 3.10.22; pip adds `colorama`, a Windows-only dependency of `click` and `tqdm` |
| CUDA Torch with driver 610.88 (CUDA 13.3) | `2.5.1+cu124 True NVIDIA GeForce RTX 3090` |
| Focused checks | 23 tests OK |
| Bounded CPU smoke | 3,294 optimizer updates, 14.4 s, 177,792 bytes |
| Data manifest against the Mac smoke | Same five file hashes and sizes, split counts and input, output and mask columns; species identifiers and eligible outputs per split hash identically |

The first attempt exposed two faults, both fixed in `fd0caaa6`. The lock's
`packaging` line pointed to a conda build directory, so `conda env create`
failed on any new machine; it is now `packaging==26.3`, the version installed on
the Mac. The runner's deadline used `signal.SIGALRM`, which Windows lacks; it
now falls back to a timer that interrupts the main thread, and the interrupt
arrives once Python bytecode runs again. Two tests cover that path. Reinstalling
from the lock kept the CUDA Torch build, because `2.5.1+cu124` satisfies the
`torch==2.5.1` pin.

The Mac smoke of the same commit took 3.4 s and wrote 175,250 bytes. Most of the
byte difference is line endings: `write_text` writes CRLF on Windows, adding one
byte per line to the two JSON reports; the rest is the longer absolute dataset
path. The manifest's whole-file hash therefore differs between machines, so the
comparison above uses its entries. The time difference is not a benchmark.

The lock was recorded on Apple
Silicon, and on Windows its PyPI Torch wheel is CPU-only, so the third step swaps
in the CUDA 12.4 build of the same Torch version. `--no-deps` keeps the other
pinned packages unchanged. The NVIDIA driver must report CUDA 12.4 or later in
`nvidia-smi`. On Linux, the PyPI Torch 2.5.1 wheel already targets CUDA 12.4,
so that swap should be unnecessary there. From an Anaconda Prompt, clone with
LF line endings so text data stay byte-identical to the repository and keep the
hashes in `data-manifest.json` comparable with the Mac smoke:

```bash
git clone -c core.autocrlf=false -c core.eol=lf -b codex/training-readiness https://github.com/joaopedrosdmm/deb-jepa.git
```

```bash
cd deb-jepa && conda env create -f environment.yml && conda activate deb-jepa
```

```bash
pip install --force-reinstall --no-deps torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Check that Torch reports `2.5.1+cu124`, `True` and the RTX 3090:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Then repeat the focused checks and the bounded CPU smoke; the results above
come from these commands:

```bash
python -m unittest discover -s tests -v
```

```bash
python -m project_code.train.run_baseline --mode smoke --output results/readiness/smoke-pc
```

Ray support on Windows is beta. The smoke imports Ray without starting it, but
tuning runs may need Linux. `filepaths.csv` uses `data/species`, which Python and
MATLAB resolve on both systems.

The readiness runner rejects any device other than CPU by design. Full-length and
GPU training use the separate runner described under [Full training](#full-training).
Run E0 and every arm compared with it on one operating system, driver and Torch
build.

## Full training

On 2 December 2026 João reported that Diogo approved the E0 recipe in
`configs/hc_initnet.json` (675 epochs, AdamW settings from the upstream trainer
example, batch size 1, no early stopping). The run budget is what the training
PC can run; João chooses arms and seeds.

Arms are compared with E0 by the fixed rule in
[evaluation-protocol.md](evaluation-protocol.md), using
`python -m project_code.evaluate.compare_arms`.

`project_code/train/run_full.py` runs that recipe with the original
`train_neural_network`. It repeats the readiness data audit, trains on CPU or
CUDA, saves a checkpoint that reloads through the readiness checks, and never
scores the test split. From the checkout root:

```bash
conda run -n deb-jepa python -m project_code.train.run_full --device cpu --seed 42 --output results/E0/seed-42
```

Options: `--epochs N` overrides the 675 epochs (for timing probes),
`--threads N` sets CPU threads (default 1), `--timeout-hours H` aborts a run,
and `--verbose` prints one line per epoch. The output directory must not exist.
It receives `checkpoint.pt`, `traces.csv` (training loss, validation loss and
validation metrics per epoch), `data-manifest.json` and `report.json` with the
commit, clean-tree flag and source hashes as of launch, configuration,
environment, step counts, final validation metrics and the CPU-reload difference. JSON reports are
written with LF line endings. The final stdout line is a JSON summary. Outside
`results/readiness/`, the outputs are small enough to commit (about 175 kB per
seed).

The output directory is created before training starts, so a second run aimed
at the same directory fails at once; if a run fails before writing anything,
the empty directory is removed again.

The upstream code had never run on CUDA, and two device faults surfaced:

- `prepare_data_tensors` moved data to the device but left the fitted scaler
  statistics on CPU. They now follow the device.
- `evaluate_parameter_predictions_on_data` handed CUDA tensors to pandas and
  numpy. It now moves targets, predictions and the output mask to CPU after the
  model predicts; the rest of the evaluation is unchanged.

Separately, `train_neural_network` gained `return_traces`, which adds the
per-epoch traces to the optional training stats; its default return contract is
unchanged.

CPU behaviour is unchanged: a one-epoch CPU run gave the same validation logQ
(1.3945189790758552) before and after the fixes, and the readiness smoke
repeated the earlier PC smoke's validation metrics exactly. A CUDA-only test
checks that preparation and evaluation on CUDA match CPU within `rtol=1e-4`; it
is skipped where CUDA is unavailable. CUDA runs are not bitwise reproducible,
and CPU and CUDA runs of one seed differ (dropout draws from a different
generator), so one comparison must not mix devices.

Timing probe on the training PC, 2 December 2026 (commit `2692a1f1`, seed 42,
10 epochs, 16,470 optimizer updates each, outputs in ignored
`results/readiness/probe10-*`):

| Device | Duration | Per epoch | Projected 675 epochs |
| --- | --- | --- | --- |
| CPU, 1 thread | 45.4 s | ≈ 4.3 s | ≈ 48 min |
| CUDA (RTX 3090) | 99.9 s | ≈ 9.9 s | ≈ 1.9 h |

With batch size 1 the GPU is about 2.2 times slower than one CPU thread, so E0
runs on CPU. Three one-epoch CPU seeds run in parallel took 7.0 s each against
6.4 s alone, so several seeds can share the 8-core CPU. The projections assume
a constant epoch time; the first full run will confirm them.

### E0 — 2 December 2026

E0 re-trains the approved recipe on the training PC: commit `49f20fa9` (clean
tree), CPU with one thread per run, seeds 42–46 run in parallel, 675 epochs and
1,111,725 optimizer updates each. Outputs are versioned in `results/E0/seed-<n>`;
epoch logs are in ignored `results/readiness/E0-logs`. Each run took about
53.4 minutes: five parallel runs need about 4.75 s per epoch, slower than the
single-run probe. Every checkpoint reloads with zero difference, all metrics are
finite and no run scored the test split.

Final-epoch validation metrics (mean ± sample standard deviation over five
seeds; range in brackets):

| Metric | E0 |
| --- | --- |
| logQ | 0.8176 ± 0.0048 [0.8119, 0.8252] |
| sMAPE | 31.49 ± 0.26 |
| MAPE | 3.07 ± 0.76 |
| DEB Loss | 0.2368 ± 0.0026 |
| validation loss | 0.4528 ± 0.0148 |
| training loss | 0.2399 ± 0.0042 |

Per seed, logQ is 0.8175, 0.8119, 0.8252, 0.8166 and 0.8165. The retained
upstream checkpoint's file name records logQ 0.81327, within one standard
deviation of the E0 mean. Validation logQ reaches its minimum between epochs
379 and 621 (0.7975–0.8136) and drifts up slightly afterwards; the recipe has no
early stopping, so the final epoch is reported. This supports a mechanical
reproduction of the baseline on validation data; it is not a test-set claim.

No claim of published-result reproduction should be made from these runs alone.

### Trainer hooks for J1 — 3 December 2026

J1 trains the T-JEPA encoder together with DEBNetHC, which needs a second
optimizer parameter group and an unfreeze step mid-training. One minimal
upstream edit makes that possible: `train_neural_network` in
`project_code/train/train_pytorch_model.py` gained two optional arguments,
`optimizer_factory(model, config)` (replaces the AdamW line when given) and
`on_epoch_start(epoch, model, optimizer)` (called before each epoch). With both
left as `None`, the default, the code path is the original one.

Evidence that E0 is unchanged, from one-epoch CPU runs with seed 42 before
(commit `a1308417`, `results/readiness/hook-pre`) and after the edit
(`results/readiness/hook-post`), command
`python -m project_code.train.run_full --device cpu --seed 42 --epochs 1 --output <dir>`:

```text
state_dict tensors: 26 differing: []
scaler tensors differing: []
traces.csv identical: True
validation_metrics identical: True 1.3945189790758552
optimizer_updates: 1647 1647
trainer sha256 pre/post: 94a054beeb2a 6ce8b3b8b335
```

`tests/test_runner.py` also checks that an equivalent AdamW factory with a
no-op hook gives exactly the default weights, metrics and counts, and that the
hook runs before each epoch with the factory's optimizer.

### J1 runner — 3 December 2026 (built; run 4 December 2026, see Batch 1 runs)

`project_code/train/run_joint.py` trains the no-reg T-JEPA encoder together with
DEBNetHC (`project_code/jepa/joint.py`, settings in `configs/j1_lpft.json`):
the head is E0's recipe on raw inputs plus z, as in E1; the encoder is frozen
for epochs 0–336 and fine-tuned from epoch 337 as a second AdamW group
(lr 1.1e-5, no weight decay). Arm `pretrained` (J1) starts from
`results/E1/noreg-seed-<n>/pretrain/encoder.pt`; arm `rand` (J1-rand) from the
same encoder's initial weights, rebuilt with E1's recipe, so the arms differ
only in pretraining. Design: [joint-vs-frozen-training.md](joint-vs-frozen-training.md);
decision rule and J1 gate: [evaluation-protocol.md](evaluation-protocol.md).

```bash
conda run -n deb-jepa python -m project_code.train.run_joint --arm rand --seed 42 --output results/J1-rand/seed-42 --timeout-hours 5
```

Tests check that the rebuilt initial encoder equals E1-rand seed 42's exactly,
that the head and random stream match a plain 98-input DEBNetHC, that the head's
input at step 0 equals E1-noreg's derived dataset (rtol 1e-5), the LP-FT
switch, and exact reload. Smoke (commit `ad155ad2`, `--arm pretrained --seed 42
--epochs 2 --unfreeze-epoch 1`, ignored `results/readiness/j1-smoke`):

```text
{"mode": "joint", "arm": "pretrained", "output": "...\\results\\readiness\\j1-smoke", "seed": 42, "epochs_completed": 2, "optimizer_updates": 3294, "encoder_unfrozen": true, "duration_seconds": 22.32799999997951, "bytes": 515995, "val_logQ": 1.0515886588498498}
```

A 4-epoch timing probe on one thread (unfreezing at epoch 2,
`results/readiness/j1-timing`) took about 6.1 s per frozen and 13.9 s per
unfrozen epoch: about 1.9 h for 675 epochs alone, roughly 2.1 h with five seeds
in parallel.

### Foundation-model baselines — 3 December 2026 (built; run 4 December 2026, see Batch 1 runs)

TabPFN v2, TabICL and Mitra run in a separate Conda environment, `deb-tfm`
(Python 3.11, Torch `2.6.0+cu124`; versions in `requirements-tfm-lock.txt`),
so `deb-jepa` stays unchanged (its `pip freeze` was compared before and after).
`python -m project_code.tfm.export` (deb-jepa) writes E0's preprocessed
train/validation arrays to the ignored `results/TFM/data/trainval.npz`;
`python -m project_code.tfm.run_tfm` (deb-tfm) fits each output on its observed
training species and saves validation predictions; `compare_arms` scores them.
Checkpoints are read from the local cache (`HF_HUB_OFFLINE=1`) and their
SHA-256 is recorded:

| Model | Package | Checkpoint | SHA-256 (first 12) |
| --- | --- | --- | --- |
| TabPFN v2 | tabpfn 10.3.0 (`ModelVersion.V2`) | `tabpfn-v2-regressor.ckpt` | `2ab5a07d5c41` |
| TabICL | tabicl 2.2.0 | `jingang/TabICL` `tabicl-regressor-v2-20260212.ckpt` | `0db9cb538f11` |
| Mitra | autogluon.tabular 1.4.0 (`MitraRegressor` defaults: 50 fine-tuning steps) | `autogluon/mitra-regressor` `model.safetensors` | `d8e75c62af0b` |

`deb-tfm` first had Torch 2.5.1, like `deb-jepa`, but AutoGluon pulled
transformers 5.25.1, which disables itself under Torch < 2.6, so Mitra failed to
import (`NameError: name 'LRScheduler' is not defined`). On João's go-ahead
`deb-tfm` alone moved to Torch `2.6.0+cu124`; `pip check` is clean and
`deb-jepa` is unchanged. The foundation models are a separate recipe family from
E0/E1/J1 (see [evaluation-protocol.md](evaluation-protocol.md#devices)), so their
Torch version does not enter those comparisons.

Smokes under Torch 2.6 (one output, 200 training rows, no validation; ignored
`results/readiness/tfm-smoke-t26-<model>`) passed offline for TabPFN (5.1 s),
TabICL (3.7 s) and Mitra (26.1 s).

```bash
conda run -n deb-tfm python -m project_code.tfm.run_tfm --model tabpfn --seed 42 --output results/TFM/tabpfn/seed-42
```

The validation runs predict validation only. For the one test scoring, export
with `python -m project_code.tfm.export --final-test` and rerun each model into
`results/TFM-final/<model>/seed-<n>`; `compare_arms --final-test --arms-config
configs/arms-final-test.json` reads those (see
[evaluation-protocol.md](evaluation-protocol.md#test-policy)). Each run's report
carries the export's data-file hashes and the export code's hash, and the
scorer refuses a run whose data files no longer match the dataset.

### E1-z — 3 December 2026 (built; run 4 December 2026, see Batch 1 runs)

Decided at the 3 December 2026 meeting: the E0 recipe on z alone, with the 34
raw traits removed (in E1 the head saw both and could ignore z).
`project_code/train/run_e1z.py` (settings in `configs/e1z.json`) embeds every
species with a frozen no-reg encoder, writes a derived dataset in which `z_0..z_63`
replace the raw input columns (`init_net/`, ignored), and trains DEBNetHC with
E0's configuration through `run_full` on CPU. No new pretraining: arm
`pretrained` (E1-z) uses `results/E1/noreg-seed-<n>/pretrain/encoder.pt`, arm
`rand` (E1-z-rand) that encoder's initial weights (the J1-rand recipe).
DEBNetHC's skip connection stays on and now carries z.

```bash
conda run -n deb-jepa python -m project_code.train.run_e1z --arm pretrained --seed 42 --output results/E1-z/seed-42 --timeout-hours 3
```

Tests check that the derived dataset has exactly the 64 z inputs with the
outputs and masks unchanged, that E1-z's z equals the z columns E1-noreg trained
on (rtol 1e-6), and that a 1-epoch run re-scores to its recorded logQ. Smoke
(commit `14090f5d`, `--arm pretrained --seed 42 --epochs 2`, ignored
`results/readiness/e1z-smoke`):

```text
{"mode": "e1z-embed", "arm": "pretrained", "seed": 42, "encoder_source": {"path": "results/E1/noreg-seed-42/pretrain/encoder.pt", "sha256": "ff59af6db380c5c266f82acc3f0e1f27c7d9ce7f527aed6af84ed340bc9d6606"}, "z_effective_rank_val": 8.049551340623168}
{"mode": "full", "output": "...\\results\\readiness\\e1z-smoke\\downstream", "device": "cpu", "seed": 42, "epochs_completed": 2, "optimizer_updates": 3294, "duration_seconds": 10.843999999924563, "bytes": 192316, "val_logQ": 1.1109871202593067}
```

A full run should take about as long as E1-noreg's downstream run (3,105 s for
seed 42; E0 took 3,213 s), so about 1 h per seed on one thread.

Masking variants that could give E1-z a better z (block and weighted targets)
are designed, not built, in [e1-masking-screen.md](e1-masking-screen.md).

### J1-z — 5 December 2026 (built; run 5 December 2026, see Batch 2 runs)

Proposed by João: J1 with the head on z alone. `run_joint` reads `"z_only": true`
from `configs/j1z_lpft.json` (otherwise identical to `configs/j1_lpft.json`);
`JointDEBNet` then builds a 64-input DEBNetHC on E1-z's column types and feeds it
z only. Arm `pretrained` (J1-z) starts from E1-noreg's encoder, arm `rand`
(J1-z-rand) from its initial weights. Checkpoints record `z_only`, so
`compare_arms` re-scores them unchanged. Pre-registered readings are in
[evaluation-protocol.md](evaluation-protocol.md#pre-registered-for-the-next-arms).

```bash
conda run -n deb-jepa python -m project_code.train.run_joint --config configs/j1z_lpft.json --arm pretrained --seed 42 --output results/J1-z/seed-42 --timeout-hours 5
conda run -n deb-jepa python -m project_code.train.run_joint --config configs/j1z_lpft.json --arm rand --seed 42 --output results/J1-z-rand/seed-42 --timeout-hours 5
```

Tests check that the z-only head and the RNG after it equal a plain 64-input
DEBNetHC for the same seed (so the frozen phase starts like E1-z), that the head's
step-zero input equals E1-z's z columns for seed 42 (rtol 1e-5), and that a
1-epoch run reloads exactly, records `z_only` and re-scores to its logQ. Smoke
(working tree on top of `5cd6aa40`, `--arm pretrained --seed 42 --epochs 2
--unfreeze-epoch 1`, ignored `results/readiness/j1z-smoke`):

```text
{"mode": "joint", "arm": "pretrained", "z_only": true, "output": "...\\results\\readiness\\j1z-smoke", "seed": 42, "epochs_completed": 2, "optimizer_updates": 3294, "encoder_unfrozen": true, "duration_seconds": 23.311999999918044, "bytes": 497350, "val_logQ": 1.0769916851348784}
```

The encoder dominates the cost, so a full run should take about as long as J1
(7,406–7,421 s per seed): ten runs at seven in parallel take about 4 h.

### Batch 1 runs — 4 December 2026

The J1 runner, the foundation-model baselines and E1-z above ran on this PC
for seeds 42–46, five seeds in parallel. Every run exited 0. CPU arms used one
thread each.

| Arm | Command (seed 42) | Code commit | Device | Duration per seed | Results commit |
| --- | --- | --- | --- | --- | --- |
| TabPFN v2, TabICL, Mitra | `conda run -n deb-tfm python -m project_code.tfm.run_tfm --model <model> --seed 42 --output results/TFM/<model>/seed-42` | `1117d05c` | cuda | 18–20 s, 14–16 s, 476–505 s | `eeed097d` |
| J1-rand | `conda run -n deb-jepa python -m project_code.train.run_joint --arm rand --seed 42 --output results/J1-rand/seed-42 --timeout-hours 5` | `1117d05c` | cpu | 7,856–7,878 s | `497373c8` |
| E1-z, E1-z-rand | `conda run -n deb-jepa python -m project_code.train.run_e1z --arm <pretrained\|rand> --seed 42 --output results/<E1-z\|E1-z-rand>/seed-42 --timeout-hours 3` | `1117d05c` | cpu | 3,098–3,474 s, 3,051–3,098 s | `bf5da351` |
| J1 | `conda run -n deb-jepa python -m project_code.train.run_joint --arm pretrained --seed 42 --output results/J1/seed-42 --timeout-hours 5` | `2922a9de` | cpu | 7,406–7,421 s | `1b1cb7fc` |

J1 ran only after J1-rand passed the gate (gap to E0 +0.0186, limit +0.025).
J1 seed 42's final line:

```text
{"mode": "joint", "arm": "pretrained", "output": "...\\results\\J1\\seed-42", "seed": 42, "epochs_completed": 675, "optimizer_updates": 1111725, "encoder_unfrozen": true, "duration_seconds": 7406.140000000014, "bytes": 596740, "val_logQ": 0.8436850372856797}
```

Scored with `compare_arms` (validation only). Verdicts and intervals are in the
[results log](evaluation-protocol.md#results-log): TabPFN and TabICL are better
than E0; every other arm ties with E0 except E1-z-rand (worse); J1 ties with
J1-rand, so pretraining is not shown to help even when the encoder adapts.
Exploratory analysis of these results: [batch1-analysis.md](batch1-analysis.md);
what follows: [next-steps.md](next-steps.md).

### Batch 2 runs — 5 December 2026

J1-z and J1-z-rand, seeds 42–46, launched on João's instruction at 12:48 from code
commit `b11a902e` (runner as in `8da27863`); CPU, one thread per run, at most
seven in parallel (seven runs, then the last three from 14:55). All ten exited 0.
Logs in ignored `results/readiness/batch2-logs`.

| Arm | Command (seed 42) | Device | Duration per seed | Results commit |
| --- | --- | --- | --- | --- |
| J1-z | `conda run -n deb-jepa python -m project_code.train.run_joint --config configs/j1z_lpft.json --arm pretrained --seed 42 --output results/J1-z/seed-42 --timeout-hours 5` | cpu | 7,139–7,595 s | `5da86f3e` |
| J1-z-rand | `conda run -n deb-jepa python -m project_code.train.run_joint --config configs/j1z_lpft.json --arm rand --seed 42 --output results/J1-z-rand/seed-42 --timeout-hours 5` | cpu | 7,136–7,586 s | `5da86f3e` |

Final validation logQ per seed (42–46): J1-z 0.8644, 0.8637, 0.8518, 0.8477,
0.8645; J1-z-rand 0.8505, 0.8701, 0.8573, 0.8755, 0.8753. J1-z seed 42's final line:

```text
{"mode": "joint", "arm": "pretrained", "z_only": true, "output": "...\\results\\J1-z\\seed-42", "seed": 42, "epochs_completed": 675, "optimizer_updates": 1111725, "encoder_unfrozen": true, "duration_seconds": 7580.9070000000065, "bytes": 578151, "val_logQ": 0.8643867479991862}
```

Scored with `compare_arms` (comparisons commit `d03592c2`): J1-z is better than
J1-z-rand (−0.0220 [−0.0440, −0.0003]), the first pretrained-vs-random pair to
clear the rule, but by less than the ±0.025 resolution; J1-z and J1-z-rand tie
with E0 ([results log](evaluation-protocol.md#results-log)).

### Stacking, TabICL → MLP (`ST-tabicl`) — 10 December 2026 (built)

Design pre-registered in [evaluation-protocol.md](evaluation-protocol.md)
(approved 9 December). Two steps, one per environment:

1. `python -m project_code.tfm.oof` (deb-tfm, GPU) splits the 1,647 training
   species into 5 folds by a seeded shuffle (seed = run seed). For each fold,
   TabICL is fitted per output on the observed rows of the other four folds and
   predicts this fold, so no training species' feature was made with its own
   label. Validation species get the ordinary full fit (the `run_tfm` recipe).
   Writes `oof.csv` (species, split, fold, `st_0..st_9` in E0's standardized
   log scale; committed) and `report.json` to `results/ST/tabicl-oof/seed-<n>`.
   `--reference` compares the validation features with the `TFM-tabicl` run of
   the same seed.
2. `python -m project_code.train.run_stack` (deb-jepa, CPU) checks `oof.csv`
   against the dataset and its own report (same data-file hashes, same species,
   same seed, same model, `oof.csv` hash recorded when it was written), adds
   the ten columns as standardized inputs of a derived dataset (ignored
   `init_net/`, rebuilt only by rerunning `run_stack`, which retrains) and trains DEBNetHC with the E0
   configuration through `run_full`, into `results/ST/tabicl/seed-<n>`.

```bash
conda run -n deb-tfm python -m project_code.tfm.oof --seed 42 --output results/ST/tabicl-oof/seed-42 --reference results/TFM/tabicl/seed-42
conda run -n deb-jepa python -m project_code.train.run_stack --oof results/ST/tabicl-oof/seed-42 --seed 42 --output results/ST/tabicl/seed-42 --timeout-hours 3
```

Test species: the train/val export holds no test inputs, so their columns hold
a placeholder (0) and the derived dataset carries `placeholder-splits.json`;
`compare_arms` refuses the test split of such a run, even with `--final-test`.
For the one test scoring, run `oof` on the `--final-test` export into
`results/ST-final/tabicl-oof/seed-<n>` (it then also predicts test; the folds and
the train and validation features should be unchanged) and `run_stack` with
`--trainval-oof results/ST/tabicl-oof/seed-<n>` into
`results/ST-final/tabicl/seed-<n>`, which `configs/arms-final-test.json` reads.
`run_stack` refuses final-test features without `--trainval-oof`, and refuses
them unless their train and validation features equal the validated run's
within 1e-5 (standardized units; TabICL on the GPU repeats itself only to about
5e-7: seed 43's smoke differed from `TFM-tabicl` seed 43 by 4.8e-7) and records
the difference; before scoring test, check that the ST-final validation logQ
matches ST's.

Known caveat, kept as designed: training features come from TabICL fitted on
80 % of the training species, validation features from 100 %, so validation
features are slightly more accurate than those the MLP learned from. This is
standard for stacking and slightly favours the arm.

Tests (`tests/test_stack.py`): folds cover every training species once; with a
1-nearest-neighbour regressor that copies any label it saw, a species'
out-of-fold feature does not move when its own label changes; each fold fits
exactly the observed labels of the other folds; features are aligned by
species ID (the file is shuffled first); seed, model, data-file and `oof.csv`
hash mismatches are refused, and so are final-test features without the
train/val equality check.

A fresh read-only review (10 December 2026) found no blocking issue; its
smaller findings (final-test equality check, `oof.csv` hash, model check,
stricter fitted-rows test) are fixed above.

Runs, 10 December 2026 (01:05–02:02), code `df2fab17`, results commit
`8c4f5a40`: `oof` seeds 42–46 one after another on cuda (43–51 s each;
validation features within 7.2e-7 of `TFM-tabicl`, three seeds exactly equal),
then the five `run_stack` runs in parallel on cpu, one thread each
(3,116–3,134 s, 675 epochs). All ten exited 0; logs in ignored
`results/readiness/st-logs`. Final validation logQ per seed (42–46): 0.8133,
0.7937, 0.8098, 0.8060, 0.7980. Seed 42's final line:

```text
{"mode": "full", "output": "...\\results\\ST\\tabicl\\seed-42\\downstream", "device": "cpu", "seed": 42, "epochs_completed": 675, "optimizer_updates": 1111725, "duration_seconds": 3116.4529999999977, "bytes": 259776, "val_logQ": 0.8133078690468764}
```

Scored with `compare_arms` (validation only): against `TFM-tabicl` +0.0289
[+0.0051, +0.0524], worse; against E0 −0.0161 [−0.0493, +0.0149], tie
([results log](evaluation-protocol.md#results-log)).

Smoke, 10 December 2026 (ignored scratch output, uncommitted code on
`246c8f63`): `oof` seed 42 took 48 s and its validation features equal
`TFM-tabicl` seed 42's predictions (max absolute difference 0.0); the out-of-fold
training features correlate 0.54–0.97 with the targets across the ten outputs;
`run_stack --epochs 2` finished in 12 s, and `compare_arms` rebuilt its
validation logQ exactly (1.0306819420402549) and refused its test split.

`ST-tabicl-only` (pre-registered in
[evaluation-protocol.md](evaluation-protocol.md)) reuses the same features with
`--inputs predictions`: the derived dataset drops the 34 raw input columns, as
E1-z does (`run_e1z.write_z_only_dataset`), so DEBNetHC has 10 inputs, and
`stack.json` records `inputs` and `removed_inputs`. The default,
`--inputs traits+predictions`, is `ST-tabicl` unchanged.

```bash
conda run -n deb-jepa python -m project_code.train.run_stack --oof results/ST/tabicl-oof/seed-42 --inputs predictions --seed 42 --output results/ST/tabicl-only/seed-42 --timeout-hours 3
```

`ST-tabdpt-only` does the same with TabDPT. `tabdpt` 1.3.2 needs
huggingface-hub < 2.0, which would break transformers (used by Mitra) in
`deb-tfm`, so it lives in `deb-dpt`, a clone of `deb-tfm` with only `tabdpt`
added (`conda create -n deb-dpt --clone deb-tfm`, then `pip install
tabdpt==1.3.2`; versions in `requirements-dpt-lock.txt`). The first run needs `--allow-download` to fetch
`tabdpt1_3.safetensors` (252 MB, Hugging Face `Layer6/TabDPT`).

```bash
conda run -n deb-dpt python -m project_code.tfm.oof --model tabdpt --seed 42 --output results/ST/tabdpt-oof/seed-42
conda run -n deb-jepa python -m project_code.train.run_stack --oof results/ST/tabdpt-oof/seed-42 --model tabdpt --inputs predictions --seed 42 --output results/ST/tabdpt-only/seed-42 --timeout-hours 3
```

Test: with `--inputs predictions` the derived dataset's inputs are exactly the
ten `st_*` columns, aligned by species, with the outputs unchanged and test
inputs at the placeholder; an unknown `--inputs` value is refused.

### Taxonomic 1-NN (`BL-taxo1nn`) — 12 December 2026 (built and run)

`project_code.tfm.run_taxo1nn` (deb-jepa, CPU, about 1 min per seed) runs
Diogo's taxonomic 1-NN (`project_code/algorithms/taxonomic_1nn.py`, unchanged)
as a scorable run. It reads `data/processed/taxo1nn/{train,val}.csv` (never
`test.csv`), checks that their species equal the export's training and
validation species, chooses `ultimate_weight_factor` × `deb_model_factor` from a
fixed 14-point grid by 10-fold cross-validation on the 1,647 training species,
blanks the values of estimated parameters in the validation queries, and writes
`predictions.npz` (E0's ten outputs, standardized like a foundation-model run)
and `report.json` (search table, choice, taxonomy-file hashes). `--smoke` uses
one grid point, 2 folds and 200 training rows and predicts no validation species.
`FastTaxonomicKNNRegressor` only vectorizes the distance matrix; a test checks it
equals Diogo's loops. Pre-registration and readings: `evaluation-protocol.md`.

```bash
conda run -n deb-jepa python -m project_code.tfm.run_taxo1nn --seed 42 --smoke --output results/readiness/taxo1nn-smoke
conda run -n deb-jepa python -m project_code.tfm.run_taxo1nn --seed 42 --output results/BL/taxo1nn/seed-42
```

The model is deterministic: seeds 42–46 give identical predictions. Score with
`compare_arms` like any arm; `TabICL+Taxo1NN` is an `{"average": [...]}` entry
in `configs/arms.json` and needs no run.

### Relative mean, tree columns and correction head — 15 December 2026 (built)

Three runners, pre-registered in `evaluation-protocol.md`:

- `project_code.tfm.run_relmean` (`BL-relmean`, deb-jepa, CPU, about 1 min per
  seed): shrunk means of training relatives (genus → phylum → global) of E0's
  standardized log outputs, `k` × `size` chosen by 10-fold CV logQ on training
  species. Reads `data/processed/taxo1nn/{train,val}.csv` for taxonomy and
  ultimate weight only. Deterministic; `--smoke` predicts no validation species.
- `project_code.tfm.augment_taxo` (deb-jepa): writes `results/TFM/data/trainval-taxo.npz`
  (+ `.json`), the export with 11 tree columns (out-of-fold for training rows: 10 folds, seed 42),
  using the setting all `BL-relmean` reports agree on. `run_tfm` then runs on it
  unchanged (`TFM-tabicl-taxo`, GPU).
- `project_code.train.run_correction` (`ST-tabicl-corr`, deb-jepa, CPU, one
  thread): TabICL's cross-fitted predictions plus a zero-initialised, penalised
  MLP correction; λ and epochs chosen on an inner 80/20 split of training species.

```bash
conda run -n deb-jepa python -m project_code.tfm.run_relmean --seed 42 --smoke --output results/readiness/relmean-smoke
conda run -n deb-jepa python -m project_code.tfm.run_relmean --seed 42 --output results/BL/relmean/seed-42
conda run -n deb-jepa python -m project_code.tfm.augment_taxo
conda run -n deb-tfm python -m project_code.tfm.run_tfm --model tabicl --seed 42 --data results/TFM/data/trainval-taxo.npz --output results/TFM/tabicl-taxo/seed-42
conda run -n deb-jepa python -m project_code.train.run_correction --oof results/ST/tabicl-oof/seed-42 --seed 42 --output results/ST/tabicl-corr/seed-42
```

`TabICL+RelMean` is an `{"average": [...]}` entry and needs no run.

### TabICL median and fine-tuning — 28 December 2026 (built, not run)

Two models added to `run_tfm` for the draft arms in
[d1-plan.md](d1-plan.md#draft-not-approved-tabicl-read-at-its-median-and-fine-tuned):
`tabicl-median` (frozen TabICL, median instead of mean) and `tabicl-ft` (the
package's `FinetunedTabICLRegressor`, one fine-tune per output). `tabicl` itself
is unchanged. No package is added to `deb-tfm`.

`tabicl-ft` overrides one private method of tabicl 2.2.0, `_run_validation`, so
that the epoch is chosen on the median. An error during that validation, such as
running out of GPU memory, stops the run; the package would record NaN and go
on. The run also stops if the number of inner scores is not one plus the number
of epochs. Tests use a stand-in for `tabicl`, which `deb-jepa` does not have, so
this code first runs against the real package in the smoke test.

Smoke test on the training PC, with the GPU otherwise free. It fine-tunes output
0 on all its 1,605 observed D0 training species and predicts 10 of them; no
validation species is used:

```bash
conda run -n deb-tfm python -m project_code.tfm.run_tfm --model tabicl-ft --seed 42 --smoke --smoke-rows 1647 --output results/readiness/tfm-smoke-tabicl-ft
```

Read from its `report.json`: `peak_gpu_reserved_bytes`, `selected_epoch` and
`inner_mae` under `tuning_per_output`, and `seconds_per_output`, which gives the
expected duration of a full run. D1 has about three times the rows, so its memory
needs a second smoke on the D1 export.

### Figures

`python -m project_code.report --output results/figures/<date>` rebuilds a data
bundle, nine thesis figures and an interactive dashboard from the committed
comparisons and runs. See [figures.md](figures.md).

Since 20 December 2026 the bundle's taxonomy input points to the 16 December
export (`data/raw/raw_amp_dataset_20261216.csv`); the 4 December file was
dropped after João's decision and remains recoverable from Git history at
commit `57598311`. The two files share every row except the two repaired
validation species, so the taxonomy columns are unchanged for all other
species.

## Review workflow and remaining science

Work on small `codex/` branches in your fork. Diogo can review proposed changes
there once João requests collaboration; pushing a branch does not imply a review
has occurred. No PR, invitation, reviewer request or message was created.

Tese owns research planning and learning materials. The fork checked out at
`Tese/deb-jepa/` owns implementation, runtime and experiment configurations.
The current setup leaves the JEPA encoder boundary, masks, anti-collapse mechanism,
matched controls and primary biological endpoint open. Temperature/mu_V semantics,
MATLAB/DEBtool availability, calibration ownership and workload must be settled
before calibration claims or sweeps. A lower supervised loss alone is insufficient.

Local review checked split isolation, source reuse, CPU/deadline/output bounds,
serialization, provenance and scope. No independent agent review ran. Maintained
source/data/runtime are protected. Local dry-run and smoke outputs are retained
readiness evidence, not disposable QA; no separate temporary collection was created.


## Review corrections — 3 November 2026

The subsequent local review found three P2 issues that did not invalidate the
original default smoke, but made its runner unsafe to extend unchanged. All
three are corrected in one local repair pass; no independent review is claimed.

| Finding | Correction | Evidence |
| --- | --- | --- |
| Reload ignored saved configuration/columns | Compare model settings and complete ordered column/transform metadata; construct model and scalers from checkpoint | Exact transformed and decoded predictions; changed clamp, architecture, preprocessing and order rejected |
| Preflight/training paths differed | Resolve `dataset` once and pass its parent/name to both upstream loaders and trainer; retain full path in manifest/report | Mocked alternative-location routing tests plus real original-data smoke |
| Update counts were inferred | Count actual optimizer steps and completed epochs; report selected checkpoint epoch separately | Batch-size-two, accumulated-gradient and early-stopping fixtures; real smoke 3,294 counted steps |

Verification: 21/21 unittest checks, `pip check`, whitespace check, zero-update
dry-run and the bounded two-epoch smoke passed. No test-performance scoring ran.
Post-fix state tensors and validation metrics match the original default smoke
exactly; all five source file hashes also match. Runtime source hashes in the
run report identify the repaired, then-uncommitted code; its `code_commit` is the
base HEAD at execution, not a claim that those edits were already committed.

The canonical Tese readiness plan retains the acceptance criteria, repair history,
remaining scientific choices and commit handoff. These corrections establish
mechanical readiness only. Full baseline reproduction still requires author-used
training provenance and an agreed run budget.
