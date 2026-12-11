# Decisions log, 2–11 December 2026

**Purpose.** A dated record of every decision taken during the working session
of 2–11 December 2026: what was decided, who decided it, why, and where it is
recorded. It supports the description of the data and protocol and an appendix
on how the study was run (who chose what, and what was fixed before which
result).

**Thesis chapter.** Chapter 4, Data and protocol; appendix (study conduct and
pre-registration record).

**Sources.** Session transcript of 2–11 December 2026 (extraction notes 1–6 and
the session's results log, outside the repo); commit log of branch
`codex/training-readiness` (`fd0caaa6` … `39b5e150`);
[evaluation-protocol.md](../evaluation-protocol.md),
[d1-plan.md](../d1-plan.md), [open-questions.md](../open-questions.md),
[next-steps.md](../next-steps.md),
[pretraining-data-options.md](../pretraining-data-options.md),
[training-readiness.md](../training-readiness.md). Future work:
[06-future-work.md](06-future-work.md). References: [references.md](references.md).

**Who decided.** *João* = João's own decision or instruction. *Diogo* = Diogo's
direction (by email or WhatsApp, relayed by João). *Meeting* = João and Diogo at
the meeting of that date. *Claude proposed, João approved* = Claude's proposal
with João's explicit yes. *Claude* = an implementation-level choice Claude made
and reported, within a rule or plan João had approved. Since 4 December, Diogo
gives direction and domain knowledge; his approval is not required.

**Where recorded.** A commit hash (branch `codex/training-readiness`) or a doc.
"Session only" means the decision exists only in the transcript; those rows are
candidates to copy into a repo doc.

---

## 1. Decisions by date

### 2 December 2026: training PC and E0

| Date | Decision | Who decided | Why | Where recorded |
| --- | --- | --- | --- | --- |
| 2 Dec | Use the existing Anaconda install (conda 24.5.0) instead of Miniconda; never install into `base` | Claude, reported | Already installed; envs are separate from base | [CLAUDE.md](../../CLAUDE.md), [training-readiness.md](../training-readiness.md) |
| 2 Dec | Install a filtered lock without the `packaging @ file:///…` line; later pin `packaging==26.3` | Claude proposed, João approved; pin done by the Mac session | `pip freeze` wrote a conda-forge build path that exists on no other machine | `fd0caaa6` |
| 2 Dec | Portable timeout: `threading.Timer` + `_thread.interrupt_main` instead of Unix-only `SIGALRM` | Mac session (João) | The readiness runner could not start on Windows | `fd0caaa6`, `84fe7733` |
| 2 Dec | Compare manifests per CSV hash and per list hash, not whole-file hash | Claude | Absolute paths and CRLF line endings make whole-file hashes differ with identical data | `8dc703ca` (docs) |
| 2 Dec | Stay on Windows: E0 and every compared arm run on this PC (Windows 11, driver 610.88, Torch 2.5.1+cu124) | João ("Ficar em Windows") | Comparisons need the same OS, driver and Torch build | [CLAUDE.md](../../CLAUDE.md) |
| 2 Dec | No re-clone outside the "OneDrive" folder | Claude, after João's information | OneDrive is not installed; the folder is local, no sync risk | Session only (memory) |
| 2 Dec | E0 recipe = `configs/hc_initnet.json` (675 epochs, batch 1, AdamW lr 1.1e-4, wd 0.0317, dropout 0.24, no early stopping) | Diogo (relayed by João) | Reproduce the published checkpoint's training as the reference | `2692a1f1`, [training-readiness.md](../training-readiness.md) |
| 2 Dec | Budget = "whatever this PC can run"; João chooses arms and seeds | João | — | [CLAUDE.md](../../CLAUDE.md) |
| 2 Dec | The training PC becomes the main machine and may change code and commit | João ("aceito mudares codigo") | The Mac session ended; avoid copying between sessions | [CLAUDE.md](../../CLAUDE.md) |
| 2 Dec | CUDA fixes (scalers to the device; evaluation tensors to CPU) with CPU behaviour unchanged | Claude proposed, João approved | Make the GPU path run without changing CPU results | `2692a1f1`, `49f20fa9` |
| 2 Dec | **Train on CPU, not GPU**: one thread per run, seeds in parallel | Claude proposed, João approved ("Sim, lança o E0") | At batch 1 the GPU is ~2.2× slower (kernel-launch overhead; 10 epochs 45.4 s CPU against 99.9 s GPU) | `49f20fa9`; [evaluation-protocol.md](../evaluation-protocol.md) §Devices |
| 2 Dec | Never mix devices within one comparison | Claude proposed, João approved | Same seed gives different values on CPU and GPU (1.3945 against 1.3518 after 1 epoch) | [evaluation-protocol.md](../evaluation-protocol.md) §Devices; scorer refuses mixed devices (`330c88b6`) |
| 2 Dec | **Retrain E0** (Diogo's MLP) on seeds 42–46 rather than reuse his published number | Claude proposed, João approved | Same code and machine as every arm; seed variance; validation (not test) curves; pipeline check against logQ 0.8133 | `6cf6d5b2` (results 0.8176 ± 0.0048), `3ef0fb96` |
| 2 Dec | Seeds 42–46 for every arm | Claude proposed, João approved | Mean and spread; 5 seeds fit the budget | `6cf6d5b2`; [evaluation-protocol.md](../evaluation-protocol.md) |
| 2 Dec | Report the last epoch, no early stopping, as Diogo did | Claude, following Diogo's recipe | Choosing the best epoch on validation would be optimistic | [evaluation-protocol.md](../evaluation-protocol.md) §Endpoint |
| 2 Dec | Skip E0-b (large-batch MLP control); go straight to T-JEPA | João ("passamos ja ao t jepa") | — | Session only |
| 2 Dec | Use the agent-skills ML skills, but critically, and record fixes | João (reversing his earlier "don't be influenced") | The skills are untested | Session only (memory) |
| 2 Dec | E1 with the proposal's defaults: 14 tokens, training split only, frozen encoder, arms E1 and E1-rand, validation logQ | João ("Vamos focar-nos em correr o e1 no main"); defaults by Claude | Diogo's review of the design still pending | `7c738d7d`, [e1-tjepa-design.md](../e1-tjepa-design.md) |
| 2 Dec | Follow the official T-JEPA launch-script hyperparameters where the paper is silent (context share 0.136–0.368, etc.); follow the paper, not the code, where they differ | Claude | Test T-JEPA as published | [e1-tjepa-design.md](../e1-tjepa-design.md), [e1-anticollapse-research.md](../e1-anticollapse-research.md) (`9f85163f`) |
| 2 Dec | Queue a pretraining-only anti-collapse screen (7 variants × seeds 42–44) | João | Test whether collapse, [REG] or context share limits z | `c140d939` |
| 2 Dec | **First pre-registered rule**: screen scored by a 5-fold ridge probe inside the training split; a variant goes downstream only if its mean beats `untrained` by more than twice the seed spread | Claude, recorded before any result | Avoid tuning on validation | `c140d939`, [e1-tjepa-design.md](../e1-tjepa-design.md) |
| 2 Dec | Run E1-noreg on seeds 42–46 | João ("corre o no-reg nas seeds 42-46") | It qualified under the pre-registered rule | `db66a90a`, results `a319bba1` |

### 3 December 2026: protocol, foundation models, J1, first meeting

| Date | Decision | Who decided | Why | Where recorded |
| --- | --- | --- | --- | --- |
| 3 Dec 00:49 | z-only 2 × 2 design (E1-z, E1-z-rand) | João suggested, Claude detailed; not confirmed then; decided at the meeting | Isolate what z carries without the raw traits | Became meeting decision 2 below |
| 3 Dec | Commit the research notes on pretraining data and joint vs frozen training | João | Keep side-session results | `d1110832` |
| 3 Dec 11:20 | Run the same-binomial overlap check (9 training entries share a binomial with 2 validation and 3 test entries) | João | Possible leakage affecting E0 and every comparison | [evaluation-protocol.md](../evaluation-protocol.md) §Same-binomial overlap |
| 3 Dec 11:21 | **Overlap handling**: keep the upstream split; report every comparison with and without the overlap species; test reported with and without its 3; group future splits by binomial; exclude same-binomial species from any extra pretraining data | Claude proposed; test policy confirmed by João on 4 Dec | Effect on validation ≤ 0.001; changing the split would change E0 | `330c88b6` (`configs/same-binomial-overlap.json`), `6306e28f` |
| 3 Dec 11:52 | Plan scope = protocol + foundation-model baselines + J1; build now, run after the meeting | João (planning questions) | Cheapest tests of outside knowledge and of a supervised transformer | Plan file (outside repo); `330c88b6` … `c075b8bc` |
| 3 Dec 11:52 | **Downloads approved**: `deb-tfm` env with tabpfn, tabicl, autogluon.tabular and their Hugging Face checkpoints | João | Needed for the foundation-model arms | `a1308417`, `requirements-tfm-lock.txt` |
| 3 Dec 12:04 | **Verdict rule**: seed-averaged prediction (mean of 5 seeds in log space); 95 % paired species-bootstrap interval (10,000 draws, generator seed 0); better = interval below 0; tie = contains 0; worse = above 0 (reported, not acted on) | Claude proposed, João accepted the plan | Fixed before any new result, because every candidate sits near the noise floor (±0.025) | `330c88b6`, `6306e28f`, [evaluation-protocol.md](../evaluation-protocol.md) |
| 3 Dec 12:04 | **J1 gate**: J1 runs only if J1-rand's seed-averaged gap to E0 is ≤ +0.025 | Claude proposed, João accepted the plan; kept by João 4 Dec | A larger gap would mean joint training itself hurts, so pretraining could not be judged on top | `6306e28f` |
| 3 Dec 12:04 | J1 uses the no-reg encoder; J1-rand is rebuilt from the same recipe's initial weights | Claude proposed (flagged "João decides"), accepted with the plan | E1-rand used the [REG] config, a mismatch with no-reg J1 | `ad155ad2`, [joint-vs-frozen-training.md](../joint-vs-frozen-training.md) |
| 3 Dec 12:04 | Foundation models with package defaults on GPU, TabPFN pinned to v2; they form their own recipe family | Claude proposed, João accepted the plan | Nothing tuned on validation; Mitra too slow on CPU | `a1308417`, [evaluation-protocol.md](../evaluation-protocol.md) |
| 3 Dec 12:04 | **Test never scored** until the end: once, with `--final-test`, for the arms João names, into a fresh folder under `results/final-test/` | Claude proposed, João accepted; standing rule since setup | Test integrity; validation has been looked at many times | `6306e28f`; lock in the library `9483eddd` |
| 3 Dec 12:04 | Foundation-model data handed over as `.npz` (no `project_code` import in `deb-tfm`); scoring back in `deb-jepa` | Claude (plan) | Avoid dependency conflicts; keep `deb-jepa` unchanged | `a1308417` |
| 3 Dec 12:25 | Optional `optimizer_factory` / `on_epoch_start` hooks in the trainer, E0 bit-identical | Claude (plan) | J1 needs two learning rates; proven bit-identical (26/26 tensors) | `f12c15a2` |
| 3 Dec 13:00 | **Env split**: upgrade `deb-tfm` only to Torch 2.6.0+cu124 so Mitra loads; `deb-jepa` stays on 2.5.1 | João (Claude recommended) | transformers 5.25.1 needs Torch ≥ 2.6 | `3d962fc1` |
| 3 Dec (afternoon) | **Meeting decisions 1–5** (see §2) | Meeting | — | `14090f5d` (E1-z), [evaluation-protocol.md](../evaluation-protocol.md); side-session note (outside repo) |
| 3 Dec 16:46 | "Remove the skip connection" read as (a): the MLP gets z only, no raw traits (arm E1-z) | João | Clarifies meeting decision 2 | `14090f5d` |
| 3 Dec 16:49 | Build E1-z, E1-z-rand and four review fixes (test lock in the library, final-test TFM path, J1 column-type check, export provenance) | Claude proposed, João approved | Meeting decision; review findings | `9483eddd`, `14090f5d`, `3f0e07d4` |
| 3 Dec 17:03 | Git-ignore the E1-z derived datasets (~70 MB) | Claude proposed, João approved | Rebuildable data | `26b3dbc8` |
| 3 Dec 17:06 | Write the masking-screen design, do not run it | Claude proposed, João approved | Tuning was a "think first" item | `802fc051` |
| 3 Dec 20:30 | Ask Diogo, for the new AmP export, to keep missing inputs as NaN, flag imputed values, give AmP ids and version, optionally parameters | Claude drafted; João to send | Mask-aware pretraining needs visible gaps; leakage exclusion | Session only |

### 4 December 2026: protocol confirmed, batch 1

| Date | Decision | Who decided | Why | Where recorded |
| --- | --- | --- | --- | --- |
| 4 Dec ~11:35 | **Diogo's role**: "we collaborate with him for direction and domain knowledge"; his approval is not required | João | — | `1117d05c`; memory `diogo-role-not-approver` |
| 4 Dec ~11:35 | **Protocol confirmed by João**, unchanged, before any batch-1 result | João | Pre-registration had to be closed before runs | `1117d05c`, [evaluation-protocol.md](../evaluation-protocol.md) header |
| 4 Dec ~11:35 | Run all three foundation models (TabPFN v2, TabICL v2, Mitra); keep the J1 gate; J1-rand first | Claude proposed, João approved | No basis to pick one in advance; control before treatment | Plan file; `1117d05c` |
| 4 Dec | CPU cap of 7 concurrent single-thread jobs; GPU jobs one at a time; no tracked-file edits while jobs run | Claude proposed, João approved | 8 physical cores; reproducible single-thread runs; clean provenance | [training-readiness.md](../training-readiness.md) (batch-1 run records, `f4e6b714`) |
| 4 Dec 15:39 | Run J1 after J1-rand passed the gate (+0.0186 ≤ +0.025) | Pre-registered rule | — | `2922a9de`, results `1b1cb7fc`, `7ba6e68a` |
| 4 Dec (email) | **D1 labels**: use the new export with AmP's own parameter values; results not comparable with his article's recalibrated ~2,300 species | Diogo ("vamos seguir com este novo dataset") | — | [open-questions.md](../open-questions.md) Q5, [d1-plan.md](../d1-plan.md) |
| 4 Dec 13:58 | Add Diogo's 4 December AmP export to the repo | João | Data for the next stage | `57598311` |
| 4 Dec 14:22 | Pre-register options A (E0 + TabICL ensemble) and B (stacking)? | Claude proposed; João did not answer that day | — | A and B were pre-registered later (6 and 9 Dec) |
| 4 Dec | Visualisation: script + dashboard; per-species views exploratory, validation only, test only as counts | Claude proposed, João approved | Make the evidence inspectable without new verdicts | `58bdcbe6`, [figures.md](../figures.md) |

### 5–6 December 2026: batch 2 and E0+TabICL

| Date | Decision | Who decided | Why | Where recorded |
| --- | --- | --- | --- | --- |
| 5 Dec 11:45 | Build J1-z and J1-z-rand (LP-FT with the head on z only), pre-registered before running | João proposed; Claude implemented and pre-registered | Cleanest test of pretraining as initialisation | `8da27863`, [evaluation-protocol.md](../evaluation-protocol.md) |
| 5 Dec 12:47 | Launch batch 2 now | João ("yes do this now") | — | Results `5da86f3e`, `d03592c2` |
| 5 Dec | Keep a living list of questions for Diogo and João's pending actions | João ("add to questions") | Possible data errors (Alosa `ab`, Ihlea `d_V`) | `4b70457d`, [open-questions.md](../open-questions.md) |
| 5 Dec | Defer accepting the TabPFN-3.5 licence to João | João | Licence acceptance is João's own action | [open-questions.md](../open-questions.md) (then) |
| 5 Dec | Direction: a few more ablations, then the bigger dataset | João | — | [next-steps.md](../next-steps.md) (`08a90cf5`) |
| 5 Dec | Write all chat-only analysis into the repo | João | Documentation completeness | `08a90cf5` ([batch1-analysis.md](../batch1-analysis.md), [next-steps.md](../next-steps.md)) |
| 5 Dec | TabICL fine-tuning (T1–T5): design note first; pooling and reconstruction changes wait for the bigger dataset | Claude proposed | "Think first" (3 Dec meeting); Mitra's precedent | [next-steps.md](../next-steps.md) |
| 6 Dec 19:29 | Start roadmap step 2: E0+TabICL average and error breakdown | João ("Yes, start step 2") | No training needed | `b0e707e3` |
| 6 Dec | E0+TabICL with equal ½ weights fixed in advance, scored against E0 and TabICL; caveats stated before scoring | Claude proposed, João approved | No tuning on validation | `b0e707e3`, results `4784dd4f` |

### 9 December 2026: D0 close-out

| Date | Decision | Who decided | Why | Where recorded |
| --- | --- | --- | --- | --- |
| 9 Dec 13:42 | **Naming**: the old `init_net` data is D0, the 4 December export is D1 | João | Keep stages apart | [d1-plan.md](../d1-plan.md); memory |
| 9 Dec 13:42 | Present the questions for Diogo at the 10 December meeting | João | — | [open-questions.md](../open-questions.md) |
| 9 Dec 14:32 | LightGBM (tuned by 5-fold CV inside training) and RealMLP (install `pytabkit` in `deb-tfm`), pre-registered with interpretation rules | Claude proposed, João approved ("do it") | Separate "outside knowledge" from "weak E0 recipe" | `c1901f15`, results `9e8501c0` |
| 9 Dec 14:32 | Drop CatBoost | Claude proposed, João approved | One tree baseline is enough | [next-steps.md](../next-steps.md) step 3 |
| 9 Dec 14:32 | TabPFN-3.5 on D0 after the licence; TabPFN 4 on D0 **and** D1 when released | Claude proposed; João amended ("we need to work with that data too") | Keep every model in one table | `2b0e823a`; [next-steps.md](../next-steps.md) |
| 9 Dec 14:32 | Cross-fitted TabICL → MLP stacking, last on D0, pre-registered against TabICL | Claude proposed, João approved | Answers João's "why not sequential?" with evidence | `df2fab17`, [evaluation-protocol.md](../evaluation-protocol.md) |
| 9 Dec 14:32 | **Close D0 before D1; no more T-JEPA variants on D0**; D1 design in a separate session | Claude proposed, João confirmed | Every D0 result points at data, not the encoder | [next-steps.md](../next-steps.md) |
| 9 Dec 15:58 | Accept the TabPFN-3.5 licence (João's own sign-in through a Windows login helper) | João | Needed for the weights | Session only (token stored outside the repo) |
| 9 Dec 17:34 | Do not replace E0 with RealMLP; consider RealMLP as a fast screening model for D1 | Claude recommended | Not better (+0.023 tie); E0 is the reference of 11 arms; ~25× faster | Session only |
| 9 Dec | Extend the refit rule of the arm-config test to `BL-` (and later `ST-`) arms | Claude | Baselines also refit for the final test | `c1901f15`, `df2fab17` |

### 10 December 2026: stacking, meeting

| Date | Decision | Who decided | Why | Where recorded |
| --- | --- | --- | --- | --- |
| 10 Dec 00:45 | Build the stacking arm, review it, run it overnight | João | — | `df2fab17`, results `8c4f5a40` |
| 10 Dec 00:56 | Apply review fixes before launch (OOF hash and model checks, exact-labels leak test, final-test feature equality) | Claude | Guarantee the scored arm is the validated one | `df2fab17` |
| 10 Dec 01:01 | Final-test features must match validated ones within 1e-5, not bit-exactly | Claude | GPU non-determinism (up to 7.2e-7) | `df2fab17` |
| 10 Dec 11:51 | TabPFN-3.5 option and pre-registration; checkpoint download (876 MB) waits for João's explicit OK | João ("Yes"); download rule by Claude | Downloads need permission | `2b0e823a` |
| 10 Dec 12:08 | Fix four review findings through the remediation loop (3 review cycles) | João | — | `cb99e659`, `83f6ce23` |
| 10 Dec 12:12 | Exploratory insights analysis (no verdicts) | João | Prepare the meeting | `ca4f812c`, [insights-2026-12-10.md](../insights-2026-12-10.md) |
| 10 Dec 13:39 | Dashboard notes use corrected versions of four over-claims; the insights doc is corrected later | Claude | Review found over-claims (LightGBM bias, distance link, abj share, overfitting) | `7709a008`, `9daf8e25`; doc correction still pending |
| 10 Dec 13:48 | Fix the stacking wiring in the architecture diagram; show all training curves | Claude proposed, João approved; curves by João | Diagram must show what was run | `cbd778f7`, `da25b683` |
| 10 Dec 14:00 | Keep the traits path in the `ST-tabicl` diagram; a no-traits version is a new arm | Claude (João had said it should not have a skip) | The diagram describes the run | `cbd778f7` |
| 10 Dec 14:48–14:50 | New arm `ST-tabicl-only` (TabICL's 10 predictions → MLP, no traits), pre-registered before any run | João ("let's do it, plan it"); plan approved | Was the traits path what made `ST-tabicl` worse? | `58c460a5`, `c25a4b4b`, results `83baa32c`, `a81a8833` |
| 10 Dec (meeting) | **D1 on hold** until more D0 experiments; then a new conversation with Diogo and Gonçalo | Meeting (as João reported on 11 Dec) | Which D0 experiments was not recorded | `f54c776d`, [d1-plan.md](../d1-plan.md), [open-questions.md](../open-questions.md) |
| 10 Dec 17:35 | `ST-tabicl-only` is not a final model, but the base for testing new inputs | Claude proposed, partly agreeing with João | Same score as TabICL at higher cost | Session only |

### 11 December 2026: D1 design, TabPFN-3.5, TabDPT

| Date | Decision | Who decided | Why | Where recorded |
| --- | --- | --- | --- | --- |
| 11 Dec | **D1 = the 4 December export on its own; AmP labels for all species**; D0 targets never mixed with D1 labels; E0 rerun on D1 | João, following Diogo's 4 Dec email | D0's ~2,300 species were recalibrated; AmP values score logQ 0.374 / 0.383 against D0 targets | `076eb34a`, `8413e6c8`, [d1-plan.md](../d1-plan.md) |
| 11 Dec | **D1 split**: old species keep the D0 split; new species 70/15/15, grouped by binomial and synonym, forced to the old split when sharing a binomial, stratified by class × DEB model, strata < 7 pooled per model type; fixed once before any D1 run | João (accepted proposals) | No leakage, balanced strata | `8413e6c8`, [d1-plan.md](../d1-plan.md) §Split |
| 11 Dec | **D1 duplicates and rows**: drop 15 exact duplicates (renamed old species) and 2 empty old-validation rows; keep DEB models std/abj/stx only; keep species missing ≥ 3 inputs and report by missing count | João (accepted proposals); Diogo asked (Q10–Q13) | At least 4 validation and 1 test species would otherwise leak under new names | `8413e6c8`, [d1-plan.md](../d1-plan.md) |
| 11 Dec | D1 inputs: mask-aware T-JEPA; NaN for LightGBM and foundation models; E0 gets imputed inputs plus missingness indicators; s_M masked for 382 abj species until Diogo answers | João (accepted proposals) | One pipeline for every species | `8413e6c8` |
| 11 Dec | D1 endpoints pre-registered: primary all D1 validation (~1,100 species); secondary old validation, new validation, far quartile of old validation | João (D1 session) | Fixed before any D1 run | `076eb34a`, [d1-plan.md](../d1-plan.md) §Endpoints |
| 11 Dec 11:26 | LP-FT is the approach for any future unfreezing | João ("seems reasonable") | Protects pretrained weights from a fresh head's gradients | Session only |
| 11 Dec 12:02 | Do not stack TabPFN-3.5 yet; order: TabPFN-3.5 alone → free average → 20-input stack only if the average wins | Claude proposed, accepted | A predictions-only stack only reproduces its model | Session only; see [06-future-work.md](06-future-work.md) §1 |
| 11 Dec 12:09 | Add TabDPT (pretrained on real OpenML tables) | João | Test real-table pretraining | `b047fa6f` |
| 11 Dec 12:14 | **Download approved**: `tabdpt` install and its 252 MB weights | João ("can't you do it?", read as approval) | — | `b047fa6f` |
| 11 Dec 12:19 | Do not install `tabdpt` into `deb-tfm` | Claude (stop rule stated before the dry run) | It would downgrade huggingface-hub 2.5.0 → 1.33.0 and break transformers 5.25.1 (Mitra) | Session only |
| 11 Dec 14:58 | **Env split**: `deb-dpt`, a clone of `deb-tfm`, holds `tabdpt` only | Claude proposed; João's "let's test this one" taken as go-ahead | Keep `deb-tfm` reproducible | `b047fa6f`, [evaluation-protocol.md](../evaluation-protocol.md) |
| 11 Dec 14:58 | TabDPT only as `ST-tabdpt-only` (predictions only, no traits); no standalone TabDPT arm | João | — | `d9616aae` |
| 11 Dec 15:03 | **Windows setting**: TabDPT with `compile=False` | Claude, under João's instruction | No triton on Windows (speed only) | `d9616aae` |
| 11 Dec 15:29 | **Amendment**: TabDPT with `use_flash=False` (float32, standard attention), recorded before any validation prediction | Claude proposed; João's "plan this and do it" | Windows PyTorch has no FlashAttention kernel ("No available kernel") | `93131b4e` |
| 11 Dec 15:29 | **Download approved**: TabPFN-3.5 checkpoint (876 MB) and run `TFM-tabpfn35` | João ("yes go ahead") | Pre-registered arm waiting on weights | Results `3d2bd8e5`, `25cdebd7` |
| 11 Dec 15:46 | Add `--model tabdpt` to the documented stack command and rerun the 5 MLP runs | João ("Yes, rerun them") | The command omitted the flag; the safety check refused TabDPT features | `39b5e150` |
| 11 Dec 16:22 | Session thesis notes go in `deb-jepa/docs` | João | Versioned with the code | This folder |

Two further Windows settings recorded for completeness: Developer Mode was
enabled by João on 2 December so agent-skills could install symbolic links, and
the preview server's `launch.json` must sit in `Tese/.claude`, outside the repo.

---

## 2. Meetings

### 3 December 2026 (João and Diogo, afternoon)

**Prepared.** A 14-slide deck with speaker notes,
`Tese/meetings/2026-12-03-e1-results.pptx`, and a summary doc. Agenda as
prepared: E0 reproduced (0.8176 ± 0.0048 against the checkpoint's 0.8133); E1,
E1-noreg and E1-rand tie with E0 once seeds are averaged; why (z is computed from
the same 34 traits; validation resolves only ±0.025); thesis framing A (T-JEPA as
the object, E1 a diagnosed negative) or B (T-JEPA as a means; outside models and
data allowed); the evaluation protocol and J1 gate; the 9 same-binomial
entries; review of the E1 design (target encoder, mean pooling).

**Decisions** (relayed by the deck session at 16:45):
1. Analyse each of the 9 DEB parameters separately.
2. E1-z: drop the 34 raw inputs, MLP on z only (reading confirmed by João).
3. T-JEPA hyperparameter tuning: think, do not run.
4. Scaling laws and synthetic data: think, do not run.
5. Test foundation models with real pretrained knowledge (TabPFN v2, TabICL v2,
   Mitra); choose the best and ask whether it replaces our transformer.

**Left open at the meeting:** the evaluation protocol (confirmed by João himself
on 4 December), J1, the order of experiments, the 9 same-binomial entries.
Framing A against B was never settled explicitly.

**Follow-ups.** E1-z/E1-z-rand built (`14090f5d`) and run in batch 1;
foundation models run 4 December (TabICL and TabPFN v2 better than E0);
per-parameter scores in every comparison and figure 05; masking-screen design
written, not run (`802fc051`); scaling discussed in notes only; Diogo's
WhatsApp messages that evening announced the new AmP export, which arrived
4 December (`57598311`).

### 10 December 2026 (João and Diogo; time not recorded)

**Prepared.** A 14-slide deck, `Tese/meetings/2026-12-10-d0-results-d1-plan.pptx`
(D0 results for 16 models, baselines, stacking plan, D1 plan, questions), and a
dashboard meeting block with 9 open questions (`7709a008`, `9daf8e25`).
Agenda: D0 results (foundation models beat E0; every T-JEPA arm ties; LightGBM
and RealMLP tie E0 and lose to TabICL); data questions 1–9 of
[open-questions.md](../open-questions.md); the D1 plan (labels, split, endpoints).

**Decision** (as João reported on 11 December): D1 is on hold. More D0
experiments come first; after them João talks to Diogo and Gonçalo again, with
new questions. Which D0 experiments was not recorded.

**Follow-ups.** `ST-tabicl-only` (10 Dec), `TFM-tabpfn35` and `ST-tabdpt-only`
(11 Dec); D1 plan written and put on hold (`076eb34a`, `8413e6c8`, `f54c776d`);
a plain-Portuguese email to Diogo (Cc Gonçalo) saved as an **unsent** draft, to be
updated with the D0 results; the list of D0 experiments before D1 is still to be
written (step 5 of [06-future-work.md](06-future-work.md) §11).

---

## 3. Open questions for Diogo

The living list is [open-questions.md](../open-questions.md). On 11 December it
held: 1 possible data errors (`Alosa_pseudoharengus` `ab`, `Ihlea_punctata`
`d_V`); 2 abj E_Hb and E_Hj identifiability; 3 taxonomy and phylogeny encoding;
4 rare classes; 5 bigger dataset (answered 4 December); 6 fixed maturity levels
(*Brachionus plicatilis*); 7 FYI on `get_parameter_mask`; 8 equal weighting of
parameters in logQ (E_Hj carries 27 % of E0's score); 9 data that could carry v,
κ and s_M; and, on hold with D1, 10 renamed and duplicate entries, 11 empty rows,
12 imputation for new species, 13 rare DEB model types, 14 s_M for abj species.
A question for later (João): whether foundation models are the reference T-JEPA
must beat or a direction of their own.

---

## 4. Points to check before quoting

- The 10 December meeting outcome is known only from João's report; the list of
  D0 experiments to run first was not recorded.
- The 3 December meeting decisions were relayed by a side session; its note
  (`side-session-notes/meeting-2026-12-03-decisions.md`) is not in the repo.
- D1's definition changed: on 9 December it was "D0 training species plus new
  species, evaluated on D0's validation species"; on 11 December, after Diogo's
  email was applied, it became "the 4 December export on its own, AmP labels for
  every species". The second is current.
- "Diogo approved E0" (2 December) predates the 4 December rule that his
  approval is not required; it is recorded as direction.
- The `--model tabdpt` docs fix is commit `39b5e150` (the transcript did not
  give the hash).
