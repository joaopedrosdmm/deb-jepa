# D1: the 4 December AmP export as the next dataset

Status: plan, written 11 December 2026, before any D1 data was built or any D1
run. Nothing here is implemented, except the runner of the fine-tuning draft
(28 December). João decides; Diogo gives direction and domain
knowledge. Each decision below carries its status. Questions for Diogo are in
[open-questions.md](open-questions.md) (questions 10–14). Earlier notes:
[pretraining-data-options.md](pretraining-data-options.md) (leakage rules,
mask-aware design) and [next-steps.md](next-steps.md) (roadmap step 5).

**Waiting on Diogo and Gonçalo.** At the meeting of 10 December 2026, as João
reported on 11 December, it was agreed to run some more experiments on D0 first,
and only then test the new dataset. Those experiments are done (through 16
December; none beats TabICL), and João sent the email with the D1 questions on
16 December 2026. This plan stays as written until their reply. Its counts and
proposals are rechecked before any D1 work starts.

**Update, 19 December 2026.** Diogo has replied to the D1 questions (his answers
are recorded in the Tese decision brief, section "Diogo's reply and the
16 December export"). Q13 is confirmed: species whose models are not std, abj
or stx are not used. Q12 is answered: the raw export carries more data than the
model later uses, precisely for imputation — a question of experimenting, and in
principle some species will be usable. Q14 is answered: he sent the s_M
predictions for the species by email, but the file has not been received; João
is asking for a resend, so option 2 stands until it arrives. Q11 is resolved:
the two empty rows are fixed in a new export. Q10 is still open. Gonçalo has
not replied. Diogo also gave two species verdicts, adopted by João on
19 December: drop *Alosa pseudoharengus* (its birth-age temperature is wrong,
121 °C) and ignore *Ihlea punctata* (d_V likely wrong; Gonçalo to review with
Bas). Two decisions remain open before the D1 build: whether D1 uses the
16 December export registered as `data/raw/raw_amp_dataset_20261216.csv`
(commit `1cb6391e`) instead of the 4 December one, and whether the two fixed
validation species re-enter the old validation split. Counts and proposals are
rechecked at build time either way.

**Update, 20 December 2026.** The s_M predictions arrived and are registered
(see Targets): Diogo's email of 16 December 09:38 attached the results of
`parallel_run_get_tj.m`, which replaced
`data/deb_model_predictions/metamorphosis_predictions.csv` (commit `b58913b7`).
The new run covers all 7,473 export species with 2,900 successes — the abj
count — so the 382-species gap is resolved and option 1 is available for the
build. Diogo says the remaining points follow soon; Q10 stays open.
**Decision, 20 December:** João chose the 16 December export for D1; the
4 December file was moved to the Mac's Trash and dropped from the working tree
(it remains in Git history at commit `57598311`), and the report bundle's
taxonomy path was repointed to the new file. The re-inclusion of the two fixed
validation species remains open; the recommendation is to re-include them (old
validation returns to 353 — see the species table).

**Decision, 25 December:** João confirmed the re-inclusion —
`Falcipennis_canadensis` and `Patagioenas_fasciata` re-enter the old validation
split, so old validation is 353 again and Secondary C keeps all of D0's
validation species. The D1 specification is now complete: 16 December export,
the 11 December split, both species re-included, s_M from Diogo's 16 December
run. Next: build `init_net` on the training PC, re-run the test suite there,
then arms 1–2 (`D1-E0-old`, `D1-E0`), then 3 (TFMs) and 4–5 (`D1-c`, `D1-d`).

Evidence labels: **[local]** counted on this PC from `data/` with read-only
scripts kept outside the repo. Training and validation species only; test
species were used by name, never their targets or predictions. **[Diogo]** from
his email of 4 December 2026. **[estimate]** not computed.

## Why D1

On D0 (`data/processed/init_net`, 1,647 / 353 / 353 species) every T-JEPA arm
ties with E0 (validation logQ 0.801). Only models that bring outside knowledge
beat it (TabICL −0.045, TabPFN −0.037). E0's error doubles from the validation
quartile nearest the training species to the farthest one (0.47 → 1.02,
exploratory). The working conclusion is that the bottleneck is data, not the
encoder. D1 has about 3× as many species. It tests that conclusion and gives
T-JEPA's self-supervised pretraining the larger unlabelled set it lacked.

## What D1 is

**D1 is the 4 December export (`data/raw/raw_amp_dataset_20261204.csv`) on its
own**, 7,473 species, with labels, inputs and splits all built from it. It
already contains the D0 species. D1 is not "D0 plus new species", and D0's
targets are not reused (decided by João, 11 December 2026).

Update 19 December: Diogo's 16 December export
(`data/raw/raw_amp_dataset_20261216.csv`, commit `1cb6391e`) differs from that
file only in the two fixed rows noted above. **Resolved, 20 December:** João
chose the 16 December export; D1 is built from
`data/raw/raw_amp_dataset_20261216.csv`. The 4 December file was moved to the
Mac's Trash and dropped from the working tree (it remains in Git history at
`57598311`); the species list is identical, so every count above applies
unchanged.

### Labels

D1 uses AmP's own parameter values for every species, including the old D0
species (Diogo's direction, 4 December: "vamos seguir com este novo dataset").
D0's targets come from Diogo's article, where the models of the ~2,300 init_net
species were recalibrated, so they differ from AmP's values [Diogo]. The size of
that difference [local]: scored as if they were predictions of D0's targets,
AmP's values reach logQ **0.374** on training and **0.383** on validation
species (8 parameters, s_M left out). For comparison, E0's error is 0.801.

| Parameter | κ | v | E_Hp | p_Am | E_Hb | p_M | k_J | E_Hj |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean \|ln(AmP / D0)\|, validation | 0.03 | 0.17 | 0.35 | 0.36 | 0.36 | 0.45 | 0.66 | 0.68 |

Consequences:
- D0 and D1 results are not comparable: E0 is rerun on D1.
- D0 targets and D1 labels are never mixed in one training or evaluation set.
- D0's results stay in the thesis as their own stage.

### Which species

| Step | Species | Status |
| --- | --- | --- |
| Rows in the export | 7,473 | [local] |
| Keep DEB models std, abj, stx (the only types in D0). Drop stf 51, abp 19, ssj 15, hax 11, hex 10, hep 9, sbp 5, asj 4, one without a type | −125 of the new species | Agreed 11 Dec; Diogo asked (Q13) |
| Drop exact duplicates: new names whose inputs are identical to an old species' (list below) | −15 | Decided by João, 11 Dec |
| Drop 2 old validation species whose rows are empty in the export (`Falcipennis_canadensis`, `Patagioenas_fasciata`) | −2 | Superseded: Diogo's 16 December export fills both rows, and João re-included them on 25 December — old validation is 353 again (see the 25 December decision above). |
| Drop `Alosa_pseudoharengus` (Diogo: birth-age temperature error, 121 °C) and `Ihlea_punctata` (d_V likely wrong; Gonçalo to review with Bas), if present in the build | −2 | Diogo's verdicts, adopted by João, 19 Dec |

**Renamed and duplicate entries [local].** Some old species appear in the
export under a newer scientific name, sometimes as well as under the old one.
Exact-input matches against old species:

| Old split | New name → old name |
| --- | --- |
| train (11) | Ardea_ibis → Bubulcus_ibis; Cacatua_leadbeateri → Lophochroa_leadbeateri; Calidris_pugnax → Philomachus_pugnax; Coloeus_monedula → Corvus_monedula; Cyclopsitta_salvadorii → Psittaculirostris_salvadorii; Gallirallus_owstoni → Hypotaenidia_owstoni; Hydrobates_leucorhous → Oceanodroma_leucorhoa; Hydrobates_microsoma → Oceanodroma_microsoma; Hydrobates_tristrami → Oceanodroma_tristrami; Trichoglossus_histrio → Eos_histrio; Zonotrichia_lateralis → Zonotrichia_capensis |
| val (3) | Botaurus_minutus → Ixobrychus_minutus; Hydrobates_furcatus → Oceanodroma_furcata; Suthora_zappeyi → Sinosuthora_zappeyi |
| test (1) | Hydrobates_castro → Oceanodroma_castro |

The old names `Ixobrychus_minutus`, `Philomachus_pugnax` and `Corvus_monedula`
are missing from the export. Their species therefore exist only under the new
name, and that row takes the old species' place and split. In every other pair
the old name is kept and the new-name row is dropped.

Two more pairs share the epithet and family and look like synonyms, but carry
**different** data: Prosomyleus_rhomboidalis / Myloplus_rhomboidalis (old: val)
and Tachysurus_vachellii / Pseudobagrus_vachellii (old: train). Both rows are
kept, and the new one joins the old one's split (Diogo asked which entry is
current, Q10).

Without these rules, at least 4 validation species and 1 test species would
reach the new training species under another name. The checks above only catch
renames that keep the epithet or keep the inputs identical. The build step
repeats the exact-input check among the new species themselves. It also flags
pairs that share an epithet within a family, for a quick manual look.

Expected size after these steps: about 1,647 old training, 353 old validation
(the two repaired species re-included, 25 December), 353 old test and about
4,980 new species, roughly 7,330 in total [estimate; exact counts come from
the build].

## Split

**Agreed 11 December 2026** (proposed by another session, refined here):

1. **Old species keep their D0 split.** A renamed species keeps the split of its
   old name.
2. **New species are split 70 / 15 / 15** (about 3,490 / 745 / 745 [estimate]),
   with:
   - **groups**: all rows that share a binomial (strains, populations,
     subspecies) or are linked as synonyms go to the same split;
   - **forced assignment**: a new species that shares a binomial with an old
     species takes the old species' split. That covers 4 species:
     `Oryctolagus_cuniculus` and `Podarcis_muralis` go to test, the other two to
     training;
   - **stratification** by class × DEB model. 33 of the 51 class × model strata
     have fewer than 7 new species (88 species in all), so strata under 7 are
     pooled into one "rare classes" stratum per model type (decided by João, 11 Dec).
     21 classes (74 new species) have no old training species at all.
3. **The split is fixed once**, with a fixed seed. It is committed (species →
   split, plus the duplicate and synonym table) before any D1 run, and never
   changed after a D1 result exists.
4. **Test** (old and new) is scored once, at the end, for the arms João names,
   as in the D0 test policy.

## Inputs

D0's inputs were imputed and complete. In the export, most rows miss some inputs
[local]:

| Missing numeric inputs | 0 | 1 | 2 | 3 | ≥ 4 |
| --- | --- | --- | --- | --- | --- |
| Old training species | 483 | 958 | 195 | 9 | 0 |
| New std/abj/stx species | 147 | 1,656 | 2,554 | 438 | 203 |

The most often missing inputs among new species are `Wwp` (3,305), `ab` (3,149),
`Ri` (1,126) and `Wwb` (937). `T_typical` and `d_V` are never missing.

- **The same pipeline for every species.** D1's inputs (old species included)
  are built from the export with the existing extraction, imputation
  (`project_code/data/imputation.py`, which uses other zero-variate data, never
  DEB parameters) and ecocode rules. Old species can therefore get slightly
  different inputs than in D0.
- **What each model gets** (agreed):
  - T-JEPA is mask-aware: an input still missing after imputation is a hidden
    token. It is never in the context, never a target, and left out of z.
  - LightGBM, TabICL and TabPFN get NaN natively. **Checked 28 December, for
    TabICL only:** tabicl 2.2.0 accepts NaN but fills it with the column mean
    (`TransformToNumerical`), so TabICL cannot see that a value was missing
    unless it gets missingness indicators, as E0's MLP does. Open for João.
  - E0's MLP gets imputed values, plus a missingness indicator per input if
    imputation leaves gaps (decided by João, 11 Dec).
- **Species missing 3 or more inputs** (641 new species): they are kept, and
  every endpoint is also reported by number of missing inputs (decided by João, 11 Dec;
  Diogo asked about imputation quality, Q12).

## Targets

The 9 D0 outputs are rebuilt from AmP's values with the D0 conversions
(`1-kap`, `s_p_M`, `s_Hb_p`, `s_Hb_j`, `s_Hj_p`, `1/s_M`, …) and masked by the
export's `estim_*` flags. The other D0 data questions (6: fixed maturity levels,
8: weighting in logQ) carry over to D1.

**s_M for abj species.** In D0, s_M = L_j / L_b came from DEB model predictions
(`data/deb_model_predictions/metamorphosis_predictions.csv`, produced by
`project_code/data/parallel_run_get_tj.m` in MATLAB). Of the 2,900 abj species in
the export, **2,518 have a successful prediction there and 382 do not** [local].
Those predictions were also made with the older collection's parameters. Options:
1. rerun the MATLAB script on the export (needs MATLAB and AmP's code);
2. mask s_M for the 382 species.

Diogo asked (Q14). Until then, option 2. **Update 19 December:** Diogo replied
that he sent the s_M predictions for the species by email (the morning of his
reply); the file has not been received and João is asking for a resend. Until
it arrives and is registered, option 2 stands for the build. **Update
20 December:** the file arrived and replaced
`data/deb_model_predictions/metamorphosis_predictions.csv` (commit `b58913b7`,
provenance recorded there). The new run covers all 7,473 export species with
2,900 successes, matching the abj count, so the 382-species gap is resolved and
option 1 is available: the build can use Diogo's predictions instead of masking
s_M. Spot checks found some shared species with changed values against the old
run, consistent with the old predictions having used the older collection's
parameters; the build recheck verifies the coverage and quantifies the changes.
s_M affects targets only, not the split or the species list.

## Endpoints (pre-registered here, before any D1 run)

The D0 protocol ([evaluation-protocol.md](evaluation-protocol.md)) applies
unchanged: seeds 42–46, seed-averaged predictions in log space, paired species
bootstrap (10,000 draws, generator seed 0), and the better / tie / worse rule.
Only the species and the reference change.

| Endpoint | Species | Role |
| --- | --- | --- |
| **Primary** | All D1 validation species (≈ 353 old + 745 new ≈ 1,100) | Every decision |
| Secondary A | Old validation species (= 353, both repaired species re-included 25 December) | Link to the D0 stage. Not comparable with D0's numbers, because the labels differ |
| Secondary B | New validation species (≈ 745) | Taxa D0 under-represents (more fish and mammals, 21 classes D0 never trained on) |
| Secondary C, far species | The quarter of old validation species farthest from the old training species | Does more data help where D0 had no neighbours? |

Secondary C is fixed now. Distance is the mean Euclidean distance to the 5
nearest D0 training species over the 8 numeric inputs (`ab, am, d_V, Wwb, Wwp,
Wwi, Ri, T_typical`). Inputs are log-transformed (except `T_typical`) and
standardised with D0 training means and SDs, computed on D0's complete
`init_net` inputs. The quartile cut is taken over D0's 353 validation species;
with the two repaired species re-included (25 December decision) all 353 are in
D1, so the "dropped from D1" clause drops none. The list is computed
once, with no reference to any model's errors, and is never recomputed after D1
species are added.

Resolution [estimate]: about ±0.017 on the primary endpoint (≈ 1,100 species,
against ±0.025 with 353). Secondary C has only about 88 species, so ±0.05–0.08:
it is reported with its interval, not used to decide alone.

## Experiments, in order

| # | Arm | What it tests | Reference |
| --- | --- | --- | --- |
| 1 | **D1-E0-old**: E0 recipe on the old training species only, with D1 labels and inputs | D0's setting with D1's labels | — |
| 2 | **D1-E0**: E0 recipe on all D1 training species. **The new reference** | With (1), the data-size effect: same labels, same validation species, only the training set grows | D1-E0-old |
| 3 | **D1-TFM**: TabICL, TabPFN v2 and LightGBM (NaN native), with all D1 training species in context; TabPFN-3.5 once its licence is accepted; TabPFN 4 once its open weights are out (expected January per João, unverified) | Does outside knowledge still help at 3× the data? | D1-E0 |
| 4 | **D1-c**: T-JEPA pretrained, mask-aware, on the inputs of all D1 training species, with the head trained on the **old** training species' labels only; random-encoder control (same recipe, untrained encoder) | Classic self-supervised setting: many unlabelled rows, few labels | D1-E0-old and the random control |
| 5 | **D1-d**: the same pretraining, head on **all** D1 training labels; random-encoder control | **The key thesis comparison**: does T-JEPA add anything once labels are plentiful? | D1-E0 and the random control |

Pretraining uses training species only, never validation or test inputs. Arms
4–5 use the frozen and LP-FT recipes already defined for E1/J1. Which of the two
is decided before those runs, from the D0 results. Arms 1–2 come first because
every later reading needs them.

## Draft, not approved: TabICL read at its median, and fine-tuned

Status: draft written 28 December 2026, before any run of either arm. **João has
not approved it.** It becomes a pre-registration only when he does; until then
neither arm predicts a validation species. The runner is built
(`project_code/tfm/run_tfm.py`, models `tabicl-median` and `tabicl-ft`) and
tested against a stand-in, not yet against the real `tabicl` package.

**Question.** Does adapting TabICL's weights to D1's training species improve on
using it frozen? The frozen model already reads the same labelled species as
context, so fine-tuning adds no new information. Expected: a tie or a small gain.

| Arm | What changes | Reference | What the reading isolates |
| --- | --- | --- | --- |
| `D1-TFM-tabicl-median` | Frozen TabICL of arm 3, predicting the median instead of the mean | TabICL of arm 3 | The point estimate alone |
| `D1-TFM-tabicl-ft` | Weights fine-tuned per output, predicting the median | `D1-TFM-tabicl-median` (**main reading**) | Fine-tuning alone |

Both run after arm 3, with seeds 42–46 and this plan's endpoints and rule. Each
is also reported against D1-E0.

**Why the median.** logQ averages absolute log errors, which the median
minimises; TabICL returns the mean by default. The argument is exact only for a
parameter read from one output. For parameters built from several outputs it is
an approximation.

**Fine-tuning recipe** (`FINETUNE` in the runner; everything else is the tabicl
2.2.0 default):

- All weights are trained, one model per output, with the package's loop: each
  step takes 80 % of the rows as context and 20 % as queries, with pinball loss.
- 100 epochs at a peak learning rate of 1e-5, no early stopping. Below 10,000
  rows an epoch is one optimizer step, so this is 100 steps, the first 10 of them
  warm-up; the package's patience of 8 epochs could end the run inside it. The
  schedule follows [arXiv 2612.31665](https://arxiv.org/abs/2612.31665).
- The epoch is chosen by the median's mean absolute error on 10 % of the training
  rows, drawn with the run's seed. Epoch 0, the pretrained weights, is a
  candidate. No validation or test species is used.
- Predictions use the chosen weights with every training row in context and the
  same 8-member ensemble as the frozen arm.

**Readings, stated in advance** (for the main reading):

| Verdict | Reading |
| --- | --- |
| Better | Adapting the prior to DEB data helps; the fine-tuned model becomes D1's arm to beat |
| Tie | No evidence that this recipe helps; frozen TabICL stays the reference |
| Worse | The recipe or its small inner split hurts; it does not show that fine-tuning cannot work |

If most outputs choose epoch 0, the arm is close to the frozen one by
construction, and a tie says only that this recipe found nothing to adapt.

**Limits.**

- The inner split is small for the sparse outputs: on D0, 54 of 544 rows for
  outputs 5, 6 and 9. D1's counts come from the build.
- The best of 101 inner scores is optimistic. It is recorded as a diagnostic and
  never reported as a result.
- Mixed precision can skip a step when a gradient overflows. The package does not
  record this, so 100 is the maximum number of updates.
- These are two more comparisons on validation, and its 353 old species were
  already used for every D0 decision.

**Choices for João before approval.**

| Choice | Proposed | Alternative |
| --- | --- | --- |
| Dataset | D1 only: about 3× the labels and a finer resolution (±0.017 [estimate]) | D0 as well, where a small gain would fall below the ±0.025 resolution |
| Schedule | 100 epochs, no early stopping | Package default: at most 30 steps, stopping after 8 without improvement |
| Epoch chosen by | Absolute error of the median | Squared error of the mean (package default) |
| Mitra control | Leave out | Run Mitra frozen (`fine_tune=False`), the only way to tell whether its fine-tuning helped on D0; not in the runner |

GPU memory and time are unknown until the smoke test in
[training-readiness.md](training-readiness.md#tabicl-median-and-fine-tuning--28-december-2026-built-not-run),
which uses training species only.

## Not done here

- `docs/evaluation-protocol.md` and `docs/next-steps.md` were not edited. When
  D1 runs start, the protocol should point to this file's endpoints, and roadmap
  step 5 should point to this plan (João, or the session that owns those files).
- No data built, no run, nothing installed.
