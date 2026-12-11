# 08 — Data: DEB parameters, traits, D0, the AmP export and D1

**Purpose.** What is predicted, from what, on which species, and how the next
dataset (D1) is defined; enough to draft the data chapter without transcripts.

**Thesis chapters.** Ch. 4 (Data and evaluation protocol); ch. 2 (DEB theory).

**Sources.** Session of 2–11 December 2026 (six transcript extractions and the
git log); repository files [`../d1-plan.md`](../d1-plan.md),
[`../pretraining-data-options.md`](../pretraining-data-options.md),
[`../evaluation-protocol.md`](../evaluation-protocol.md),
[`../training-readiness.md`](../training-readiness.md),
[`../open-questions.md`](../open-questions.md),
`data/processed/init_net/types_of_col.json` and
[`project_code/inference/parameters.py`](../../project_code/inference/parameters.py).

**Evidence labels.** **[repo]** committed file; **[session]** stated or measured
in the session; **[background]** standard DEB knowledge not checked in the
session (verify against Kooijman 2010 / AmP docs); **[estimate]** not computed.
All numbers are validation or data counts; test has never been scored.

---

## 1. The prediction task (ch. 2 and 4)

### Why

Dynamic Energy Budget (DEB) theory describes how an individual acquires energy
from food and spends it on maintenance, growth, maturation and reproduction.
Add-my-Pet (AmP) fits a DEB model to each species' data (ages, sizes, weights,
reproduction, growth curves). That fit is slow and expert-driven. The thesis
predicts the fitted DEB parameters directly from a few easy-to-collect traits,
which can serve as a starting point (initialization) for the fit. The upstream
work is Diogo's `DEB_ML_Init` (MLP baseline E0, checkpoint logQ 0.81327) [repo].

### What is predicted: 9 DEB parameters through 10 network outputs

The network does not predict the 9 parameters directly. It predicts 10
transformed outputs, chosen so that bounded or derived quantities are easy to
constrain; `convert_output_to_parameter_predictions` turns them back into the 9
parameters that logQ scores [repo].

| Parameter (scored) | Meaning [background] | Usual unit [background] |
| --- | --- | --- |
| `p_Am` | Maximum surface-area-specific assimilation rate | J d⁻¹ cm⁻² |
| `kap` (κ) | Fraction of mobilised reserve allocated to soma (κ-rule) | – |
| `v` | Energy conductance (reserve mobilisation speed) | cm d⁻¹ |
| `p_M` | Volume-specific somatic maintenance rate | J d⁻¹ cm⁻³ |
| `E_Hb`, `E_Hj`, `E_Hp` | Maturity thresholds at birth, metamorphosis, puberty | J |
| `k_J` | Maturity maintenance rate coefficient | d⁻¹ |
| `s_M` | Acceleration factor (L_j / L_b); 1 for non-accelerating models | – |

| Output (trained) | Transform qualifiers [repo] | Back to parameters [repo] |
| --- | --- | --- |
| `p_M`, `v`, `E_Hp`, `k_J` | log, scale, quantile | directly |
| `1-kap` | log, scale, bounded01 | κ = 1 − output |
| `s_p_M` | log, scale, bounded01 | `p_Am` = ∛(k_J E_Hp p_M² / (s_p_M s_M³ κ² (1−κ))) |
| `s_Hb_p` | log, scale, bounded01 | `E_Hb` = s_Hb_p · E_Hp (non-abj species) |
| `s_Hb_j`, `s_Hj_p` | log, scale, bounded01 | `E_Hj` = s_Hj_p · E_Hp; `E_Hb` = s_Hb_j · E_Hj (abj species) |
| `1/s_M` | log, scale, bounded01 | `s_M` = 1 / output |

**How.** Outputs are log-transformed and standardised with training statistics
(`LogScaleTensorTransformer`; the code calls these scalers "transformers", but
they have no weights and no attention [session]). The six `bounded01` outputs
are ratios ≤ 1; DEBNetHC enforces the bound with a final log-sigmoid clamp, and
models without that layer (foundation models) are clipped at the same bound by
the scorer (1 clip in 15 foundation-model runs) [session].

**Masks.** Not every parameter is estimated for every species. Fifteen
`estim_*` flags (plus `metamorphosis`, which is both input and mask: 16 mask
columns) say which outputs are real. Unobserved outputs are replaced by the true
value before scoring, so only estimated entries affect logQ [repo].
`E_Hj` and `s_M` are model-dependent: they exist only for abj species
(`MODEL_DEPENDENT_PARAMETER_COLS`) [repo]. In D0, `E_Hj` and `s_M` are present
for about 33 % of species and `k_J` for about 50 % [session]; `E_Hj` has 544
training and 117 validation species [session].

**Metric.** logQ = mean over the 9 parameters of the mean |ln(predicted /
true)| over species where that parameter is estimated. 0.80 means a typical
error factor of e^0.80 ≈ 2.2 [session]. Each parameter weighs 1/9 regardless of
how many species carry it, so `E_Hj` (117 validation species, every arm ≈ 1.9)
is 27 % of E0's logQ (open question 8 for Diogo) [session]. Full protocol:
[`../evaluation-protocol.md`](../evaluation-protocol.md).

**DEB model types.** D0 contains only three AmP model types: `std` (standard
DEB model), `abj` (type-M acceleration between birth and metamorphosis) and
`stx` (standard with foetal development, used for mammals) [background, check
AmP docs]. In D0 validation: std 223, abj 117, stx 10, unknown 3 [session].
abj species are hardest (E0 mean 0.88 vs 0.66 for std) and carry 54.5 % of
E0's logQ, because `E_Hj` and `s_M` exist only for them [session].

### What it is predicted from: 34 input traits

| Group | Columns | Count | Transform [repo] | Meaning [background] |
| --- | --- | --- | --- | --- |
| Ages | `ab`, `am` | 2 | log, scale | age at birth; life span (d) |
| Weights | `Wwb`, `Wwp`, `Wwi` | 3 | log, scale | wet weight at birth, puberty, ultimate (g) |
| Reproduction | `Ri` | 1 | log, scale | maximum reproduction rate (#/d) |
| Temperature | `T_typical` | 1 | scale | typical body temperature (K) |
| Density | `d_V` | 1 | none | specific density of structure (g cm⁻³) |
| Class | `class_Aves`, `_Actinopterygii`, `_Reptilia`, `_Chondrichthyes`, `_Amphibia`, `_Mammalia`, `_Bivalvia`, `_Branchiopoda`, `_Malacostraca`, `class_other` | 10 | boolean one-hot | taxonomic class; 9 named, rest pooled |
| Climate | `climate_A`…`climate_E` | 5 | boolean multi-hot | Köppen climate groups (AmP ecocodes) |
| Habitat | `habitat_T`, `_F`, `_S`, `_M` | 4 | boolean multi-hot | AmP habitat ecocodes (exact code meanings to check) |
| Food | `food_P`, `_O`, `_H`, `_C`, `food_other` | 5 | boolean multi-hot | AmP food ecocodes (exact code meanings to check) |
| Flags | `migrate_T`, `metamorphosis` | 2 | boolean | temperature-driven migration; has metamorphosis |

Total 8 numeric + 26 binary = 34. For T-JEPA the 34 columns form 14 tokens:
the 10 single traits plus grouped `class`, `climate`, `habitat`, `food`
[session]. In D0 all inputs are imputed upstream and complete; an empty
`migrate` ecocode means "no temperature migration", not missing [repo].

---

## 2. D0: the `init_net` dataset

**Why.** D0 is Diogo's published dataset; unchanged, it keeps E0 comparable
with his checkpoint and every arm with E0. **How.** `data/processed/init_net/` (`train.csv`, `val.csv`, `test.csv`,
`init_net.csv`, `types_of_col.json`) from upstream commit `be449417` [repo]. The
split is upstream's random split by row; it was not grouped by species [repo].
Targets are Diogo's recalibrated values: in his article the DEB models of the
~2,300 `init_net` species were recalibrated, so they differ from AmP's own
values (§5.1) [session, Diogo's email of 4 Dec].

**What.**

| Item | Value |
| --- | --- |
| Species | 1,647 train / 353 val / 353 test = 2,353 [repo] |
| Columns | 34 inputs, 10 outputs, 16 mask columns [session] |
| Eligible outputs | train 11,527, val 2,463, test 2,456 [session] |
| CSV sizes | train 914,204 B, val 196,388 B, test 196,384 B, init_net 1,318,886 B [session] |
| Hashes | per-file sha256 in each run's `data-manifest.json`; identical on Mac and PC [session] |

The test split is locked: no run scores it, reports carry `test_scored: false`,
and the scorer refuses test without `--final-test`
([`../evaluation-protocol.md#test-policy`](../evaluation-protocol.md#test-policy)).

### Same-binomial overlap check (3 Dec)

**Why.** Because the split is by row, strains, populations and subspecies of one
species can sit in different splits (e.g. `Gallus_gallus` in train,
`Gallus_gallus_IR` in validation). If they are near-duplicates, validation
scores are optimistic for every arm, E0 included.

**How.** A read-only script compared every pair sharing genus and species
(binomial) across splits, using the median |ln ratio| of their DEB outputs, and
re-scored all 20 saved checkpoints without the affected validation species
[session].

**What.** 9 training entries form 12 pairs with 2 validation entries
(`Alburnoides_eichwaldii_ZarrinGol`, `Heteronotia_binoei`) and 3 test entries
(`Gallus_gallus_IR`, `Heteronotia_binoei_EA6`, `Trichiurus_lepturus`) [session].

| Pair type | Median \|ln ratio\| of outputs |
| --- | --- |
| `Heteronotia_binoei_*` vs val/test | 0.07–0.18 (near-duplicates) |
| `Gallus_gallus_WL` vs `Gallus_gallus_IR` | 0.32 (inputs 0.02) |
| `Alburnoides_eichwaldii_*` vs `_ZarrinGol` | 0.45–0.84 |
| `Gallus_gallus`, `Trichiurus_lepturus_japonicus` vs test | 1.34, 1.06 (different) |
| Reference: same genus / random pairs | 0.43 / 1.47 |

Dropping the 2 validation species moves every arm by **≤ 0.001** (E1 − E0
+0.0085 → +0.0080); E0 is not unusually good on them (42nd and 81st percentile)
[session]. Decision: keep the splits, report every comparison with and without
the overlap species (`configs/same-binomial-overlap.json`), and report test with
and without the 3 test species [repo]. Side finding: different species of one
genus are almost as similar (0.43) as strain pairs, so D0 validation mostly
measures filling in species from genera already seen in training [session].

### Where D0 is hard (exploratory)

- **Distance to training species.** Mean Euclidean distance to the 5 nearest
  training species over the 8 numeric inputs (log, standardised): E0's error is
  0.47 in the nearest quartile and 1.02 in the farthest; Spearman 0.28 [session].
- **Shared difficulty.** Per-species errors of all 17 arms correlate at mean
  r 0.91 (PC1 91 %): the species decides the error more than the method. This
  points to missing information about hard species, or to noisy AmP targets
  [session].
- **Rare classes.** 13 validation species fall in `class_other` (mean error
  1.45 vs 0.70) [session].

### Data-quality flags raised with Diogo

| Species | Flag | Evidence [session / repo] |
| --- | --- | --- |
| `Alosa_pseudoharengus` (alewife) | `ab` = 0.0034 d (≈ 5 min), 4.6 SD below the training mean | Among E0's six hardest validation species; unit or entry error? |
| `Ihlea_punctata` (a salp) | `d_V` = 0.0007, 17.8 SD below the training mean (log scale) | Real for a gelatinous animal, or entry error? |
| `Brachionus plicatilis` | All maturity outputs marked not estimated in D0; the 4 Dec export shows fixed values | Should fixed maturity levels be trained? |
| abj fish | `E_Hb`/`E_Hj` off by 5–7 log units (factor 150–1,100) | Weak identifiability in abj fits? |

E0's worst species: *Branchotenthes octohamatus* (3.78) [session]. Questions 1,
2, 6 in [`../open-questions.md`](../open-questions.md), unanswered.

---

## 3. The 4 December AmP export (commit `57598311`)

**What.** `data/raw/raw_amp_dataset_20261204.csv`, delivered by Diogo from his
AmP download script: **7,473 species, 66 columns**, including 8 new `estim_*`
flags; the older raw export had 5,319 species and 58 columns (2,167 added, 13
dropped) [session]. It contains 1,645 of 1,647 D0 training, 352 of 353
validation and 353 of 353 test species by name; the gaps are renamed species
(§5.2) [session]. Labels are AmP's own fitted values, not D0's recalibrated ones.

### Imputation versus masking: what was asked of Diogo (3 Dec)

**Why it matters, from first principles.** For a *predictor*, filling an
unknown input is harmless. For *self-supervised pretraining*, the inputs are
the targets: T-JEPA hides tokens and predicts them from the rest. If a
missing `ab` has been filled by `imputation.py` from `tg`, the encoder is
trained to reproduce the imputation formula, not the biology. Imputed values
become fake reconstruction targets. Masking instead treats a missing input as
one more hidden token: it is never in the context, never a target, and is left
out of the pooled z. JEPA already learns from rows with hidden parts, so a row
with a missing trait is natural training data [session; design in
[`../pretraining-data-options.md`](../pretraining-data-options.md) §3].

**What was requested** (Portuguese reply drafted by Claude, sent by João;
3 Dec): (1) keep missing values as NaN; (2) flag imputed values; (3) an AmP
name/ID per row (for leakage exclusion); (4) collection date/version;
(5) optionally the DEB parameters [session]. Whether every request was met by
the delivered file was not checked in the session [open].

---

## 4. Outside species: labelled rows outside D0

**What.** Before the new export, `data/interim/filled_data.csv` already held
5,564 AmP species; **3,211 are outside `init_net`** [repo]. They were left out
because they miss at least one numeric input (only 42 are complete). All carry
fitted DEB parameters, so they are labelled rows, not just unlabelled ones
[session].

| Property | Value [repo] |
| --- | --- |
| Missing numeric inputs (0/1/2/3/4/5/6) | 42 / 2,325 / 517 / 181 / 112 / 31 / 3 |
| Most often missing | `ab` 1,723, `Wwp` 1,206, `Ri` 985, `Wwi` 357, `Wwb` 206, `am` 46 |
| DEB model types | abj 1,720, std 742, stx 655, other 151 (stf, ssj, abp, hex, …) |
| Composition | Actinopterygii 1,634, Mammalia 655, Aves 38 (D0: 961 birds, 736 fish, 76 mammals) |
| Leakage | 2 share a binomial with val/test (`Oryctolagus_cuniculus`, `Podarcis_muralis`); 373 share a genus |

**Use.** Candidate pretraining rows (≈ 4,856 with the training split) or
labelled rows (Levin et al. 2023: supervised upstream beats SSL when labels
exist) [repo]. Unused so far; superseded by D1.

---

## 5. D1: definition (decided 11 Dec 2026, on hold)

**Status: ON HOLD.** Plan only; 10 Dec meeting: more D0 experiments first, then
talk to Diogo and Gonçalo again (`f54c776d`). Decisions marked "decided" were accepted by João on
11 December (`8413e6c8`); full plan in [`../d1-plan.md`](../d1-plan.md)
(`076eb34a`).

**Why D1.** On D0 every T-JEPA arm ties E0; only outside-knowledge models beat
it (TabICL −0.045, TabPFN v2 −0.037, TabPFN-3.5 −0.049), and E0's error doubles
from near to far species: the bottleneck is data, not the encoder. D1 has ≈ 3×
the species and is the pool T-JEPA lacked [repo].

### 5.1 What D1 is

**D1 is the 4 December export on its own**, with labels, inputs and split all
built from it. It is not "D0 plus new species", and D0's targets are not reused.

**Labels: AmP values for every species**, including old D0 species (Diogo:
"vamos seguir com este novo dataset"). Measured gap between the two label sets:
scoring AmP's values as if they were predictions of D0's targets gives logQ
**0.374** (training) and **0.383** (validation), 8 parameters, s_M left out,
against E0's 0.801 [repo].

| Parameter | κ | v | E_Hp | p_Am | E_Hb | p_M | k_J | E_Hj |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean \|ln(AmP/D0)\|, val | 0.03 | 0.17 | 0.35 | 0.36 | 0.36 | 0.45 | 0.66 | 0.68 |

As error factors: recalibration ≈ 1.5×, model error ≈ 2.2× [session].
Consequences: **D0 and D1 results are not comparable**; E0 is rerun on D1; D0
targets and D1 labels are never mixed; D0 stays in the thesis as its own stage.

### 5.2 Which species

| Step | Effect | Status |
| --- | --- | --- |
| Rows in export | 7,473 | [local count] |
| Keep model types std/abj/stx only (drop stf 51, abp 19, ssj 15, hax 11, hex 10, hep 9, sbp 5, asj 4, 1 untyped) | −125 new species | agreed; Diogo asked (Q13) |
| Drop exact duplicates: new names with inputs identical to an old species | −15 | decided |
| Drop 2 old validation species with empty rows (`Falcipennis_canadensis`, `Patagioenas_fasciata`) | −2 | decided; Diogo asked (Q11) |
| Expected result | ≈ 1,647 train + 351 val + 353 test old, ≈ 4,980 new; ≈ 7,330 total | [estimate] |

**Duplicates (15 renamed old species).** AmP renames taxa between versions.
11 old training, 3 validation and 1 test species reappear under newer names
with identical inputs (e.g. `Ardea_ibis` → `Bubulcus_ibis`,
`Botaurus_minutus` → `Ixobrychus_minutus`, `Hydrobates_castro` →
`Oceanodroma_castro`). Where the old name is gone (`Ixobrychus_minutus`,
`Philomachus_pugnax`, `Corvus_monedula`), the new-name row takes the old
species' place and split; otherwise the new-name row is dropped. This explains
the "1,645 / 352" coverage above. **2 synonym pairs** carry *different* data
(`Prosomyleus_rhomboidalis` / `Myloplus_rhomboidalis`, old val;
`Tachysurus_vachellii` / `Pseudobagrus_vachellii`, old train): both kept, new
one joins the old one's split (Q10). Without these rules at least 4 validation
and 1 test species would leak into training under another name [repo].

### 5.3 Split rules

1. **Old species keep their D0 split**; a renamed species keeps its old split.
2. **New species: 70 / 15 / 15** (≈ 3,490 / 745 / 745 [estimate]),
   - *grouped* by binomial and synonym link (strains, populations, subspecies
     and synonyms go to one split);
   - *forced*: a new species sharing a binomial with an old one takes its split
     (4 species; `Oryctolagus_cuniculus` and `Podarcis_muralis` go to test);
   - *stratified* by class × DEB model type, with strata under 7 species pooled.
3. Split fixed once with a fixed seed, committed (with the duplicate/synonym
   table) before any D1 run, never changed after a D1 result exists.
4. Test (old and new) scored once at the end, as in D0.

**Pooling small strata, from first principles.** Stratification means
splitting each group separately (e.g. "birds × abj" 70/15/15), so every split
gets the same mix of classes and model types and no split is accidentally
all-fish. It only works if a group is big enough to cut three ways. With 6
species, 15 % is 0.9: rounding gives validation 0 or 1 species and the 70/15/15
promise is meaningless; with tiny groups, one species' placement swings the
split's composition. So groups under 7 species are merged before splitting, into
one "rare classes" stratum per model type. 33 of 51 class × model strata are
under 7 (88 species); 21 classes (74 new species) have no old training species
at all [repo; explanation session 11 Dec].

### 5.4 Inputs and targets

| Missing numeric inputs | 0 | 1 | 2 | 3 | ≥ 4 |
| --- | --- | --- | --- | --- | --- |
| Old training species | 483 | 958 | 195 | 9 | 0 |
| New std/abj/stx species | 147 | 1,656 | 2,554 | 438 | 203 |

Most often missing among new species: `Wwp` 3,305, `ab` 3,149, `Ri` 1,126,
`Wwb` 937; `T_typical` and `d_V` never [repo]. Rules (decided): the same
extraction and imputation pipeline for every species (old species may get
slightly different inputs than in D0); T-JEPA mask-aware; LightGBM, TabICL and
TabPFN get NaN natively; E0's MLP gets imputed values plus one missingness
indicator per input; the **641 new species missing ≥ 3 inputs** are kept and
every endpoint is also reported by number of missing inputs (Q12).

**Targets.** The 10 outputs are rebuilt from AmP values with D0's conversions
and masked by the export's `estim_*` flags. **s_M for abj:** in D0, s_M = L_j/L_b
came from MATLAB DEB predictions (`metamorphosis_predictions.csv`); 2,518 of the
export's 2,900 abj species have one, **382 do not**. Until Diogo answers (Q14),
s_M is masked for those 382 [repo].

### 5.5 Endpoints (pre-registered) and run order

Protocol unchanged (seeds 42–46, seed-averaged log predictions, paired species
bootstrap, better/tie/worse); only species and reference change.

| Endpoint | Species | Role |
| --- | --- | --- |
| **Primary** | All D1 validation (≈ 351 old + 745 new ≈ 1,100) | Every decision; resolution ≈ ±0.017 [estimate] |
| Secondary A | Old validation (≈ 351) | Link to D0; not comparable (labels differ) |
| Secondary B | New validation (≈ 745) | Taxa D0 under-represents |
| Secondary C | Farthest quartile of old validation species (≈ 88), distance list fixed now | Does more data help where D0 had no neighbours? ±0.05–0.08, not decisive alone |

Run order [repo]: (1) **D1-E0-old** (E0 recipe, old training species, D1
labels); (2) **D1-E0**, all D1 training species — the new reference; (1) vs (2)
is the data-size effect; (3) **D1-TFM** (TabICL, TabPFN v2, LightGBM; later
TabPFN-3.5/4); (4) **D1-c**: mask-aware T-JEPA pretrained on all D1 training
inputs, head on old labels only, plus random control; (5) **D1-d**: same
pretraining, head on all D1 labels, plus random control — **the key thesis
comparison** (does T-JEPA add anything once labels are plentiful?).
Pretraining never sees validation or test inputs.

---

## 6. Pretraining-scale data: what exists and what each teaches

Discussed 11 Dec [session]; table counts from
[`../pretraining-data-options.md`](../pretraining-data-options.md) §1.3.

| Source | Size | Labels? | What it would teach | Limits |
| --- | --- | --- | --- | --- |
| **D1** (4 Dec AmP export) | ≈ 7,300 species; ≈ 5,100 training [estimate] | yes (AmP fits) | How real species' traits and DEB parameters co-vary | Still fine-tuning scale; AmP fitting noise; different calibration from D0 |
| **Trait databases** (Amniote 21k, FishBase ≈ 36k, SeaLifeBase ≈ 85k, ReptTraits 12k, AVONET 11k, AmphiBIO 7k, AnAge 4.6k, PanTHERIA 5.4k) | ≈ 100–150k unique species, ≈ 10⁶ tokens | no DEB labels | Trait–trait regularities over many more taxa (the unlabelled rows JEPA is designed for) | Fill 3–6 of 14 tokens; none gives `Wwp`, `d_V` or Köppen climate; other definitions and taxonomies; licences vary (FishBase CC BY-NC) |
| **DEB simulator** (sample parameters, compute traits with DEB equations, add noise) | unlimited | yes, exact | DEB theory itself (allometry, κ-rule); natural objective becomes supervised (simulation-based inference) | Weeks to port/bridge DEBtool (no MATLAB on PC); only as realistic as the simulator; "think first" item |
| **General table corpora** (TabLib 627M tables, T4 ≈ 3–4M, GitTables ≈ 1M, OpenML thousands; TabDPT used 123 OpenML tables) | 10⁹–10¹⁰ cells | any column can be the label | *Procedure* (skew, heavy tails, monotone relations, missingness), not DEB *content* | Needs a column-agnostic encoder; competes with TabICL/TabDPT, which already bring this procedure |

Scale: at ~20 tokens/parameter (order of magnitude only), the 93k-parameter
T-JEPA needs ~2×10⁶ tokens (~100k species); D1 gives ~10⁵ per epoch [estimate].
D1 first; simulator only if D1 hits AmP's noise ceiling.

---

## 7. Discrepancies and open points

| Item | Sources disagree / unresolved |
| --- | --- |
| Number of outputs | Some early notes say 9 or "10 parameters": the network has **10 outputs**, scored as **9 parameters** |
| Species outside D0 in the export | "~5,800" (corrected), "~5,100", 5,123 (9 Dec profile), ≈ 4,980 after D1 filters |
| D1 training size | ≈ 5,250 (9 Dec proposal, other session) vs ≈ 1,647 + 3,490 ≈ 5,140 (d1-plan) — both estimates |
| Missing `ab`/`Wwp` among new species | 3,179 / 3,401 (all 5,123) vs 3,149 / 3,305 (std/abj/stx only): different denominators |
| D0 model counts (val) | std 222 / abj 110 / stx 9 (pre-build text) superseded by 223 / 117 / 10 |
| Diogo's five data requests | Not checked against the delivered export |
| Habitat / food ecocode letters | Meanings not documented in the session; check AmP ecocode tables |
| DEB definitions in §1 | [background]; verify units and model-type descriptions against Kooijman (2010) and AmP |
