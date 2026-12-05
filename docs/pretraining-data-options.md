# Pretraining the T-JEPA encoder on more species: data options

Status: **research note, nothing implemented, nothing run, nothing decided**
(3 December 2026). It answers João's question "vamos explorar se devemos ter
pretreino de outra tabelas primeiro antes de irmos a eta", read here as: before
the next stage (E2), should the T-JEPA encoder be pretrained on tables other
than the 1,647 training species, and on which ones? Input for João's and
Diogo's decision. Companion to [e1-tjepa-design.md](e1-tjepa-design.md) and
[e1-anticollapse-research.md](e1-anticollapse-research.md).

Update, 4 December 2026: Diogo's new AmP export arrived
(`data/raw/raw_amp_dataset_20261204.csv`, commit `57598311`): 7,473 species and
66 columns. It contains 1,645 of 1,647 training, 352 of 353 validation and all 353
test species of init_net, so about 5,100 species are outside every split.
Pretraining on it must drop the validation and test species first. Its
parameters are AmP's own values, not the recalibrated ones of init_net. Still
nothing implemented or decided; the counts below refer to the older export.

Evidence labels: **[local]** counted on this PC from `data/` with a read-only
script (not in the repo); **[paper]** / **[code]** read in the cited source;
**[abstract]** abstract or secondary page only; **[not verified]**;
**[inference]** my reasoning.

## Summary

1. **The cheapest extra data is already in the repo.** `data/interim/filled_data.csv`
   has 5,564 AmP species; **3,211 are not in `init_net`** (train/val/test). Their
   inputs come from the same AmP pipeline and the same imputation, and their
   ecocodes map to our multi-hot columns with the exact rule `preprocess_data.py`
   uses (100 % agreement on the 1,647 training species) [local]. They were left out
   of `init_net` because they miss at least one numeric input (only 42 are
   complete); `ab` and `Wwp` are the usual gaps [local]. Together with the
   training split that is about 4,850 rows for pretraining, about 3× today.
2. **The live AmP collection has about 7,455 entries** (3 December 2026), so a
   fresh `AmPdata` export would add roughly 1,850 more AmP species; it needs the
   MATLAB extraction and an answer on AmP's terms of use [not verified: count by
   a research subagent from the species list]. **External tables** (AnAge, the
   Amniote database, PanTHERIA, AmphiBIO, ReptTraits, AVONET, FishBase) cover at
   most 5–7 of our 14 tokens, never Köppen climate or `Wwp`, use other trait
   definitions and other taxonomies. They are a later step, not the first one.
3. **Leakage is manageable**: exclude validation and test species by accepted
   name after synonym resolution, by binomial (strains, populations, subspecies)
   and in hybrids; freeze the exclusion list before pretraining. Two local
   outside species already need excluding on these rules (§2). Separately, the
   existing split has **9 training entries that share a binomial with a
   validation/test entry** (e.g. `Gallus_gallus` in train, `Gallus_gallus_IR` in
   validation). That predates E1 and affects E0 too; flagged, not fixed here.
4. **Missing inputs** need mask-aware pretraining: missing tokens are never in
   the context, never a target, ignored by the target encoder through a key
   padding mask, and left out of the pooled z (§3). With every token observed the
   code path can stay bit-identical to today's.
5. **The literature gives weak, indirect support.** No tabular SSL paper varies
   the unlabelled set size at fixed labels. Reported gains appear with tens of
   thousands of unlabelled rows or a large unlabelled/labelled ratio; at a few
   thousand rows they are about ±1 point, around seed noise (§4). A null result
   is the most likely outcome.
6. **Recommendation: a small, gated go.** The experiment is cheap and it tests
   the one stated explanation of the E1 null ("too few rows"), which the thesis
   needs either way. Use only the in-repo AmP species, run a pretraining-only
   screen first (about 30–45 min of CPU), and spend the 55-minute 5-seed
   downstream arm only if the pre-registered probe gate passes (§5). Do not
   download or match external tables yet.

## 1. Candidate data

### 1.1 What is local

| Source | Rows | Notes |
| --- | --- | --- |
| `data/species/` | 5,626 AmP folders (`mydata_*.m`, `results_*.mat`, …) | 62 folders have no row in `filled_data.csv` (failed extraction; see `data/raw/errors_in_AmP.txt`); they would need the MATLAB pipeline [local] |
| `data/raw/raw_amp_dataset.csv` | 5,319 | Zero-variate data and parameters before imputation |
| `data/interim/filled_data.csv` | 5,564 | After theory-based imputation (`project_code/data/imputation.py`, which uses other zero-variate data such as `tg`, `t_0`, `Ni`, never DEB parameters) [local, code] |
| `data/processed/init_net/` | 2,353 = 1,647 / 353 / 353 | All in `filled_data.csv` and in `data/species` [local] |
| `data/processed/taxo1nn/` | same 2,353 species | Taxonomy columns for the 1-NN baseline |
| `data/deb_model_predictions/metamorphosis_predictions.csv` | 5,625 | `L_j/L_b` for abj models |

### 1.2 The 3,211 outside species in `filled_data.csv` [local]

Numeric inputs missing per species (`ab, am, Wwb, Wwp, Wwi, Ri, T_typical, d_V`):

| Missing | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Species | 42 | 2,325 | 517 | 181 | 112 | 31 | 3 |

Missing per input: `ab` 1,723 (mostly Actinopterygii, 1,225), `Wwp` 1,206
(mostly Mammalia, 651 of 655), `Ri` 985, `Wwi` 357, `Wwb` 206, `am` 46;
`T_typical` and `d_V` never. `class`, `climate`, `habitat`, `food` and
`metamorphosis` are never missing. `migrate` is empty for 2,272, but it is also
empty for 1,290 of the 2,353 `init_net` species, where it is encoded as
`migrate_T = False`: an empty ecocode means "no temperature migration", not
missing.

So in token terms (14 tokens), 2,367 outside species miss at most 1 token and
2,884 at most 2. As a mask-aware encoder sees them, most are "a complete row
with one token hidden", which is exactly what JEPA pretraining does anyway.

Composition differs from `init_net`:

| | Actinopterygii | Mammalia | Aves | Reptilia | Amphibia | Chondrichthyes | other |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `init_net` (2,353) | 736 | 76 | 961 | 154 | 91 | 144 | 191 |
| outside (3,211) | 1,634 | 655 | 38 | 189 | 114 | 84 | 497 |

Outside DEB model types: abj 1,720, std 742, stx 655, and 151 of rarer types
(stf, ssj, abp, hex, …); `init_net` has only std/abj/stx. 2,923 outside species
fall in the 9 named classes, 288 in `class_other`.

The pretraining set would therefore shift towards fish and mammals and away from
birds. That is a reason to keep the training split in the pretraining set and to
watch per-class probe errors, not a reason to stop [inference].

The outside species also carry fitted DEB parameters (they are AmP entries).
Using them as **labelled** rows is a different, probably larger lever (Levin et
al. 2023 find supervised upstream pretraining beats SSL, §4) and belongs to the
E2 design; this note only uses their inputs.

### 1.3 Public tables

Checked 3 December 2026 by a research subagent from the primary pages; no
published overlap counts with AmP exist, and I did not download anything.
"Tokens" counts which of our 14 tokens a table can fill, directly or with a
stated conversion.

| Table | Species | Tokens it can fill (conversion) | Gaps | Licence | Matching |
| --- | --- | --- | --- | --- | --- |
| **AmP, live** ([species list](https://www.bio.vu.nl/thb/deb/deblab/add_my_pet/species_list.html), [AmPtool](https://github.com/add-my-pet/AmPtool)) | ≈ 7,455 entries; `AmPdata.zip` dated 17 Nov 2026 [not verified] | all 14 (same definitions) | needs our MATLAB extraction (`build_dataset_from_AmP.m`) | site: "freely available", no data licence stated; AmPtool code: Free Public License 1.0.0; ask the curators before redistributing | same AmP binomials; AmPtool has CoL/ITIS/WoRMS ids |
| **AnAge** build 15 ([site](https://genomics.senescence.info/species/), [legal](https://genomics.senescence.info/legal.html)) | 4,645 species + 26 taxa (Dec 2024) | `ab` (gestation/incubation), `am` (max longevity), `Wwb`, `Wwi`, `Ri` (litter size × litters/yr ÷ 365), `T_typical` (sparse), class | `Wwp`, climate, habitat, food, migration | CC BY 3.0 | ITIS genus + species |
| **Amniote life-history DB** (Myhrvold et al. 2015, [E096-269](https://esapubs.org/archive/ecol/E096/269/metadata.php)) | 21,322 (9,802 birds, 4,953 mammals, 6,567 reptiles) | `ab`, `am`, `Wwb`, `Wwi`, `Ri` (clutch × clutches/yr), class | `Wwp`, T, ecocodes | no copyright restrictions | IOC 4.1, MSW05, Reptile Database + synonym tables |
| **PanTHERIA** ([E090-184](https://esapubs.org/archive/ecol/E090/184/metadata.htm)) | 5,416 mammals (MSW05, 2008) | `ab`, `am`, `Wwb`, `Wwi`, `Ri`, food (trophic level), terrestrial | `Wwp`, T, climate; dense −999 | no copyright restrictions | MSW05 + synonym file |
| **AmphiBIO** ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5584397/)) | 6,775 amphibians | `Wwi`, `am`, `Ri`-like, metamorphosis (larval stage), habitat, food | `ab`, `Wwb`, `Wwp`, T, climate | CC BY | Amphibian Species of the World |
| **ReptTraits** ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10899194)) | 12,060 reptiles | `Wwi`, `Wwb`, `Ri`-like, `am`, `T_typical` (field body temperature), food, habitat | `ab`, `Wwp`, climate | article CC BY 4.0; dataset [not verified] | Reptile Database |
| **AVONET** ([figshare](https://figshare.com/articles/dataset/AVONET_morphological_ecological_and_geographical_data_for_all_birds_Tobias_et_al_2021_Ecology_Letters_/16586228)) | 11,009 birds | `Wwi`, food (trophic niche), habitat, migration (not temperature-driven) | all life history | CC BY [dataset licence not verified] | BirdLife, eBird, BirdTree |
| **FishBase / SeaLifeBase** ([rfishbase](https://docs.ropensci.org/rfishbase/)) | ≈ 36,500 fish; ≈ 85,000 other (2023) | `Wwi`, `am`, `Ri`-like, habitat (fresh/brackish/marine), food (troph), temperature range | `ab` sparse, `Wwb`, `Wwp`; SeaLifeBase sparse | CC BY-NC 4.0 (FishBase) | FishBase taxonomy, `synonyms()` |
| COMBINE, EltonTraits, Bird et al. 2020, FishLife, GlobTherm | — | one or two tokens each (diet, mass, generation length, thermal limits) | most | various | various |

What none of them gives: **Köppen climate groups** (would need range maps over a
Köppen raster), **`Wwp`** (only age at maturity), **`d_V`** (an AmP class
default; can be filled from class), and good **invertebrate** coverage. Their
definitions also differ from AmP's (max longevity vs AmP's `am`, median across
sources, captive vs wild), so they would add rows from a shifted distribution
[inference]. External tables are worth it only if the in-repo AmP species show a
gain (§5).

## 2. Leakage: keeping validation and test species unseen

Rule: no validation or test species may enter pretraining, with or without
labels, including under another name. Steps, in order, producing one exclusion
list that is frozen (and its hash recorded) before any pretraining run:

1. **Exact name.** Drop any row whose AmP id is in `val.csv` or `test.csv`.
2. **Binomial.** Compare the first two name parts. AmP has strains,
   populations, breeds and subspecies as separate entries
   (`Gallus_gallus_IR`, `Podarcis_muralis_Castanet`,
   `Alburnoides_eichwaldii_ZarrinGol`, `Bos_primigenius_Holstein`, …; 47
   folders have more than two name parts). Drop any outside row sharing a
   binomial with a validation/test entry. Locally this hits 2 outside species:
   `Oryctolagus_cuniculus` (validation/test has `Oryctolagus_cuniculus_NZW`) and
   `Podarcis_muralis` [local].
3. **Hybrids.** Drop names of the form `A_x_B` (e.g.
   `Clarias_gariepinus_x_Heterobranchus_longifilis`) if either parent binomial
   is a validation/test binomial.
4. **Synonyms and re-identified taxa.** AmP renames entries between versions
   (the extraction log still mentions `Bos_taurus_Angus` while the folder is
   `Bos_primigenius_Angus` [local, inference]), and external tables use other
   backbones. Resolve every name — outside rows and validation/test species —
   to an accepted taxon id (GBIF backbone or Catalogue of Life; AmPtool already
   stores CoL/ITIS/WoRMS ids for AmP entries) and drop outside rows whose
   accepted species-level id equals a validation/test one. Unresolved names are
   dropped, not kept. For external tables add a conservative fuzzy check
   (edit distance ≤ 2 on the binomial) and inspect hits by hand.
5. **Duplicated records.** Drop outside rows whose numeric traits equal a
   validation/test row's. Locally no outside row matches a validation/test row
   on the six numeric traits `ab, am, Wwb, Wwp, Wwi, Ri` [local].
6. **Everything fitted is fitted on train only.** The input scaler stays the
   E0 scaler fitted on the 1,647 training species; extra rows are transformed
   with it, never used to refit it. Probes and the selection rule use the
   training split only, as in the screen.

Optional stricter sensitivity: also drop outside species sharing a genus with a
validation/test species (373 species locally; 99 of them in genera that appear
only in validation/test) [local]. That is not leakage of a held-out row, but
it removes close relatives whose traits are phylogenetically correlated; worth
one sensitivity run if the main arm shows a gain [inference].

**Pre-existing issue (flag, not in scope).** Inside `init_net`, 9 training
entries share a binomial with validation/test entries: three
`Alburnoides_eichwaldii_*` populations vs `..._ZarrinGol`; `Gallus_gallus` and
`Gallus_gallus_WL` vs `Gallus_gallus_IR`; three `Heteronotia_binoei_*` vs
`Heteronotia_binoei` and `..._EA6`; `Trichiurus_lepturus_japonicus` vs
`Trichiurus_lepturus` [local]. The upstream split (`preprocess_data.py`,
random by row) did not group by species. It affects E0, E1 and every arm
equally; whether to re-split is Diogo's and João's call.

## 3. Missing traits: what the code would need

Described only; nothing is changed. Today `Encoder.forward` tokenizes all 14
tokens, `sample_masks` draws context and targets uniformly from all 14, the
target encoder attends to all of them, and z is the mean over all 14. A NaN in
any input would propagate through the target encoder's attention to every token.

1. **Data.** Build the extra rows from `filled_data.csv` with the same encoding
   as `preprocess_data.py` (class one-hot with `class_other`, substring rule for
   climate/habitat/food/migrate), transform them with the E0 input scaler, and
   return a per-token `observed` mask (B, 14): a token is observed when all its
   columns are. Replace NaN by 0 after the mask is taken. Filter rows with fewer
   than about 4 observed tokens.
2. **`sample_masks(..., observed=None)`.** Rank tokens by the same random draw
   as now plus a large offset for missing ones (`rand + 2·~observed`), so missing
   tokens sort last and are never in the context or a target. Sizes stay
   batch-shared; a row with too few observed tokens gets padded positions, so the
   function also returns `context_valid` and `target_valid` masks. With all
   tokens observed this consumes the generator exactly as today, so masks, and
   therefore existing runs, are reproducible.
3. **`Encoder.forward(x, keep=None, padding=None)`.** Pass
   `src_key_padding_mask` to `nn.TransformerEncoder`: invalid context positions
   for the context encoder, missing tokens for the target encoder. [REG] (when
   used) is never padded, which also guarantees no all-masked row.
4. **`Predictor.forward`.** Key padding mask for invalid context positions and
   for padded query positions; compatible with the ResidualPred `mask`.
5. **`TJEPA.loss`.** Masked mean over valid target tokens:
   Σ valid · ‖pred − target‖² / (Σ valid · h). The VICReg/SIGReg pooling, if used,
   averages observed tokens only.
6. **`encode_tokens` / `embed`.** Pool z over observed tokens only. For
   `init_net` species every token is observed, so downstream z is computed as
   now and DEBNetHC is unchanged.
7. **`pretrain()` and the runners.** Accept the pretraining matrix (train +
   extra) and its `observed` mask separately from the training split used for
   diagnostics and probes; record the extra-species list, its hash and the
   exclusion list in the provenance. Steps per epoch rise from 7 to 19 at batch
   256 (≈ 4,850 rows), so the config needs an update budget, not only epochs (§5).
8. **Tests.** (a) all-observed input gives bit-identical masks, loss and z to
   the current code; (b) a missing token never appears in a context or target
   index and changes no other row's output; (c) exclusion list contains no
   validation/test id or binomial.

Alternative considered: a learned per-feature [MISSING] embedding fed to both
encoders. Simpler (no padding masks) but the target encoder would then encode
"missing" as a value and the predictor could be asked to predict it; I would use
it only for the context side, if at all. ReMasker uses the masking view
("missing = naturally masked, loss only on observed") for tabular data
([arXiv 2309.13793](https://arxiv.org/abs/2309.13793)) [abstract].

## 4. Evidence that more unlabelled rows help

Searched 3 December 2026 by a research subagent (full text through a fetch tool
unless marked); I have not re-read these papers myself.

| Source | What it shows about data size | Label |
| --- | --- | --- |
| T-JEPA ([arXiv 2410.05016](https://arxiv.org/abs/2410.05016), Table 11, §4.1) | 7 datasets of 20,640–108,000 rows; pretraining on the same training split; **no experiment varies pretraining or labelled size**; no low-label experiment | [paper] |
| SCARF ([arXiv 2106.15147](https://arxiv.org/abs/2106.15147), Table 1, §4.1 vs §4.3) | 69 OpenML-CC18 sets: +2.35 % relative with all rows labelled, +3.69 % with 25 % labelled and pretraining on all rows | [paper] |
| TabNet ([arXiv 1908.07442](https://arxiv.org/abs/1908.07442), Tables 7, 10) | Higgs with ~10.5 M unlabelled rows: +3.9 points at 1k labels, +1.4 at 10k, +0.27 at 100k; Forest Cover +1.95 at 1k | [paper] |
| SAINT ([arXiv 2106.01342](https://arxiv.org/abs/2106.01342), Table 3) | 14 sets, AUROC gain from pretraining: +1.13 (50 labels), +1.03 (200), +0.10 (500), −0.14 (all) | [paper] |
| TabTransformer ([arXiv 2012.06678](https://arxiv.org/abs/2012.06678), Tables 3–4) | > 30k unlabelled rows: +1.0 to +2.1 AUC; < 30k: −0.9 to +1.1; authors: useful "when the size of unlabeled data is large" | [paper] |
| Rubachev et al. 2022 ([arXiv 2207.03208](https://arxiv.org/abs/2207.03208)) | Pretraining on the target table only helps MLPs on average; smaller gains with numerical embeddings; target-aware pretraining best | [paper] |
| Levin et al., ICLR 2023 ([arXiv 2206.15306](https://arxiv.org/abs/2206.15306), §5) | Upstream pretraining helps most at 4–2,000 labelled rows; **supervised upstream beats every SSL option**; MLM ≈ from scratch | [paper] |
| XTab ([arXiv 2305.06090](https://arxiv.org/abs/2305.06090), App. C, F) | Cross-table pretraining wins 56–71 % vs scratch; advantage does not grow as fine-tuning data shrinks | [paper] |
| TransTab ([arXiv 2205.09328](https://arxiv.org/abs/2205.09328)) | Pretraining on unrelated tables "usually yields few benefits" | [paper] |
| Var-JEPA ([arXiv 2603.20111](https://arxiv.org/abs/2603.20111)) | Frozen Var-T-JEPA embeddings + MLP vs raw features: +0.002 to +0.009, worse on Covertype; nothing on data size | [paper] |
| Drive vs. Decay ([arXiv 2610.02344](https://arxiv.org/abs/2610.02344)) | Collapse boundary vs predictor scale and mask ratio, not data size | [paper, partial] |
| "When does self-supervised pretraining help tabular models?" ([arXiv 2608.24381](https://arxiv.org/abs/2608.24381)) | 14 OpenML tasks, 1–20 % labels: +0.007 AUC at 5 % (not significant), reversed at 20 %; SSL won on 1 of 4 tasks with native missingness; seed sd 0.004–0.015 | [not verified by me] |
| Jeon et al. 2026 ([arXiv 2609.25541](https://arxiv.org/abs/2609.25541)) | JEPA term trailed the value-only arm on 147 datasets | [abstract] |
| Trait imputation in ecology (Penone et al. 2014, MEE 5:961; Johnson et al. 2021, GEB 30:51) | Phylogenetic/missForest imputation uses partially observed species; accuracy depends on trait correlation and phylogenetic signal; no study varies the number of extra species | [abstract] |

Reading [inference]:

- **No paper isolates "more unlabelled rows at fixed labels".** The support is
  indirect: TabNet's and TabTransformer's statements, SCARF's 25 %-label setting.
- **Gains come with large pools** (≥ 30k rows) or large unlabelled/labelled
  ratios. Here the ratio would be about 3 : 1 and the total about 4,850 rows —
  the regime where TabTransformer's gains were −0.9 to +1.1 AUC.
- **Frozen JEPA embeddings appended to raw inputs** gain at most about 1 % in
  Var-JEPA, and E1 already sits slightly below E0. A realistic hope is that more
  rows close the E1–E0 gap (+0.0085 logQ), not that they open a large gain.
- **The E1 evidence points partly elsewhere.** The screen showed that fixing
  collapse did not help and that the linear probe overstates z relative to the
  MLP on raw inputs. More rows test one remaining explanation, data size; they
  do not address the possibility that 34 well-curated inputs leave little for an
  SSL representation to add.

## 5. Recommendation

**Go, small and gated.** The test is cheap, uses data already in the repo, and
answers the one open explanation for the E1 null that the thesis has to address
anyway. A negative result is informative ("3× more AmP species does not help
T-JEPA here"). Do not go to external tables unless this shows a gain.

### Smallest experiment

**Data.** Pretraining set = the 1,647 training species + the 3,211 outside
species from `filled_data.csv`, minus the exclusion list of §2 (at least the 2
binomial matches; ≈ 4,856 rows). Downstream data, scaler, DEBNetHC recipe,
probes and diagnostics unchanged (training split only).

**Configuration.** The E1 default (one [REG]), so the existing E1 downstream
results are a valid control; `no-reg` was only marginally better in the screen.

**Stage A — pretraining screen (probe only), seeds 42–44.**

| Arm | Pretraining rows | Updates | Purpose |
| --- | --- | --- | --- |
| `default` (rerun on the new commit) | 1,647 | 2,100 (300 epochs × 7) | control; confirms the masked code is identical with no missing tokens |
| `amp-matched` | ≈ 4,856 | 2,100 (≈ 110 epochs × 19) | more rows at the same compute: isolates data |
| `amp-300ep` (optional) | ≈ 4,856 | ≈ 5,700 (300 epochs × 19) | more rows and more compute, as one would run it naturally |

Primary score, as in the screen: 5-fold `probe_raw_z` on the training split.
**Gate, fixed before running:** an `amp-*` arm goes downstream only if its mean
over seeds 42–44 is below the `default` mean by more than twice the larger seed
sd (screen sd ≈ 0.004, so a margin of about 0.008). Also report per-class probe
errors, effective rank and the input probe, as now.

**Stage B — downstream, only if the gate passes.** Arm `E1-amp` = raw 34 inputs
⊕ z from the gated encoder, seeds 42–46, compared paired by seed with E0
(0.8176 ± 0.0048) and E1 (0.8261 ± 0.0068) on final-epoch validation logQ. A
result needs E1-amp below E0 by more than the seed spread. Because the probe
ranked E1 above the raw inputs although E1 lost downstream, Stage A can only
stop the experiment; only Stage B can confirm a gain.

**Cost on this PC** (pretraining about 5 min per encoder at 2,100 updates,
roughly linear in updates; downstream about 55 min per 5 seeds):

| Item | CPU time |
| --- | --- |
| Code changes of §3 + exclusion list + tests | about half a day of agent work, reviewed by João |
| Stage A without `amp-300ep`: 6 encoders × ≈ 5 min | ≈ 30 min sequential, ≈ 10 min with 3 in parallel |
| `amp-300ep`: 3 × ≈ 14 min | ≈ 40 min sequential |
| Stage B: 5 encoders + 5 downstream seeds | ≈ 55–60 min in parallel |

**If Stage A or B is null**, stop here: report it next to the E1 screen as
evidence that neither collapse fixes nor 3× more AmP rows make T-JEPA useful for
this task, and spend the budget on E2. **If it passes**, the next steps in order
are: the genus-exclusion sensitivity run, the ≈ 1,850 newer AmP species (after
the curators' answer on terms), and only then AnAge/Amniote rows for
amniotes, with `Wwp` and climate always masked.

### Decisions for João and Diogo

1. Is "eta" the next stage (E2)? This note assumes so.
2. Go with Stage A, or stop E1 here and move to E2?
3. Should the 9 same-binomial train/validation/test pairs inside `init_net`
   (§2) be fixed before any new comparison? Fixing them would change E0.
4. Should the outside species instead (or also) enter as **labelled** rows? That
   is the E2 design's question and probably the larger lever.

## Sources

Local: `data/README.md`, `data/interim/filled_data.csv`,
`data/raw/raw_amp_dataset.csv`, `data/processed/init_net/*.csv`,
`project_code/data/preprocess_data.py`, `project_code/data/imputation.py`,
`project_code/jepa/model.py`, `project_code/jepa/pretrain.py`,
`configs/e1_tjepa.json`. Counts from a read-only script run on 3 December 2026
in the `deb-jepa` environment (not committed).

Web: as linked in §1.3 and §4. Additional data pages: AnAge statistics
<https://genomics.senescence.info/species/stats.php>; COMBINE
<https://www.pubmed.gov/33742448/>; EltonTraits
<https://esapubs.org/archive/ecol/E095/178/metadata.php>; Bird et al. 2020
<https://ueaeprints.uea.ac.uk/id/eprint/74289/>; FishLife
<https://github.com/James-Thorson-NOAA/FishLife>; GlobTherm
<https://datadryad.org/dataset/doi:10.5061/dryad.1cv08>; Johnson et al. 2021
<https://nora.nerc.ac.uk/id/eprint/529220>.

Not verified: the live AmP entry count and `AmPdata.zip` date; AVONET's and
ReptTraits' dataset licences; SeaLifeBase's 2026 size; arXiv 2608.24381 and
2609.25541 beyond what is quoted; per-class counts in AnAge.
