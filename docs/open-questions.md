# Open questions and pending actions

Living list, started 5 December 2026. Remove an item once it is answered or done,
and record the answer where the work it affects is documented. Evidence:
[batch1-analysis.md](batch1-analysis.md); plan: [next-steps.md](next-steps.md).

## Questions for Diogo

Evidence for the first four is an exploratory per-species analysis of validation
errors (E0 and TabICL, `results/figures/2026-12-04/bundle`), not a protocol result.

1. **Possible data errors.**
   - `Alosa_pseudoharengus` (alewife) has `ab` = 0.0034 d (about 5 minutes; its eggs
     take days to hatch), 4.6 SD below the training mean. Unit or entry error?
   - `Ihlea_punctata` (a salp) has `d_V` = 0.0007, 17.8 SD below the training mean
     on the log scale. Real for a gelatinous animal, or an entry error?
   Both are among E0's six hardest validation species.
2. **abj models.** E0's worst errors are E_Hb and E_Hj of abj fish, off by 5–7 log
   units (factor 150–1,100); abj species average 0.88 logQ against 0.66 for std.
   Are E_Hb and E_Hj weakly identified in abj fits, and should the thesis report
   them separately?
3. **Taxonomy as input.** Only 9 classes have their own one-hot column; the other
   classes share `class_other` (13 validation species, mean error 1.45 against
   0.70). Is it acceptable to encode phylum and the full class instead, and is
   there a phylogeny-based encoding he would recommend?
4. **Rare classes.** Monogenea, Thaliacea, Insecta and Cephalaspidomorphi have 0–1
   training species. Should rare-class species be reported as their own group, and
   is class-balanced weighting acceptable?
5. **Bigger dataset.** *Answered* (his email of 4 December 2026): use the new
   export with AmP's own parameters. Results are not comparable with his article,
   whose ~2,300 species were recalibrated. Recorded in [d1-plan.md](d1-plan.md).
6. **Fixed maturity levels.** In init_net, all maturity outputs of
   *Brachionus plicatilis* are marked not estimated, so its E_Hb and E_Hj are
   undefined. The 4 December export shows the levels exist but were fixed:
   `E_Hb` = 0.000313 and `E_Hp` = 0.000623, with `estim_E_Hb` = `estim_E_Hp` = 0.
   Should species whose maturity levels were fixed, not estimated, train those
   outputs?
7. **FYI on his code, no answer needed.** `get_parameter_mask` raises
   `IndexError` on a one-row DataFrame (reproduced at `3015b043` for a single
   species); on a full split the mask matches the flags.
8. **Weighting in logQ.** logQ weighs the nine parameters equally, so E_Hj, which
   exists only for the 117 abj validation species, carries 27 % of E0's score, and
   every arm is near 1.9 on it. Is that the intended weighting, or should the
   thesis also report a species-weighted variant? (Exploratory evidence:
   [insights-2026-12-10.md](insights-2026-12-10.md).)
9. **Inputs for v, kap and s_M.** From the 34 traits these three are barely
   predictable (skill 0.14–0.36 against a constant; predictions pulled hard toward
   the mean), while E_Hb and E_Hp reach 0.7–0.8. Which species data outside the 34
   traits would carry them?

### About the D1 dataset (4 December export)

Plan and evidence: [d1-plan.md](d1-plan.md). Counts are local, read-only checks.

**Sent, waiting for the reply.** The 10 December 2026 meeting put D1 on hold
until more D0 experiments; those are done (through 16 December). The
plain-language email drafted on 11 December (questions 1–3 and 8–14, not 4, 6,
7; a reply to Diogo's thread "Dataset Add-my-Pet atualizado", To: Diogo, Cc:
Gonçalo) was sent by João on 16 December 2026. D1 work starts after the reply.

10. **Renamed and duplicate entries.** 15 rows of the export repeat an old
    species under a newer name with identical inputs (e.g. `Hydrobates_castro` /
    `Oceanodroma_castro`, `Ardea_ibis` / `Bubulcus_ibis`). Two pairs look like
    synonyms but carry different data: `Prosomyleus_rhomboidalis` /
    `Myloplus_rhomboidalis` and `Tachysurus_vachellii` / `Pseudobagrus_vachellii`.
    Which entry is the current AmP one? The plan drops exact duplicates and keeps
    each pair in one split. **Still open, 20 December:** Diogo says the
    remaining points follow soon.
11. **Empty rows.** `Falcipennis_canadensis` and `Patagioenas_fasciata` (old
    validation species) have no data in the export. Renamed, or removed from AmP?
    **Answered (16 December email):** species-code errors from a new MATLAB
    version; Diogo's attached export fills both rows.
12. **Imputation for the new species.** Is the theory-based imputation of D0
    valid for the new species? 641 of them miss 3 or more of the 8 numeric inputs,
    and 21 classes (74 species) have no old training species at all.
    **Answered (16 December email):** it depends on what is missing; the raw
    export carries more data than the model later uses, precisely for
    imputation — a question of experimenting, and in principle some will be
    usable.
13. **Rare DEB models.** The plan keeps std, abj and stx only and drops 124 new
    species with other models (stf 51, abp 19, ssj 15, hax 11, hex 10, hep 9,
    sbp 5, asj 4). Is that right, or should some of these types be mapped to
    the three kept types? **Confirmed (16 December email):** yes — those
    species have very few examples and are not used.
14. **s_M for abj species.** D0 took s_M = L_j / L_b from
    `metamorphosis_predictions.csv` (MATLAB, older parameters). 382 of the 2,900
    abj species in the export have no prediction there. Can he rerun
    `parallel_run_get_tj.m` on the export, or should s_M be masked for them?
    **Answered and resolved (20 December):** Diogo reran the script and sent the
    results (16 December email); they replaced the file (commit `b58913b7`) and
    cover all 7,473 export species with 2,900 successes — the abj count — so no
    masking is needed. See d1-plan.

## Questions for later

- **What the foundation-model result means for the thesis.** On the old data,
  TabICL and TabPFN v2 beat E0 with no training of their own, while every E1 and
  J1 arm ties E0. Treat them as the reference T-JEPA must beat, or as a direction
  of its own? João decides once batch 1 is repeated on the 4 December export.

- **Inconsistent family names in the taxonomic 1-NN data** (found 15 December,
  not in the sent email). `data/processed/taxo1nn` has `Crocodylidae` and
  `Crocodilidae` for *Crocodylus*, `Mytilidae ` (trailing space) and `Mytilidae`
  for *Perna*, *Lates stappersii* under `Latridae`/`Centrarchiformes` while the
  other *Lates* are `Latidae`/`Centropomiformes`, and `Psittacidae` vs
  `Psittaculidae` for *Psittacula*. They split a few genera in the tree arms;
  too few species to change any verdict. Fix in his data, or keep as is?
- **Growth curves** (not in the sent email). Can AmP's length/weight-at-age data
  be exported per species? It is the one new source of information available
  before D1 (thesis note 10).

## João's to-do

- **Share the dashboard with Diogo** (private artifact, see
  [figures.md](figures.md)).
