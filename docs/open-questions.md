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
5. **Bigger dataset.** The 4 December export (7,473 species) has AmP's own
   parameters, not the recalibrated ones of init_net. Use it only for
   self-supervised pretraining (init_net unchanged, comparable with E0), or rebuild
   the splits and rerun everything?
6. **Fixed maturity levels.** In init_net, all maturity outputs of
   *Brachionus plicatilis* are marked not estimated, so its E_Hb and E_Hj are
   undefined. The 4 December export shows the levels exist but were fixed:
   `E_Hb` = 0.000313 and `E_Hp` = 0.000623, with `estim_E_Hb` = `estim_E_Hp` = 0.
   Should species whose maturity levels were fixed, not estimated, train those
   outputs?
7. **FYI on his code, no answer needed.** `get_parameter_mask` raises
   `IndexError` on a one-row DataFrame (reproduced at `3015b043` for a single
   species); on a full split the mask matches the flags.

## Questions for later

- **What the foundation-model result means for the thesis.** On the old data,
  TabICL and TabPFN v2 beat E0 with no training of their own, while every E1 and
  J1 arm ties E0. Treat them as the reference T-JEPA must beat, or as a direction
  of its own? João decides once batch 1 is repeated on the 4 December export.

## João's to-do

- **TabPFN-3.5 licence.** Sign in to Prior Labs and accept the TabPFN-3.5 licence
  (non-commercial; fine for the thesis), or create a `TABPFN_TOKEN`, so the
  weights can download into `deb-tfm`. The package there (`tabpfn` 10.3.0) already
  supports it; our runs used the v2 weights explicitly.
- **Share the dashboard with Diogo** (private artifact, see
  [figures.md](figures.md)).
