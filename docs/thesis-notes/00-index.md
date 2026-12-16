# Thesis notes from the 2–12 December 2026 working session

**Purpose.** Material for writing the thesis, gathered from one long working
session on the training PC (2–12 December 2026). Each note covers one theme,
organized as why / how / what, and explains ideas from first principles.
Numbers come from committed results, not from the chat.
**Status.** Notes, not thesis prose. Every claim carries its source: a
commit, a repository file, or a paper. Estimates and figures read only through
summaries are marked.
**Sources.** The session transcript (355 user messages, extracted in six
chronological slices), the 94 commits on `codex/training-readiness` from
`fd0caaa6` (2 Dec) to `39b5e150` (11 Dec), plus the 12 Dec review, fixes and
average (through `87f821f5`), `results/comparisons/*/summary.md`,
and the results log in [evaluation-protocol.md](../evaluation-protocol.md).

## Map to the thesis

| Note | Contents | Thesis chapter (`Tese/thesis/README.md`, outside this repo) |
| --- | --- | --- |
| [01-principle-and-results.md](01-principle-and-results.md) | The information principle; the master table of every D0 arm; how we score (logQ, seed averaging, bootstrap, resolution); exploratory insights with their corrections | 6 Results |
| [02-stacking-and-ensembles.md](02-stacking-and-ensembles.md) | E0+TabICL average, cross-fitted stacking, `ST-tabicl`, `ST-tabicl-only`, `ST-tabdpt-only`, the correction-only head | 5 Models, 6 Results |
| [03-foundation-models.md](03-foundation-models.md) | What tabular foundation models are; TabPFN v2 and 3.5, TabICL, Mitra, TabDPT: size, pretraining data, how we ran them, results | 3 Tabular ML, 5 Models |
| [04-jepa.md](04-jepa.md) | Self-supervision and JEPA; our T-JEPA (E1, E1-z, J1, J1-z); why it added no information; collapse screen; LP-FT and the unfreeze dip; T-JEPA paper; LeJEPA and SIGReg; Graph-JEPA | 3 Tabular ML, 5 Models, Discussion |
| [05-compute.md](05-compute.md) | Measured durations; foundation-model pretraining costs; estimating compute (FLOPs formula, the two-number timing model) | 5 Models, appendix |
| [06-future-work.md](06-future-work.md) | Next steps from first principles and the recommendations table (what / why / how) | 7 Conclusions |
| [07-decisions-log.md](07-decisions-log.md) | Every decision with date, who decided and why; the 3 and 10 December meetings | 4 Data and protocol, appendix |
| [08-data.md](08-data.md) | DEB outputs and input traits; D0; overlap check; the 4 December AmP export; D1 design (on hold); pretraining-scale data sources | 2 DEB, 4 Data and protocol |
| [09-engineering-and-reproducibility.md](09-engineering-and-reproducibility.md) | Training PC, conda envs, Windows fixes, reproducibility rules, scorer, figure pipeline, failures and fixes | 5 Models, appendix |
| [10-data-structure-and-jepa.md](10-data-structure-and-jepa.md) | Tables vs time series vs graphs (same storage, different symmetry); one T-JEPA with an axis per structure; proposed tests (tree columns, growth curves) | 3 Tabular ML, 7 Conclusions |
| [11-sequence-graph-and-bert-lessons.md](11-sequence-graph-and-bert-lessons.md) | How time-series and graph foundation models are built; Chronos, TimesFM, MOMENT and Moirai side by side; lessons from BERT, RoBERTa, ALBERT, SpanBERT, ELECTRA and DeBERTa; whether next-sentence prediction transfers to tables or time series | 3 Tabular ML, 7 Conclusions |
| [12-session-synthesis.md](12-session-synthesis.md) | One-place synthesis of 2–12 December: first principles, every scored arm (what / how / why / reading), analysis findings F1–F10, ideas ledger with why each might or might not work, concepts, decisions; figures in [figures/](figures/) | All chapters (map) |
| [13-tree-arms-and-figures.md](13-tree-arms-and-figures.md) | 13–16 December: relative-mean baseline, correction head on TabICL, tree columns for TabICL (a tie) and a withdrawn leak finding, figure grammar and the `ml-architecture-figures` skill; what next | 6 Results, 5 Models, Discussion |
| [14-session-summary-2-16-dec.md](14-session-summary-2-16-dec.md) | One-page review of the whole session, 2–16 December: bottom line, every arm by information channel, timeline, analyses, ideas with why each might or might not work, tools, learnings, open items | All chapters (map) |
| [references.md](references.md) | Papers, models, datasets and packages, with links, suggested BibTeX keys and how each was verified | Bibliography |

## The story of the session in one page

1. **Setup and baseline (2 Dec).** The Windows training PC was made to run the
   project (`fd0caaa6`, `2692a1f1`). Training runs on the CPU, because at batch
   size 1 the RTX 3090 is about 2.2× slower. E0, Diogo's MLP, was retrained on
   seeds 42–46 and reproduced his checkpoint (`6cf6d5b2`).
2. **T-JEPA as designed adds nothing (2–3 Dec).** E1 feeds a frozen T-JEPA
   embedding z alongside the 34 traits. It ties E0. z is a function of the same
   traits it is pretrained on (ridge R² 0.96–0.97), so it cannot carry new
   information. An anti-collapse screen showed that collapse is real but not the
   bottleneck (`a77694a5`).
3. **A protocol before more runs (3–4 Dec).** A scorer with a paired species
   bootstrap and pre-registered verdicts (`330c88b6`, `6306e28f`). João
   confirmed it himself (`1117d05c`). The test split stays locked.
4. **Outside knowledge wins (4 Dec).** TabICL and TabPFN v2 beat E0 on all 9
   parameters (`d9cd696e`). Every T-JEPA variant (E1-z, J1, J1-rand, and later
   J1-z) ties or loses.
5. **Ruling out the alternatives (5–9 Dec).**
   - Pretraining as initialization (J1-z vs J1-z-rand) helps a little, within
     resolution.
   - Averaging E0 with TabICL ties TabICL.
   - The strong same-table baselines LightGBM and RealMLP tie E0. So TabICL's
     lead comes from outside knowledge, not from a better recipe.
6. **Stacking (10 Dec).**
   - TabICL predictions plus traits → MLP is worse than TabICL: the MLP drifts
     back to E0.
   - TabICL predictions only → MLP ties TabICL: the MLP copies it.
   - The 10 Dec meeting put D1 on hold until more D0 experiments; those
     were done by 16 Dec and João sent the D1 email that day.
7. **Newer foundation models (11 Dec).**
   - TabPFN-3.5 ties TabICL (`25cdebd7`).
   - TabDPT, pretrained on real OpenML tables, runs as `ST-tabdpt-only`.
   - D1 was planned in a side session, with labels from Diogo's
     4 Dec email (`076eb34a`, `8413e6c8`, `f54c776d`).
   - The conceptual work of the session: what JEPA is for, LeJEPA, compute
     estimation, and where new information could come from.
8. **Closing the foundation-model question (12 Dec).**
   - `ST-tabdpt-only` ties TabICL (+0.0124): real-table pretraining brings no
     measurable gain (`3dba45b3`).
   - The TabICL + TabPFN-3.5 average ties TabICL (−0.0065 [−0.0147, +0.0016]):
     the two models' errors don't cancel, so the 20-input stack is not run
     (`9fbc7162` pre-registration, `e37d3e4e` results).
   - A review of 2–11 Dec found no bugs; four doc and reproducibility fixes
     (roadmap, insights corrections, lock files, dashboard headline).
   - Discussion: tables, time series and graphs differ in symmetry, not
     storage; one T-JEPA could carry all three as attention axes
     ([10](10-data-structure-and-jepa.md)).
   - How time-series and graph foundation models are built, and what BERT
     and its variants teach: data beats objective; continue pretraining an
     already-pretrained model rather than starting from scratch; choosing the
     negatives of a pairing task chooses the lesson
     ([11](11-sequence-graph-and-bert-lessons.md)).
   - Diogo's taxonomic 1-NN scored as an arm: 0.50 worse than E0; the tree
     carries information (congener means near E0's level) but one neighbour
     copies its noise, so relatives must be pooled. Everything gathered in one
     synthesis with figures ([12](12-session-synthesis.md)).

**The thread through all of it:** a model can only use information that
reaches it, through its inputs, its training rows or its pretraining.
Re-arranging a model (stacking, unfreezing, another self-supervised objective)
changes how it uses the information it already has; it never adds any. Every
tie in the results log is a re-arrangement; every win brought outside
information. See [01](01-principle-and-results.md#1-the-information-principle).

## Timeline

| Date | What happened | Key commits |
| --- | --- | --- |
| 2 Dec | PC setup and Windows fixes; `run_full` runner; E0 seeds 42–46; E1 runner; anti-collapse research and screen; E1, E1-rand, E1-noreg | `fd0caaa6` → `a319bba1` |
| 3 Dec (morning) | Why E1 trails E0 (noise, redundancy); research notes on pretraining data and joint vs frozen training; scorer and protocol; `deb-tfm` env; trainer hooks and J1 runner; Mitra on Torch 2.6 | `d1110832` → `3d962fc1` |
| 3 Dec (afternoon) | Meeting with Diogo (per-parameter view, E1-z, foundation models; tuning, scaling and synthetic data to think about first); E1-z runner; test lock in the scorer library; masking-screen design (not run) | `9483eddd` → `802fc051` |
| 4 Dec | Protocol confirmed by João; Diogo's new AmP export; batch 1: foundation models, J1-rand gate, E1-z, J1; first figures and dashboard | `1117d05c` → `5cd6aa40` |
| 5 Dec | J1-z and J1-z-rand (batch 2); open questions for Diogo; batch-1 analysis | `8da27863` → `89c1cdc5` |
| 6 Dec | E0+TabICL average; exploratory error breakdown | `b0e707e3` → `bf50ced2` |
| 8–9 Dec | README and diagrams; dashboard architecture; LightGBM and RealMLP baselines; model research and D0/D1 naming | `e2a1a4e5` → `246c8f63` |
| 10 Dec | `ST-tabicl`; TabPFN-3.5 pre-registration; review fixes; exploratory insights; meeting material and dashboard; meeting with Diogo; `ST-tabicl-only` | `df2fab17` → `c7671ec6` |
| 11 Dec | D1 plan (side session), then on hold; TabDPT and the `deb-dpt` env; `TFM-tabpfn35`; `ST-tabdpt-only` features and MLP runs; JEPA, LeJEPA, compute and future-work discussion; these notes | `076eb34a` → `39b5e150` |
| 12 Dec | `ST-tabdpt-only` scored; review and test (no bugs; 4 fixes); insights corrections recomputed; lock files; dashboard headline names ties; TabICL + TabPFN-3.5 average pre-registered and scored (tie); tables vs time series vs graphs; time-series and graph foundation models; lessons from BERT and its variants; taxonomic 1-NN (`BL-taxo1nn`) and TabICL+Taxo1NN pre-registered and scored (both worse); closest-relative facet; synthesis note 12 with figures | `282ee705` → `87f821f5` |
| 13–15 Dec | E0/E1/J1 gradient-flow figure (v1, then v2 generated); `ml-architecture-figures` skill built, merged and installed (agent-skills `e056937`); `BL-relmean`, `TFM-tabicl-taxo` and `ST-tabicl-corr` pre-registered; `BL-relmean` worse than E0, `TabICL+RelMean` worse than TabICL, `ST-tabicl-corr` ties TabICL; review flagged a leave-one-out label leak in the tree columns (columns made out of fold; arm waited for the GPU); D1 email rewritten, not sent | `36f89d4e` → `0f5f3f64` |
| 16 Dec | Leak finding withdrawn: the within-genus anti-correlation is mechanical and survives out of fold; amendment reason corrected before any prediction; `TFM-tabicl-taxo` run and scored: ties TabICL (+0.0070); figures bundle and dashboard through 16 Dec (27 arms); correction head scores epoch 0; notes 01/06/13 updated (note 13 §8) | `4b0ffda5` → `bf5778c0` |

## Corrections made during and after the session

These matter for honest writing. Each is recorded in the note named.

| Claim made in the session | Correction | Note |
| --- | --- | --- |
| TabICL's target enters only in its last (in-context) block | In `tabicl` 2.2.0 the column embedder also sees the target (`col_target_aware: True`) | [03](03-foundation-models.md) |
| TabDPT has 78 M parameters (paper) | Its weights file holds 63,040,624 parameters; unresolved | [03](03-foundation-models.md) |
| The dip at epochs 300–400 is "J1's" | It is J1-z's score; J1's encoder changed almost as much, but its score stayed flat | [04](04-jepa.md) |
| Insights doc (10 Dec): gain vs distance r = −0.25; "every MLP arm overfits"; 61 % of the lead from abj; LightGBM's bias | Rank correlation about zero; smoothed, E0 ends 0.004 above its best; abj already carry 54.5 % of E0's logQ; bias doesn't explain the deficit. The doc now has a corrections section (12 Dec) | [01](01-principle-and-results.md) |
| Early scratch CIs for E1-noreg and E1-rand (3 Dec, before the scorer) | The committed scorer's intervals are the ones to cite | [01](01-principle-and-results.md) |
| "10 DEB parameters" | The network has 10 outputs, converted into 9 scored DEB parameters | [08](08-data.md) |
| LeJEPA saves "about a third" per step | Dropping the teacher pass removes 2 of 8 FLOPs per token: 25 % | [05](05-compute.md) |

## Caveats before citing

- **Read through summaries only:** the T-JEPA paper's compute figures (its
  table and text disagree), LeJEPA's Galaxy10 numbers, and the I-JEPA figures.
  Check the PDFs. [references.md](references.md) marks each source.
- **Not peer-reviewed:** TabICL's 24.5 H100-days comes from a non-peer-reviewed
  report. The original TabICL cost is quoted as both "2 weeks" and "20 days" on
  3 A100s.
- **Weak sources for the meetings:** the 3 Dec decisions came through a side
  session's note; the 10 Dec outcome is known only from João's report. Neither
  records which D0 experiments come before D1.
- **Label calibration:** the ~3,211 outside species carry AmP values, which
  differ from D0's recalibrated targets (logQ 0.374 / 0.383). Any idea that uses
  their parameters on D0 (for example the masked-parameter prior) mixes two
  calibrations. See [06](06-future-work.md).
- **Reproducibility (fixed 12 Dec):** `requirements-tfm-lock.txt` now lists
  `pytabkit` 1.8.0, and `requirements-dpt-lock.txt` records `deb-dpt`. Each run's `report.json` also
  records its package versions. See [09](09-engineering-and-reproducibility.md).
