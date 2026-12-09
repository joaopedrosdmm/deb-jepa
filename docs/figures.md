# Figures and dashboard

One command turns the committed results into a data bundle, ten thesis figures and an
interactive dashboard:

```
conda run -n deb-jepa python -m project_code.report --output results/figures/<YYYY-MM-DD>
```

It writes three folders and refuses an existing output folder:

| Folder | Contents |
|---|---|
| `bundle/` | Tidy CSV tables, `manifest.json` (commit, comparisons used, row counts, self-check) and `bundle.js` for the dashboard |
| `figures/` | Ten figures, each as PNG (300 dpi) and SVG |
| `dashboard/` | `index.html` + `bundle.js`: open the HTML file in a browser, or publish both files as a page. Its first section, "How the arms are wired", draws each scored arm's path (traits, T-JEPA encoder, foundation model, MLP head, log-space average) from the `arms`, `gaps`, `pairwise` and `encoder` tables |

Code: `project_code/report/` (`bundle.py`, `figures.py`, `dashboard/index.html`). Tests:
`tests/test_figures.py`.

## What is a protocol result and what is not

- **Protocol numbers are copied, not recomputed.** Gaps, 95 % intervals, verdicts, per-seed and
  per-parameter logQ come from the committed `results/comparisons/*/comparison.json` files
  (see [evaluation-protocol.md](evaluation-protocol.md)). An arm counts as "better" or "worse"
  only through those files.
- **Per-species views are exploratory.** The bundle rebuilds each run's validation predictions
  with `compare_arms.run_predictions`, averages them over seeds in log space as the scorer does,
  and stops unless the seed-averaged logQ it gets equals the committed value within 1e-9
  (`max_logQ_difference_from_comparisons` in `manifest.json`). Figures 8–10 and the
  dashboard's species explorer and "Where models fail" section are labelled "exploratory, not a
  protocol result": they describe
  where a difference comes from and add no verdicts.
- **Validation only.** The builder refuses comparisons on any other split and only asks for
  validation predictions. The test split appears as species and eligibility counts, nothing
  else.

## The figures

| File | Shows | Source tables |
|---|---|---|
| `01-arm-map` | What each arm feeds the MLP: inputs, encoder, pretraining data, training | `arms` |
| `02-data-overview` | Species per split, share of species with each parameter estimated, missing inputs | `split_counts`, `input_missing` |
| `03-gap-to-e0` | Seed-averaged gap to E0 with the protocol interval, per-seed mean gap, ±0.025 resolution | `gaps` |
| `04-per-seed` | Each seed's logQ and the seed-averaged logQ, against E0's seed range | `per_seed`, `gaps` |
| `05-per-parameter` | Arm − E0 error per DEB parameter | `per_parameter` |
| `06-training-curves` | Validation logQ by epoch for the checkpoint arms (foundation models have no epochs) | `curves` |
| `07-encoder-diagnostics` | J1 / J1-rand joint training (drift, z rank, probe error) and E1 pretraining traces | `encoder` |
| `08-per-species` | Best arm vs E0 per species and by class (exploratory) | `species_errors`, `species` |
| `09-predicted-vs-true` | ln predicted vs ln true per parameter, E0 and the best arm (exploratory) | `species_errors` |
| `10-error-breakdown` | Best single arm − E0 within groups of validation species: class, DEB model type, class in the inputs (own one-hot or `class_other`), distance to the training species (exploratory) | `breakdown` |

Colour marks the arm group and is the same in every figure and in the dashboard: E0 grey,
foundation models blue, same-table T-JEPA orange, random-encoder controls green, averages of
arms (such as E0+TabICL) yellow. The hues pass
the `dataviz` palette validator; every arm is also labelled by name, so colour is never the
only cue.

## Adding an arm

1. Train and score it as usual; commit its comparison against E0 (and any pre-registered pairwise
   comparison) under `results/comparisons/`.
2. Add its run pattern to `configs/arms.json` (already needed for scoring) and a description to
   `configs/arm-descriptions.json` (group, inputs, encoder, pretraining, training; optionally
   `pretrain_traces`). The builder stops if a scored arm has no description.
3. Rerun the command into a new dated folder.

## Error breakdown (`breakdown` table, figure 10, "Where models fail")

Each arm's seed-averaged error is recomputed inside groups of validation species, next to E0's
on the same species, with a 95 % species-bootstrap interval of the difference (2,000 draws,
seed 0, the same draws for every arm). The score inside a group is the mean over parameters
(those with at least one eligible species in the group) of the mean |ln ratio|; over all species
it equals logQ. Groupings:

- **Class** and **DEB model type** (`std`, `abj`, …) from `data/raw/raw_amp_dataset_20261204.csv`;
  levels with fewer than 15 validation species are pooled.
- **Class in the inputs:** whether the species has its own class one-hot or falls in
  `class_other`; not pooled.
- **Distance to the training species:** mean Euclidean distance to the 5 nearest training species
  over the continuous inputs (ab, am, d_V, Wwb, Wwp, Wwi, Ri, T_typical), log-transformed and
  standardized with the training mean and sd; quartile bands.

Averaged arms (`{"average": [...]}` in `configs/arms.json`) are left out when a figure picks the
"best arm", because they contain E0.
