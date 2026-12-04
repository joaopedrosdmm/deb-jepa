# Figures and dashboard

One command turns the committed results into a data bundle, nine thesis figures and an
interactive dashboard:

```
conda run -n deb-jepa python -m project_code.report --output results/figures/<YYYY-MM-DD>
```

It writes three folders and refuses an existing output folder:

| Folder | Contents |
|---|---|
| `bundle/` | Tidy CSV tables, `manifest.json` (commit, comparisons used, row counts, self-check) and `bundle.js` for the dashboard |
| `figures/` | Nine figures, each as PNG (300 dpi) and SVG |
| `dashboard/` | `index.html` + `bundle.js`: open the HTML file in a browser, or publish both files as a page |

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
  (`max_logQ_difference_from_comparisons` in `manifest.json`). Figures 8 and 9 and the
  dashboard's species explorer are labelled "exploratory, not a protocol result": they describe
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

Colour marks the arm group and is the same in every figure and in the dashboard: E0 grey,
foundation models blue, same-table T-JEPA orange, random-encoder controls green. The hues pass
the `dataviz` palette validator; every arm is also labelled by name, so colour is never the
only cue.

## Adding an arm

1. Train and score it as usual; commit its comparison against E0 (and any pre-registered pairwise
   comparison) under `results/comparisons/`.
2. Add its run pattern to `configs/arms.json` (already needed for scoring) and a description to
   `configs/arm-descriptions.json` (group, inputs, encoder, pretraining, training; optionally
   `pretrain_traces`). The builder stops if a scored arm has no description.
3. Rerun the command into a new dated folder.
