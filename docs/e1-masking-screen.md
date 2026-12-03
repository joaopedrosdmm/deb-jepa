# T-JEPA masking screen: design (not run)

Status, 3 December 2026: design only. Nothing here has been implemented or run.
Tuning the T-JEPA transformer was a "think first" item at the 3 December meeting
with Diogo, and no new training runs until João confirms the evaluation protocol
([evaluation-protocol.md](evaluation-protocol.md)).

## Summary

- E1 masks the 14 input tokens **uniformly at random**, with the T-JEPA paper's
  shares. Nothing in the masks knows that some traits are near-copies of others.
- With correlated traits, uniform masks mostly train the encoder on easy
  questions (predict `Wwp` from `Wwi`), which the MLP already answers from the
  raw traits.
- Two new mask schemes are proposed, each one change on top of the no-reg
  encoder that E1-noreg, J1 and E1-z use:
  - **`block`**: hide whole groups of related traits, so the encoder has to
    predict one group from the others;
  - **`weighted`**: pick life-history traits as targets more often.
- A pretraining-only screen (3 seeds each, training split only) picks at most
  one of them, with a rule fixed below before any result. The winner gets an
  E1-z arm.
- Masking cannot add information: z is still a function of the same 34 traits.
  So the expected effect on E1 (raw traits + z) is below what one validation
  split resolves (about ±0.025). The screen matters for **E1-z**, where z is the
  MLP's only input, and as groundwork for pretraining on the extra AmP species
  ([pretraining-data-options.md](pretraining-data-options.md)), where masks are
  what make rows with missing traits usable.

## 1. Current masking

Code: `sample_masks` in `project_code/jepa/model.py`; shares in
`configs/e1_tjepa_noreg.json`.

| Piece | Setting |
| --- | --- |
| Tokens | 14: `ab`, `am`, `Wwb`, `Wwp`, `Wwi`, `Ri`, `T_typical`, `d_V`, `metamorphosis`, `migrate_T`, and the groups `class_*` (10 columns), `climate_*` (5), `habitat_*` (4), `food_*` (5) |
| Context | 13.6–36.8 % of the tokens: 2–5 tokens, chosen uniformly per species |
| Targets | 4 target masks, each 15.6–62.2 % of the tokens (2–9), chosen uniformly from the tokens outside the context; they may overlap each other, never the context |
| Sizes | Drawn once per optimizer step, shared by the batch (7 steps per epoch, 2,100 steps) |
| Loss | Mean squared error between the predictor's output and the EMA target encoder's representation of each target token; the target encoder sees all 14 tokens |
| z | Mean of the target encoder's 14 output tokens, no masking |

### Already tested

The E1 pretraining screen ([e1-tjepa-design.md](e1-tjepa-design.md#pretraining-screen-anti-collapse-variants))
included one masking change: `context-30-70` (context 30–70 % instead of
13.6–36.8 %). Its raw ⊕ z probe was 0.4852 ± 0.0003, against 0.4834 for the
default and 0.4799 for no-reg, so a larger context alone did not help. It is not
repeated here.

## 2. Proposed variants

All variants start from `configs/e1_tjepa_noreg.json` and change only how the
context and target tokens are chosen. Sizes stay batch-shared, as now, so every
sample in a batch has the same number of context and target tokens and the
existing gather-based encoder and predictor work unchanged.

| Variant | Masks | Why |
| --- | --- | --- |
| `untrained` | no pretraining (the initial no-reg encoder) | reference: what pretraining must beat |
| `noreg` | current uniform masks | control: the encoder E1-z already uses |
| `block` | targets are whole trait blocks (below) | forces cross-block prediction instead of copying a correlated trait |
| `weighted` | uniform context; target tokens drawn with weight 3 for life-history tokens, 1 for the rest | points the representation at the traits that drive the DEB parameters |

### `block`

Proposed blocks over the 14 tokens (to be checked with Diogo):

| Block | Tokens |
| --- | --- |
| size | `Wwb`, `Wwp`, `Wwi` |
| timing and reproduction | `ab`, `am`, `Ri` |
| environment | `T_typical`, `climate`, `habitat`, `food`, `migrate_T` |
| lineage and development | `class`, `metamorphosis`, `d_V` |

Per optimizer step (batch-shared): draw 1 or 2 target blocks uniformly without
replacement; each target block is one target mask (so 1–2 target masks instead
of 4). Per species, the context is a uniformly random 50–100 % of the tokens in
the remaining blocks, at least 2 tokens. With 2,100 steps each block is a target
in about 790 of them.

### `weighted`

Context as now. Each of the 4 target masks keeps its current size, but its
tokens are drawn without replacement from the non-context tokens with
probability proportional to the weight: 3 for `ab`, `am`, `Wwb`, `Wwp`, `Wwi`,
`Ri`, `T_typical`; 1 for the other 7. The weight 3 is fixed here, not tuned.
It uses domain knowledge about which traits matter, so it must not be adjusted
after seeing results.

## 3. Screen protocol

Runner: `project_code/train/run_e1_screen.py` with `--config
configs/e1_tjepa_noreg.json` and the new variants. Everything uses the **training
split only**; validation is not read.

- Seeds 42–44, 300 epochs, CPU, one thread, the existing diagnostics every 25
  epochs.
- `untrained` and `noreg` are rerun on the new commit (not taken from the
  2 December screen), so all four variants share one code version.
- 12 runs. The 2 December screen runs took 22–27 min each with 5 in parallel,
  so about 50–75 min of wall time.

**Selection rule, fixed before any result.** The primary score is the 5-fold
ridge probe from **z alone** to the transformed DEB targets (`probe_z`), because
z is all the E1-z head sees. (The 2 December screen used `probe_raw_z` because
E1 fed raw ⊕ z; that is reported here too.) A variant earns a 5-seed downstream
arm only if its mean `probe_z` over seeds 42–44 is below the `noreg` mean by more
than twice the larger of the two seed standard deviations. If both qualify, only
the lower goes forward. If neither qualifies, the masking question is closed for
the same-table data: no downstream arm.

Limit already seen in the 2 December screen: a linear probe ranked E1 above
E1-rand correctly but overstated z against E0, because it cannot see what the
nonlinear MLP extracts. The probe can select among encoders; only the downstream
arm says whether z helps.

## 4. Downstream arm for the winner

- Arm `E1-z-<variant>`: pretrain the winning variant for seeds 42–46, then the
  E1-z recipe on its z (`run_e1z`). Needs one change: `run_e1z` takes its
  encoder from a pretraining config instead of loading E1-noreg's (or `run_e1`
  gains a pretraining-only mode whose encoders `run_e1z` loads).
- Comparisons under the protocol rule: `E1-z-<variant>` against `E1-z`
  (reference `E1-z`: did the masks help z?) and against E0.
- Cost: about 5 min of pretraining plus about 1 h downstream per seed; five seeds
  in parallel, about 1.1 h.

## 5. Implementation sketch

- `sample_masks(..., scheme="uniform", blocks=None, weights=None)`. The
  `uniform` path must consume the generator exactly as today, so E1, E1-noreg,
  J1 and E1-z stay reproducible.
- `block`: blocks given as token indices from `token_groups`; config key
  `pretrain.mask = {"scheme": "block", "blocks": [...], "target_blocks": [1, 2],
  "context_share": [0.5, 1.0]}`.
- `weighted`: Gumbel top-k over the non-context tokens with log weights; config
  `pretrain.mask = {"scheme": "weighted", "weights": {"ab": 3, ...}}`.
- Screen: new `VARIANTS` entries in `run_e1_screen.py`.
- Tests:
  - uniform masks bit-identical to the current code for fixed seeds;
  - targets never overlap the context, under every scheme;
  - `block` targets are exactly whole blocks;
  - `weighted` target frequencies match the weights within a tolerance over many
    draws;
  - a 2-epoch screen smoke run per variant.

## 6. Missing traits (later)

Pretraining on the 3,211 extra AmP species needs masks that never put a missing
token in the context or the targets. That design is in
[pretraining-data-options.md §3](pretraining-data-options.md#3-missing-traits-what-the-code-would-need).
It combines with either scheme here: missing tokens are removed from the pool
before blocks or weights are applied. It waits for Diogo to confirm that those
species' data are valid.

## 7. Decisions for João and Diogo

1. Are the four blocks biologically sensible, or should size and timing be
   split differently?
2. Are the life-history weights (3 vs 1) acceptable as pre-registered domain
   knowledge?
3. Select on `probe_z` (for E1-z) as proposed, or on `probe_raw_z` (for E1)?
4. Run the screen now, after the first batch of the protocol runs, or only
   together with the extra-species pretraining?
