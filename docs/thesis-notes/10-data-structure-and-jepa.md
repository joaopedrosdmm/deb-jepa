# 10 — Tables, time series and graphs: structure, and one JEPA for all three

**Purpose.** The 12 December discussion: why a table, a time series and a graph
differ even though all can be stored as tables, and how one T-JEPA could
handle all three. Ideas and a proposed test order; nothing here is built or
run.
**Thesis chapters.** 3 (Tabular ML: inductive biases), 7 (Conclusions and
future work); background for the cross-domain encoder in
[06-future-work.md](06-future-work.md).
**Sources.** The 12 December session; this repo's results
([01](01-principle-and-results.md)); the papers in [references.md](references.md).
Models named below are cited from memory and marked so. Follow-up:
how time-series and graph foundation models are built, and lessons from BERT,
in [11-sequence-graph-and-bert-lessons.md](11-sequence-graph-and-bert-lessons.md).

## 1. Same storage, different structure

### Why

The question was: aren't time series and plots just tables on x and y? As
storage, yes: anything can be written as rows and columns. What differs is
which rearrangements of the rows lose nothing. That symmetry is what a model
can exploit, and it decides which model family fits.

### What

| Data | As a table | What the row layout hides | Rearrangement that loses nothing |
| --- | --- | --- | --- |
| Plain table (our species traits) | rows × columns | nothing | any reordering of rows (rows exchangeable) |
| Plot of y against x | two columns | nothing: a picture of a two-column table | any reordering |
| Time series (stocks, machine sensors) | time, value(s) | order: row t depends on t−1, t−2, … | none along time; shuffling destroys the signal |
| Graph (phylogeny, molecules) | a node table and an edge table | links: a node's meaning depends on its neighbours, which are other rows | relabelling nodes, if edges are relabelled with them |

### Consequences for models

- **Tabular foundation models** (TabICL, TabPFN, TabDPT) assume exchangeable
  rows: their output does not change if training rows are reordered. Right for
  species; wrong for a raw time series, where order is the signal.
- **Time-series foundation models** build order in: windows of recent values,
  trends, seasons, lags (Chronos, TimesFM, Moirai; from memory, unverified).
- **Graph models** pass information along edges.
- **The bridge:** lag features turn a time series into a table (row "time t",
  columns value at t−1, t−7, rolling means, calendar features; target t+1).
  Rows then become close enough to exchangeable for LightGBM or TabPFN; this is
  how TabPFN is applied to forecasting (TabPFN-TS, from memory).
- **Evaluation changes with structure.** Time series need splits that cut
  forward in time; a random split leaks the future. Graphs need splits that
  respect neighbourhoods, which is the same issue as our same-binomial overlap
  check ([08-data.md](08-data.md)).

### Reading for this thesis

Species are not fully exchangeable either: they are related through the
family tree. Distance to the nearest training species predicts error
(Pearson 0.45, Spearman 0.28 with E0's per-species error;
[insights-2026-12-10.md](../insights-2026-12-10.md), corrections section).
Species tables sit between a plain table and a graph.

## 2. One T-JEPA for tables, time series and graphs

### Why

João's goal is a framework that also works for stocks and sensor data, and
the thesis data carry a tree. The question is how T-JEPA could take all three
structures.

### How (from first principles)

T-JEPA turns cells into tokens, hides some, and predicts the encoder's
representation of the hidden ones. Three design choices carry the structure:

1. **What a token carries:** column identity and value, plus a time position
   or a graph position when the data have one.
2. **Which tokens attend to which:** the axes along which information flows.
3. **What is hidden:** the masking pattern defines the prediction task, so it
   is the structure the model learns.

| Data | Token | Attention | Hidden (the JEPA task) |
| --- | --- | --- | --- |
| Table (current T-JEPA) | column + value | within the row | random cells of a row: how traits co-vary |
| Time series | column + value + time position (often a window per token) | the same variable's past; other variables at the same time | the next block: forecasting in representation space |
| Graph (phylogeny) | species' traits + position in the tree | relatives, along the edges | a whole species, predicted from its relatives (Graph-JEPA's task) |

**Combined design:** one encoder with separate attention steps per axis:
within the row, then along time, then along graph edges. Each dataset switches
on only the axes it has, and the masking rule follows the axes. TabICL already
attends in separate steps (columns, then rows), so this is the same kind of
architecture with more steps. LeJEPA's loss (one encoder, SIGReg, no teacher;
[04-jepa.md](04-jepa.md)) would keep the training recipe simple across domains.

### What it can and cannot add

The information principle ([01](01-principle-and-results.md)) applies: a new
axis helps only if data on that axis reaches the model.

| Axis | New information for DEB? | Status |
| --- | --- | --- |
| Graph (phylogeny) | Yes: the tree is not in the 34 traits, and relatedness predicts error | Worth testing |
| Time | Not in the 34 traits. DEB parameters are fitted from growth curves (length or weight against age); if AmP's curve data can be exported per species, a time axis would bring new data | Question for Diogo |
| Time (stocks, sensors) | The core of those domains | Part of the cross-domain plan ([06](06-future-work.md)) |

### Proposed order (cheapest evidence first)

1. **Tree as plain columns:** add taxonomy columns or phylogenetic
   eigenvectors to TabICL and score as usual (pre-registered). If TabICL cannot
   use the tree, a tree-aware T-JEPA is unlikely to. Minutes on the GPU once
   the tree is built.
2. **Growth curves:** ask Diogo whether AmP's uni-variate data (growth curves)
   can be exported per species.
3. **Only if 1 or 2 helps:** add the graph (or time) axis to T-JEPA and
   pretrain it on outside species too, with the LeJEPA loss.

**Hinsight:** a JEPA learns whatever task its masking pattern defines. Hiding
random cells teaches co-variation; hiding the future teaches dynamics; hiding
a species teaches resemblance to relatives. Combining the three is mostly a
choice of what to hide and which neighbours to show, and it pays only when
those neighbours carry information the model lacked.
