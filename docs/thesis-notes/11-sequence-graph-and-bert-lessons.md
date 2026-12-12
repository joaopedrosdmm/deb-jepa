# 11 — Beyond tables: time-series and graph foundation models, and lessons from BERT

**Purpose.** The end of the 12 December discussion: how foundation models for
time series and graphs are built, what four time-series architectures look
like, what the BERT family of language models teaches about self-supervised
pretraining, and whether a "next sentence prediction" task has a useful
equivalent for tables or time series. Ideas only; nothing here was built or run.
**Thesis chapters.** 3 (Tabular ML: self-supervision and inductive biases),
7 (Conclusions and future work); background for the cross-domain encoder in
[06-future-work.md §8](06-future-work.md) and the combined T-JEPA in
[10-data-structure-and-jepa.md](10-data-structure-and-jepa.md).
**Sources.** The 12 December session. Every model's details below come from
memory **[memory]**. The paper titles and arXiv numbers in the
[references](#references) were checked against the arXiv API on 12 December;
the content (sizes, data, losses) was not. Check each figure against its paper
before citing.

---

## 1. The common recipe for a foundation model

**Why.** We asked whether the TabICL story (one pretrained model that
conditions on a new dataset) exists for time series and graphs. It does for
time series and only partly for graphs. The reason is one step of the recipe.

**How.** Every foundation model follows three steps:

1. **A shared vocabulary.** Map very different datasets into one space without
   losing their meaning.
2. **A huge mixed corpus and a self-supervised or synthetic task.** Predict the
   next piece, fill in hidden pieces, or learn from generated data.
3. **Zero-shot use.** Condition on the new data instead of retraining.

Step 1 decides how mature a field's foundation models are.

**What.**

| | Tables | Time series | Graphs |
|---|---|---|---|
| Shared vocabulary | cell values; columns encoded from position or statistics | scaled values, or patches of them | none natural: text descriptions, pure structure, or one domain |
| Main training signal | synthetic tables from random causal models (TabPFN, TabICL) or real tables (TabDPT) | next-patch or masked-patch prediction on real plus synthetic series | masking or contrast within one domain |
| Maturity | strong | strong (Chronos, TimesFM, Moirai, MOMENT) | strong only within one domain (molecules, materials, knowledge graphs) |

**Hinsight.** A foundation model is possible exactly when many datasets can be
mapped into one shared space without losing their meaning. Numbers in a
sequence map easily after rescaling. Table columns map with more effort. Graph
nodes map only through text or pure structure.

---

## 2. Time-series foundation models

### Why

Stocks and machine sensors, João's other target domains, are time series. Any
cross-domain encoder would compete with these models there.

### How they are built **[memory]**

| Step | What is done | Examples |
|---|---|---|
| 1. Normalise each series | Divide by its mean or scale, so units disappear | all of them |
| 2. Make tokens | Cut the series into **patches** of consecutive points, or **quantise** each value into one of a fixed set of bins (like words) | TimesFM, Moirai and MOMENT use patches; Chronos uses about 4,000 bins |
| 3. Choose the task | **Predict the next patch** (like next-word prediction) or **reconstruct hidden patches** | TimesFM and Chronos predict next; MOMENT and Moirai mask |
| 4. Predict uncertainty | Output quantiles or a probability distribution, not one number | Chronos, Moirai, Lag-Llama |
| 5. Data | Billions of points from energy, traffic, retail, weather and web traffic, plus **synthetic series** from random trend, season and noise generators | Moirai's LOTSA collection; Chronos's KernelSynth generator |

Most models treat each variable separately ("channel independence"). Moirai
instead puts all variables into one sequence, tagged by variable, so attention
can cross between them.

**The bridge to tables.** TabPFN-TS shows that a tabular foundation model can
forecast well once time is turned into columns: the value at *t−1*, *t−7*,
rolling means and calendar features (the lag-feature bridge of
[note 10](10-data-structure-and-jepa.md)).

### Four architectures **[memory]**

Two pipelines that **predict what comes next**:

```text
Chronos (Amazon)                        TimesFM (Google)
context window                          context window
  → mean scaling                          → normalise, cut 32-point patches
  → quantise: value = 1 of ~4,096 bins    → residual-MLP embedding + position
  → T5 encoder–decoder (unchanged LM)     → decoder-only causal transformer
  → softmax over bins, cross-entropy      → MLP head: next 128 points, MSE
  → sample many paths → quantiles         → point forecast, few steps
```

Two pipelines that **hide patches and fill them in**:

```text
MOMENT (CMU)                            Moirai (Salesforce)
fixed window, 512 values, one channel   all variables, any length, one sequence
  → RevIN, 64 patches of 8                → patch size chosen by frequency (8–128)
  → mask random patches ([MASK] vector)   → mask the FUTURE patches + variate IDs
  → T5 encoder only                       → any-variate encoder
  → linear head rebuilds values, MSE      → mixture-distribution head, likelihood
  → reused: forecast, classify, impute    → probabilistic forecast
```

| | Chronos | TimesFM | MOMENT | Moirai |
|---|---|---|---|---|
| Token | one value turned into a bin | patch of 32 points | patch of 8 | patch of 8–128 |
| Transformer | encoder–decoder | decoder only | encoder only | encoder only |
| What is hidden or predicted | the next token | the next patch | random patches | the future patches |
| Loss | cross-entropy | MSE | MSE | likelihood of a distribution |
| Multiple variables | separately | separately | separately | one shared sequence |
| Output | sampled paths, giving quantiles | one number per point | rebuilt values or features | a distribution per point |

The four designs differ mostly in **two choices**:

- **What a token is.** Patches keep sequences short enough for attention and
  give each token local shape, which a single value cannot carry.
- **What gets hidden.** The next step, random gaps or the future. The hiding
  pattern defines the task the model ends up good at: MOMENT learns general
  structure, Moirai learns to forecast.

### Where a JEPA fits

All four predict **values** (bins, points or distributions); none predicts
**representations**. A time-series JEPA would keep the MOMENT/Moirai layout
and change only the target: the hidden patches go through an encoder too, and
the model predicts those *embeddings*.

The case for JEPA is stronger here than for tables. One table cell is already a
meaningful quantity, so predicting its value wastes little
([04-jepa.md](04-jepa.md); this is why value prediction works for TabDPT). A
patch of 32 noisy sensor readings is mostly unpredictable jitter, which a value
loss forces the model to spend capacity on. So the time axis is the most
promising place for JEPA in the combined T-JEPA of
[note 10](10-data-structure-and-jepa.md).

---

## 3. Graph foundation models

**Why.** The family tree is the graph in our problem, and Graph-JEPA is on the
future-work list ([04-jepa.md §8](04-jepa.md)).

**How.** Graphs share no vocabulary: one graph's nodes are atoms with charges,
another's are papers with text, another's are species with traits, and sizes
and shapes vary enormously. The field works around this in four ways
**[memory]**:

| Strategy | Idea | Examples |
|---|---|---|
| Stay in one domain | Domains whose nodes already share a vocabulary | Self-supervised GNN pretraining on millions of molecules (Hu et al. 2019; GraphMAE) |
| Make node features universal with text | Describe every node in words and embed the text with a language model | One-for-All (OFA) |
| Use structure only | Learn relative patterns that carry across graphs, ignoring node identity | ULTRA, for knowledge graphs: zero-shot on new graphs |
| Self-supervised tasks | Mask node features or subgraphs, or contrast augmented views | GraphMAE, GraphCL, Graph-JEPA |

**What it means for the thesis.** We do not need a graph foundation model: we
have one tree in one domain. Tree features as columns for TabICL, or a
Graph-JEPA trained on that tree, fit the situation
([note 10](10-data-structure-and-jepa.md), proposed order).

---

## 4. Lessons from BERT and its variants

### Why

The BERT family is the largest worked example of what we attempted: pretrain
an encoder by hiding parts of the input, then fine-tune on a small labelled
task. Most of its lessons carry over.

### What each variant changed and taught **[memory]**

| Model | What changed | What it taught | Lesson for us |
|---|---|---|---|
| **BERT** (2018) | Hide 15 % of words and predict them; plus next sentence prediction (NSP) | Self-supervised pretraining, then fine-tuning the whole model, beat task-specific designs | The pattern our T-JEPA, TabDPT and MOMENT all follow |
| **RoBERTa** (2019) | Same architecture; about 10× more data, longer training, bigger batches, a new mask each epoch, NSP dropped | BERT was badly under-trained: **data and training length mattered more than the objective**, and NSP added nothing | Same as the information principle: reworking the objective on the same data gains little; new data (D1) is the lever |
| **ALBERT** | Weights shared across layers; NSP replaced by sentence-order prediction | Parameter count can shrink a lot; an auxiliary task helps only if it is hard | Small models are fine; a pretraining task that is too easy teaches nothing |
| **SpanBERT** | Hide whole spans, not scattered words | Scattered masks can be filled in from neighbours; spans force real understanding | Hide **groups**: all maturity traits together, a stretch of time, a branch of the tree |
| **ELECTRA** | A small model swaps some words; the main model judges **every** word as original or replaced | Learning from all tokens instead of 15 % was several times more compute-efficient | With small data, get signal from every cell. On tables this already exists: VIME's "which cells were corrupted?" task |
| **DeBERTa** | Each word's content and position are represented and attended to separately | Mixing "what" and "where" in one vector loses information | For a table encoder, keep a cell's value and its column's identity separate: key for the cross-domain encoder, whose columns change between tables |

### Two practical lessons beyond architecture

**1. Fine-tuning on small data is unstable** (Mosbach et al. 2020; Zhang et
al. 2020). With a few thousand examples, many fine-tuning runs fail. The
fixes: a learning-rate warm-up and then a low rate, re-initialising the top
layers, training longer than the defaults, and several seeds with the spread
reported. That is our setting (1,647 species), the toolkit to use if TabICL is
unfrozen, and it explains why J1 needed LP-FT and a learning rate 10× below
the head's ([04-jepa.md §5](04-jepa.md)).

**2. "Don't stop pretraining"** (Gururangan et al. 2020). Continuing the
self-supervised training of an *already pretrained* model on in-domain,
unlabelled text gave consistent gains, even with small in-domain corpora. This
sheds light on E1: E1 pretrained **from scratch** on the same 1,647 species, so
it could only rediscover what the MLP already saw. The BERT recipe starts
broad and *adapts*. Our equivalent: take TabICL or TabDPT, continue its
pretraining on species tables (D1 plus outside species, unlabelled), then
fine-tune. It combines what worked here (a large pretrained model) with new
data.

### What tables already tried

BERT-style masking on tables has a history: TabTransformer, SAINT, VIME; TaBERT
and TAPAS for tables mixed with text. Gains over gradient-boosted trees were
mostly modest ([references §4](references.md)). The large step came from
in-context models trained on many tables (TabPFN, TabICL). Masked pretraining
on one table has rarely paid off, which matches E1.

**Hinsight.** Each big gain in the BERT family came from more or better
training signal, not from a cleverer objective on the same data: RoBERTa added
data and time, ELECTRA got signal from every token, continued pretraining
brought in domain text. On D0 every rearrangement tied for the same reason.

---

## 5. Next sentence prediction: does it transfer?

### Why NSP failed, and what fixed it

- **NSP:** given sentences A and B, is B the real next sentence or a random
  one from another document? RoBERTa found that removing it did not hurt.
- **The cause was a shortcut.** A random B usually comes from another topic,
  so the model could answer by matching topics without learning how sentences
  connect.
- **ALBERT's fix, sentence-order prediction:** both sentences always come
  from the same document; the task is only whether their order was swapped.
  Topic cannot give the answer away.

**General rule:** a "do these belong together?" task teaches whatever separates
the positive pairs from the negatives. With easy negatives, it teaches a
shortcut.

### Time series: yes, and it already exists

| Version | Task | Shortcut risk | Fix |
|---|---|---|---|
| NSP-like | Does window B follow window A? | B from another series differs in scale, level or noise: the model learns "same series?" instead of dynamics | Negatives from the **same series at another time** |
| Order-prediction-like | Are two adjacent windows in the right order? | Low: both always come from the same series | Good default for a binary task |
| **Latent version (strongest)** | Predict the *embedding* of the next window, against negatives | — | This is **CPC** (contrastive predictive coding); TS2Vec and TNC are relatives. Remove the negatives and add anti-collapse terms, and it becomes a **JEPA that predicts the future** |

### Tables: no "next row", but "belong together" works

Species rows are exchangeable, so "next row" means nothing. What can work:

| Version | Task | Shortcut risk | Fix for our data |
|---|---|---|---|
| Same row? | Split one species' traits in two groups; is group B from the same species? (SCARF-like) | A random species differs in body size, so size alone answers | Negatives from **close relatives** (same genus or family) |
| Related species? | Are these two species sisters on the tree? | Size and class give it away | Compare against cousins, not strangers; close to link prediction in Graph-JEPA |
| Plausible parameters? | Is this DEB parameter vector real, or was one parameter swapped in from another species? | Low if swapped values come from similar species | ELECTRA-style; the discriminator version of the masked-parameter prior ([06-future-work.md §3](06-future-work.md)) |
| Same table? (cross-domain) | Do two columns come from the same dataset? | Units and scale give it away | Normalise columns first; useful only for the cross-domain encoder |

### What it means here

- **On D0 alone: not worth it.** A pairing task on the same 1,647 species adds
  no information and gives one bit per pair, sparser than masking every cell.
- **With the family tree:** "sister or cousin?" with close-relative negatives
  is a cheap, meaningful pretraining task, because the tree carries
  information the 34 traits lack. It belongs to the phylogeny step.
- **For time series:** the latent next-window version is the combined T-JEPA's
  time axis.

**Hinsight.** Contrastive and pairing tasks never learn "the truth" directly;
they learn whatever difference separates positives from negatives, so
choosing the negatives is choosing the lesson. Random negatives teach coarse
features the model mostly knows already (topic, scale, body size). Negatives
that differ only in the detail you care about force the model to learn it.

---

## 6. What to carry forward

None of these is pre-registered or scheduled; they refine items already in
[06-future-work.md §11](06-future-work.md).

| Idea | Source | Where it applies | Status |
|---|---|---|---|
| Continued self-supervised pretraining of TabICL or TabDPT on species tables, then fine-tuning | "Don't stop pretraining" | A new route between "fine-tune TabICL" and D1 | candidate, not in the recommendations table |
| Fine-tuning toolkit for small data (warm-up, low rate, re-initialised top layers, several seeds) | BERT fine-tuning studies | Any unfreezing of TabICL; LP-FT | use when unfreezing |
| Hide groups, not scattered cells | SpanBERT; MAE-style masking | Masked-parameter prior; T-JEPA masks | design choice |
| Signal from every cell (replaced-cell detection) | ELECTRA; VIME | Pretraining on outside species | candidate |
| Close-relative negatives | ALBERT's order task; the NSP failure | Phylogeny step | candidate |
| Separate value and column identity | DeBERTa | Cross-domain, column-agnostic encoder | design choice |
| Predict future patch embeddings (time-series JEPA) | CPC; MOMENT/Moirai layout | Time axis of the combined T-JEPA | design choice |

---

## References

Titles and arXiv numbers checked against the arXiv API on 12 December 2026;
content from memory. BibTeX keys follow `firstauthorYEARword`.

| Paper | arXiv | Key |
|---|---|---|
| Devlin et al. 2018, BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | https://arxiv.org/abs/1810.04805 | `devlin2019bert` |
| Liu et al. 2019, RoBERTa: A Robustly Optimized BERT Pretraining Approach | https://arxiv.org/abs/1907.11692 | `liu2019roberta` |
| Lan et al. 2019, ALBERT: A Lite BERT for Self-supervised Learning of Language Representations | https://arxiv.org/abs/1909.11942 | `lan2020albert` |
| Joshi et al. 2019, SpanBERT: Improving Pre-training by Representing and Predicting Spans | https://arxiv.org/abs/1907.10529 | `joshi2020spanbert` |
| Clark et al. 2020, ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators | https://arxiv.org/abs/2003.10555 | `clark2020electra` |
| He et al. 2020, DeBERTa: Decoding-enhanced BERT with Disentangled Attention | https://arxiv.org/abs/2006.03654 | `he2021deberta` |
| He et al. 2021, DeBERTaV3 (ELECTRA-style pretraining) | https://arxiv.org/abs/2111.09543 | `he2023debertav3` |
| Gururangan et al. 2020, Don't Stop Pretraining: Adapt Language Models to Domains and Tasks | https://arxiv.org/abs/2004.10964 | `gururangan2020dontstop` |
| Mosbach et al. 2020, On the Stability of Fine-tuning BERT | https://arxiv.org/abs/2006.04884 | `mosbach2021stability` |
| Zhang et al. 2020, Revisiting Few-sample BERT Fine-tuning | https://arxiv.org/abs/2006.05987 | `zhang2021revisiting` |
| Ansari et al. 2024, Chronos: Learning the Language of Time Series | https://arxiv.org/abs/2403.07815 | `ansari2024chronos` |
| Das et al. 2023, A decoder-only foundation model for time-series forecasting (TimesFM) | https://arxiv.org/abs/2310.10688 | `das2024timesfm` |
| Goswami et al. 2024, MOMENT: A Family of Open Time-series Foundation Models | https://arxiv.org/abs/2402.03885 | `goswami2024moment` |
| Woo et al. 2024, Unified Training of Universal Time Series Forecasting Transformers (Moirai) | https://arxiv.org/abs/2402.02592 | `woo2024moirai` |
| Rasul et al. 2023, Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting | https://arxiv.org/abs/2310.08278 | `rasul2023lagllama` |
| Hoo et al. 2025, From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting (TabPFN-TS) | https://arxiv.org/abs/2501.02945 | `hoo2025tabpfnts` |
| van den Oord et al. 2018, Representation Learning with Contrastive Predictive Coding | https://arxiv.org/abs/1807.03748 | `oord2018cpc` |
| Yue et al. 2021, TS2Vec: Towards Universal Representation of Time Series | https://arxiv.org/abs/2106.10466 | `yue2022ts2vec` |
| Tonekaboni et al. 2021, Temporal Neighborhood Coding | https://arxiv.org/abs/2106.00750 | `tonekaboni2021tnc` |
| Hu et al. 2019, Strategies for Pre-training Graph Neural Networks | https://arxiv.org/abs/1905.12265 | `hu2020strategies` |
| Hou et al. 2022, GraphMAE: Self-Supervised Masked Graph Autoencoders | https://arxiv.org/abs/2205.10803 | `hou2022graphmae` |
| You et al. 2020, Graph Contrastive Learning with Augmentations (GraphCL) | https://arxiv.org/abs/2010.13902 | `you2020graphcl` |
| Liu et al. 2023, One for All: Towards Training One Graph Model for All Classification Tasks | https://arxiv.org/abs/2310.00149 | `liu2024oneforall` |
| Galkin et al. 2023, Towards Foundation Models for Knowledge Graph Reasoning (ULTRA) | https://arxiv.org/abs/2310.04562 | `galkin2024ultra` |

Not looked up: VIME (Yoon et al., NeurIPS 2020), TaBERT, TAPAS. Years in the
table are arXiv first-submission years; venue years (used in the keys) may
differ and must be checked.
