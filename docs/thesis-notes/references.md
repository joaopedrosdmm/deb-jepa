# References cited in the 2–11 December 2026 session

**Purpose.** One list of every paper, model, dataset, package and URL that the
working session of 2–11 December 2026 cited, with what the project uses it for,
a suggested BibTeX key, and how far it was checked. Meant as the starting point
for the thesis bibliography; it is not the bibliography.

**Thesis chapter.** All chapters; mainly 2 (background), 3 (methods), 5–6
(results and discussion) and 7 (future work).

**Sources.** Session transcript of 2–11 December 2026 (extraction notes 1–6,
outside the repo); [pretraining-data-options.md](../pretraining-data-options.md),
[e1-anticollapse-research.md](../e1-anticollapse-research.md) and
[next-steps.md](../next-steps.md) for URLs and reading labels. Related notes:
[06-future-work.md](06-future-work.md), [07-decisions-log.md](07-decisions-log.md).

**"Verified?" column.**
- **read**: full text or code read in the session, by Claude or a research
  subagent, with specific sections, tables or files cited (the repo notes label
  these [paper] / [code]). Subagent reading is noted.
- **summary**: abstract, leaderboard, vendor page or a subagent's summary only;
  figures need checking against the source before quoting.
- **memory**: named from model knowledge; no source fetched in the session.
  Authors, year and venue in such rows must be checked.
- **used**: software or weights installed and run in the project (versions are
  the ones run).

BibTeX keys follow `firstauthorYEARword`. Venue and year marked "?" are
uncertain.

---

## 1. JEPA and self-supervised learning

| Title / authors / year / venue | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| T-JEPA: Augmentation-free self-supervised learning for tabular data. Thimonier et al., ICLR 2025 | https://arxiv.org/abs/2410.05016 ; poster https://iclr.cc/virtual/2025/poster/28793 | The method of arms E1/J1 (14 trait tokens, EMA target encoder, [REG] token); hyperparameters from its launch script | `thimonier2025tjepa` | read (subagent, Table 11, §3, §5.2, App. D/H); training-cost figures via summary only; dataset count inconsistent (7 listed, 77 claimed) |
| T-JEPA official code, jose-melo/t-jepa @ `98dda991` | https://github.com/jose-melo/t-jepa | Checked against the paper (code differs on [REG] handling); no released checkpoints | — (cite as software) | read (code, toy batch run) |
| Drive vs. Decay: on the training dynamics of JEPAs. De Melo Costa et al., NeurIPS 2026 | https://arxiv.org/abs/2610.02344 | Low context share and collapse; source of ResidualPred (screen variant `residual-pred`) | `demelocosta2026drive` | read (partial, subagent) |
| I-JEPA: Self-supervised learning from images with a joint-embedding predictive architecture. Assran et al., ICCV 2023 | https://arxiv.org/abs/2301.08243 | Origin of JEPA; large semantic target blocks motivate the `block` masking variant | `assran2023ijepa` | read (subagent, anti-collapse note); compute figure (ViT-H < 72 h on 16 A100) from memory |
| LeJEPA: provable and scalable self-supervised learning without the heuristics. Balestriero & LeCun, 2025 (arXiv) | https://arxiv.org/abs/2511.08544 | SIGReg (screen variant `sigreg`); proposed basis of a cross-domain encoder | `balestriero2025lejepa` | read (§4.2, §5, §6.3 by subagent); some figures via summary; title from memory |
| Graph-JEPA: joint-embedding predictive architectures for graph-level representation learning. Skenderi et al., TMLR 2025 | https://arxiv.org/abs/2309.16014 | Future work: JEPA on the phylogenetic tree | `skenderi2025graphjepa` | summary (speed claims are the authors') |
| HP-JEPA (title not recorded), 2026 | https://arxiv.org/pdf/2608.00491 | Named in the 11 December discussion of JEPA variants | `hpjepa2026` | summary (URL only) |
| Predict, Cluster, Refine (JEPA variant), 2025 | https://arxiv.org/pdf/2502.01684v4 | Named in the JEPA survey of 11 December | `pcr2025` | summary (URL only) |
| Spiking JEPA for dynamic graphs, 2026 | https://arxiv.org/pdf/2607.18412 | Named in the graph-JEPA discussion | `spikingjepa2026` | summary (URL only) |
| Var-JEPA. Gögl & Yau, ICML 2026 | https://arxiv.org/abs/2603.20111 | Frozen T-JEPA embeddings gain ≤ 0.009; T-JEPA collapse on Covertype | `gogl2026varjepa` | read (subagent) |
| A JEPA recipe for tabular foundation models. Jeon et al., 2026 | https://arxiv.org/abs/2609.25541 | JEPA term trailed a value-only arm on 147 datasets | `jeon2026jepatabular` | summary (abstract) |
| When does self-supervised pretraining help tabular models? 2026 | https://arxiv.org/abs/2608.24381 | Weak support for SSL gains at small scale | `ssltabular2026when` | summary (not verified) |
| VICReg: variance-invariance-covariance regularization. Bardes, Ponce & LeCun, ICLR 2022 | https://arxiv.org/abs/2105.04906 | Screen variant `vicreg` | `bardes2022vicreg` | read (subagent) |
| RankMe: assessing the downstream performance of pretrained SSL representations by their rank. Garrido et al., ICML 2023 | https://arxiv.org/abs/2210.02885 | Effective-rank diagnostic of z | `garrido2023rankme` | summary (abstract) |
| Vision transformers need registers. Darcet et al., ICLR 2024 | https://arxiv.org/abs/2309.16588 | Background for the [REG] token hypothesis | `darcet2024registers` | read (subagent) |
| BYOL. Grill et al., NeurIPS 2020 | https://arxiv.org/abs/2006.07733 | EMA teacher; nearest JEPA form for TabDPT-like row tokens | `grill2020byol` | read (subagent) |
| DINO. Caron et al., ICCV 2021; DINOv2, Oquab et al., 2023; DINOv3, Siméoni et al., 2025 | https://arxiv.org/abs/2104.14294 ; https://arxiv.org/abs/2304.07193 ; https://arxiv.org/abs/2508.10104 | Contrastive/self-distillation comparison; LeJEPA's Galaxy10 comparison | `caron2021dino`, `oquab2023dinov2`, `simeoni2025dinov3` | read (DINO, DINOv2, subagent); DINOv3 summary |
| V-JEPA (Bardes et al., 2024) and V-JEPA 2 (Assran et al., 2025) | https://arxiv.org/abs/2404.08471 ; https://arxiv.org/abs/2506.09985 | "JEPA is not just for vision": video and robot planning | `bardes2024vjepa`, `assran2025vjepa2` | summary |
| LLM-JEPA, 2025 | — | JEPA applied to language models | `llmjepa2025` | memory |
| MAE: masked autoencoders are scalable vision learners. He et al., CVPR 2022 | — | Reconstruction objective compared with JEPA | `he2022mae` | memory |
| SimCLR. Chen et al., ICML 2020 | — | Contrastive objective compared with JEPA | `chen2020simclr` | memory |
| data2vec. Baevski et al., ICML 2022 | — | Latent-target prediction of a full row (TabDPT-JEPA discussion) | `baevski2022data2vec` | memory |
| Fine-tuning can distort pretrained features and underperform out-of-distribution (LP-FT). Kumar et al., ICLR 2022 | https://arxiv.org/abs/2202.10054 | J1/J1-z schedule (frozen to epoch 336, encoder lr 1.1e-5 after); accepted for all future unfreezing | `kumar2022lpft` | summary (URL fetched for citation; method explained from the abstract and memory) |

## 2. Tabular foundation models

| Title / authors / year / venue | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| TabPFN: a transformer that solves small tabular classification problems in a second. Hollmann et al., ICLR 2023 | — | Background: prior-fitted networks | `hollmann2023tabpfn` | memory |
| Accurate predictions on small data with a tabular foundation model (TabPFN v2). Hollmann et al., Nature 2025 | https://www.nature.com/articles/s41586-024-08328-6 | Arm `TFM-tabpfn` (better than E0, −0.0372) | `hollmann2025tabpfnv2` | summary; title from memory; checkpoint `tabpfn-v2-regressor.ckpt` used |
| TabPFN-2.5 technical report, Prior Labs, 2025 | https://arxiv.org/pdf/2511.08667 | Model landscape; RealTabPFN-2.5 on TabArena | `priorlabs2025tabpfn25` | summary |
| TabPFN-3 report, Prior Labs, 2026 | https://arxiv.org/abs/2605.13986 | Model landscape | `priorlabs2026tabpfn3` | summary |
| TabPFN-3.5 technical report, Prior Labs, 2026 | https://arxiv.org/pdf/2609.17895 | Arm `TFM-tabpfn35` (ties TabICL, better than E0, −0.0493); non-commercial licence `tabpfn-3-5-license-v1.0` | `priorlabs2026tabpfn35` | summary; weights `tabpfn-v3.5-20260909.safetensors` used |
| TabPFN-4 announcement, Prior Labs | https://priorlabs.ai/blog-posts/tabpfn-4 ; https://docs.priorlabs.ai/changelog/tabpfn-4 | Planned on D0 and D1 when open weights are out (João: January, unverified) | `priorlabs2026tabpfn4` | summary (not checked) |
| TabICL: a tabular foundation model for in-context learning on large data. Qu et al., ICML 2025 | https://arxiv.org/pdf/2502.05564 | Background; original compute (about 20 days on 3 A100s) | `qu2025tabicl` | summary; authors/venue from memory |
| TabICLv2, 2026 | https://arxiv.org/html/2602.11139 | Arm `TFM-tabicl`, the best D0 arm (−0.0451 against E0); base of all stacking arms | `tabiclv2026` | summary; architecture checked in code (below) |
| TabICL code, soda-inria/tabicl (tabicl 2.2.0, BSD-3) | https://github.com/soda-inria/tabicl | `tabicl/_model/tabicl.py` (three blocks), `tabicl/_finetune` (`FinetunedTabICLRegressor`), `tabicl.prior`, `tabicl.train` | `tabicl2026code` | read (code); used, checkpoint `tabicl-regressor-v2-20260212.ckpt` |
| MegaTabICL, NeurIPS 2026 (not yet peer-reviewed) | https://neurips.cc/virtual/2026/156951 | TabICL-scale compute (24.5 H100-days per run) | `megatabicl2026` | summary |
| Mitra: mixed synthetic priors for enhancing tabular foundation models. Amazon AutoGluon team, 2025 | https://arxiv.org/pdf/2510.21204 | Arm `TFM-mitra` (ties E0; fine-tunes 50 steps) | `mitra2025` | summary; authors from memory; checkpoint `autogluon/mitra-regressor` used |
| Mitra-v2 report, 2026 | https://arxiv.org/pdf/2609.04540 ; https://huggingface.co/autogluon/mitra-regressor-2 | Model landscape (needs Torch ≥ 2.10) | `mitrav2026` | summary |
| TabDPT: scaling tabular foundation models on real data. Ma et al., NeurIPS 2025 | https://arxiv.org/abs/2410.18164 ; v3 https://arxiv.org/html/2410.18164v3 | Arm `ST-tabdpt-only` (pretraining on 123 real OpenML tables) | `ma2025tabdpt` | read (paper and docs, subagent); title from memory |
| TabDPT inference code and weights (Layer 6, `tabdpt` 1.3.2, Apache-2.0) | https://github.com/layer6ai-labs/TabDPT-inference ; https://huggingface.co/Layer6/TabDPT | `tabdpt1_3.safetensors` (252 MB); `use_flash`, `compile` options in `tabdpt/utils.py` | `tabdpt2025code` | read (code); used |
| CARTE: pretraining and transfer for tabular learning. Kim, Grinsztajn & Varoquaux, ICML 2024 | — | Transfer via column-name embeddings and the YAGO knowledge graph | `kim2024carte` | memory |
| XTab: cross-table pretraining for tabular transformers. Zhu et al., ICML 2023 | https://arxiv.org/abs/2305.06090 | Cross-table pretraining gives modest gains | `zhu2023xtab` | read (subagent, App. C, F) |
| TransTab: learning transferable tabular transformers across tables. Wang & Sun, NeurIPS 2022 | https://arxiv.org/abs/2205.09328 | Pretraining on unrelated tables "usually yields few benefits" | `wang2022transtab` | read (subagent) |
| Structural coverage in tabular foundation models, 2026 | https://arxiv.org/pdf/2609.06912 | Cited when discussing what a generator's prior can represent | `structcoverage2026` | summary (URL only) |
| nanoTabPFN (AutoML group) | https://github.com/automl/nanoTabPFN | Unofficial TabPFN-style prior and training loop | `nanotabpfn` | summary |
| PriorForge | https://pypi.org/project/priorforge/ | Unofficial prior generator | `priorforge` | summary |
| Kumo-Tabular (NVIDIA), 2026 | https://arxiv.org/abs/2611.23001 ; https://huggingface.co/nvidia/kumo-tabular | Model landscape (needs Torch ≥ 2.7) | `kumotabular2026` | summary |
| Causilo 1.5 | https://github.com/nums-ai/causilo ; https://arxiv.org/abs/2609.22866 | Model landscape (top of TabArena regression snapshot) | `causilo2026` | summary |
| LimiX-2 | https://huggingface.co/stable-ai/LimiX-2 | Model landscape; imputation for D1 | `limix2026` | summary |
| Inpriora | https://github.com/ai-for-data/inpriora | Model landscape | `inpriora2026` | summary |
| TabFM (Google) | https://huggingface.co/google/tabfm-1.0.0-pytorch | Model landscape | `tabfm2026` | summary |
| Lattice(-MT), 2026; TabPFN-MT, 2026 | https://arxiv.org/abs/2612.02229 ; https://arxiv.org/abs/2605.20234 | Multi-output ideas for D1 | `lattice2026`, `tabpfnmt2026` | summary |
| Benchmark of generalist tabular models, 2026 | https://arxiv.org/abs/2611.13001 | Model landscape | `generalist2026bench` | summary |
| ConTextTab, ModernNCA, xRFM, TabM-A (TabArena entries) | — | Leaderboard context only | — | summary (leaderboard) |

## 3. Tabular baselines and tabular deep learning

| Title / authors / year / venue | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| Better by default: strong pre-tuned MLPs and boosted trees on tabular data (RealMLP). Holzmüller, Grinsztajn & Steinwart, NeurIPS 2024 | https://github.com/dholzmueller/pytabkit | Arm `BL-realmlp` (ties E0, worse than TabICL) | `holzmuller2024realmlp` | memory (title/venue); used (pytabkit 1.8.0, `RealMLP_TD_Regressor`) |
| LightGBM: a highly efficient gradient boosting decision tree. Ke et al., NeurIPS 2017 | — | Arm `BL-lightgbm` (ties E0, worse than TabICL) | `ke2017lightgbm` | memory; used (lightgbm 4.7) |
| CatBoost; XGBoost | — | CatBoost dropped (9 Dec); leaderboard context | `prokhorenkova2018catboost`, `chen2016xgboost` | memory |
| Revisiting deep learning models for tabular data. Gorishniy et al., NeurIPS 2021 | — | Benchmark set reused by T-JEPA | `gorishniy2021revisiting` | memory |
| On embeddings for numerical features in tabular deep learning. Gorishniy et al., NeurIPS 2022 | — | Numeric embeddings to keep exact trait values (future) | `gorishniy2022embeddings` | memory |
| TabM: advancing tabular deep learning with parameter-efficient ensembling. Gorishniy et al., ICLR 2025 | — | Cheap built-in ensembles for an improved E0 | `gorishniy2025tabm` | memory |
| Set Transformer (ISAB blocks). Lee et al., ICML 2019 | — | TabICL's column embedder | `lee2019settransformer` | memory |
| Stacked generalization; scikit-learn `StackingRegressor(passthrough=True)` | https://scikit-learn.org | Design of `ST-tabicl` (traits passed through) and cross-fitting | `wolpert1992stacking`, `pedregosa2011sklearn` | memory |

## 4. Tabular self-supervised learning and transfer

| Title / authors / year / venue | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| Transfer learning with deep tabular models. Levin et al., ICLR 2023 | https://arxiv.org/abs/2206.15306 | Supervised upstream pretraining beats SSL when labels exist: outside AmP species as labelled rows | `levin2023transfer` | read (subagent, §5) |
| Revisiting pretraining objectives for tabular deep learning. Rubachev et al., 2022 | https://arxiv.org/abs/2207.03208 | Target-table pretraining helps MLPs on average; fine-tune end to end | `rubachev2022pretraining` | read (subagent) |
| SCARF. Bahri et al., ICLR 2022 | https://arxiv.org/abs/2106.15147 | Gains grow with unlabelled/labelled ratio | `bahri2022scarf` | read (subagent, Table 1) |
| SAINT. Somepalli et al., 2021 | https://arxiv.org/abs/2106.01342 | Pretraining gains vanish with all labels | `somepalli2021saint` | read (subagent, Table 3) |
| TabNet. Arik & Pfister, AAAI 2021 | https://arxiv.org/abs/1908.07442 | Gains with ~10 M unlabelled rows shrink as labels grow | `arik2021tabnet` | read (subagent, Tables 7, 10) |
| TabTransformer. Huang et al., 2020 | https://arxiv.org/abs/2012.06678 | Useful only with > 30 k unlabelled rows | `huang2020tabtransformer` | read (subagent, Tables 3–4) |
| ReMasker: imputing tabular data with masked autoencoding. Du et al., ICLR 2024 | https://arxiv.org/abs/2309.13793 | "Missing = naturally masked" for mask-aware pretraining | `du2024remasker` | summary (abstract) |

## 5. Scaling and compute

| Title / authors / year / venue | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| Training compute-optimal large language models (Chinchilla). Hoffmann et al., NeurIPS 2022 | https://arxiv.org/abs/2203.15556 | ~20 tokens per parameter: E1 is ~80× short (0.25 tokens/parameter) | `hoffmann2022chinchilla` | memory (rule cited; URL given) |
| Scaling data-constrained language models. Muennighoff et al., NeurIPS 2023 | https://arxiv.org/abs/2305.16264 | Repeated data worth about as much as new up to ~4 epochs | `muennighoff2023dataconstrained` | memory (rule cited; URL given) |

## 6. Table corpora and benchmarks

| Title / authors / year / venue | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| TabLib: a dataset of 627M tables with context. Eggert et al., 2023 | https://arxiv.org/abs/2310.07875 | Candidate corpus for a cross-domain encoder (69 TiB, access by permission) | `eggert2023tablib` | summary |
| T4 (The Tremendous TabLib Trawl). Gardner et al., 2024 (TabuLa-8B paper) | https://arxiv.org/abs/2406.12031 | Candidate corpus (~3–4 M tables; counts differ between versions) | `gardner2024tabula` | summary; authors from memory |
| GitTables. Hulsebos et al., SIGMOD 2023 | — | Candidate corpus (~1 M tables) | `hulsebos2023gittables` | memory |
| OpenML. Vanschoren et al., SIGKDD Explorations 2014 | https://www.openml.org | TabDPT's pretraining source; candidate corpus subset | `vanschoren2014openml` | memory |
| OpenML-CTR23 regression benchmark | — | TabDPT against TabPFN v2 (R² 0.742 against 0.740) | `fischer2023ctr23` | summary |
| Why do tree-based models still outperform deep learning on tabular data? Grinsztajn et al., NeurIPS 2022; TabZilla (McElfresh et al., NeurIPS 2023); AMLB (Gijsbers et al., JMLR 2024) | — | Sources of TabDPT's datasets (leakage check against AmP pending) | `grinsztajn2022trees`, `mcelfresh2023tabzilla`, `gijsbers2024amlb` | memory |
| TabArena leaderboard and code. Erickson et al., 2025 | https://huggingface.co/spaces/TabArena/leaderboard ; https://github.com/autogluon/tabarena | Model research of 5 December (regression snapshot, wide Elo intervals) | `erickson2025tabarena` | summary (numbers unverified) |
| Galaxy10 | — | LeJEPA's small in-domain SSL result | `galaxy10` | summary |
| T-JEPA benchmark datasets: California Housing, Adult, Helena, MNIST, Jannis, Higgs, ALOI, Covertype | — | Scale comparison (smallest 20,640 rows, ~8× our training rows) | — | read (T-JEPA Table 11); sizes partly memory |

## 7. Biology data and DEB theory

| Title / authors / year / venue | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| Dynamic Energy Budget theory for metabolic organisation, 3rd ed. Kooijman, Cambridge University Press 2010 | — | Theory behind the predicted parameters. **Not cited in the session**; standard reference to add | `kooijman2010deb` | memory |
| The AmP project: comparing species on the basis of dynamic energy budget parameters. Marques et al., PLoS Comput Biol 2018 | — | Add-my-Pet collection. **Not cited in the session**; standard reference to add | `marques2018amp` | memory |
| Add-my-Pet collection (species list) and AmPtool (CoL/ITIS/WoRMS ids) | https://www.bio.vu.nl/thb/deb/deblab/add_my_pet/species_list.html ; https://github.com/add-my-pet/AmPtool | Source of D0 (`init_net`), the 3,211 outside species and D1 (4 Dec export, 7,473 rows) | `amp2026collection` | summary (live count ≈ 7,455 not verified) |
| DEBtool (MATLAB) | — | Forward model for a DEB simulator (future); not on the PC | `debtool` | memory |
| Diogo's article and DEB_ML_Init fork (recalibrated init_net targets; checkpoint `logQ_81327e-01_MLP.pth`) | — | E0 architecture and recipe; D0 targets | to be supplied by Diogo | read (checkpoint loaded exactly) |
| AnAge (build 15). de Magalhães et al. | https://genomics.senescence.info/species/ | Trait-only species (future, unlabelled) | `demagalhaes2009anage` | summary |
| Amniote life-history database. Myhrvold et al., Ecology 2015 | https://esapubs.org/archive/ecol/E096/269/metadata.php | Trait-only species | `myhrvold2015amniote` | summary |
| PanTHERIA. Jones et al., Ecology 2009 | https://esapubs.org/archive/ecol/E090/184/metadata.htm | Trait-only species (mammals) | `jones2009pantheria` | summary |
| AmphiBIO. Oliveira et al., Scientific Data 2017 | https://pmc.ncbi.nlm.nih.gov/articles/PMC5584397/ | Trait-only species (amphibians) | `oliveira2017amphibio` | summary |
| ReptTraits. Oskyrko et al., Scientific Data 2024 | https://pmc.ncbi.nlm.nih.gov/articles/PMC10899194 | Trait-only species (reptiles) | `oskyrko2024repttraits` | summary |
| AVONET. Tobias et al., Ecology Letters 2022 | https://figshare.com/articles/dataset/AVONET_morphological_ecological_and_geographical_data_for_all_birds_Tobias_et_al_2021_Ecology_Letters_/16586228 | Trait-only species (birds) | `tobias2022avonet` | summary |
| FishBase / SeaLifeBase (via rfishbase) | https://docs.ropensci.org/rfishbase/ | Trait-only species (fish, other aquatic; CC BY-NC) | `froese2024fishbase` | summary |
| COMBINE; EltonTraits; Bird et al. 2020; FishLife; GlobTherm | https://www.pubmed.gov/33742448/ ; https://esapubs.org/archive/ecol/E095/178/metadata.php ; https://ueaeprints.uea.ac.uk/id/eprint/74289/ ; https://github.com/James-Thorson-NOAA/FishLife ; https://datadryad.org/dataset/doi:10.5061/dryad.1cv08 | One or two tokens each | `soria2021combine`, `wilman2014elton`, `bird2020generation`, `thorson2017fishlife`, `bennett2018globtherm` | summary |
| Trait imputation: Penone et al., MEE 2014; Johnson et al., GEB 2021 | https://nora.nerc.ac.uk/id/eprint/529220 | Phylogenetic imputation with partially observed species | `penone2014imputation`, `johnson2021imputation` | summary (abstract) |
| GBIF backbone / Catalogue of Life | — | Synonym resolution for leakage exclusion | `gbif`, `col` | memory |

## 8. Software and weights

| Package / model | URL | Use in the project | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| PyTorch 2.5.1+cu124 (`deb-jepa`), 2.6.0+cu124 (`deb-tfm`, `deb-dpt`) | https://download.pytorch.org/whl/cu124 | All training | `paszke2019pytorch` | used |
| tabpfn 10.3.0 (Prior Labs) | https://github.com/PriorLabs/TabPFN ; https://pypi.org/project/tabpfn/ | TabPFN v2 and 3.5 arms; licence sign-in at ux.priorlabs.ai; weights https://huggingface.co/Prior-Labs/tabpfn_3_5 | `tabpfn2026pkg` | used |
| tabicl 2.2.0 | https://github.com/soda-inria/tabicl | TabICL arm and stacking features | see §2 | used |
| autogluon.tabular 1.4.0 (`MitraRegressor`) | https://auto.gluon.ai/stable/tutorials/tabular/tabular-foundational-models.html ; 1.6.0 notes https://auto.gluon.ai/stable/whats_new/v1.6.0.html | Mitra arm | `erickson2020autogluon` | used (1.4.0); 1.6.0 notes summary |
| tabdpt 1.3.2 | https://pypi.org/project/tabdpt/ | `ST-tabdpt-only` (`deb-dpt` env) | see §2 | used |
| pytabkit 1.8.0 | https://github.com/dholzmueller/pytabkit | RealMLP arm | see §3 | used |
| lightgbm 4.7; scikit-learn (`RandomizedSearchCV`, `KFold`) | — | LightGBM arm and its tuning | see §3 | used |
| transformers 5.25.1; huggingface-hub 2.5.0 (1.x in `deb-dpt`) | — | Mitra loading; the TabDPT dependency conflict | — | used |
| pptxgenjs | — | Meeting decks (needed id and content-type fixes on this PC) | — | used |
| faster-whisper, Whisper large-v3-turbo | — | Proposed for audio transcription; never installed | — | memory |

## 9. Commentary and secondary sources

| Title | URL | Use | BibTeX key | Verified? |
| --- | --- | --- | --- | --- |
| The state of tabular foundation models (2026), Mindful Modeler | https://mindfulmodeler.substack.com/p/the-state-of-tabular-foundation-models | Background survey | `molnar2026tfmstate` | summary |
| The current generation of tabular foundation models: a critical review, MDPI MAKE | https://www.mdpi.com/2504-4990/8/8/244 | Background survey | `tfmcriticalreview2026` | summary |
| TFMs: a gradient of openness, Probabl blog (18 Nov 2026) | https://www.probabl.ai/blog/tfms-gradient-of-openness/ | Licence overview | `probabl2026openness` | summary |
| Hugging Face papers search, "tabular foundation models" | https://huggingface.co/papers?q=Tabular+foundation+models | Literature search | — | summary |

## 9a. Sequence, graph and language-model pretraining (12 Dec)

The 24 papers on time-series and graph foundation models, BERT and its
variants, contrastive predictive coding and BERT fine-tuning are listed in
[11-sequence-graph-and-bert-lessons.md, References](11-sequence-graph-and-bert-lessons.md#references).
Verified? **title** (title and arXiv number checked against the arXiv API on
12 December; content from memory).

## 10. Project repositories and documents

| Item | URL / path | Use | Verified? |
| --- | --- | --- | --- |
| deb-jepa repository, branch `codex/training-readiness` | https://github.com/joaopedrosdmm/deb-jepa | All code, results and docs | used |
| agent-skills repository and PR #2 (ML experiment lessons) | https://github.com/joaopedrosdmm/agent-skills ; https://github.com/joaopedrosdmm/agent-skills/pull/2 | Skills used during the session | used |
| Session report (Claude Doc, private) | https://claude.ai/artifact/XZxQoXcmZRd3W1v7wVuPFH | E1 and batch-1 write-up with charts | used |
| Evidence dashboard (private artifact) | https://claude.ai/artifact/XzvcZuqsGnrv8FbqDUU7Da | Figures and dashboard built by `project_code.report` | used |
| E1 deck summary (private) and setup tutorial | https://claude.ai/artifact/QxJ88QPAJrMf1UkHQrCj5V ; https://claude.ai/artifact/XofViiKLWrbLddhDupeRQD | Meeting of 3 December; PC setup | used |
| Meeting decks | `Tese/meetings/2026-12-03-e1-results.pptx`, `Tese/meetings/2026-12-10-d0-results-d1-plan.pptx` | Meetings of 3 and 10 December | used |

---

## Items to check before the bibliography is final

1. Titles, author lists and venues of every **memory** row, in particular
   TabICL, Mitra, RealMLP, T4 and LeJEPA.
2. T-JEPA's training-cost figures (one A100, 0.3–4.8 GPU-hours per dataset) and
   its dataset count; LeJEPA's figures (79 % ImageNet linear probe ViT-H/14;
   1,024 projections recommended).
3. TabICL's pretraining compute (MegaTabICL is not peer-reviewed; the original
   figure is approximate).
4. TabArena Elo values (5 December snapshot) before quoting any of them.
5. TabPFN 4's open-weight release date.
6. Whether Kooijman 2010 and Marques et al. 2018 are the references Diogo wants
   for DEB theory and AmP (they were not cited in the session).
