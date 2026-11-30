# Benchmarks

Numerical implementations of method papers from the [reading list](../README.md),
each trained on a benchmark dataset and tested on data it has not seen.
Results, figures, and tables are in [RESULTS.md](RESULTS.md).

## Contents

- [What "implemented" means here](#what-implemented-means-here)
- [The test: data the model has not seen](#the-test-data-the-model-has-not-seen)
- [Running](#running)
- [Figures](#figures)
- [Coverage](#coverage)
- [Small-neighbourhood follow-up](#small-neighbourhood-follow-up)
- [Ensemble, kernel-input, and dynamics follow-ups](#ensemble-kernel-input-and-dynamics-follow-ups)
- [Full-input kernels and nested spatial tuning](#full-input-kernels-and-nested-spatial-tuning)
- [Boosting, and the three-class EuroSAT task](#boosting-and-the-three-class-eurosat-task)
- [General ML and QML follow-ups](#general-ml-and-qml-follow-ups)
- [Edge-aware voting on every dataset](#edge-aware-voting-on-every-dataset)
- [A check on the projected quantum kernel](#a-check-on-the-projected-quantum-kernel)
- [A deeper circuit, without a closed form](#a-deeper-circuit-without-a-closed-form)
- [Physics-guided inputs: mixtures, and shape apart from brightness](#physics-guided-inputs-mixtures-and-shape-apart-from-brightness)
- [Capacity, generalization, and the case for a quantum advantage](#capacity-generalization-and-the-case-for-a-quantum-advantage)
- [A learned parameterization inside a running model](#a-learned-parameterization-inside-a-running-model)
- [An encoding that cannot turn back, from Earth observation to climate](#an-encoding-that-cannot-turn-back-from-earth-observation-to-climate)
- [Paired forecast and map comparisons](#paired-forecast-and-map-comparisons)

## What "implemented" means here

- **Gate-based methods** are simulated exactly with a state-vector simulator
  ([`qc4eo/qsim.py`](qc4eo/qsim.py)): no noise and no shot sampling, at most 17 qubits.
  New full-input structured kernels use exact product formulas or a two-state
  transfer contraction instead of a full state vector. They are efficiently
  classically simulable. The EuroSAT Nyström classifier is an explicitly
  approximate representation of its exact kernel.
- **Annealing methods** are QUBO problems solved by classical simulated annealing
  ([`qc4eo/anneal.py`](qc4eo/anneal.py)). No quantum annealer was used. The results
  test each paper's formulation, not the hardware.
- **Quantum-inspired methods** are classical tensor-network algorithms and run as published.
- Each method follows the approach of the paper it cites. It is not a line-by-line
  replication: hyperparameters, datasets, and sometimes encodings differ, and the
  differences are stated in the code and in the results files.
- Wherever a quantum-specific step can be swapped for a classical one, the classical
  version is run too and reported as a control.

## The test: data the model has not seen

**EuroSAT models are tested on a different image.** They are trained on EuroSAT
patches (2017-18) and then applied to a Sentinel-2 image of western Berlin acquired
on 26 June 2026. The result is shown as a land-cover map and compared with ESA
WorldCover on the patches that product assigns almost entirely to one land-cover group.

**Hyperspectral models are tested on a different part of the image.** Papers usually
split pixels at random, so test pixels sit next to training pixels. Here each scene
is cut into blocks. A fixed 30% of blocks supply all training pixels and the rest are
held out. Accuracy under the literature's random split is reported as well, so the
numbers can be set against published ones.

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install -r benchmarks/requirements.txt
for t in benchmarks/tests/test_*.py; do .venv/bin/python "$t"; done
.venv/bin/python benchmarks/eo/get_data.py            # EuroSAT, the Berlin scene, WorldCover, OpenStreetMap land use: about 175 MB
.venv/bin/python benchmarks/eo/run.py
.venv/bin/python benchmarks/eo/run.py --task three     # industrial, residential, or rest
.venv/bin/python benchmarks/eo/score_three.py          # scores those maps against OpenStreetMap land use
.venv/bin/python benchmarks/eo/tree_cover.py           # the boosting family on forest against the rest
.venv/bin/python benchmarks/hyperspectral/run.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/run.py --scene indian_pines
.venv/bin/python benchmarks/hyperspectral/experiments.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/best.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/features_study.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/boosting.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/standard_split.py      # needs IndianPine.mat, see the script
.venv/bin/python benchmarks/hyperspectral/unmixing.py
.venv/bin/python benchmarks/make_figures.py           # every figure, from the saved results
.venv/bin/python benchmarks/make_report.py
.venv/bin/python benchmarks/make_latex.py             # the generated parts of the report and of the paper, from RESULTS.md; checks every claim
.venv/bin/python benchmarks/paper_figures.py          # the five figures that only the paper uses
```

The technical report,
[`report/QC4SI_technical_report.pdf`](../report/QC4SI_technical_report.pdf),
covers the data, the models, the design of the benchmark, the results, a
discussion, and a conclusion. Its results section is a typeset copy of
[RESULTS.md](RESULTS.md) with 58 of the figures, written by `make_latex.py`; the
other sections take every number they quote from the result files.

The two documents are in the repository as PDFs. Their LaTeX sources are not
part of it, so the documents cannot be compiled from the repository, and
`scripts/make_arxiv.py` and `scripts/make_summary.py`, which read the source of
the paper, stop with a message.

The paper, [`report/QC4SI_paper.pdf`](../report/QC4SI_paper.pdf), is the same work for
readers outside the project, 84 pages with its appendix. It opens with the main
conclusion and eleven findings as short bullet points, each with one or two
numbers, and a chart of every quantum, annealing, and tensor-network model
against the classical model it is paired with. Then come five research
questions, the data and protocols, the models, the metrics, the answers, a
discussion, and a conclusion drawn from the results. The fifth question is
about a quantum model as a component of a climate model. Appendix A holds the
tables of every study. The text holds no result of its own: every value and
every table of results is generated by `make_latex.py`. It reuses fifteen
figures of `results/` and has five of its own, drawn by `paper_figures.py`
from the same result files.

## Where the results are

Each track has one folder in [`results/`](results/): `eo/`, `hyperspectral/`,
and `climate/`. Inside a track, the files are sorted by kind:

| Folder | What it holds |
|---|---|
| `json/` | The numbers that a study wrote: scores, settings, and paired differences |
| `arrays/` | Saved predictions, maps, and forecasts (`.npz`); the figures are drawn from them |
| `plots/` | Charts of numbers: lines, dots, and bars |
| `visuals/` | Maps, fields, and images: a prediction beside its reference, with the errors |

A file has the same name in every folder of its study, e.g.,
`pavia_u.json`, `pavia_u_maps.npz`, `pavia_u_summary.png`, and `pavia_u_maps.png`.
A script names a file and not its folder; the rule that sorts the files is
[`qc4eo/layout.py`](qc4eo/layout.py). [`results/summary.json`](results/summary.json)
is the summary of the whole benchmark for language models.

## Figures

The benchmark scripts do not draw. They write JSON metrics and small `.npz` arrays
(predicted maps, forecasts) to `benchmarks/results/`, and
[`make_figures.py`](make_figures.py) draws every figure from those files, so a
figure can be restyled without training anything:

```bash
.venv/bin/python benchmarks/make_figures.py                 # all three tracks
.venv/bin/python benchmarks/make_figures.py hyperspectral   # one track: eo, hyperspectral, climate
```

Each track has one figure module (`eo/figures_eo.py`, `hyperspectral/figures.py`,
`climate/figures.py`). The five climate demos are the exception: they take seconds,
draw their own figures, and are re-run by the `climate` track. Results of all
experiments on a scene, the follow-ups included, appear in the same figures.

All figures share the style in [`qc4eo/plotting.py`](qc4eo/plotting.py), which
uses one colour convention: `RdBu`
for continuous quantities and accuracy tables (red low, blue high), and seaborn's
`rocket` for the hyperspectral class maps, with unlabelled pixels at its dark end.
A colour ramp cannot keep nine or sixteen classes clearly apart, so every one of
those maps is paired with a map of where the prediction is right (light blue) and
wrong (red). In charts, blue marks quantum kernels and circuits, light blue tensor
networks, red annealing formulations, and grey classical models.

Every map of the Berlin scene is drawn as a translucent tint over the Sentinel-2
image (`figures_eo.tint`), so a prediction can be read against the ground it
describes: a patch is tinted with the colour of its class, a patch a model
calls "rest" or "not forest" is left clear, and a patch a reference says
nothing about is dimmed. These figures contain a photograph and are saved as
JPEG (`.jpg`, 170 dpi); as PNG they would be 10 to 25 MB each. A model predicts
one class per 640 m patch, so its tints are squares of 320 m, while the
OpenStreetMap polygons in `berlin_land_use.jpg` are drawn at 10 m.

The hyperspectral figures keep their flat maps, and every figure of error maps
also exists as an overlay (`*_overlay.jpg`): the same errors as light-blue and
red tints over the false-colour image, with unscored pixels left clear. Both
kinds are drawn by the same function (`error_panel` in `hyperspectral/figures.py`),
and the tinting itself is `plotting.overlay`.

The EuroSAT land-cover maps are the one exception to the ramp: ten classes on
one ramp cannot be told apart, so each of the ten classes has its own colour
(`plotting.LAND_COVER`). Hue follows the land-cover group (water blue, vegetation
green, crops yellow to orange, built-up red, purple, and grey) and lightness
separates the classes inside a group. The colours were chosen by a search over
lightness and chroma so that every pair stays apart for normal vision and under
simulated red-green colour blindness. The three-class maps reuse the industrial
and residential colours.

The hyperspectral scenes are not in the repository. Download `PaviaU.mat`,
`PaviaU_gt.mat`, `Indian_pines_corrected.mat`, and `Indian_pines_gt.mat` from the
[Hyperspectral Remote Sensing Scenes](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
page into `benchmarks/data/pavia_u/` and `benchmarks/data/indian_pines/`.
On a laptop the EuroSAT track takes about 35 minutes, each hyperspectral script
10 to 30 minutes per scene, and the five climate demos under three minutes in
total. The learned parameterization of the last section is the exception among the
climate scripts: about an hour and a half with its ten draws in parallel.

## Coverage

### Implemented and run

| Paper | Where | Dataset |
|---|---|---|
| Otgonbaatar & Datcu 2022; Farhi & Neven 2018 (readout-qubit circuit on 16 bits, 17 qubits) | `eo/run.py` `ReadoutCircuit`, `qc4eo/circuits.py` | EuroSAT, then Berlin |
| Mari et al. 2020; Otgonbaatar et al. 2023 (quantum transfer learning on a pretrained backbone) | `eo/run.py` `QuantumTransfer` | EuroSAT, then Berlin |
| Sebastianelli et al. 2022 (quantum layer inside a convolutional network, with and without entanglement) | `eo/run.py` `HybridCnn` | EuroSAT, then Berlin |
| Henderson et al. 2020, 2021 (quanvolutional filters) | `eo/run.py` `Quanvolution` | EuroSAT, then Berlin |
| Boyda et al. 2017; Neven et al. 2008 (tree cover with QBoost) | `eo/run.py` `TreeCoverQBoost` | EuroSAT, then Berlin |
| Huang et al. 2021 (geometric-difference test and engineered labels); Cristianini et al. 2001 (kernel-target alignment) | `hyperspectral/best.py` | Pavia University, Indian Pines |
| Caro et al. 2022 (generalization from few training data) | `hyperspectral/best.py` | Pavia University, Indian Pines |
| Miroszewski et al. 2023 (quantum kernel with input scales trained on kernel-target alignment) | `hyperspectral/features_study.py` `AlignedKernelSvm` | Pavia University, Indian Pines |
| Feature engineering for classical and quantum models: multi-scale context, morphological profiles, discriminant inputs, score smoothing, region alignment | `hyperspectral/features_study.py` | Pavia University, Indian Pines |
| Like-for-like comparison with the published table of Hong et al. 2022 (SpectralFormer) | `hyperspectral/standard_split.py` | Indian Pines, standard training and test sets |
| Havlíček et al. 2019; Delilbasic et al. 2021; Miroszewski et al. 2023 (quantum kernel SVM, with and without entanglement) | `hyperspectral/methods.py` `QuantumKernelSvm` | Pavia University, Indian Pines |
| Thanasilp et al. 2024 (kernel concentration) | `hyperspectral/experiments.py` | Pavia University, Indian Pines |
| Gawron & Lewiński 2020; Pérez-Salinas et al. 2020 (circuit classifier with data re-uploading) | `CircuitClassifier` | same |
| Fujii & Nakajima 2017; Dao et al. 2026 (quantum extreme learning) | `QuantumExtremeLearning` | same |
| Willsch et al. 2020; Cavallaro et al. 2020 (SVM ensembles as QUBOs) | `QuboSvmEnsemble` | same |
| Otgonbaatar & Datcu 2021, *Electronics*; Otgonbaatar, Datcu & Demir 2022 (coresets) | `CoresetQuboSvm`, `experiments.py` | same |
| Otgonbaatar & Datcu 2021, *JSTARS* (band selection as a QUBO) | `BandSelectionSvm`, `experiments.py` | same |
| Neven et al. 2008; Boyda et al. 2017 (QBoost) | `QBoost` | same |
| Freund & Schapire 1997; Zhu et al. 2009; Friedman 2001 (AdaBoost and gradient boosting, the conventional algorithms QBoost is read against; not on the reading list) | `Boosted`, `GradientBoosted`, `hyperspectral/boosting.py`, `eo/tree_cover.py` | Pavia University, Indian Pines; EuroSAT, then Berlin |
| Schuld & Petruccione 2018; Wang et al. 2024 (AdaBoost with small circuits as weak learners; not on the reading list) | `Boosted("circuit")`, same scripts, `eo/run.py --task three` | same |
| Stoudenmire & Schwab 2016; Otgonbaatar & Kranzlmüller 2023 (matrix product state classifier) | `MpsClassifier` | same |
| Novikov et al. 2015; Otgonbaatar & Kranzlmüller 2023 (tensor-train layers) | `TtMlp`, `experiments.py` | same |
| Riet et al. 2025 (spectral unmixing as a QUBO) | `hyperspectral/unmixing.py` | Artificial mixtures of Pavia University spectra |
| Harrow, Hassidim & Lloyd 2009 (linear systems) | `climate/hhl_poisson.py` | 1D Poisson problem |
| Liu et al. 2021 (Carleman linearization) | `climate/carleman_burgers.py` | 1D Burgers equation |
| Fujii & Nakajima 2017; Pfeffer et al. 2022 (quantum reservoir computing) | `climate/reservoir_lorenz.py` | Lorenz-63 |
| Kotsuki et al. 2024 (data assimilation on an annealer) | `climate/annealing_4dvar_lorenz96.py` | Lorenz-96 |
| Gourianov et al. 2022; Khoromskij 2011 (tensor-train flow compression) | `climate/tensor_train_flow.py` | 2D decaying turbulence |
| Pastori et al. 2026 (a variational circuit as a parameterization, against classical networks of equal size) for the question; Lorenz 1996 and Arnold et al. 2013, who build on Wilks 2005, for the test bed and its classical closures (the last two are not on the reading list). The combination is this repository's own; the model is checked against the cubic closure that Arnold et al. print | `climate/parameterization_lorenz96.py`, `qc4eo/lorenz96.py`, `qc4eo/closures.py` | Two-scale Lorenz-96, trained at one forcing and tested at five |

### Not implemented

| Paper | Reason |
|---|---|
| Otgonbaatar & Datcu 2020 (SAR segmentation); Kelany et al. 2020 and Otgonbaatar & Datcu 2021 (phase unwrapping); Otgonbaatar & Datcu 2022 (PolSAR Stokes embedding); Giovagnoli et al. 2025; Sekwao et al. 2026 | No SAR, InSAR, or PolSAR data on hand |
| Stollenwerk et al. 2021; Rainjonneau et al. 2023; Quetschlich et al. 2023; Makarov et al. 2024 | Mission planning has no image to test on |
| Pasetto et al. 2022 (support vector regression); Delilbasic et al. 2024 (single-step multiclass SVM) | Not done in this pass |
| Lin & Chen 2023 (HyperQUEEN); Chang et al. 2024 (quantum GAN); Delilbasic et al. 2026 (tensor-network-simulated kernels on all bands) | Not done in this pass |
| Arunachalam & Maity 2020 (quantum boosting; not on the reading list) | It speeds up the search for each weak learner on a fault-tolerant computer and returns the classifier AdaBoost returns, so it has no accuracy of its own to measure |
| The remaining Part III algorithms (Schrödingerization, lattice Boltzmann circuits, variational PDE solvers) | Not done in this pass |
| Pastori et al. 2026 on its own data (cloud cover from ICON climate-model output) | The question is taken to the two-scale Lorenz-96 model instead, where the learned term can be run inside the model; the ICON data are not used |

## Small-neighbourhood follow-up

Run `.venv/bin/python benchmarks/hyperspectral/local_context.py` from the repository
root to compare a training-selected local SVM with the original spectral SVM on
Indian Pines. It runs three training draws under held-out blocks and 10% random
pixels. The candidate grid is fixed in the script; block experiments use grouped
inner validation and spatial averages confined to each individual block. All
configurations are saved before test evaluation. Results, validation choices, and
the held-out predictions of draw 0 are written to `benchmarks/results/hyperspectral/`.

Run `.venv/bin/python benchmarks/tests/test_local_context.py` to check spatial
isolation, then `.venv/bin/python benchmarks/make_report.py` to refresh the report.
This is a classical follow-up and makes no quantum-advantage claim.

## Ensemble, kernel-input, and dynamics follow-ups

The following scripts preserve earlier results and write their own JSON files and
arrays. Afterward, redraw the figures with `benchmarks/make_figures.py`, where
their results join the other models, and regenerate `RESULTS.md` with
`benchmarks/make_report.py`.

```bash
.venv/bin/python benchmarks/hyperspectral/pavia_ensemble.py
.venv/bin/python benchmarks/hyperspectral/block_kernel.py
.venv/bin/python benchmarks/climate/polynomial_lorenz.py
.venv/bin/python benchmarks/tests/test_followups.py
```

- `pavia_ensemble.py`: a predeclared five-member bootstrap ensemble against the
  original CORAL/LDA SVM, three draws under both hyperspectral protocols. The
  negative result is retained.
- `block_kernel.py`: an average of four independently simulated eight-qubit ZZ
  kernels, taking 32 PCA inputs, with eight-input and matched classical controls.
  Evaluates the fixed Indian Pines standard sets plus three draws under both
  held-out-block and random-pixel protocols. No quantum hardware is used.
- `polynomial_lorenz.py`: learns a quadratic vector field from training
  transitions through an RK4 integrator, with three training subsamples and the
  reservoir benchmark's original held-out trajectory. This is a strong dynamics
  prior on noiseless data, not a general climate forecasting claim. Horizon-
  censored forecast durations are reported as lower bounds.

## Full-input kernels and nested spatial tuning

```bash
.venv/bin/python benchmarks/hyperspectral/full_input_kernel.py
.venv/bin/python benchmarks/hyperspectral/pavia_nested.py
.venv/bin/python benchmarks/eo/full_input_kernel.py
.venv/bin/python benchmarks/tests/test_chain_kernel.py
.venv/bin/python benchmarks/tests/test_nested_features.py
```

`qc4eo/chain_kernel.py` evaluates a diagonal Z/nearest-neighbour ZZ feature map
exactly with a two-state transfer recurrence. The product-state special case
is a product of squared cosines. The small C++ evaluator is compiled by
`clang++` on first use and cached in the system temporary directory; without
a compiler, or with `QC4EO_CHAIN_BACKEND=numpy`, an equivalent NumPy version
runs instead. Tests
compare the contraction against explicit complex state vectors and check
normalization and positive semidefiniteness at high input dimension.

The hyperspectral experiment removes PCA compression to eight inputs and uses
matched RBF controls, including a control with the same adjacent feature
products as the entangling circuit. The EuroSAT experiment keeps the frozen
backbone, uses all its inputs, and compares product-state and RBF kernels with
identical Nyström landmarks and ridge-readout tuning. It regenerates Berlin
features from the original normalization pipeline because the old scene cache
does not record its provenance. This requires no new download.

`pavia_nested.py` rebuilds features, discriminant reduction and alignment inside
each validation fold. Its separate source/validation/outer-test masks prevent
spatial windows from crossing those regions. The negative result is retained;
stricter validation did not improve the original held-out winner.

## Boosting, and the three-class EuroSAT task

```bash
.venv/bin/python benchmarks/hyperspectral/boosting.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/boosting.py --scene indian_pines
.venv/bin/python benchmarks/eo/tree_cover.py
.venv/bin/python benchmarks/eo/run.py --task three
.venv/bin/python benchmarks/tests/test_boosting.py
```

QBoost, where a QUBO chooses which decision stumps vote, was the only boosting
method in the suite. These scripts add what it should be read against:

- AdaBoost (multi-class SAMME, the code in `hyperspectral/methods.py` reproduces
  scikit-learn's ensemble exactly) with decision stumps and depth-3 trees, and
  gradient boosting in its classical and histogram-based forms.
- AdaBoost whose weak learners are four-qubit, two-layer circuits, simulated
  exactly. Its classical controls run on the same eight inputs: the same
  boosting over MLPs with the circuit's number of parameters (three hidden
  units) and over MLPs with the circuit's read-out width (four hidden units).
  Every kind of learner is also bagged with equal votes, which shows what the
  reweighting itself adds. The second MLP and the bagged MLPs were added after
  the first control alone made the circuits look ahead; with them the gap
  mostly closes, and trees or an SVM on the same eight inputs are above both.

Rounds, tree depth, and the gradient-boosting learning rate are fixed in advance
at standard values. The learning rate of the network learners is chosen by
cross-validation on the training data (0.03, 0.1, 0.3, 1.0), grouped by block
on the hyperspectral scenes. `boosting.py --only key1,key2` and
`tree_cover.py --only key1,key2` run the named models and keep the saved
results of the others. `boosting.py` uses the held-out-block protocol of `run.py`;
`tree_cover.py` trains every model, QBoost included, on the same 1,000 EuroSAT
patches and applies it to the Berlin scene.

`run.py --task three` merges eight of the ten EuroSAT classes into "rest" and
asks every model, plus the boosting ensembles, for industrial, residential, or
rest. The split is the one of the ten-class run, but training uses a
class-balanced draw (all industrial and residential training patches and as
many "rest" patches): on the unbalanced split, where "rest" is 80% of the
patches, the CNNs trained from scratch predicted "rest" for nearly everything.
The headline number is the mean of the three class recalls. `run.py --redo
key1,key2` retrains the named models and keeps the saved results of the others. WorldCover has a single
built-up class, so `run.py` itself scores only "built-up or not" on the Berlin
scene (built-up at 60% cover or more, other land cover at 10% or less;
thresholds fixed before any model was scored).

`score_three.py` adds the reference that separates the two kinds of built-up
ground. `get_data.py osm` downloads the OpenStreetMap land-use polygons of the
scene's window from the Overpass API (25 MB), `eo/common.py` rasterizes them on
the scene's 10 m grid, and each patch becomes industrial (industrial,
commercial, or retail land use on 60% of it or more), residential (residential
land use on 60% or more), rest (WorldCover built-up on 10% or less), or not
scored. The script trains nothing: it reads the maps that `run.py` saved, for
every training run of the models trained more than once, and reports the recall
of each reference class and their mean. The reference is a volunteer map with
its own date; agreement with it is indicative. Land use: © OpenStreetMap
contributors, Open Database License; the attribution has to travel with the
derived reference in `results/eo/arrays/berlin_three_osm.npz` if the repository is
published.

`features_study.py` also saves the predictions of four configurations under the
random 10% split (`--random-maps-only` for that step alone), drawn in the same
two-row layout as the Indian Pines standard sets. The fixed training and test
sets of Pavia University used by Hong et al. are not in their repository, and
the Google Drive folder their README points to no longer exists, so that scene
has no standard-set figure.

## General ML and QML follow-ups

`hyperspectral/bilateral_vote.py` evaluates edge-aware voting inspired by
Tomasi and Manduchi's [bilateral filter](https://vision.soe.ucsc.edu/node/77).
`hyperspectral/bilateral_partitions.py` repeats the training-only search on
three additional label-count-eligible block partitions. Inference uses
unlabeled neighboring target pixels, confined to their blocks. The result
files report both overall and per-class accuracy.

`hyperspectral/projected_study.py` evaluates full-input projected quantum
kernels, following the projected-kernel concept of [Huang et al.](https://www.nature.com/articles/s41467-021-22539-9),
with raw and polynomial-input classical RBF controls and a measurement-shot
stress test. Local expectations of the specific diagonal phase-chain circuit
are evaluated exactly by `qc4eo/projected_kernel.py`; this circuit is
efficiently classically simulable and the test does not demonstrate a quantum
advantage. Shot estimates are independent binomial samples per observable,
not a correlated hardware noise model.

The follow-up scripts test the same ideas under domain shift and finite shots:

- `hyperspectral/pavia_bilateral_transfer.py` and
  `hyperspectral/pavia_bilateral_random.py` apply the spatial voting search to
  Pavia University. This scene was already studied extensively; one preliminary
  held-out result was inspected before the search was enlarged, so the Pavia
  results are exploratory. The same inner folds choose the features and filter.
- `hyperspectral/salinas_transfer.py` tests voting and self-training on a new
  Salinas scene, fixing all selections before scoring. It uses three draws per
  protocol on one scene; its held-out region is chosen using whole-scene class
  counts, and the same validation folds select features, voting and self-training.
  Download `Salinas_corrected.mat` and `Salinas_gt.mat` from the
  [Salinas archive](https://doi.org/10.5281/zenodo.15771735) into
  `benchmarks/data/salinas/`. The archive credits NASA as the original source;
  the imagery is NASA/JPL AVIRIS. Check file availability and terms at the source.
- `hyperspectral/self_training.py` tests one-round, confidence-filtered
  pseudo-labeling inspired by [Zou et al.](https://openaccess.thecvf.com/content_ICCV_2019/html/Zou_Confidence_Regularized_Self-Training_ICCV_2019_paper.html).
  It includes no adaptation as an option and admits unlabeled background pixels.
  This is an inspired simplification, not a reproduction of CRST.
- `hyperspectral/label_shift.py` tests a regularized soft-confusion prior
  correction inspired by [Lipton et al.](https://proceedings.mlr.press/v80/lipton18a.html).
  Its confidence screen is a heuristic, not an open-set guarantee; validation
  reuses folds from prior model selection, and SVM probability calibration uses
  internal random folds.
- `hyperspectral/shot_aware.py` selects projected-kernel settings with simulated
  measurement noise, then compares them against ideal-selected settings at the
  same shot count and tuned classical controls. Independent binomial samples
  model each observable; device noise and cross-qubit correlations are omitted.
  The measurement and selection costs are recorded in the result file.

```bash
.venv/bin/python benchmarks/hyperspectral/pavia_bilateral_transfer.py
.venv/bin/python benchmarks/hyperspectral/pavia_bilateral_random.py
.venv/bin/python benchmarks/hyperspectral/salinas_transfer.py
.venv/bin/python benchmarks/hyperspectral/self_training.py
.venv/bin/python benchmarks/hyperspectral/label_shift.py
.venv/bin/python benchmarks/hyperspectral/shot_aware.py
```

Run each script from the repository root with `.venv/bin/python`; run
`benchmarks/tests/test_bilateral_vote.py` and
`benchmarks/tests/test_projected_kernel.py` to validate their invariants.
Results are included in the existing figures and the generated report.

## Edge-aware voting on every dataset

```bash
.venv/bin/python benchmarks/hyperspectral/voting_standard.py   # Indian Pines, standard sets
.venv/bin/python benchmarks/eo/voting.py                       # every saved map of the Berlin scene
.venv/bin/python benchmarks/hyperspectral/voting_models.py     # every saved map of the hyperspectral models
.venv/bin/python benchmarks/tests/test_voting.py
```

The voting method of `hyperspectral/bilateral_vote.py` had been run on held-out
blocks and random splits of Indian Pines, Pavia University, and Salinas. These
two scripts cover what was left:

- `voting_standard.py` runs it on the Indian Pines standard sets with the
  recipe and grids of the random-split run in `salinas_transfer.py`. Features,
  SVM parameters, and the voting setting are chosen on the training pixels and
  written to disk before the test pixels are scored.
- `eo/voting.py` runs it on the Berlin scene, for the map of every EuroSAT
  model in all three tasks. The grid is the grid of patches, the guide is
  eight whitened principal components of the patches' backbone features, and
  the setting is fixed in advance, because EuroSAT patches have no neighbours
  and so there are no training folds to choose it on. Nine neighbouring
  settings are reported beside it; none is selected.

- `voting_models.py` applies the vote to the saved map of every other model
  (the 13 methods and the 12 boosting ensembles on held-out blocks, three
  models on the standard sets), with the setting the training folds chose for
  the SVM of the same scene and draw. It trains nothing, takes about two
  minutes, and first checks that it reproduces the voted SVM map of the run
  the setting comes from.

`qc4eo/voting.py` holds the voting computation for both tracks. The method does
not apply to the EuroSAT test split (independent patches) or to the climate
demos (no class maps). On tree cover the vote lowers agreement for every model;
that result is in the report as it is.

Figures: `hyperspectral/voting_summary.png` for all hyperspectral scenes and
protocols; `<scene>_voting_<protocol>_maps.png`, `_errors.png`, and
`_errors_overlay.jpg` in the layout of the Salinas figures; and
`eo/berlin_voting.png` with `berlin_voting_ten.jpg`, `berlin_voting_three.jpg`,
and `berlin_voting_tree.jpg`; and `hyperspectral/voting_models.png` with
`<scene>_voting_models_errors.png` and its overlay.

## A check on the projected quantum kernel

```bash
.venv/bin/python benchmarks/hyperspectral/projected_check.py
```

`projected_study.py` and `shot_aware.py` find that a projected
quantum kernel scores like an RBF kernel and loses accuracy under finite shots.
`projected_check.py` measures why, on training pixels only: at the settings
validation chose, how far the kernel matrix is from the nearest RBF kernel on
the same inputs, and how large a measured expectation value is next to its shot
noise. It trains nothing and takes a few seconds.


## A deeper circuit, without a closed form

```bash
.venv/bin/python benchmarks/tests/test_mps.py
.venv/bin/python benchmarks/tests/test_deep_projected.py
.venv/bin/python benchmarks/hyperspectral/deep_projected.py --protocol blocks --depths 1 2 3 4
.venv/bin/python benchmarks/hyperspectral/deep_projected.py --protocol standard --depths 1 2 3
```

The projected kernel above has one layer and a closed form, and at the
settings validation chooses it is an RBF kernel. `deep_projected.py` repeats
the layer (a Hadamard on every qubit, then the same nearest-neighbour phase
unitary) up to four times on all inputs of Indian Pines, one qubit per input
(200 on the held-out blocks, 197 on the standard sets). From the second layer
on there is no closed form. `qc4eo/mps.py` computes ⟨X⟩, ⟨Y⟩, and ⟨Z⟩ of every
qubit with a matrix product state: each layer doubles the bond dimension, so
after L layers it is 2^L and nothing is truncated. `tests/test_mps.py` checks
it against a full state vector for up to eight qubits and against the closed
form at one layer.

Inputs, training draws, folds, the grids of kernel width and C, and the two
classical controls are those of `projected_study.py`; the grid of encoding
scales is that study's with 0.1 and 0.4 added. For every depth the setting is
chosen on the training folds and saved before a test pixel is scored, and the
script checks that one layer and the controls reproduce the earlier study on
its own grid. Beside the headline it reports every encoding scale: accuracy,
accuracy with 10,000 shots per expectation value, how far the kernel is from
the nearest RBF kernel on the same inputs, and how much a measured expectation
value differs from pixel to pixel in units of the shot noise.

The simulation is exact and classical. A circuit of fixed depth on a chain is
cheap to simulate with or without a closed form (a factor of 8 per layer and
per qubit), so nothing here bears on quantum advantage. Run times on the
M1 Pro: about 25 minutes for the held-out blocks with four layers, 6 minutes
for the standard sets with three. The result is in `RESULTS.md` under
"A deeper circuit, without a closed form" and in
`hyperspectral/indian_pines_deep_projected.png`; the deeper circuits also
appear as rows in `indian_pines_levers.png` and `indian_pines_standard.png`
and as a panel in the error-map figures of both.

## Physics-guided inputs: mixtures, and shape apart from brightness

```bash
.venv/bin/python benchmarks/tests/test_mixing.py
.venv/bin/python benchmarks/tests/test_physics_features.py
.venv/bin/python benchmarks/hyperspectral/physics_features.py --scene indian_pines
.venv/bin/python benchmarks/hyperspectral/physics_features.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/physics_features.py --scene salinas
```

This study gives the classifier inputs that
follow how a spectrum is formed, to see whether they carry over to unseen
ground better than the spectrum, and whether they help a quantum kernel more
than a classical one. `qc4eo/mixing.py` has the two descriptions.

- **Linear mixing.** A spectrum is written as a mixture of component spectra
  with coefficients that are non-negative and sum to one (fully constrained
  least squares, solved exactly per pixel). The components are extreme pixels
  of the training sample (successive projection) or the mean spectra of the
  training classes. They are spectra of pixels, not of laboratory materials,
  so the coefficients are called mixture coefficients, not abundances.
- **Shape apart from brightness.** A spectrum is split into its direction
  (unit length) and the logarithm of its length. The classifier gets the shape
  alone, or the shape with brightness at a weight chosen by validation.

`physics_features.py` runs eight input representations on the held-out blocks
of Indian Pines, Pavia University, and Salinas, three training draws each: the
spectra, principal components (the control for compression), coefficients on
the same components without the constraints (the control for the constraints),
the mixture coefficients, mixtures on class means, spectra and mixtures
together, shape, and shape with brightness. A ninth row, the spectrum rebuilt
from the constrained mixture, is a diagnostic: it tells a loss of information
in the fit from a loss caused by the coordinates. On each representation it
runs an SVM, the same SVM with edge-aware voting, and the one-layer projected
quantum kernel, whose control is the SVM on the same inputs.

Every fitted step is refitted inside the validation folds, the folds are
grouped by block, and all choices are saved before a test pixel is scored. The
reconstruction error of the mixture model is reported as a diagnostic and is
never an input. Indian Pines and Salinas are at-sensor radiance, so nothing
here retrieves a physical quantity; a radiative-transfer inversion would need
calibration and acquisition metadata that these files do not carry.

Run times on the M1 Pro: about 6 minutes for Indian Pines, 11 for Pavia
University, and 13 for Salinas.

### The constraints, isolated, and the mixture with its residual

```bash
.venv/bin/python benchmarks/hyperspectral/physics_constraints.py --scene indian_pines
.venv/bin/python benchmarks/hyperspectral/physics_constraints.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/physics_constraints.py --scene salinas
```

In the study above the constrained and the unconstrained coefficients each
chose their own number of components, so the gap between them was not the
effect of the constraints alone. A review of the study pointed this out
and proposed a softer use of the mixture: keep what it cannot explain.
`physics_constraints.py` runs both. At every number of components (8, 16, 32,
64) the same extreme pixels are fitted with no constraint, with non-negative
coefficients, and with coefficients that are non-negative and sum to one. It
also scores the residual of the constrained mixture on its own, and the
constrained coefficients together with that residual. Two controls make the
same construction without physics: the unconstrained fit with its residual,
and principal components with what they leave out.

With the components held fixed, the constraints cost accuracy at every size on
Indian Pines and Salinas and do not on Pavia University. Constrained
coefficients with their residual beat the spectra and both controls at every
size on Indian Pines, do nothing on Salinas, and lose on Pavia University, and
validation on the training folds does not tell these cases apart. The numbers
are in `RESULTS.md` under "The constraints, isolated"; the figure is
`hyperspectral/physics_constraints.png`. Run times: 3, 5, and 10 minutes.

Figures: `hyperspectral/physics_features.png` (all representations and models
on the three scenes), `physics_per_class.png` (gain over the spectra, class by
class), and `<scene>_physics_errors.png` with its overlay for each scene (the
reconstruction error of the mixture model as a map, and the SVM's errors on
each representation). The result is in `RESULTS.md` under "Physics-guided
inputs".

## Capacity, generalization, and the case for a quantum advantage

```bash
pip install -e <path to quantum-advantage-checker>     # version 0.3.2; the package is not public
.venv/bin/python benchmarks/tests/test_advantage.py
.venv/bin/python benchmarks/hyperspectral/advantage_check.py --scene indian_pines
.venv/bin/python benchmarks/hyperspectral/advantage_check.py --scene pavia_u
.venv/bin/python benchmarks/hyperspectral/advantage_check.py --scene salinas
.venv/bin/python benchmarks/eo/advantage_check.py
.venv/bin/python benchmarks/hyperspectral/figures.py advantage    # only this study's figures; needs no scene file
.venv/bin/python benchmarks/eo/figures_eo.py advantage
```

What each quantity means, and how to read each panel of the ten figures, is
written under the figure in [RESULTS.md](RESULTS.md#capacity-generalization-and-the-case-for-a-quantum-advantage)
("How to read the figure"): what a high and a low value say about a model, and
what would and would not count towards an advantage.

The `quantum-advantage-checker` package checks whether a quantum method
does a matched task better or faster than a classical one, and records what
each conclusion rests on. Its L1 learning layer (`layers.l1_learning` and
`layers.l1_learning_scaling`) treats every model, quantum or classical, as a
feature map with a read-out, and applies published metrics to it. These two
scripts apply that layer to the models of this benchmark: the 13 methods of
`hyperspectral/run.py` and five classical controls on the held-out blocks of
three scenes, and the models of `eo/run.py` with two controls on EuroSAT and
the Berlin scene. The package computes every
metric. [`qc4eo/advantage.py`](qc4eo/advantage.py) is the bridge: it turns a
fitted model into a feature matrix on its training rows, separates circuit
seconds from classical seconds, estimates Fisher matrices, and reduces the
package's records to what the result files keep.

| Question | What the package computes | Source |
|---|---|---|
| Capacity | Numerical rank and ridge effective degrees of freedom of each read-out; its effective dimension as a share of its parameters; for the circuit classifier and the MLP of equal size, the effective dimension from Fisher matrices at 100 uniform parameter draws | Hastie et al. 2009; Abbas et al. 2021 |
| Generalization, measured | Accuracy on the training rows, on unseen rows of the same kind, and far from them (held-out blocks, or the Berlin scene), at four training sizes | |
| Generalization, predicted | Kernel-target alignment; the share of the labels in the kernel's leading directions; the model complexity s_K over a range of regularization | Cortes et al. 2012; Canatar et al. 2021; Huang et al. 2021 |
| A quantum advantage | The geometric difference from a classical kernel to each gate model, with its training-error term; paired tests of held-out quality against classical comparators on the same inputs; the fewest labels at which each side reaches an accuracy target | Huang et al. 2021; Holm 1979; Mattson et al. 2020 |

How a model enters. A model with a feature map (quantum extreme learning, the
last hidden layer of a network, the expectation values a circuit hands to its
linear layer) enters as that feature matrix. A kernel machine enters as the
N-column matrix whose Gram matrix is its kernel, so its read-out has one
parameter per training row. Targets are coded one column per class, +1 and -1.

What is compared. A gate model is compared with classical models that get the
same inputs: on the hyperspectral scenes an RBF SVM, an MLP with the circuit's
parameter count, and random Fourier features with the read-out of quantum
extreme learning. The annealing formulations and the tensor networks are
compared with the SVM on all bands and with their like-for-like control: the
uncompressed MLP for the tensor networks, the same ensemble and the same
coreset with an exact solver in place of the QUBO, and greedy band selection by
the same criterion. On EuroSAT each quantum model has the control `run.py`
gives it, and every model is trained on the same draws, which `run.py` does not
do, so the accuracies differ from `eurosat.json`.

A model counts as ahead only when it beats every comparator by more than the
tolerance. The first pass gave the tensor networks, the annealing formulations,
and quanvolution a single comparator each, and the package called three of
them ahead at some sizes. Each then got a second comparator before the result
was used; both verdicts are in the result files (`first_pass_comparisons`), and
the report says what changed.

Seconds. The package compares a classical comparator's seconds with the
classical part of a quantum model, not with the cost of simulating it.
`advantage.quantum_clock` times the simulator, the closed-form circuit, the
QUBO solver, and the backward pass that follows a circuit, and the rest is the
model's classical part. Quantum execution time is not estimated, and the
package reports `practical_quantum_advantage: NOT_EVALUATED` in every case.

Declared in the scripts before the study was run: a tolerance of 2 points for
the paired tests (1 point as a sensitivity check), level 0.05 with Holm's
correction over the training sizes, accuracy targets of 40 to 80% (50 to 90%
on EuroSAT) that at most a quarter of the draws may miss, and a threshold on
the geometric difference of one tenth of sqrt(N), because the paper gives no
cut-off. The accuracies of the earlier studies were known by then, so these are
not blind choices; every per-draw score is saved.

Circuits are simulated exactly and QUBOs are solved by simulated annealing, so
this measures formulations, not hardware. Layers L2 to L4 of the package
(resource estimates, control timing, economics) were not applied: they need
circuit counts and device timings that this benchmark does not have.

Results are in `RESULTS.md` under "Capacity, generalization, and the case for a
quantum advantage". Figures: `hyperspectral/advantage_capacity.png`,
`advantage_generalization.png`, `advantage_diagnostics.png`,
`advantage_quantum.png`, and `advantage_verdicts.png` (three scenes side by
side), and the same five for EuroSAT as `eo/eurosat_advantage_*.png`.

## A learned parameterization inside a running model

```bash
.venv/bin/python benchmarks/tests/test_lorenz96.py
.venv/bin/python benchmarks/tests/test_closures.py
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --truth      # test trajectories of the five forcings, kept in benchmarks/data/lorenz96
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --draws 0    # one process per training draw, 0 to 9; the draws are independent
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --merge
.venv/bin/python benchmarks/climate/figures.py parameterization               # only this study's six figures
```

The five climate demos each check one formulation against a classical
solution. This study puts a quantum model inside a simulation, and asks of it
what the Earth-observation tracks ask of a classifier: is it as good as its
classical counterpart on the same inputs, and does its skill carry over to
data from outside the training region.

A weather or climate model resolves the large scales and estimates the effect
of the small ones with a parameterization. The test bed is the two-scale model
of Lorenz (1996) with 8 slow and 256 fast variables, in the configuration of
Arnold et al. (2013), who build on Wilks (2005). The slow variables X_k stand for the
resolved scales, and the term U_k that the fast variables add to the equation
of X_k is what a parameterization has to supply. A closure estimates U_k from
the slow variables, and the reduced model runs with the closure in place of
the fast variables. [`qc4eo/lorenz96.py`](qc4eo/lorenz96.py) has both models
and the scores; [`qc4eo/closures.py`](qc4eo/closures.py) has the closures.

- **Closures**, each on two sets of inputs (X_k alone; X_k with two neighbours
  on each side): linear regression, a cubic polynomial (the usual form of
  closure for this model), an MLP with the circuit's parameter count, a wider MLP, and a
  five-qubit data re-uploading circuit with and without its CNOT ring.
- **Scores.** Offline: the share of the variance of U_k that a closure
  explains on test trajectories. Online, with the reduced model started from
  the true slow variables: how long a forecast stays valid, how far the
  distribution of X_k is from the full model's (Hellinger distance), and
  whether a trajectory blows up.
- **Outside the training climate.** Every closure is trained at the forcing
  F = 20 and scored at F = 12, 16, 20, 24, and 28. A weaker forcing keeps X_k
  inside the range of the training climate and a stronger one takes it outside.
  A wide MLP trained in each test climate is the reference for what the shift
  costs.
- **Shots.** The trained circuit is called with 1 to 1,000 measurements per
  time step, against the same circuit with Gaussian noise of the same variance
  and against noise fitted to the residual of the closure, the usual stochastic
  parameterization of this model.
- **Capacity and paired tests** with the learning layer of
  `quantum-advantage-checker`, as in the section above, for regression
  targets. This part is left out when the package is not installed.

Ten training draws; a draw is 16 new trajectories of the full model (4,096
rows) and a new random start of every network. Learning rates and ridge
strengths are chosen on folds grouped by trajectory, over one grid for the
circuits and the MLPs. The test trajectories are generated with other seeds
and are the same for every draw.

What it found. In the training climate the circuit is level with the MLP of
its size on every score and both input sets, and a wider MLP is ahead of both.
The neighbours of X_k raise the offline score of both by nearly four points
and leave the forecasts as they were. At the stronger forcings the circuit is
behind that MLP on every score: a circuit is periodic in its inputs and turns
back beyond the range it was trained on, where an MLP levels off as the full
model does. The cubic polynomial is worse still there; fitted as in this
study, a large share of the trajectories blow up with it, and with the
coefficients published for the model a few percent do. Called with 100 shots per time step the circuit
forecasts as well as with exact expectation values, because the model adds up
many calls, and Gaussian noise of the same variance does the same. No circuit
is ahead of the classical closures in any cell of the checker's paired test.

Where it comes from. The five climate demos each implement one article; this
study does not. The question (a circuit against a network of its size, its
capacity, shots) is that of Pastori et al. (2026), who score offline on
climate-model output. The test bed, the cubic closure, the red noise, and the
Hellinger distance are those of Arnold et al. (2013). Running the circuit
inside the model and testing it outside its training climate is this
repository's own design, and no article reports these numbers. What can be
checked against a publication is the model: fitted as Arnold et al. fit it,
its cubic closure is the one they print, for both of their settings
(`parameterization_lorenz96.py --published`, and a test in
`tests/test_lorenz96.py`). One difference is on record: they fit the tendency
over one forecast step, and this study fits the subgrid term at one instant,
for every closure alike. `RESULTS.md` has the table of sources and what the
difference changes for the cubic.

The circuits are simulated exactly (32 amplitudes); with shots, measurement
outcomes are sampled from the exact distribution, without device noise. The
numbers are in `RESULTS.md` under "A learned parameterization inside a running
model", inside the section on climate and weather. Figures, all in
`results/climate/`: `parameterization_lorenz96_summary.png` (every closure at
every forcing), `_maps.png` (one forecast of every slow variable beside the
full model, with the difference below it), `_published.png` (the model against
the published closure), `_closures.png` (what the closures learned, beyond
their training range), `_forecast.png`, `_paired.png` (the circuit minus a
classical closure, with intervals), `_shots.png`, and `_capacity.png`.

![One forecast of every slow variable beside the full model, with the difference from the full model below](results/climate/visuals/parameterization_lorenz96_maps.png)

Run time on the 16-core Windows laptop: about 95 minutes per draw with ten
draws in parallel, 15 hours summed over the processes. Most of it is the
cross-validation of the circuits (ten minutes each) and the reduced model,
which calls a circuit at every one of its 4,000 time steps for 800 values of
X_k at once.

## An encoding that cannot turn back, from Earth observation to climate

The circuit of the learned parameterization reads a standardized input with a
free scale in front of the rotation angle, so it is periodic in its inputs
and turns back outside their training range. A pilot study
proposed a bound: squash every input with (2 / pi) arctan and limit every
input scale to one radian. This study tests the bound under the protocols of
the benchmark in both tracks, each time with the classical model of the same
size on the same inputs.

- **Climate** ([`climate/encoding_lorenz96.py`](climate/encoding_lorenz96.py)).
  The ten training draws, test trajectories, grids, and budgets of the learned
  parameterization. Five closures on five inputs (circuit, bounded circuit,
  MLP of the circuit's size, the same MLP on squashed inputs, wide MLP), each
  fitted to two targets: the subgrid term at one instant, and the tendency
  over one forecast step, which is the target of Arnold et al. (2013).
  `--controls` adds two classical closures (a wide MLP on squashed inputs and
  a ridge regression on harmonics of the squashed inputs), and `--scheme`
  runs the closures of the second target with explicit Euler steps.
- **Earth observation**
  ([`hyperspectral/encoding_check.py`](hyperspectral/encoding_check.py)).
  The circuit classifier and the MLP of equal size on the held-out blocks of
  three scenes, ten training draws, with three encodings: clipped at the
  training range (the benchmark's), bounded, and linear.

What it found. Above the training forcing the bounded circuit is ahead of the
circuit in every comparison and close to the MLP on the same inputs, not ahead
of it; in the training climate the bound costs half a point of variance
explained. On the held-out blocks the bound does not help, because a held-out
block leaves the range of the inputs nearly as it was. On the second target
the bounded circuit looked ahead of every classical closure, and two further
classical closures did not remove the lead. The time step did: that target is
exact for an Euler step and the study steps with a Runge-Kutta scheme, and
with Euler steps the bounded circuit is behind the MLP. `RESULTS.md` has the
tables and the figures under the same heading.

![What a closure does beyond its training range, with and without the bounded encoding](results/climate/plots/encoding_lorenz96_curves.png)

```powershell
.venv\Scripts\python.exe benchmarks/climate/encoding_lorenz96.py --draws 0        # to 9, one process each
.venv\Scripts\python.exe benchmarks/climate/encoding_lorenz96.py --controls --draws 0   # to 9
.venv\Scripts\python.exe benchmarks/climate/encoding_lorenz96.py --merge
.venv\Scripts\python.exe benchmarks/climate/encoding_lorenz96.py --scheme --draws 0     # to 9, after the merge
.venv\Scripts\python.exe benchmarks/climate/encoding_lorenz96.py --merge
.venv\Scripts\python.exe benchmarks/climate/figures.py encoding
.venv\Scripts\python.exe benchmarks/hyperspectral/encoding_check.py --scene indian_pines --draws 0   # to 9; also pavia_u, salinas; then --merge
.venv\Scripts\python.exe benchmarks/hyperspectral/figures.py encoding
```

## Paired forecast and map comparisons

These follow-ups use fresh Lorenz-96 trajectories,
geographic holdouts for Sentinel-2, and held-out blocks for hyperspectral. The
comparison figures put the reference beside the classical models and the
candidate predictions, with errors beneath. [Results and figures](RESULTS.md)

Three points of method. The class probabilities in `context_voting.py` are
calibrated with one temperature, which keeps the predicted class. A logistic
regression fitted on the scores of fold models that have not seen every class
changes four predictions in five on Kennedy Space Center, and
`--calibration logistic` keeps that variant as a record. The balanced
agreement of `multispectral_transfer.py` averages over the classes with at
least 20 reference patches. The two Lorenz-96 pilots are reported with spreads
and paired differences, and the encoding study above supersedes their numbers.

```powershell
.venv\Scripts\python.exe benchmarks/climate/lorenz96_followups.py --workers 6
.venv\Scripts\python.exe benchmarks/hyperspectral/context_voting.py --scene indian_pines
.venv\Scripts\python.exe benchmarks/hyperspectral/context_voting.py --scene pavia_u
.venv\Scripts\python.exe benchmarks/hyperspectral/context_voting.py --scene salinas
.venv\Scripts\python.exe benchmarks/hyperspectral/context_voting.py --scene ksc
.venv\Scripts\python.exe benchmarks/eo/soft_voting.py
.venv\Scripts\python.exe benchmarks/eo/multispectral_data.py
.venv\Scripts\python.exe benchmarks/eo/multispectral_data.py --dofa
.venv\Scripts\python.exe -m pip install --target benchmarks/data/multispectral/dofa/vendor --no-deps timm==0.9.2
.venv\Scripts\python.exe benchmarks/eo/multispectral_transfer.py
.venv\Scripts\python.exe benchmarks/climate/figures.py followups
.venv\Scripts\python.exe benchmarks/hyperspectral/figures.py followups
.venv\Scripts\python.exe benchmarks/eo/figures_eo.py followups
.venv\Scripts\python.exe benchmarks/make_report.py
```

## The task of a published study of quantum kernels

A study of large quantum kernels for Indian Pines
([arXiv:2605.17587](https://arxiv.org/abs/2605.17587) · [doi](https://doi.org/10.1109/JSTARS.2026.3727251)) reports a
fidelity kernel with one qubit per band above an RBF kernel, for two and four
classes, with 50 and 100 training pixels, on the 50 bands of largest variance.
The accuracies of this benchmark on the same scene are for another task, so
[`hyperspectral/published_task.py`](hyperspectral/published_task.py) runs the
kernels of the benchmark on the task of that study and puts them beside the
published values. Its docstring lists what is the same as in the source and
what is not: the splits, the circuit, and the search. Ten draws assign the
blocks of the scene to training, validation, and test, so that no block holds
pixels of two sets. The quantum kernels are level with the RBF kernel on both
tasks, and no model is more accurate than its published value.
[Results and the figure](RESULTS.md#the-task-of-a-published-study-of-quantum-kernels)

```powershell
.venv\Scripts\python.exe benchmarks/hyperspectral/published_task.py      # about two minutes
.venv\Scripts\python.exe benchmarks/hyperspectral/figures.py published
.venv\Scripts\python.exe benchmarks/tests/test_published_task.py
```

Save `KSC.mat` and `KSC_gt.mat` under `benchmarks/data/ksc/`. The benchmark
checks both digests before use. [Kennedy Space Center scene archive](https://doi.org/10.5281/zenodo.22828439)

The Sentinel-2 download records STAC item IDs, dates, band scales, and the
reference tile in each site cache. The EO transfer script uses the pinned
DOFA base checkpoint by default and accepts `--skip-dofa` for the reflectance
and ResNet arms alone. [DOFA reference implementation](https://github.com/zhu-xlab/DOFA)
