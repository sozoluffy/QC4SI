# QC4SI: guide for an agent working in this repository

Read this before changing anything. Numbers live in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md), which is generated from result files and is the
source of truth. A one-page summary with the findings is [llms.txt](llms.txt), and the same as data
is [benchmarks/results/summary.json](benchmarks/results/summary.json).

## What this repository is

1. **A reading list** ([README.md](README.md)) on quantum computing for Earth observation and for
   weather and climate modeling, restricted on purpose to fundamental works. Inclusion rules are in
   [CONTRIBUTING.md](CONTRIBUTING.md); every identifier is checked by `scripts/check_refs.py`.
2. **A benchmark suite** ([benchmarks/](benchmarks/)): numerical implementations of the method
   papers on the list, each tested on data it has not seen, beside classical models on the same
   inputs. Three tracks: `eo/` (EuroSAT, tested on a Sentinel-2 scene of Berlin),
   `hyperspectral/` (pixel classifiers on held-out blocks of a scene), and `climate/` (five
   algorithm checks, and a circuit as a component of the two-scale Lorenz-96 model).
3. **Two documents** in [report/](report/), as PDFs: a technical report
   (`QC4SI_technical_report.pdf`) and a paper (`QC4SI_paper.pdf`). Their LaTeX sources are not
   part of the repository.

What the benchmark found, in one sentence: the quantum models are as accurate as the classical
model on the same inputs in the best cases and never more accurate, the inputs matter more than
the model family, and accuracy beside the training data does not carry over to unseen data. The
findings with their numbers are in `llms.txt`.

## What may be claimed

Every gate-based circuit is simulated exactly on a conventional computer. Every "annealing" result
is a QUBO solved by classical simulated annealing. The numbers test formulations, not hardware. No
result here shows a quantum advantage, and none is to be described as one. Where a quantum model
is ahead of its classical counterpart, say by how much, over how many training draws, and which
classical model is above both.

## Map

| Path | Role |
|---|---|
| `README.md`, `CONTRIBUTING.md`, `references.bib` | The reading list, its inclusion rules, and generated BibTeX |
| `llms.txt`, `benchmarks/results/summary.json` | The entry points for a language model: findings, research questions with answers, every model against its classical counterpart. Written by `scripts/make_summary.py` |
| `CITATION.cff`, `LICENSE`, `ATTRIBUTION.md` | How to cite; CC BY-NC 4.0 for the code, the text, the figures, and the result files, i.e., non-commercial use with credit; credits and terms of every data source |
| `benchmarks/README.md` | What is implemented, what is not, and the commands of every study |
| `benchmarks/qc4eo/` | Shared code: the state-vector simulator (`qsim.py`), the QUBO solver (`anneal.py`), kernels, the matrix-product-state simulator, voting, the Lorenz-96 model and its closures, the helpers of a study run (`runs.py`, with the clock that separates circuit seconds from classical seconds), the one figure style (`plotting.py`), and the folders of the result files (`layout.py`) |
| `benchmarks/eo/`, `benchmarks/hyperspectral/`, `benchmarks/climate/` | The three tracks. A script runs a study and saves JSON and `.npz`; the track's figure module (`figures_eo.py`, `figures.py`) draws from the saved files |
| `benchmarks/results/<track>/` | The results of a track, in four folders: `json/` (the numbers a study wrote), `arrays/` (saved predictions and forecasts, `.npz`), `plots/` (charts of numbers), and `visuals/` (maps, fields, and images). A script names a file and not its folder; `qc4eo/layout.py` holds the rule |
| `benchmarks/data/` | Downloads and per-draw parts; ignored by git |
| `benchmarks/tests/test_*.py` | One file per helper, each on cases with a known answer; run each file with Python |
| `benchmarks/make_report.py` | Result files to `benchmarks/RESULTS.md`, including its sentences |
| `report/QC4SI_paper.pdf`, `report/QC4SI_technical_report.pdf` | The paper and the technical report. They hold no result of their own: every number in them comes from the result files |
| `benchmarks/make_latex.py`, `benchmarks/markdown_tables.py` | `RESULTS.md` and result files to the generated parts of the two documents: the results section of the report, the numbers both documents quote, the paper's tables and appendix. The output goes to `report/generated/`, which is not tracked |
| `benchmarks/paper_figures.py` | The five figures that only the paper uses, into `report/figures/` (not tracked) |
| `scripts/make_arxiv.py` | A self-contained copy of the paper for upload to arXiv. It needs the LaTeX source of the paper |
| `scripts/make_summary.py` | `llms.txt` and `summary.json`, cut from the paper and the result files. It needs the LaTeX source of the paper |
| `scripts/check_refs.py`, `scripts/check_links.py` | Identifiers against the registries; relative links and anchors of the Markdown files |

The scripts of the capacity study are not part of the repository. Its result files
(`<scene>_advantage.json`, `eurosat_advantage.json`, and the capacity part of
`parameterization_lorenz96.json`) and the code of its figures are, so its figures and its part
of `RESULTS.md` can be regenerated.

## How a number reaches a reader

```
study script -> results/<track>/*.json, *.npz -> make_report.py -> RESULTS.md
                                              -> make_latex.py  -> tables and numbers -> the two PDFs in report/
                                                                -> make_summary.py -> llms.txt, summary.json
```

Never edit by hand: `benchmarks/RESULTS.md`, `llms.txt`, `benchmarks/results/summary.json`,
`references.bib`. Change the code or the result, and regenerate.
A sentence of the report or the paper that rests on an order or a sign has a `claim(...)` in
`make_latex.py`; the build stops when a result no longer supports it.

The LaTeX sources of the two documents are not part of the repository, so the last steps, i.e.,
compiling the documents and running `scripts/make_arxiv.py` and `scripts/make_summary.py`, cannot
be repeated from the repository alone. Everything up to `RESULTS.md` and `make_latex.py` can.

## Commands

Run from the root of the repository, with the interpreter of the environment
(`.venv/bin/python`, or `.venv\Scripts\python.exe` on Windows).

```bash
for t in benchmarks/tests/test_*.py; do .venv/bin/python "$t"; done   # every test file
.venv/bin/python scripts/check_links.py
.venv/bin/python benchmarks/make_report.py        # result files -> RESULTS.md
.venv/bin/python benchmarks/make_latex.py         # RESULTS.md -> the generated parts of the documents; checks every claim
.venv/bin/python benchmarks/paper_figures.py      # the paper's own figures
```

The commands of every study are in [benchmarks/README.md](benchmarks/README.md). A study is not
re-run to redraw a figure: the figure modules draw from saved results
(`benchmarks/make_figures.py`, or `figures.py <study>` in a track).

## Rules that keep the results trustworthy

Each exists because breaking it produced a wrong conclusion at least once.

- Say what is simulated, in every document.
- Give a quantum model a classical control on the same inputs, and more than one. A control differs
  from the model in one thing only.
- Never select on the test set. Fix the configuration before looking at test scores.
- Refit every fitted step inside the validation folds, and group the folds the way the test is
  grouped (by block, by trajectory).
- Tune the control and the quantum model over the same grid, and widen the grid when a choice sits
  at its edge.
- Report spread: at least three training draws, and paired differences with intervals where two
  models share the draws.
- A model is ahead only against every comparator. If a quantum model seems ahead, assume the
  classical side is under-tuned and check that first; then check the test bed (the target, the
  numerical scheme, and the score against each other).
- A kernel of quantum form that reduces to a classical one is a classical result. Label it so.
- Score a learned component inside the model it serves, and test outside the training range.
- On an unbalanced task, balance the training set and report class-averaged scores. A score needs
  enough reference samples; list a class below the minimum and leave it out of the average.
- A step that prepares a prediction (a calibration, a vote) is checked for what it changes.
- A saved map is the model's own prediction, and every training run is saved, not only the first.
- A selected example is shown with the rule by which it was selected and the result over all
  draws beside it.
- Published numbers are traceable to a table or figure of the source, and a test bed taken from
  an article is checked against a number the article prints.
- Numbers reach a document only through result files. Figures come only from saved results, in the
  one style of `qc4eo/plotting.py`. A figure of a metric gets a reading guide in the same change.
- Every result is drawn beside the truth: a map beside its reference with the errors below, a
  forecast beside the full model with the difference below.
- Look at every figure and every compiled page after generating it.
- A quantum model's seconds are those of its classical part, not of its simulation.

## Before claiming an improvement

Run it under every protocol that applies, with at least three training draws and a classical
control on the same inputs; fix the configuration before looking at test scores; regenerate
`RESULTS.md` and the figures; run every test file; open the figures.
