"""Draw every figure of the benchmark suite from the saved results.

    python benchmarks/make_figures.py            # all tracks
    python benchmarks/make_figures.py eo         # one track: eo, hyperspectral, or climate

Nothing is trained. The benchmark scripts write JSON metrics and ``.npz`` arrays to
``benchmarks/results/``; the three figure modules read them:

* ``eo/figures_eo.py``            EuroSAT models and the Berlin scene
* ``hyperspectral/figures.py``    Pavia University and Indian Pines
* ``climate/figures.py``          the Lorenz-63 forecast figure and the Lorenz-96 parameterization study

The other climate figures are drawn by the demos themselves, which take seconds, so ``climate``
also re-runs those. ``climate/parameterization_lorenz96.py`` takes about an hour and is not
re-run: its figures are drawn from its saved results. Each module runs in its own process
because the EuroSAT and hyperspectral tracks both have a module called ``common``.

All figures share one style, ``qc4eo/plotting.py``, with one colour convention: ``RdBu`` for continuous quantities and accuracy tables,
seaborn's ``rocket`` for class maps with the unlabelled background at its dark end.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
TRACKS = {
    "eo": ["eo/figures_eo.py"],
    "hyperspectral": ["hyperspectral/figures.py"],
    "climate": ["climate/hhl_poisson.py", "climate/carleman_burgers.py", "climate/annealing_4dvar_lorenz96.py",
                "climate/tensor_train_flow.py", "climate/reservoir_lorenz.py", "climate/polynomial_lorenz.py", "climate/figures.py"],
}


def main():
    chosen = sys.argv[1:] or list(TRACKS)
    unknown = [name for name in chosen if name not in TRACKS]
    if unknown:
        sys.exit(f"unknown track {unknown}; choose from {list(TRACKS)}")
    for name in chosen:
        for script in TRACKS[name]:
            print(f"== {script}", flush=True)
            subprocess.run([sys.executable, str(ROOT / script)], check=True)
    figures = sorted(path for path in (ROOT / "results").glob("*/*/*") if path.suffix in (".png", ".jpg"))
    print(f"{len(figures)} figures in {ROOT / 'results'}")


if __name__ == "__main__":
    main()
