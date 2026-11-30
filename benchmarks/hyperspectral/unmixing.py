"""Linear spectral unmixing as a QUBO, after Riet et al. (2025).

    python benchmarks/hyperspectral/unmixing.py

Each pixel of a hyperspectral image is modelled as a mixture of a few pure
spectra (endmembers); unmixing recovers the mixing fractions (abundances). The
abundances are written in fixed-point binary, which turns the constrained
least-squares problem into a QUBO with ``endmembers * bits`` variables.

As in the paper, the mixtures are artificial: four endmembers are the mean
spectra of four Pavia University classes, and a 48 x 48 image is mixed from
them with known abundances and added noise. Three solvers are compared:

* simulated annealing on the QUBO (the stand-in for a quantum annealer),
* exhaustive search on the same QUBO (its exact optimum, which shows how much
  error comes from the binary encoding rather than from the solver),
* fully constrained least squares, the classical reference.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls

from common import RESULTS, Scene, save_json
from qc4eo import anneal

ENDMEMBERS = ["Meadows", "Asphalt", "Bare soil", "Metal sheets"]
SIZE, BITS, SNR_DB = 48, 4, 30.0


def make_scene(rng):
    scene = Scene("pavia_u")
    spectra = []
    for name in ENDMEMBERS:
        pixels = scene.train_pool[scene.labels[scene.train_pool] == scene.classes.index(name) + 1]
        spectra.append(scene.cube[pixels].mean(0) / 8000.0)
    endmembers = np.stack(spectra, 1)  # (bands, K)
    fields = np.stack([gaussian_filter(rng.normal(size=(SIZE, SIZE)), 7) for _ in ENDMEMBERS], -1)
    fields = 2.0 * fields / fields.std()
    abundance = np.exp(fields) / np.exp(fields).sum(-1, keepdims=True)
    clean = abundance.reshape(-1, len(ENDMEMBERS)) @ endmembers.T
    noise = rng.normal(size=clean.shape) * np.sqrt((clean**2).mean() / 10 ** (SNR_DB / 10))
    return endmembers, abundance.reshape(-1, len(ENDMEMBERS)), clean + noise


def qubo_terms(endmembers, bits):
    """Quadratic part shared by all pixels, and the map from a pixel's spectrum to its linear part."""
    k = endmembers.shape[1]
    decode = np.kron(np.eye(k), 2.0 ** -np.arange(1, bits + 1)[None, :])  # abundances = decode @ q
    penalty = (endmembers**2).sum() / k
    ones = decode.sum(0)
    quadratic = decode.T @ endmembers.T @ endmembers @ decode + penalty * np.outer(ones, ones)
    linear = lambda pixels: -2.0 * (pixels @ endmembers @ decode + penalty * ones[None, :])
    return decode, quadratic, linear


def exact(quadratic, linear_terms):
    """Global minimum of every pixel's QUBO by enumerating all bit strings."""
    n = quadratic.shape[0]
    states = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.float32)
    base = np.einsum("si,ij,sj->s", states, quadratic.astype(np.float32), states)
    best, energy = [], []
    for chunk in np.array_split(linear_terms, max(1, len(linear_terms) // 128)):
        total = base[:, None] + states @ chunk.T.astype(np.float32)
        index = total.argmin(0)
        best.append(states[index])
        energy.append(total[index, np.arange(len(chunk))])
    return np.concatenate(best), np.concatenate(energy)


def fully_constrained_least_squares(endmembers, pixels, weight=50.0):
    """Non-negative least squares with the sum-to-one constraint added as a heavily weighted row."""
    design = np.vstack([endmembers, weight * np.ones((1, endmembers.shape[1]))])
    return np.stack([nnls(design, np.append(pixel, weight))[0] for pixel in pixels])


def rmse(estimate, truth):
    return float(np.sqrt(((estimate - truth) ** 2).mean()))


def main():
    start = time.time()
    rng = np.random.default_rng(0)
    endmembers, truth, pixels = make_scene(rng)

    decode, quadratic, linear = qubo_terms(endmembers, BITS)
    terms = linear(pixels)
    annealed, annealed_energy = [], []
    for index, term in enumerate(terms):
        # The endmember spectra are strongly correlated, so the energy landscape is rugged even at 16 variables:
        # with 8 reads of 60 sweeps the optimum is found for under half of the pixels, with these settings for about 98%.
        x, value, _, _ = anneal.solve_qubo(quadratic + np.diag(term), num_reads=32, num_sweeps=400, seed=index, cooling=1e5)
        annealed.append(x)
        annealed_energy.append(value)
    annealed = np.array(annealed) @ decode.T
    optimum, optimum_energy = exact(quadratic, terms)
    reached = float((np.array(annealed_energy) <= optimum_energy + 1e-4).mean())
    classical = fully_constrained_least_squares(endmembers, pixels)

    floor = {}
    for bits in (2, 3, 4):
        d, q, lin = qubo_terms(endmembers, bits)
        floor[bits] = rmse(exact(q, lin(pixels))[0] @ d.T, truth)

    results = {
        "paper": ["Riet et al. 2025, Quantum annealing for linear spectral unmixing: A proof-of-concept"],
        "what_is_simulated": "The paper's QUBO formulation, solved by classical simulated annealing and by exhaustive search. "
                             "Mixtures are artificial, built from mean spectra of four Pavia University classes.",
        "setup": {"endmembers": ENDMEMBERS, "pixels": SIZE * SIZE, "bits_per_abundance": BITS,
                  "qubo_variables": len(ENDMEMBERS) * BITS, "snr_db": SNR_DB},
        "metrics": {
            "abundance_rmse_simulated_annealing": rmse(annealed, truth),
            "abundance_rmse_exact_qubo_optimum": rmse(optimum @ decode.T, truth),
            "abundance_rmse_fully_constrained_least_squares": rmse(classical, truth),
            "pixels_where_annealing_reached_the_optimum": reached,
            "exact_optimum_rmse_by_bits": floor,
            "mean_abundance_sum_simulated_annealing": float(annealed.sum(1).mean()),
        },
        "runtime_seconds": round(time.time() - start, 1),
    }
    save_json(RESULTS / "unmixing.json", results)

    # Abundance maps (pixels x endmembers) for the figure, which figures.py draws.
    np.savez_compressed(RESULTS / "unmixing.npz", truth=truth.astype(np.float32), annealed=annealed.astype(np.float32),
                        classical=classical.astype(np.float32))
    print(results["metrics"])


if __name__ == "__main__":
    main()
