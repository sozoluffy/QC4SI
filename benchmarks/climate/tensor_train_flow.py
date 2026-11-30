"""Tensor-train (matrix product state) compression of a 2D turbulent vorticity field.

Reproduces the core numerical claim of
    Gourianov, Lubasch, Dolgov, van den Berg, Babaee, Givi, Kiffner, Jaksch
    (2022), "A quantum-inspired approach to exploit turbulence structures",
    Nature Computational Science 2, 30-37;
    Khoromskij (2011), "O(d log N)-quantics approximation of N-d tensors in
    high-dimensional numerical modeling", Constructive Approximation 34, 257-280:
a flow field sampled on a 2^n x 2^n grid can be written as a tensor train over
the binary digits of the grid indices, ordered from coarse to fine scales, and
a turbulent field needs a far smaller bond dimension than an unstructured
field, because correlations between length scales are limited.

This is a classical algorithm ("quantum-inspired": the data structure is the
matrix product state of quantum many-body physics). Nothing quantum is
simulated. Only the representation of one snapshot is tested; the paper goes
further and time-steps the Navier-Stokes equations inside the compressed format.

Steps
    1. Decaying 2D turbulence: pseudo-spectral vorticity solver, 256 x 256,
       2/3-rule dealiasing, RK4, random initial field, integrated for 6 time units.
    2. Quantics encoding: index bits interleaved (x1, y1, x2, y2, ..., x8, y8),
       most significant (coarsest) first, giving 16 sites of dimension 2.
    3. TT-SVD truncated to bond dimension chi, then reconstruction.
    4. The same for a smooth field (four Gaussian vortices) and for white noise.

Run from the repository root:  .venv/bin/python benchmarks/climate/tensor_train_flow.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import scipy.fft as sfft

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import plotting  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

from qc4eo.layout import Results  # noqa: E402
OUT = Results(pathlib.Path(__file__).resolve().parents[1] / "results" / "climate")

GRID = 256
VISCOSITY = 1.0e-3
PEAK_WAVENUMBER = 8.0
T_END, DT = 6.0, 0.005
BONDS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
SHOWN_BONDS = [8, 16, 32, 64]


# ----------------------------------------------------------------------------
# Pseudo-spectral solver for  d(omega)/dt + u . grad(omega) = nu lap(omega)  on [0, 2 pi)^2
# ----------------------------------------------------------------------------
class Spectral:
    def __init__(self, n: int):
        self.n = n
        kx, ky = sfft.rfftfreq(n, 1.0 / n), sfft.fftfreq(n, 1.0 / n)
        self.kx, self.ky = np.meshgrid(kx, ky)  # arrays are indexed [y, x]
        self.k2 = self.kx**2 + self.ky**2
        self.inv_k2 = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)
        self.dealias = ((np.abs(self.kx) <= n // 3) & (np.abs(self.ky) <= n // 3)).astype(float)
        self.weight = np.full(self.k2.shape, 2.0)  # half-spectrum weights for sums over all wavenumbers
        self.weight[:, 0] = 1.0
        self.weight[:, -1] = 1.0

    def velocity(self, w_hat):
        psi_hat = w_hat * self.inv_k2  # omega = -lap(psi), u = d(psi)/dy, v = -d(psi)/dx
        return sfft.irfft2(1j * self.ky * psi_hat), sfft.irfft2(-1j * self.kx * psi_hat)

    def rhs(self, w_hat, nu):
        u, v = self.velocity(w_hat)
        wx, wy = sfft.irfft2(1j * self.kx * w_hat), sfft.irfft2(1j * self.ky * w_hat)
        return -self.dealias * sfft.rfft2(u * wx + v * wy) - nu * self.k2 * w_hat

    def step(self, w_hat, nu, dt):
        k1 = self.rhs(w_hat, nu)
        k2 = self.rhs(w_hat + 0.5 * dt * k1, nu)
        k3 = self.rhs(w_hat + 0.5 * dt * k2, nu)
        k4 = self.rhs(w_hat + dt * k3, nu)
        return w_hat + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def energy(self, w_hat):
        return 0.5 * float((self.weight * np.abs(w_hat) ** 2 * self.inv_k2).sum()) / self.n**4

    def enstrophy(self, w_hat):
        return 0.5 * float((self.weight * np.abs(w_hat) ** 2).sum()) / self.n**4


def turbulence(seed: int = 0):
    """Random initial vorticity with energy spectrum ~ k^4 exp(-2 (k/k0)^2), unit rms velocity, then decay."""
    sp = Spectral(GRID)
    rng = np.random.default_rng(seed)
    k = np.sqrt(sp.k2)
    w_hat = sfft.rfft2(rng.normal(size=(GRID, GRID))) * np.sqrt(k**5 * np.exp(-2 * (k / PEAK_WAVENUMBER) ** 2)) * sp.dealias
    w_hat /= np.sqrt(2 * sp.energy(w_hat))  # energy 1/2, i.e. rms speed 1
    steps = int(round(T_END / DT))
    energy, enstrophy = [sp.energy(w_hat)], [sp.enstrophy(w_hat)]
    for _ in range(steps):
        w_hat = sp.step(w_hat, VISCOSITY, DT)
        energy.append(sp.energy(w_hat))
        enstrophy.append(sp.enstrophy(w_hat))
    energy, enstrophy = np.array(energy), np.array(enstrophy)
    dissipated = 2 * VISCOSITY * DT * (enstrophy.sum() - 0.5 * (enstrophy[0] + enstrophy[-1]))  # trapezoid rule
    u, v = sp.velocity(w_hat)
    spectrum = np.abs(w_hat) ** 2 * sp.weight
    diagnostics = {
        "energy_initial": float(energy[0]), "energy_final": float(energy[-1]),
        "enstrophy_initial": float(enstrophy[0]), "enstrophy_final": float(enstrophy[-1]),
        "energy_budget_relative_error": float(abs((energy[0] - energy[-1]) - dissipated) / dissipated),
        "energy_monotonically_decreasing": bool(np.all(np.diff(energy) < 0)),
        "cfl_number_final": float(max(np.abs(u).max(), np.abs(v).max()) * DT / (2 * np.pi / GRID)),
        "enstrophy_fraction_above_80_percent_of_cutoff": float(spectrum[k > 0.8 * (GRID // 3)].sum() / spectrum.sum()),
        "eddy_turnover_times_simulated": float(DT * np.sqrt(2 * enstrophy).sum()),  # integral of rms vorticity
        "reynolds_number_initial": float(2 * np.pi / VISCOSITY),
    }
    return sfft.irfft2(w_hat), diagnostics


def smooth_field():
    x = np.arange(GRID) * 2 * np.pi / GRID
    X, Y = np.meshgrid(x, x)
    field = np.zeros((GRID, GRID))
    for x0, y0, amplitude in [(1.5, 1.8, 1.0), (4.4, 1.2, -0.8), (2.6, 4.5, -1.0), (5.0, 4.4, 0.7)]:
        dx = np.minimum(np.abs(X - x0), 2 * np.pi - np.abs(X - x0))  # periodic distance
        dy = np.minimum(np.abs(Y - y0), 2 * np.pi - np.abs(Y - y0))
        field += amplitude * np.exp(-(dx**2 + dy**2) / (2 * 0.6**2))
    return field


# ----------------------------------------------------------------------------
# Quantics tensor train with interleaved x and y bits
# ----------------------------------------------------------------------------
def interleave_order(n_bits: int):
    """Axis permutation from (y1..yn, x1..xn) to (x1, y1, x2, y2, ..., xn, yn)."""
    return [axis for k in range(n_bits) for axis in (n_bits + k, k)]


def to_scale_tensor(field):
    n_bits = int(np.log2(field.shape[0]))
    return field.reshape((2,) * (2 * n_bits)).transpose(interleave_order(n_bits))


def from_scale_tensor(tensor):
    n_bits = tensor.ndim // 2
    return tensor.transpose(np.argsort(interleave_order(n_bits))).reshape(2**n_bits, 2**n_bits)


def tt_svd(field, chi: int):
    """Left-to-right TT-SVD keeping at most ``chi`` singular values per bond.

    Returns the cores (shape r_left x 2 x r_right) and the norm discarded at each bond.
    """
    tensor = to_scale_tensor(field)
    sites = tensor.ndim
    cores, discarded, rank = [], [], 1
    rest = tensor.reshape(2, -1)
    for _ in range(sites - 1):
        U, s, Vt = np.linalg.svd(rest, full_matrices=False)
        keep = min(chi, len(s))
        discarded.append(float(np.sqrt((s[keep:] ** 2).sum())))
        cores.append(U[:, :keep].reshape(rank, 2, keep))
        rest = (s[:keep, None] * Vt[:keep]).reshape(keep * 2, -1)
        rank = keep
    cores.append(rest.reshape(rank, 2, 1))
    return cores, discarded


def tt_to_field(cores):
    out = cores[0]
    for core in cores[1:]:
        out = np.tensordot(out, core, axes=(-1, 0))
    return from_scale_tensor(out.reshape((2,) * len(cores)))


def tt_size(cores) -> int:
    return int(sum(core.size for core in cores))


def bond_ranks(field, tolerance: float = 1e-10):
    """Number of singular values above ``tolerance`` (relative) across each cut of the bit chain."""
    tensor = to_scale_tensor(field)
    ranks = []
    for cut in range(1, tensor.ndim):
        s = np.linalg.svd(tensor.reshape(2**cut, -1), compute_uv=False)
        ranks.append(int((s > tolerance * s[0]).sum()))
    return ranks


def best_bipartite_error(field, chi: int) -> float:
    """Largest error forced by any single cut: a lower bound on the error of every tensor train of bond chi."""
    tensor = to_scale_tensor(field)
    worst = 0.0
    for cut in range(1, tensor.ndim):
        s = np.linalg.svd(tensor.reshape(2**cut, -1), compute_uv=False)
        worst = max(worst, float(np.sqrt((s[chi:] ** 2).sum())))
    return worst / float(np.linalg.norm(field))


def compression_curve(field):
    norm = np.linalg.norm(field)
    errors, sizes = [], []
    for chi in BONDS:
        cores, discarded = tt_svd(field, chi)
        error = float(np.linalg.norm(tt_to_field(cores) - field) / norm)
        # Standard TT-SVD guarantee: the error is at most the root-sum-square of what each bond discarded.
        assert error <= np.sqrt(np.sum(np.square(discarded))) / norm * (1 + 1e-9) + 1e-13
        errors.append(error)
        sizes.append(tt_size(cores))
    return np.array(errors), np.array(sizes)


def fourier_references(field, sizes):
    """Two classical ways to spend the same storage, both exact once they hold every non-zero Fourier mode.

    * coarse grid: the field resampled spectrally on an m x m grid with m^2 <= size (all modes up to a cutoff);
    * largest coefficients: the ``size`` largest Fourier coefficients (their positions are not counted as storage).
    """
    n = field.shape[0]
    power = np.abs(sfft.fft2(field)) ** 2
    total = power.sum()
    k = np.abs(sfft.fftfreq(n, 1.0 / n))
    box = np.maximum(k[:, None], k[None, :])  # a mode is kept by an m x m grid if both |kx|, |ky| <= (m - 1) / 2
    ranked = np.cumsum(np.sort(power.ravel())[::-1])
    coarse, largest = [], []
    for size in sizes:
        cutoff = (min(int(np.sqrt(size)), n) - 1) // 2
        coarse.append(float(np.sqrt(max(0.0, 1.0 - power[box <= cutoff].sum() / total))))
        largest.append(float(np.sqrt(max(0.0, 1.0 - ranked[min(size, power.size) - 1] / total))))
    return np.array(coarse), np.array(largest)


# ----------------------------------------------------------------------------
# Checks against independent results
# ----------------------------------------------------------------------------
def self_checks() -> dict:
    # 1. Advection term against a hand-computed case:
    #    omega = cos 2x + cos 3y  gives  -(u w_x + v w_y) = (5/6) sin 2x sin 3y.
    sp = Spectral(64)
    x = np.arange(64) * 2 * np.pi / 64
    X, Y = np.meshgrid(x, x)
    advection = sfft.irfft2(sp.rhs(sfft.rfft2(np.cos(2 * X) + np.cos(3 * Y)), 0.0))
    advection_error = float(np.abs(advection - 5 / 6 * np.sin(2 * X) * np.sin(3 * Y)).max())
    assert advection_error < 1e-12, f"advection term is wrong: {advection_error}"

    # 2. A field made of modes with one |k| has no nonlinear term and decays as exp(-nu k^2 t).
    w0 = np.sin(3 * X) * np.cos(4 * Y) + 0.5 * np.cos(5 * X)
    w_hat, nu, dt, steps = sfft.rfft2(w0), 0.01, 0.01, 200
    for _ in range(steps):
        w_hat = sp.step(w_hat, nu, dt)
    decay_error = float(np.abs(sfft.irfft2(w_hat) - w0 * np.exp(-25 * nu * dt * steps)).max())
    assert decay_error < 1e-9, f"viscous decay is wrong: {decay_error}"

    # 3. Known quantics ranks: a plane wave and a linear ramp both have rank 2 at every bond.
    wave = np.sin(3 * X + 5 * Y)
    ramp = np.arange(64)[None, :] + 64.0 * np.arange(64)[:, None]
    ranks_wave, ranks_ramp = bond_ranks(wave), bond_ranks(ramp)
    assert max(ranks_wave) == 2 and max(ranks_ramp) == 2, (ranks_wave, ranks_ramp)
    cores, _ = tt_svd(wave, 2)
    rank2_error = float(np.linalg.norm(tt_to_field(cores) - wave) / np.linalg.norm(wave))
    assert rank2_error < 1e-12, f"rank-2 tensor train does not reproduce a plane wave: {rank2_error}"
    return {"advection_term_max_error": advection_error, "viscous_decay_max_error": decay_error,
            "plane_wave_max_bond_rank": max(ranks_wave), "linear_ramp_max_bond_rank": max(ranks_ramp),
            "plane_wave_rank2_reconstruction_error": rank2_error}


# ----------------------------------------------------------------------------
def main() -> None:
    start = time.time()
    plotting.setup()
    checks = self_checks()

    vorticity, flow = turbulence()
    assert flow["energy_monotonically_decreasing"] and flow["energy_budget_relative_error"] < 1e-3
    print(f"turbulence solved in {time.time() - start:.0f} s: {flow}")
    fields = {
        "turbulence": vorticity,
        "smooth": smooth_field(),
        "white_noise": np.random.default_rng(1).normal(size=(GRID, GRID)),
    }
    labels = {"turbulence": "Decaying 2D turbulence (vorticity)", "smooth": "Smooth field (four Gaussian vortices)",
              "white_noise": "White noise (no structure)"}

    curves, metrics = {}, {"self_checks": checks, "flow": flow, "grid": GRID, "sites": 16, "bond_dimensions": BONDS}
    for name, field in fields.items():
        errors, sizes = compression_curve(field)
        assert errors[-1] < 1e-12, f"full-rank tensor train does not reproduce the {name} field: {errors[-1]}"
        curves[name] = (errors, sizes)
        first_below = lambda level: next((int(c) for c, e in zip(BONDS, errors) if e < level), None)
        metrics[name] = {
            "relative_error_by_bond_dimension": [float(e) for e in errors],
            "tensor_train_parameters_by_bond_dimension": [int(s) for s in sizes],
            "compression_ratio_by_bond_dimension": [float(field.size / s) for s in sizes],
            "full_rank_relative_error": float(errors[-1]),
            "smallest_listed_bond_for_error_below_10_percent": first_below(0.10),
            "smallest_listed_bond_for_error_below_1_percent": first_below(0.01),
        }
    # Independent lower bound from single cuts of the chain: the tensor train cannot beat it.
    for chi in SHOWN_BONDS:
        bound = best_bipartite_error(vorticity, chi)
        error = curves["turbulence"][0][BONDS.index(chi)]
        assert error >= bound * (1 - 1e-9), "tensor-train error is below the bipartite lower bound"
        metrics["turbulence"][f"bipartite_lower_bound_chi_{chi}"] = bound
    sizes = curves["turbulence"][1]
    coarse, largest = fourier_references(vorticity, sizes)
    metrics["turbulence"]["coarser_grid_error_at_same_parameter_count"] = [float(e) for e in coarse]
    metrics["turbulence"]["largest_fourier_coefficients_error_at_same_parameter_count"] = [float(e) for e in largest]
    metrics["turbulence"]["nonzero_fourier_modes_after_dealiasing"] = int((2 * (GRID // 3) + 1) ** 2)

    # --------------------------------------------------- figure (a): fields
    limit = float(np.abs(vorticity).max())
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.5), constrained_layout=True)
    image = axes[0].imshow(vorticity, cmap=plotting.DIVERGING, vmin=-limit, vmax=limit, origin="lower")
    plotting.image_axes(axes[0], "Original, 256 × 256")
    axes[0].set_xlabel("65,536 grid values")
    for ax, chi in zip(axes[1:], SHOWN_BONDS):
        cores, _ = tt_svd(vorticity, chi)
        index = BONDS.index(chi)
        ax.imshow(tt_to_field(cores), cmap=plotting.DIVERGING, vmin=-limit, vmax=limit, origin="lower")
        plotting.image_axes(ax, f"χ = {chi}: error {100 * curves['turbulence'][0][index]:.0f}%"
                            if curves["turbulence"][0][index] >= 0.095 else f"χ = {chi}: error {100 * curves['turbulence'][0][index]:.1f}%")
        ax.set_xlabel(f"{sizes[index]:,} parameters ({vorticity.size / sizes[index]:.1f}× fewer)")
    bar = fig.colorbar(image, ax=axes, shrink=0.85, pad=0.01)
    bar.set_label("Vorticity (dimensionless units)")
    bar.outline.set_visible(False)
    fig.suptitle("Turbulent vorticity rebuilt from a tensor train truncated to bond dimension χ (classical, quantum-inspired)",
                 x=0.005, ha="left", fontsize=11, fontweight="bold")
    plotting.save(fig, OUT / "tensor_train_flow_fields.png")

    # --------------------------------------------------- figure (b): curves
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    floor = 1e-6  # smaller errors are rounding-level (exact representation) and are not drawn
    visible = lambda e: np.where(e >= floor, e, np.nan)
    for (name, (errors, sizes_n)), colour, marker in zip(curves.items(), plotting.SERIES, ("o", "s", "^")):
        axes[0].loglog(BONDS, visible(errors), marker=marker, color=colour, label=labels[name])
        axes[1].loglog(fields[name].size / sizes_n, visible(errors), marker=marker, color=colour, label=labels[name])
    axes[1].loglog(vorticity.size / sizes, visible(coarse), "--", marker="D", markersize=4, color=plotting.NEUTRAL, linewidth=2,
                   label="Turbulence on a coarser grid with the same\nstorage (spectral truncation, classical reference)")
    axes[0].set_title("Truncation error against bond dimension")
    axes[0].set_xlabel("Bond dimension χ of the tensor train")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256], [1, 2, 4, 8, 16, 32, 64, 128, 256])
    axes[1].set_title("Truncation error against storage saved")
    axes[1].set_xlabel("Compression ratio (grid values / tensor-train parameters)")
    axes[1].axvline(1.0, color=plotting.TEXT_SECONDARY, linewidth=1, linestyle=":")
    axes[1].text(0.93, 1.6e-6, "no saving left\nof this line", fontsize=8.5, color=plotting.TEXT_SECONDARY, va="bottom", ha="right")

    for ax in axes:
        ax.set_ylabel("Relative error of the reconstruction (2-norm)")
        ax.set_ylim(floor, 2.0)
    axes[0].legend(loc="lower left", fontsize=8.5)
    axes[1].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.text(0.5, -0.02, "Errors below 1e-6 (representation exact to rounding) are not drawn.", ha="center",
             fontsize=8.5, color=plotting.TEXT_SECONDARY)
    plotting.save(fig, OUT / "tensor_train_flow_error.png")

    result = {
        "paper": [
            "Gourianov, Lubasch, Dolgov, van den Berg, Babaee, Givi, Kiffner, Jaksch (2022). A quantum-inspired approach to exploit "
            "turbulence structures. Nature Computational Science 2, 30-37.",
            "Khoromskij (2011). O(d log N)-quantics approximation of N-d tensors in high-dimensional numerical modeling. "
            "Constructive Approximation 34, 257-280.",
        ],
        "what_is_simulated": (
            "Classical, quantum-inspired: a 256 x 256 vorticity snapshot of decaying 2D turbulence from a pseudo-spectral solver "
            "is encoded as a quantics tensor train (matrix product state over 16 interleaved index bits), truncated by SVD and "
            "reconstructed. No quantum computation is simulated, and the flow is not time-stepped in the compressed format."
        ),
        "metrics": metrics,
        "runtime_seconds": round(time.time() - start, 2),
    }
    (OUT / "tensor_train_flow.json").write_text(json.dumps(result, indent=2))

    print(f"checks: {checks}")
    print("chi        " + " ".join(f"{c:>8d}" for c in BONDS))
    for name in fields:
        print(f"{name:<11}" + " ".join(f"{e:8.1e}" for e in curves[name][0]))
    print("ratio      " + " ".join(f"{vorticity.size / s:8.2f}" for s in sizes))
    print("coarse grid" + " ".join(f"{e:8.1e}" for e in coarse))
    print("largest F  " + " ".join(f"{e:8.1e}" for e in largest))
    print(f"runtime {result['runtime_seconds']} s")


if __name__ == "__main__":
    main()
