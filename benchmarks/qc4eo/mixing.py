"""Two simple physical descriptions of a pixel's spectrum.

**Linear mixing.** A pixel that holds several materials has, to a first approximation, the
spectrum ``x = M a``: the columns of ``M`` are the spectra of the components and ``a`` are their
shares, with ``a >= 0`` and ``sum(a) = 1``. ``extreme_pixels`` picks component spectra from the
data, and ``simplex_coefficients`` solves for ``a`` under both constraints (fully constrained
least squares). ``nonnegative_coefficients`` keeps only ``a >= 0``, and ``free_coefficients``
solves the same least-squares problem without either constraint, which is a linear map of the
spectrum. On the same components the three differ in the constraints and in nothing else.

The components found this way are spectra of pixels, not of laboratory materials, so the shares
are called mixture coefficients here, not abundances.

**Shape and brightness.** Illumination scales a spectrum by a factor to a first approximation.
``shape_and_brightness`` splits a spectrum into its direction (unit length) and the logarithm of
its length, so that a model can use either or both.

Everything here is classical and deterministic.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def extreme_pixels(spectra, count):
    """Indices of ``count`` rows of ``spectra`` chosen by successive projection.

    The row of largest norm is taken first; the data are then projected onto the complement of
    every row taken so far and the row of largest remaining norm is taken next. If the data are
    exact mixtures of ``count`` components that each occur pure, these are the pure pixels.
    """
    residual = np.asarray(spectra, dtype=np.float64).copy()
    chosen = []
    for _ in range(count):
        norms = np.einsum("ij,ij->i", residual, residual)
        j = int(np.argmax(norms))
        if norms[j] <= 0:
            break
        chosen.append(j)
        direction = residual[j] / np.sqrt(norms[j])
        residual -= np.outer(residual @ direction, direction)
    return np.array(chosen, dtype=int)


def _reduce(components):
    """QR factors of the component matrix: least squares in ``bands`` dimensions becomes least squares in ``count`` dimensions."""
    q, r = np.linalg.qr(np.asarray(components, dtype=np.float64).T)  # (bands, count) = q r
    return q, r


def simplex_coefficients(spectra, components, weight=1e4):
    """Mixture coefficients ``a >= 0``, ``sum(a) = 1`` that best reconstruct each spectrum from the rows of ``components``.

    Fully constrained least squares after Heinz & Chang (2001): the sum-to-one condition is added
    as one heavily weighted equation and the non-negative problem is solved exactly for each
    spectrum. ``weight`` is that equation's weight relative to the size of the component spectra;
    the sum then equals 1 to about 1e-8.
    """
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    q, r = _reduce(components)
    count = r.shape[1]
    delta = weight * np.abs(r).max()
    system = np.vstack([r, np.full((1, count), delta)])
    targets = np.hstack([spectra @ q, np.full((len(spectra), 1), delta)])
    out = np.empty((len(spectra), count))
    for i, target in enumerate(targets):
        out[i] = nnls(system, target)[0]
    return out


def nonnegative_coefficients(spectra, components):
    """Coefficients ``a >= 0`` without the sum-to-one condition (non-negative least squares, exact per spectrum)."""
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    q, r = _reduce(components)
    out = np.empty((len(spectra), r.shape[1]))
    for i, target in enumerate(spectra @ q):
        out[i] = nnls(r, target)[0]
    return out


def free_coefficients(spectra, components):
    """Least-squares coefficients on the same components without any constraint: a linear map of the spectrum."""
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    return spectra @ np.linalg.pinv(np.asarray(components, dtype=np.float64))


def reconstruction_error(spectra, components, coefficients):
    """Relative error of each reconstruction: ``|x - a M| / |x|``."""
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    residual = spectra - coefficients @ np.asarray(components, dtype=np.float64)
    return np.linalg.norm(residual, axis=1) / np.maximum(np.linalg.norm(spectra, axis=1), 1e-12)


def shape_and_brightness(spectra):
    """Each spectrum as a unit vector, and the logarithm of its length as a column."""
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    length = np.maximum(np.linalg.norm(spectra, axis=1, keepdims=True), 1e-12)
    return spectra / length, np.log(length)
