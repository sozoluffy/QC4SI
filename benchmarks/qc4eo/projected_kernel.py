"""One-qubit projections of an exactly contractible nearest-neighbour phase circuit.

For |psi(x)> = exp(i s [sum_j x_j Z_j + beta sum_j x_j x_{j+1} Z_j Z_{j+1}]) |+>^n,
<X_j>+i<Y_j> = exp(-2 i s x_j) product_{k adjacent to j} cos(2 s beta x_j x_k).
The corresponding Gaussian kernel on the one-qubit reduced states is a
projected quantum kernel (Huang et al., Nature Communications 12, 2631, 2021).
The formula is classically efficient and does not model shots or device noise.
"""
import numpy as np


def projected_features(x, scale, coupling):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError('x must be a finite 2D array with at least one feature')
    angles = 2 * scale * x
    attenuation = np.ones_like(x)
    bonds = np.cos(2 * scale * coupling * x[:, :-1] * x[:, 1:])
    attenuation[:, :-1] *= bonds
    attenuation[:, 1:] *= bonds
    return np.concatenate((attenuation * np.cos(angles), -attenuation * np.sin(angles)), axis=1)
