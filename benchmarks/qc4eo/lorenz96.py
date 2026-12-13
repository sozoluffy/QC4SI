"""The two-scale Lorenz-96 model, its reduced form with a closure, and the scores of a closure.

The model (Lorenz 1996) couples K slow variables X_k on a ring to K * J fast variables Y_j on a
longer ring, J of them in the sector of each X_k:

    dX_k/dt = -X_{k-1} (X_{k-2} - X_{k+1}) - X_k + F - U_k,      U_k = (h c / b) * sum of Y_j in sector k
    dY_j/dt = -c b Y_{j+1} (Y_{j+2} - Y_{j-1}) - c Y_j + (h c / b) X_{k(j)}

It is the usual test bed for parameterizations: a weather or climate model resolves the X_k and
has to estimate U_k, the effect of what it does not resolve, from the X alone. The reduced model
keeps only the first equation and takes U_k from a closure, a function of the slow variables:

    dX_k/dt = -X_{k-1} (X_{k-2} - X_{k+1}) - X_k + F - closure(X)_k

Everything here is classical numerics in NumPy. The first axis of every state is a batch of
independent trajectories, so that an ensemble costs one array operation per step.

A closure is called once per time step and its value is held over the four stages of the
Runge-Kutta step, which is how a parameterization is coupled to a dynamical core. That makes a
closure with random output well defined (one draw per step), and ``reduced_run`` treats every
closure the same way.
"""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class TwoScale:
    """Parameters of the model. The defaults are the configuration with 8 slow and 256 fast variables."""

    K: int = 8  # slow variables
    J: int = 32  # fast variables per slow variable
    h: float = 1.0  # coupling strength
    b: float = 10.0  # ratio of the amplitudes
    c: float = 10.0  # ratio of the time scales

    @property
    def coupling(self) -> float:
        return self.h * self.c / self.b


# ----------------------------------------------------------------------------
# Tendencies
# ----------------------------------------------------------------------------
def slow_advection(x):
    """-X_{k-1} (X_{k-2} - X_{k+1}); it conserves the sum of X_k squared."""
    return -np.roll(x, 1, -1) * (np.roll(x, 2, -1) - np.roll(x, -1, -1))


def fast_advection(y, p: TwoScale):
    """-c b Y_{j+1} (Y_{j+2} - Y_{j-1}); it conserves the sum of Y_j squared."""
    return -p.c * p.b * np.roll(y, -1, -1) * (np.roll(y, -2, -1) - np.roll(y, 1, -1))


def subgrid(y, p: TwoScale):
    """U_k, the term of the slow equation that the fast variables supply, shape ``(batch, K)``."""
    return p.coupling * y.reshape(y.shape[:-1] + (p.K, p.J)).sum(-1)


def tendency_over_step(X, forcing, interval):
    """The subgrid term estimated from a series of X alone: what one step of length ``interval`` leaves unexplained.

    ``[-X_{k-1} (X_{k-2} - X_{k+1}) - X_k + F] - (X_k(t + interval) - X_k(t)) / interval`` for a series ``X``
    of shape ``(times, batch, K)`` saved every ``interval``; the result has one time fewer. It is the
    target that Arnold et al. (2013, their eq. 3.3) fit their closure to. It differs from ``subgrid``
    at the same time by the change of the resolved terms within the step.
    """
    return slow_advection(X[:-1]) - X[:-1] + forcing - (X[1:] - X[:-1]) / interval


def tendencies(x, y, forcing, p: TwoScale):
    """dX/dt and dY/dt of the two-scale model."""
    dx = slow_advection(x) - x + forcing - subgrid(y, p)
    dy = fast_advection(y, p) - p.c * y + p.coupling * np.repeat(x, p.J, -1)
    return dx, dy


def reduced_tendency(x, u, forcing):
    """dX/dt of the reduced model for a given value ``u`` of the closure."""
    return slow_advection(x) - x + forcing - u


# ----------------------------------------------------------------------------
# Time stepping
# ----------------------------------------------------------------------------
def step(x, y, forcing, dt, p: TwoScale):
    """One fourth-order Runge-Kutta step of the two-scale model."""
    k1x, k1y = tendencies(x, y, forcing, p)
    k2x, k2y = tendencies(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, forcing, p)
    k3x, k3y = tendencies(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, forcing, p)
    k4x, k4y = tendencies(x + dt * k3x, y + dt * k3y, forcing, p)
    return x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x), y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)


def reduced_step(x, u, forcing, dt):
    """One fourth-order Runge-Kutta step of the reduced model with the closure held at ``u``."""
    k1 = reduced_tendency(x, u, forcing)
    k2 = reduced_tendency(x + 0.5 * dt * k1, u, forcing)
    k3 = reduced_tendency(x + 0.5 * dt * k2, u, forcing)
    k4 = reduced_tendency(x + dt * k3, u, forcing)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def spin_up(batch, forcing, time, dt, p: TwoScale, seed=0):
    """``batch`` independent states on the attractor: random starts, integrated for ``time``."""
    rng = np.random.default_rng(seed)
    x = forcing * (0.5 + 0.1 * rng.standard_normal((batch, p.K)))
    y = 0.1 * rng.standard_normal((batch, p.K * p.J))
    for _ in range(int(round(time / dt))):
        x, y = step(x, y, forcing, dt, p)
    return x, y


def truth_run(x, y, forcing, steps, dt, every, p: TwoScale):
    """Integrate the two-scale model and save X and U every ``every`` steps, the start included.

    Returns ``(X, U, x_end, y_end)`` with X and U of shape ``(steps // every + 1, batch, K)``.
    """
    xs, us = [x.copy()], [subgrid(y, p)]
    for index in range(1, steps + 1):
        x, y = step(x, y, forcing, dt, p)
        if index % every == 0:
            xs.append(x.copy())
            us.append(subgrid(y, p))
    return np.stack(xs), np.stack(us), x, y


def reduced_run(x, closure, forcing, steps, dt, every, bound=1e3, scheme="rk4"):
    """Integrate the reduced model with ``closure`` and save X every ``every`` steps, the start included.

    ``closure(x)`` maps an array ``(batch, K)`` to U of the same shape and is called once per
    step. A trajectory that leaves ``[-bound, bound]`` or stops being finite has blown up: it is
    frozen at NaN from then on, and the second return value marks it. ``scheme="euler"`` takes
    one explicit Euler step per time step instead of a Runge-Kutta step: the scheme for which
    ``tendency_over_step`` is the exact closure.
    """
    x = np.array(x, dtype=np.float64)
    blown = np.zeros(len(x), dtype=bool)
    out = [x.copy()]
    for index in range(1, steps + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            u = np.where(blown[:, None], 0.0, closure(np.where(blown[:, None], 0.0, x)))
            x = reduced_step(x, u, forcing, dt) if scheme == "rk4" else x + dt * reduced_tendency(x, u, forcing)
            blown |= ~np.all(np.isfinite(x) & (np.abs(x) <= bound), axis=1)
        x[blown] = np.nan
        if index % every == 0:
            out.append(x.copy())
    return np.stack(out), blown


def stencil(x, offsets):
    """The inputs of a closure for every k: X_{k+o} for each offset o, shape ``(..., K, len(offsets))``."""
    return np.stack([np.roll(x, -o, -1) for o in offsets], -1)


# ----------------------------------------------------------------------------
# Scores
# ----------------------------------------------------------------------------
def valid_time(forecast, truth, scale, threshold, interval):
    """How long each forecast stays within ``threshold`` of the truth.

    ``forecast`` and ``truth`` have shape ``(times, batch, K)`` and start from the same state.
    The error at a time is the root-mean-square difference over the K variables divided by
    ``scale`` (the standard deviation of X in the climate of the truth). The valid time is the
    first saved time at which it exceeds the threshold, and the whole horizon when it never does.
    A forecast that has blown up is no longer valid.
    """
    with np.errstate(invalid="ignore"):
        error = np.sqrt(np.mean((forecast - truth) ** 2, axis=-1)) / scale
    bad = ~(error <= threshold)  # NaN counts as bad
    first = np.where(bad.any(0), bad.argmax(0), len(error) - 1)
    return first * interval


def hellinger(a, b, bins=60, low=None, high=None):
    """Hellinger distance between the distributions of two samples, from histograms on common bins.

    0 for identical histograms and 1 for histograms that do not overlap. Values that are not
    finite are left out.
    """
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return 1.0
    low = min(a.min(), b.min()) if low is None else low
    high = max(a.max(), b.max()) if high is None else high
    edges = np.linspace(low, high, bins + 1)
    p = np.histogram(np.clip(a, low, high), edges)[0] / len(a)
    q = np.histogram(np.clip(b, low, high), edges)[0] / len(b)
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q)))))


def autocorrelation(series, lags):
    """Autocorrelation of X at the given lags (in saved steps), averaged over trajectories and variables.

    ``series`` has shape ``(times, batch, K)``. Trajectories with a value that is not finite are left out.
    """
    keep = np.all(np.isfinite(series), axis=(0, 2))
    series = series[:, keep]
    if series.shape[1] == 0:
        return np.full(len(lags), np.nan)
    anomaly = series - series.mean()
    variance = np.mean(anomaly**2)
    return np.array([np.mean(anomaly[: len(anomaly) - lag] * anomaly[lag:]) / variance for lag in lags])
