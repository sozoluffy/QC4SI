"""Closures for the two-scale Lorenz-96 model: models that estimate the subgrid term from the slow variables.

A closure is a regression model. Its inputs are slow variables around X_k (``lorenz96.stencil``)
and its target is U_k, the term that the fast variables supply. Every closure has the interface

    fit(x, u, groups, seed)     x: (rows, inputs), u: (rows,), groups: one label per row
    predict(x)                  the estimate of U for any rows
    features(x)                 what its linear read-out sees, for the capacity diagnostics

``groups`` names the trajectory a row comes from. A setting that is chosen (ridge strength,
learning rate) is chosen by cross-validation with the folds grouped by trajectory, because a
closure is tested on trajectories it has not seen, and every fitted step, the standardization
included, is refitted inside each fold.

The circuits are simulated exactly: a state vector, expectation values without sampling noise.
``Circuit.sampled`` draws measurement outcomes instead, which is the only place where shots
enter. ``Circuit.exact`` is a NumPy evaluation of the trained circuit for use inside a time
loop; ``tests/test_closures.py`` checks it against the gate-by-gate simulator.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures
from torch import nn

from qc4eo import qsim

FOLDS = 4
PHASE_LIMIT = 1.0  # radians: the largest input scale of a bounded circuit, per layer
EPOCHS, BATCH = 100, 512
RATES = (0.01, 0.03, 0.1, 0.3, 1.0)  # learning rates offered to every trained network, circuit or not
RIDGES = (1e-8, 1e-5, 1e-3, 1e-1, 10.0)  # ridge strengths of the polynomial closures, per row


def squash(z):
    """Standardized inputs mapped to (-1, 1) by an arctangent.

    An input far outside the range of the training rows comes close to a bound and never passes
    it. A model that reads squashed inputs therefore levels off outside its training range,
    whatever it does inside it.
    """
    return (2.0 / np.pi) * np.arctan(z)


class Closure:
    """Standardizes inputs and target on the rows it is fitted on, and chooses its setting by grouped cross-validation."""

    key = label = family = ""
    grid: tuple = (None,)

    def __init__(self):
        self.extra = {}
        self.setting = None

    # -- what a subclass provides, all in standardized units
    def _train(self, z, t, setting, seed):
        raise NotImplementedError

    def _output(self, z):
        raise NotImplementedError

    def _features(self, z):
        raise NotImplementedError

    # -- the common part
    def _fit_once(self, x, u, setting, seed):
        self.centre, self.spread = x.mean(0), x.std(0) + 1e-12
        self.u_mean, self.u_std = float(u.mean()), float(u.std() + 1e-12)
        self._train(self._standardized(x), (u - self.u_mean) / self.u_std, setting, seed)

    def _standardized(self, x):
        return (np.asarray(x, dtype=np.float64) - self.centre) / self.spread

    def fit(self, x, u, groups, seed):
        x, u = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
        scores = {}
        if len(self.grid) > 1:
            folds = list(GroupKFold(FOLDS).split(x, u, groups))
            for setting in self.grid:
                errors = []
                for train, held in folds:
                    self._fit_once(x[train], u[train], setting, seed)
                    errors.append(np.mean((self.predict(x[held]) - u[held]) ** 2))
                scores[setting] = float(np.mean(errors))
            self.setting = min(scores, key=scores.get)
        else:
            self.setting = self.grid[0]
        self._fit_once(x, u, self.setting, seed)
        self.extra.update(setting=self.setting, validation_mse={str(k): v for k, v in scores.items()},
                          setting_at_edge_of_grid=bool(len(self.grid) > 1 and self.setting in (self.grid[0], self.grid[-1])))
        return self

    def predict(self, x):
        return self.u_mean + self.u_std * self._output(self._standardized(x))

    def features(self, x):
        return self._features(self._standardized(x))


# ----------------------------------------------------------------------------
# Classical closures
# ----------------------------------------------------------------------------
class Polynomial(Closure):
    """Ridge regression on all monomials of the inputs up to ``degree``.

    With one input and degree 3 it has the form of the cubic closure that is the usual deterministic
    parameterization of this model; with degree 1 it is linear regression.
    """

    family = "classical"
    grid = RIDGES

    def __init__(self, degree):
        super().__init__()
        self.degree = degree
        self.key = {1: "linear", 3: "cubic"}.get(degree, f"polynomial_{degree}")
        self.label = {1: "Linear regression", 3: "Cubic polynomial"}.get(degree, f"Polynomial of degree {degree}")

    def _train(self, z, t, setting, seed):
        self.expand = PolynomialFeatures(self.degree, include_bias=False).fit(z)
        monomials = self.expand.transform(z)
        self.model = Ridge(alpha=setting * len(z)).fit(monomials, t)
        self.extra["parameters"] = int(monomials.shape[1] + 1)

    def _output(self, z):
        return self.model.predict(self.expand.transform(z))

    def _features(self, z):
        return self.expand.transform(z)


def train_regression(model, z, t, epochs, rate, batch, seed):
    """Minibatch Adam on the mean squared error with a cosine schedule; the same loop for every network."""
    torch.manual_seed(seed)
    z, t = torch.as_tensor(z, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        for index in torch.randperm(len(z)).split(batch):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(z[index]).squeeze(-1), t[index]).backward()
            optimizer.step()
        schedule.step()
    return model.eval()


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


class Mlp(Closure):
    """A network with tanh hidden layers and a linear read-out.

    ``bounded=True`` feeds it squashed inputs (``squash``), the control of a bounded circuit.
    """

    family = "classical"
    grid = RATES

    def __init__(self, hidden, key, label, bounded=False):
        super().__init__()
        self.hidden, self.key, self.label, self.bounded = tuple(hidden), key, label, bounded

    def _standardized(self, x):
        z = super()._standardized(x)
        return squash(z) if self.bounded else z

    def _train(self, z, t, setting, seed):
        torch.manual_seed(seed)
        sizes = (z.shape[1],) + self.hidden
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.Tanh()]
        self.body, self.head = nn.Sequential(*layers), nn.Linear(sizes[-1], 1)
        self.model = train_regression(nn.Sequential(self.body, self.head), z, t, EPOCHS, setting, BATCH, seed)
        self.weights = [(m.weight.detach().double().numpy().T, m.bias.detach().double().numpy()) for m in self.body if isinstance(m, nn.Linear)]
        self.readout = (self.head.weight.detach().double().numpy()[0], float(self.head.bias.detach()))
        self.extra["parameters"] = count_parameters(self.model)

    def _features(self, z):
        for weight, bias in self.weights:
            z = np.tanh(z @ weight + bias)
        return z

    def _output(self, z):
        return self._features(z) @ self.readout[0] + self.readout[1]


class Harmonics(Closure):
    """Ridge regression on sines and cosines of the squashed inputs: a classical model of the form a bounded circuit has.

    The features are the first three harmonics of every squashed input and the first harmonic of
    the sum and of the difference of every pair. A bounded circuit is a sum of such terms with
    coefficients tied by its gates; here the coefficients are free and fitted in closed form.
    It follows the Fourier-feature control of the pilot in ``climate/lorenz96_followups.py``.
    """

    family = "classical"
    grid = RIDGES
    key, label = "harmonics_bounded", "Ridge regression on harmonics of the squashed inputs"

    def _features(self, z):
        a = squash(z)
        i, j = np.triu_indices(a.shape[1], k=1)
        angles = np.concatenate((a, 2 * a, 3 * a, a[:, i] + a[:, j], a[:, i] - a[:, j]), axis=1)
        return np.concatenate((np.sin(angles), np.cos(angles)), axis=1)

    def _train(self, z, t, setting, seed):
        features = self._features(z)
        self.model = Ridge(alpha=setting * len(z)).fit(features, t)
        self.extra["parameters"] = int(features.shape[1] + 1)

    def _output(self, z):
        return self.model.predict(self._features(z))


# ----------------------------------------------------------------------------
# Circuit closures
# ----------------------------------------------------------------------------
def ring_permutation(qubits):
    """``source`` such that a CNOT ring maps amplitudes as ``new[:, j] = old[:, source[j]]``."""
    images = qsim.entangle(torch.eye(2**qubits, dtype=qsim.CDTYPE), "ring")  # row i is the image of basis state i
    return images.real.argmax(0).numpy()


def circuit_expectations(theta, scale, source, signs, angles):
    """<Z> of every qubit after the re-uploading circuit, with merged gates.

    The three rotations of a qubit are applied as one gate and the CNOT ring as a permutation of
    the amplitudes (``source``; ``None`` leaves the ring out). It is a module-level function so
    that ``advantage.quantum_clock`` can count its seconds as circuit work.
    """
    rows, n = angles.shape
    state = qsim.zero_state(rows, n)
    for layer_theta, layer_scale in zip(theta, scale):
        fixed = torch.matmul(qsim.rz(layer_theta[:, 1]), qsim.ry(layer_theta[:, 0]))  # (qubits, 2, 2)
        half = 0.5 * layer_scale * angles
        cos, sin = torch.cos(half)[:, :, None].to(qsim.CDTYPE), torch.sin(half)[:, :, None].to(qsim.CDTYPE)
        gates = torch.stack([fixed[None, :, :, 0] * cos + fixed[None, :, :, 1] * sin,  # fixed @ RY(scale * input)
                             fixed[None, :, :, 1] * cos - fixed[None, :, :, 0] * sin], -1)
        for q in range(n):
            psi = state.reshape(rows, 2**q, 2, 2 ** (n - q - 1))
            state = torch.einsum("bij,bajc->baic", gates[:, q], psi).reshape(rows, 2**n)
        if source is not None:
            state = state[:, source]
    return qsim.probabilities(state) @ signs


class _Circuit(nn.Module):
    """Data re-uploading: per layer RY(scale * input) on every qubit, trainable RY and RZ, and a CNOT ring.

    ``expectations`` is the fast evaluation used in training, ``circuit_expectations``.
    ``gate_by_gate`` is the same circuit written with the simulator's gates, kept as the reference.
    ``bounded=True`` limits every input scale to ``PHASE_LIMIT`` radians (a tanh of the trainable
    number). Together with inputs in (-1, 1) the angle an input adds stays within one radian per
    layer, so the circuit cannot run through a period of its input.
    """

    def __init__(self, qubits, layers, entangling, bounded=False):
        super().__init__()
        self.qubits, self.entangling, self.bounded = qubits, entangling, bounded
        self.theta = nn.Parameter(0.3 * torch.randn(layers, qubits, 2))
        self.scale = nn.Parameter(torch.ones(layers, qubits))
        self.head = nn.Linear(qubits, 1)
        self.register_buffer("source", torch.from_numpy(ring_permutation(qubits)))
        self.register_buffer("signs", qsim.z_signs(qubits))

    def scales(self):
        """The scale each layer multiplies its inputs by: the trainable number, or its bounded form."""
        return PHASE_LIMIT * torch.tanh(self.scale) if self.bounded else self.scale

    def gate_by_gate(self, angles):
        state = qsim.zero_state(angles.shape[0], angles.shape[1])
        for theta, scale in zip(self.theta, self.scales()):
            state = qsim.apply_all(state, qsim.ry(scale * angles))
            state = qsim.apply_all(state, qsim.ry(theta[:, 0]))
            state = qsim.apply_all(state, qsim.rz(theta[:, 1]))
            if self.entangling:
                state = qsim.entangle(state, "ring")
        return qsim.expval_z(state)

    def expectations(self, angles):
        return circuit_expectations(self.theta, self.scales(), self.source if self.entangling else None, self.signs, angles)

    def forward(self, angles):
        return self.head(self.expectations(angles))


class Circuit(Closure):
    """A simulated variational circuit with one qubit per input; <Z> of every qubit feeds a linear read-out.

    With fewer inputs than qubits the inputs are repeated over the qubits (qubit q loads input
    q mod inputs), each with its own trainable scale. ``entangling=False`` leaves out the CNOT
    ring, so that every state is a product state.

    ``bounded=True`` is the encoding that cannot turn back: the inputs are squashed to (-1, 1)
    (``squash``) and every input scale is limited to ``PHASE_LIMIT`` radians. A circuit with free
    scales is periodic in its inputs; outside the range of the training rows it repeats what it
    does inside. The bounded circuit levels off there, as a network with tanh units does.
    """

    family = "gate"
    grid = RATES

    def __init__(self, qubits=5, layers=3, entangling=True, bounded=False):
        super().__init__()
        self.qubits, self.layers, self.entangling, self.bounded = qubits, layers, entangling, bounded
        self.key = ("circuit" if entangling else "circuit_product") + ("_bounded" if bounded else "")
        self.label = (f"Circuit, {qubits} qubits" if entangling else f"Circuit, {qubits} qubits, no entanglement") + (", bounded angles" if bounded else "")

    @staticmethod
    def parameter_count(qubits, layers):
        return layers * qubits * 3 + qubits + 1

    def _angles(self, z):
        z = squash(z) if self.bounded else z
        return z[:, np.arange(self.qubits) % z.shape[1]]

    def _train(self, z, t, setting, seed):
        torch.manual_seed(seed)
        self.model = train_regression(_Circuit(self.qubits, self.layers, self.entangling, self.bounded), self._angles(z), t, EPOCHS, setting, BATCH, seed)
        self._export()
        self.extra.update(parameters=count_parameters(self.model), qubits=self.qubits, layers=self.layers)

    def _export(self):
        """The trained circuit as NumPy arrays, in the form ``probabilities`` uses.

        The two RY rotations of a qubit add up to one rotation by ``offset + scale * input``, and
        the RZ rotations of a layer are one diagonal of phases on the basis states.
        """
        with torch.no_grad():
            self.scales = self.model.scales().double().numpy().copy()
            self.offsets = self.model.theta[..., 0].double().numpy().copy()
            turns = self.model.theta[..., 1].double().numpy()
            self.weights = self.model.head.weight.double().numpy()[0].copy()
            self.bias = float(self.model.head.bias)
        self.signs = qsim.z_signs(self.qubits).double().numpy()
        self.phases = np.exp(-0.5j * turns @ self.signs.T)  # (layers, 2**qubits)
        self.source = ring_permutation(self.qubits) if self.entangling else None

    def probabilities(self, z):
        """Outcome probabilities of the computational-basis measurement, shape ``(rows, 2**qubits)``.

        The rows are the last axis of the state, so that every array operation runs over them.
        """
        angles = self._angles(z)
        rows, n = len(angles), self.qubits
        state = np.zeros((2**n, rows), dtype=np.complex128)
        state[0] = 1.0
        for layer in range(self.layers):
            half = 0.5 * (self.offsets[layer] + self.scales[layer] * angles)
            cos, sin = np.cos(half).T, np.sin(half).T  # (qubits, rows)
            for q in range(n):
                psi = state.reshape(2**q, 2, 2 ** (n - q - 1), rows)
                rotated = np.empty_like(psi)
                rotated[:, 0] = cos[q] * psi[:, 0] - sin[q] * psi[:, 1]
                rotated[:, 1] = sin[q] * psi[:, 0] + cos[q] * psi[:, 1]
                state = rotated.reshape(2**n, rows)
            state = state * self.phases[layer][:, None]
            if self.entangling:
                state = state[self.source]
        p = (state.real**2 + state.imag**2).T
        return p / p.sum(1, keepdims=True)

    def _features(self, z):
        return self.probabilities(z) @ self.signs

    def _output(self, z):
        return self._features(z) @ self.weights + self.bias

    # -- three ways to evaluate the trained circuit inside a time loop, all in physical units
    def exact(self, x):
        """Exact expectation values; the same numbers as ``predict``."""
        return self.predict(x)

    def shot_variance(self, x):
        """Variance of the single-shot estimate of U at every row."""
        p = self.probabilities(self._standardized(x))
        outcome = self.signs @ self.weights  # the read-out of each measurement outcome, without the bias
        return self.u_std**2 * np.clip(p @ outcome**2 - (p @ outcome) ** 2, 0.0, None)

    def sampled(self, x, shots, rng):
        """U estimated from ``shots`` measurements of the circuit: every <Z> comes from the same outcomes."""
        p = self.probabilities(self._standardized(x))
        counts = rng.multinomial(shots, p)
        return self.u_mean + self.u_std * ((counts @ self.signs) / shots @ self.weights + self.bias)

    def gaussian(self, x, shots, rng):
        """The exact value plus Gaussian noise with the variance that ``shots`` measurements have at that input.

        The control of ``sampled``: the same mean and variance at every input, and only the shape
        of the distribution differs.
        """
        p = self.probabilities(self._standardized(x))
        outcome = self.signs @ self.weights
        mean = p @ outcome
        deviation = np.sqrt(np.clip(p @ outcome**2 - mean**2, 0.0, None) / shots)
        return self.u_mean + self.u_std * (mean + self.bias + deviation * rng.standard_normal(len(mean)))


# ----------------------------------------------------------------------------
# Random closures for the time loop
# ----------------------------------------------------------------------------
def with_stencil(function, offsets):
    """A function of closure inputs as a function of the state ``(batch, K)`` that ``lorenz96.reduced_run`` calls."""
    from qc4eo.lorenz96 import stencil

    def closure(state):
        return function(stencil(state, offsets).reshape(-1, len(offsets))).reshape(state.shape)

    return closure


def with_white_noise(function, deviation, rng):
    """``function`` plus independent Gaussian noise at every call; ``deviation`` is a number or a function of the inputs."""

    def noisy(x):
        sigma = deviation(x) if callable(deviation) else deviation
        return function(x) + sigma * rng.standard_normal(len(x))

    return noisy


class RedNoise:
    """``function`` plus first-order autoregressive noise, the usual stochastic parameterization of this model.

    The noise of each variable of each trajectory keeps its own state between calls:
    e <- phi e + deviation * sqrt(1 - phi**2) * xi. The first call draws it from its stationary distribution.
    """

    def __init__(self, function, deviation, phi, rng):
        self.function, self.deviation, self.phi, self.rng = function, deviation, phi, rng
        self.state = None

    def __call__(self, x):
        if self.state is None or len(self.state) != len(x):
            self.state = self.deviation * self.rng.standard_normal(len(x))
        else:
            self.state = self.phi * self.state + self.deviation * np.sqrt(1.0 - self.phi**2) * self.rng.standard_normal(len(x))
        return self.function(x) + self.state


def equal_size_hidden(inputs, parameters):
    """Hidden units of a one-hidden-layer network on ``inputs`` whose parameter count is closest to ``parameters``."""
    return max(1, round((parameters - 1) / (inputs + 2)))
