# Climate and weather track

Five small numerical reproductions of results from the quantum-computing-for-climate
literature, and one larger study of a learned parameterization inside a running model
(its own section, at the end). Each of the five scripts is deterministic, uses only
synthetic or model-generated data, and runs from the repository root in under 90 seconds
on a laptop. Nothing here shows, or is meant to show, a quantum advantage: the circuits
are simulated exactly on a classical computer, the "annealing" results use classical
simulated annealing as a stand-in for a D-Wave machine, and two of the five scripts are
purely classical.

Figures and metrics are written to `benchmarks/results/climate/` as `<name>*.png` and
`<name>.json` (keys: `paper`, `what_is_simulated`, `metrics`, `runtime_seconds`). The
numbers below are copied from those JSON files. One figure is drawn separately:
`reservoir_lorenz.py` and the classical control `polynomial_lorenz.py` save their
forecasts, and `figures.py` draws the two reservoirs and the control together.

| Script | Paper(s) | What is simulated | Headline numbers | Run |
|---|---|---|---|---|
| `hhl_poisson.py` | Harrow, Hassidim, Lloyd (2009); caveats from Aaronson (2015) | Full HHL circuit as an exact state vector (phase estimation, eigenvalue-controlled rotation, uncomputation, post-selection) for a finite-difference 1D Poisson problem. exp(iAt) comes from a classical eigendecomposition and the right-hand side is written into the register directly. | 8 unknowns (condition number 32): 1 − fidelity falls from 0.48 at 3 clock qubits to 2.1e-6 at 12, below 1e-3 from 9 clock qubits. 16 unknowns (condition number 116): 0.51 to 3.4e-5, below 1e-3 from 10 clock qubits. Success probability 0.033 and 0.032 (ideal values 0.033 and 0.032). With a uniform clock state instead of the paper's sine-weighted one the error stalls near 1.5e-3 and 3.8e-3. | `.venv/bin/python benchmarks/climate/hhl_poisson.py` |
| `carleman_burgers.py` | Liu, Kolden, Krovi, Loureiro, Trivisa, Childs (2021) | Classical only. Forced viscous Burgers equation on 16 grid points, lifted to the truncated Carleman linear system of order N = 1…4 (16 to 69,904 variables) and integrated with an adaptive Runge-Kutta method; compared with direct integration of the nonlinear ODE. No quantum solver is simulated. | Largest relative error over 0 ≤ t ≤ 3 for N = 1, 2, 3, 4. R = 0.86: 9.2e-4, 2.2e-6, 6.0e-9, 1.6e-11. R = 38 (parameters of the paper's example): 0.17, 0.082, 0.042, 0.023. R = 190 (viscosity five times lower): 0.49, 0.94, 2.2, 6.0 (diverges). | `.venv/bin/python benchmarks/climate/carleman_burgers.py` |
| `reservoir_lorenz.py` | Fujii, Nakajima (2017); Pfeffer, Heyder, Schumacher (2022) | 8-qubit reservoir circuit simulated exactly (angle encoding, fixed random RZZ/RX circuit, 108 Pauli expectation values, classical ridge readout; memory by feeding the previous readout back into the encoding). Baseline: echo state network with 108 units, same readout and tuning budget. Expectation values are exact unless stated. | Held-out Lorenz-63 segment, median over 5 reservoir seeds (min–max). One-step RMSE in standardized units: quantum reservoir 2.1e-6, echo state network 2.2e-6, persistence 0.15. Valid prediction time in Lyapunov times: quantum reservoir 8.6 (8.1–9.1), echo state network 8.8 (8.5–9.8), persistence 0.06. With sampling noise the quantum reservoir drops to 0.6 (10^4 shots per setting) and 1.7 (10^6 shots). | `.venv/bin/python benchmarks/climate/reservoir_lorenz.py` |
| `annealing_4dvar_lorenz96.py` | Kotsuki, Kawasaki, Ohashi (2024) | Classical only. Incremental 4D-Var for 40-variable Lorenz-96 (24 h windows, tangent-linear model, 100 cycles) with the quadratic cost written as a QUBO and minimized by simulated annealing, which stands in for a D-Wave annealer; compared with L-BFGS on the same cost. | Mean analysis RMSE after 20 spin-up cycles: no assimilation 5.08, L-BFGS 0.228, QUBO with signed 4 + 4 bits per variable (320 bits) 0.230, QUBO with 5-bit offset binary (200 bits) 0.238. Increment step 0.05, so the quantization floor is 0.0144 rms per component. Cost left above the exact minimum: 0.085 and 0.84 (0.069 if the exact minimizer is rounded to the grid; 11.9 before minimization). | `.venv/bin/python benchmarks/climate/annealing_4dvar_lorenz96.py` |
| `tensor_train_flow.py` | Gourianov et al. (2022); Khoromskij (2011) | Classical, quantum-inspired. A 256 × 256 vorticity snapshot of decaying 2D turbulence from a pseudo-spectral solver is encoded as a quantics tensor train over 16 interleaved index bits, truncated by SVD to bond dimension χ and reconstructed. | Turbulence: relative error 54%, 29%, 12%, 2.7% at χ = 8, 16, 32, 64, with 45×, 14×, 4.4×, 1.5× fewer parameters than grid values. Smooth field: 5.0% at χ = 8, 0.11% at χ = 16. White noise: 97% at χ = 16, 72% at χ = 64. Spectral truncation to a coarser grid of the same storage gives 21%, 7.9%, 2.0% and an exact copy for the turbulent field. | `.venv/bin/python benchmarks/climate/tensor_train_flow.py` |

## Reading the results

**HHL.** The output of the circuit is a quantum state proportional to the solution; the
figure compares its amplitudes with the classical solution, which a real device could
only sample. The right-hand side has to be loaded as a quantum state, and the number
of clock qubits needed grows with the condition number (one to two more when going
from 8 to 16 unknowns). For this problem the condition number grows as the square of
the grid size, so the example says nothing about a speed-up.

**Carleman linearization.** R is computed as
(‖u_in‖ ‖F2‖ + ‖F0‖ / ‖u_in‖) / |Re λ1| with Euclidean norms of the grid vectors, the
spectral norm of the symmetrized F2 and λ1 the eigenvalue of F1 closest to zero. The
value depends on these conventions (for instance, ‖u_in‖ grows with the square root of
the number of grid points). R < 1 is the condition under which the paper proves
convergence; it is sufficient, not sharp: the case with the paper's own parameters has
R = 38 here and still converges, while a case with R = 190 diverges. The advection term
uses an energy-conserving central difference so that the reference solution exists at
low viscosity.

**Reservoir computing.** The two reservoirs are statistically indistinguishable: the
echo state network has the higher median valid time (8.8 against 8.6 Lyapunov times),
and the ranges over seeds overlap. Both do best with weak input scaling and the
smallest ridge parameter offered (1e-12), a regime that depends on features being
known to many digits. That is free in a state-vector simulation and expensive on
hardware: with 10^6 shots per measurement setting the quantum reservoir's valid time
falls below 2 Lyapunov times. The quantum reservoir without any feedback scores 8.2,
so memory is not what makes the forecast work for this fully observed system.

**4D-Var as a QUBO.** Both encodings resolve the increment in steps of 0.05. Simulated
annealing finds the best representable increment with the signed encoding (difference
of two 4-bit numbers) but not with plain offset binary, where a carry between adjacent
values flips several bits at once; the analysis is 1% and 5% worse than L-BFGS
respectively. The encodings and the annealing schedule are choices of this
demonstration, not taken from the paper, and no statement about annealing hardware
follows from them.

**Tensor train.** Structure is what compresses: the turbulent field sits between the
smooth field and white noise. At this resolution the saving is modest (2.7% error
costs two thirds of the original storage), and a coarser spectral grid of the same
size is more accurate for this band-limited field. Only the representation of one
snapshot is tested; the paper's algorithm also advances the flow in compressed form.

## Checks built into the scripts

Every script asserts its own consistency before producing results and stores the
measured values under `metrics.self_checks` (or `metrics.checks`):

- `hhl_poisson.py`: gate-level QFT against the DFT matrix; exact recovery of A⁻¹b when
  all eigenvalues lie on the clock grid; convergence to `numpy.linalg.solve`.
- `carleman_burgers.py`: Carleman blocks against the product rule; order 1 against the
  closed-form solution of the forced heat equation; energy conservation of the
  advection term.
- `reservoir_lorenz.py`: precomputed circuit matrix against a gate-by-gate `qsim` run;
  estimated largest Lyapunov exponent (0.91) against the value used (0.906);
  persistence and linear-regression baselines.
- `annealing_4dvar_lorenz96.py`: tangent-linear model against finite differences; QUBO
  energy against the cost of the decoded increment; annealer against
  `anneal.brute_force` on 16-bit instances; L-BFGS against a direct linear solve.
- `tensor_train_flow.py`: advection term and viscous decay against closed forms; energy
  budget of the flow; rank 2 for a plane wave and a linear ramp; full-rank tensor train
  reproduces every field to rounding error; errors bracketed by the SVD bounds.

## A learned parameterization inside a running model

`parameterization_lorenz96.py` follows the question of Pastori, Grundner, Eyring, and
Schwabe (2026), who train a variational circuit as a parameterization on climate-model
output and score it offline. Here the question is taken to the standard test bed for
parameterizations, the two-scale model of Lorenz (1996) with 8 slow and 256 fast
variables, where the learned term can also be run inside the model. A closure estimates
the term U_k that the fast variables add to the equation of the slow variable X_k, and the
reduced model runs with the closure in place of the fast variables.

![One forecast of every slow variable beside the full model, with the difference from the full model below, in the training climate and outside it](../results/climate/visuals/parameterization_lorenz96_maps.png)

The figure is the study in one picture: the full model on the left, the reduced model
with three closures beside it, and each forecast minus the full model below. A closure is
good for as long as its lower panel stays pale.

**Where it comes from.** The five scripts above each implement one article. This one does
not. Its question is that of Pastori et al. (2026): a circuit against a network with the
same number of parameters, its capacity, and shots. Its test bed is that of Arnold, Moroz,
and Palmer (2013, [doi:10.1098/rsta.2011.0479](https://doi.org/10.1098/rsta.2011.0479)),
who build on Wilks (2005): the configuration of the model, the cubic closure, the red
noise, and the Hellinger distance for the climate. Running the circuit inside the model,
training at one forcing and testing at others, the neighbours as inputs, and shots against
Gaussian noise of the same variance are this repository's own design, with the rules of
its Earth-observation tracks. No article reports these numbers. `benchmarks/RESULTS.md`
has the table of sources.

Unlike the five scripts above, it takes about an hour (ten training draws, best run as ten
processes), saves its scores and arrays, and has its figures drawn by `figures.py`:

```bash
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --truth
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --draws 0     # and 1 to 9, each in a process of its own
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --merge
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --published   # one minute: the model against the published closure
.venv/bin/python benchmarks/climate/parameterization_lorenz96.py --fields      # one minute: forecasts of the first draw as fields
.venv/bin/python benchmarks/climate/figures.py parameterization
```

What is simulated: the five-qubit circuits exactly, as state vectors with 32 amplitudes.
With shots, measurement outcomes are sampled from the exact distribution, without device
noise. Everything else is classical numerics.

Every closure is trained at the forcing F = 20 and scored at five forcings. The numbers
below are for the closures on five inputs (X_k and two neighbours on each side), mean ±
standard deviation over ten training draws, copied from the result file. The valid time
of a forecast is in model time units; the Hellinger distance is between the distribution
of X_k in the reduced and in the full model.

| Closure | F = 20, the training climate: variance of U explained (%) / valid time / Hellinger distance | F = 28, outside it: the same three |
|---|---|---|
| Circuit, 5 qubits (51 parameters) | 88.8 ± 0.2 / 1.44 ± 0.04 / 0.018 | 73.3 ± 4.3 / 0.68 ± 0.06 / 0.058 |
| MLP with the same number of parameters | 88.6 ± 0.2 / 1.46 ± 0.04 / 0.017 | 83.1 ± 1.1 / 0.86 ± 0.05 / 0.014 |
| MLP, two hidden layers of 32 units | 90.8 ± 0.1 / 1.52 ± 0.06 / 0.013 | 84.3 ± 0.6 / 0.88 ± 0.03 / 0.015 |
| Circuit without entanglement | 86.0 ± 0.1 / 1.45 ± 0.05 / 0.016 | 79.7 ± 1.3 / 0.87 ± 0.02 / 0.029 |
| Cubic polynomial (the usual form of closure, fitted as in this study) | 87.6 ± 0.1 / 1.32 ± 0.02 / 0.018 | 54.1 ± 4.3 / 0.66 ± 0.06 / 0.069, and 20% of the trajectories blow up |
| Linear regression | 80.1 ± 0.0 / 1.17 ± 0.01 / 0.020 | 75.2 ± 0.4 / 0.84 ± 0.00 / 0.041 |
| Wide MLP trained at the test forcing (reference) | 90.8 ± 0.1 / 1.52 ± 0.06 / 0.013 | 88.0 ± 0.1 / 0.96 ± 0.02 / 0.007 |

**Reading the result.** In the training climate the circuit is level with the MLP of its
size on all three scores, with five inputs and with X_k alone, paired over the draws. The
neighbours of X_k raise the variance both explain by nearly four points and do not
lengthen their forecasts, so the offline score overstates what an input is worth inside
the model. Outside the training range the circuit is behind that MLP on every score at
F = 24 and F = 28. The left panel of `parameterization_lorenz96_closures.png` shows why: a
circuit is periodic in its inputs and turns back where an MLP levels off, as the term
itself does. Entanglement is worth 2.7 points of variance explained with five inputs and
nothing with one: without the CNOT ring the circuit is a sum of functions of single
inputs.

**Shots.** Called with 100 measurements per time step the circuit gives a valid time of
1.39 against 1.44 with exact expectation values, and with 1 measurement 0.82. The reduced
model calls the circuit 1,600 times per time unit and adds the calls up, so noise that is
large in one call matters little. This is the opposite of the reservoir above, which
loses most of its valid time at 10,000 shots. Gaussian noise of the same variance gives
the same numbers, so the effect is that of white noise and can be had classically.

**Against the published closure.** Arnold et al. print the cubic closure of this model
for two ratios of the time scales. Fitted as they fit it, the cubic of this repository's
model lies on theirs for both (top row of the figure below), so the test bed is the
published one.

![This repository's Lorenz-96 model against the cubic closure published for it, and what the published target changes inside the reduced model](../results/climate/plots/parameterization_lorenz96_published.png)

The study does not fit their target. They estimate the subgrid tendency from the series of
X over one forecast step; the study takes the subgrid term itself at one instant, for every
closure alike. For the cubic the difference shows inside the model (bottom row): in the
training climate the study's target gives the longer forecasts (1.28 against 1.20 time
units), and at F = 28 the published cubic blows up in 3% of the trajectories where the
cubic of X_k as this study fits it does in 42%.

**The encoding, and the article's target** (`encoding_lorenz96.py`, 27 November 2026).
The loss outside the training climate comes from how the circuit reads a number. With
every input squashed to (-1, 1) by an arctan and every input scale limited to one radian,
the circuit cannot run through a period. Above the training forcing this bounded circuit
is ahead of the circuit in all six comparisons (at F = 28: 82% of the variance against
73%, and a Hellinger distance of 0.018 against 0.058), at a cost of half a point of
variance explained in the training climate. It is then close to the MLP on the same
squashed inputs and not ahead of it.

![What a closure does beyond its training range, and the climate it gives, with and without the bounded encoding](../results/climate/plots/encoding_lorenz96_curves.png)

![One forecast beside the full model for the circuit, the bounded circuit, and the MLP of its size, with the difference below](../results/climate/visuals/encoding_lorenz96_maps.png)

The same run fits every closure to the article's target as well. There the bounded
circuit came out ahead of all five classical closures in five of six cells above the
training forcing, also after two classical closures were added for that reason. The lead
was a property of the test bed: the article's target is the closure with which one
explicit Euler step lands on the full model, and this study steps with a Runge-Kutta
scheme. With Euler steps the same fitted closures put the bounded circuit behind the MLP
(`--scheme`). An apparent lead of a quantum model is checked against more classical
controls first, and then against the test bed.

```bash
.venv/bin/python benchmarks/climate/encoding_lorenz96.py --draws 0      # and 1 to 9; then --controls --draws 0 to 9; then --merge
.venv/bin/python benchmarks/climate/encoding_lorenz96.py --scheme --draws 0   # and 1 to 9, after the merge; then --merge again
.venv/bin/python benchmarks/climate/figures.py encoding
```

**Limits.** One test bed in one configuration; the slow variables are known exactly at
the start of a forecast; a closure sees the present state only; with shots, only sampling
noise is simulated; the shot study is run in the training climate only. At F = 12 the
full model is in a regular regime, where valid times are capped by the horizon and say
little. All of it, with the capacity diagnostics and the paired tests of the
`quantum-advantage-checker` package, is in `benchmarks/RESULTS.md` under "A learned
parameterization inside a running model".

Checks: `tests/test_lorenz96.py` (energy conservation of the advection and coupling terms,
fourth-order time stepping, the single-scale limit, the scores on cases with a known
answer, and the published cubic closure, which the model has to return) and `tests/test_closures.py` (the fast evaluation of the circuit against the
gate-by-gate simulator, mean and variance of the sampled estimate, the classical closures
against closed forms). The script also saves two checks of its own: the NumPy evaluation
of the trained circuits against the simulator, and the closure called once per time step
against the closure called at every stage of the step.
