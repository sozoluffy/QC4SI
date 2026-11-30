"""The climate figures that are drawn from saved arrays: the Lorenz-63 forecast and the Lorenz-96 parameterization study.

    python benchmarks/climate/figures.py                     # both
    python benchmarks/climate/figures.py parameterization    # only the Lorenz-96 study
    python benchmarks/climate/figures.py followups            # only the closure comparisons

``reservoir_lorenz.py`` saves the closed-loop forecasts of the two reservoirs and
``polynomial_lorenz.py`` the forecast of the classical control that fits a quadratic vector
field. The three share the trajectory, the held-out starts, the threshold, and the horizon, so
they are shown in one figure. ``parameterization_lorenz96.py`` takes about an hour, so it saves
its scores and arrays and its eight figures are drawn here; a name after ``parameterization``
(``maps``, ``published``, ...) draws only that one. Nothing is trained here. The other climate
figures are drawn by their own scripts, which run in seconds.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import plotting as P  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from qc4eo.layout import Results  # noqa: E402
OUT = Results(pathlib.Path(__file__).resolve().parents[1] / "results" / "climate")
TRUTH = "#c4c4c4"


def forecast_figure():
    reservoir, control = OUT / "reservoir_lorenz.npz", OUT / "polynomial_lorenz.npz"
    if not reservoir.exists():
        return
    r = np.load(reservoir)
    c = np.load(control) if control.exists() else None
    setup = json.loads((OUT / "reservoir_lorenz.json").read_text())["metrics"]["setup"]
    horizon = float(r["lead_time"][-1])
    models = [("Quantum reservoir (8 qubits, simulated)", r["quantum_x"], r["quantum_valid"], P.SERIES[0], "o", float(r["quantum_median"])),
              (f"Echo state network ({setup['readout_features']} units)", r["echo_x"], r["echo_valid"], P.SERIES[1], "s", float(r["echo_median"]))]
    if c is not None:
        models.append(("Quadratic vector field fitted to the data (classical control)", c["forecast_x"], c["valid_times"], P.SERIES[4], "^", None))

    fig = plt.figure(figsize=(13.4, 2.25 * len(models) + 0.9))
    grid = fig.add_gridspec(len(models), 2, width_ratios=(1.75, 1.0), wspace=0.16, hspace=0.42)
    for row, (label, forecast, valid, colour, _, _) in enumerate(models):
        ax = fig.add_subplot(grid[row, 0])
        ax.plot(r["lead_time"], r["truth_x"], color=TRUTH, linewidth=4.0, solid_capstyle="round", label="Lorenz-63 (truth)")
        ax.plot(r["lead_time"], forecast, color=colour, linewidth=1.5, label="Closed-loop forecast")
        censored = valid[0] >= horizon - 1e-9
        if not censored:
            ax.axvline(valid[0], color=P.TEXT_SECONDARY, linewidth=1.0, linestyle=(0, (4, 3)))
        note = "valid to the end of the horizon" if censored else f"valid for {valid[0]:.1f} Lyapunov times"
        before = censored or valid[0] > 0.6 * horizon  # write the note on the side of the line that has room
        ax.annotate(note, (horizon if censored else valid[0], -23.5), xytext=(-5 if before else 5, 0), textcoords="offset points",
                    ha="right" if before else "left", va="bottom", fontsize=8.5, color=P.TEXT_SECONDARY)
        ax.set_xlim(0, horizon)
        ax.set_ylim(-25, 27)
        ax.set_yticks([-20, -10, 0, 10, 20])
        ax.set_ylabel("Lorenz x")
        ax.set_title(label, fontsize=10)
        ax.legend(loc="upper right", ncol=2, fontsize=8, borderaxespad=0.1, handlelength=1.6)
        if row == len(models) - 1:
            ax.set_xlabel(f"Forecast lead time (Lyapunov times; 1 = {1 / setup['lyapunov_exponent_used']:.2f} time units)")

    ax = fig.add_subplot(grid[:, 1])
    starts = np.arange(1, len(r["quantum_valid"]) + 1)
    for label, _, valid, colour, marker, median in models:
        censored = np.all(valid >= horizon - 1e-9)
        text = label.split(" (")[0].split(" fitted")[0] + (": the whole horizon at every start" if censored else f": mean {valid.mean():.1f}")
        if median is not None:
            text += f" (median of 5 seeds {median:.1f})"
        filled = marker != "s"
        ax.scatter(starts, valid, s=38, marker=marker, facecolor=colour if filled else P.SURFACE, edgecolor=colour if not filled else P.SURFACE,
                   linewidth=1.3 if not filled else 0.8, label=text, zorder=3)
    ax.axhline(horizon, color=P.TEXT_SECONDARY, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(f"forecast horizon, {horizon:.1f}", (starts[-1] + 0.6, horizon), xytext=(0, -4), textcoords="offset points", ha="right", va="top",
                fontsize=8.5, color=P.TEXT_SECONDARY)
    ax.axhline(float(r["persistence"]), color=P.NEUTRAL, linewidth=1.6, zorder=2)
    ax.set_xlim(0.2, starts[-1] + 0.8)
    ax.set_ylim(0, horizon + 4.6)
    ax.set_xticks(starts[::2])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Held-out forecast start (in time order)")
    ax.set_ylabel("Valid prediction time (Lyapunov times)")
    ax.set_title(f"Valid prediction time at {len(starts)} held-out starts", fontsize=10)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=P.NEUTRAL, linewidth=1.6))
    labels.append(f"Persistence: mean {float(r['persistence']):.2f}")
    ax.legend(handles, labels, loc="upper left", fontsize=8, borderaxespad=0.2, handletextpad=0.4)
    P.finish(fig, OUT / "reservoir_lorenz_forecast.png", layout=False,
             title="Lorenz-63: closed-loop forecasts of x(t) from the first held-out start, and how long each model stays valid")
    print("drew the Lorenz forecast figure", flush=True)


# ----------------------------------------------------------------------------
# The learned parameterization of the two-scale Lorenz-96 model
# ----------------------------------------------------------------------------
NAME = "parameterization_lorenz96"
CLOSURE = {  # colour, marker, and name in a legend
    "circuit": (P.SERIES[0], "o", "Circuit, 5 qubits (simulated)"),
    "circuit_product": (P.SERIES[2], "D", "Circuit without entanglement (simulated)"),
    "mlp_equal": (P.SERIES[1], "s", "MLP with the circuit's parameter count"),
    "mlp_wide": (P.SERIES[3], "^", "MLP, two hidden layers of 32 units"),
    "cubic": (P.SERIES[4], "v", "Cubic polynomial"),
    "linear": (P.NEUTRAL, "P", "Linear regression"),
}
DASHED, DOTTED = (0, (5, 3)), (0, (1, 2))
AHEAD, BEHIND, LEVEL = P.SERIES[0], P.SERIES[1], P.NEUTRAL
HIGHER_IS_BETTER = {"r2": True, "valid_time": True, "hellinger": False}


def tag(forcing):
    return f"{forcing:g}"


def parameterization_data():
    path = OUT / f"{NAME}.json"
    if not path.exists():
        return None, None
    return json.loads(path.read_text(encoding="utf-8"))["metrics"], np.load(OUT / f"{NAME}.npz")


def closure_handles(keys):
    return [Line2D([], [], color=CLOSURE[k][0], marker=CLOSURE[k][1], markeredgecolor=P.SURFACE, markeredgewidth=1.0, label=CLOSURE[k][2]) for k in keys]


def over_draws(entry, forcings, score):
    """A score of one closure as an array ``(forcings, draws)``."""
    return np.array([entry["by_forcing"][tag(f)][score] for f in forcings], dtype=float)


def parameterization_summary(m, arrays):
    """Every closure at every test forcing: the offline score and the two online scores."""
    forcings, train, inputs = m["setup"]["test_forcings"], m["setup"]["training_forcing"], m["setup"]["inputs"]
    det, ref, truth = m["per_draw"]["deterministic"], m["per_draw"]["reference"], m["truth"]
    panels = (("r2", "Offline: variance of the subgrid term explained (%)"), ("valid_time", "Online: valid time of a forecast (model time units)"),
              ("hellinger", "Online: Hellinger distance of the climate from the full model's"))
    fig, axes = plt.subplots(len(inputs), 3, figsize=(16.5, 4.4 * len(inputs)), sharex=True, squeeze=False)
    for r, (name, spec) in enumerate(inputs.items()):
        for c, (score, title) in enumerate(panels):
            ax = axes[r, c]
            ax.axvspan(train - 1.3, train + 1.3, color=P.GRID, alpha=0.6, linewidth=0, zorder=0)
            reference = np.array([ref[name][tag(f)][score] for f in forcings], dtype=float).mean(1)
            ax.plot(forcings, reference, color=P.TEXT_SECONDARY, linewidth=1.3, linestyle=DASHED, zorder=2)
            if score == "valid_time":
                ax.plot(forcings, [truth[tag(f)]["full_model_with_unknown_fast_variables_valid_time"] for f in forcings], color=P.TEXT_SECONDARY, linewidth=1.5,
                        linestyle=DOTTED, zorder=2)
                horizon = m["setup"]["forecast_horizon"]
                ax.set_yscale("log")
                ax.set_yticks([0.5, 1, 2, 4, horizon], ["0.5", "1", "2", "4", f"{horizon:g} (horizon)"])
                ax.minorticks_off()
            if score == "hellinger":
                ax.plot(forcings, [truth[tag(f)]["hellinger_of_two_halves"] for f in forcings], color=P.TEXT_SECONDARY, linewidth=1.5, linestyle=DOTTED, zorder=2)
                ax.set_yscale("log")
            lowest = []
            for k, key in enumerate(m["order"]):
                colour, marker, _ = CLOSURE[key]
                values = over_draws(det[name][key], forcings, score)
                lowest.append(values.mean(1).min())
                x = P.dodge(forcings, k, len(m["order"]), step=0.014)
                ax.errorbar(x, values.mean(1), yerr=values.std(1), color=colour, marker=marker, markeredgecolor=P.SURFACE,
                            markeredgewidth=1.0, capsize=2.5, elinewidth=1, zorder=4 if key in m["gate_models"] else 3)
                blown = over_draws(det[name][key], forcings, "blown").mean(1) > 0
                if score != "r2" and blown.any():  # an online score of a closure with which some trajectories blew up
                    ax.scatter(x[blown], values.mean(1)[blown], s=150, marker="o", facecolor="none", edgecolor=P.WRONG, linewidth=1.6, zorder=5)
            if score == "r2":  # a closure far below the others would flatten every other line
                floor = min(reference.min(), np.median(lowest)) - 12.0
                if min(lowest) < floor:
                    ax.set_ylim(bottom=floor)
                    ax.annotate("lower values are cut off; the table has them", (0.02, 0.03), xycoords="axes fraction", fontsize=8, color=P.TEXT_SECONDARY)
            ax.set_title(f"{title}\nInputs: {spec['label']}", fontsize=10)
            ax.set_xticks(forcings)
            if r == len(inputs) - 1:
                ax.set_xlabel("Forcing F of the test climate")
    handles = closure_handles(m["order"]) + [
        Line2D([], [], color=P.WRONG, marker="o", markersize=10, markerfacecolor="none", markeredgewidth=1.6, linestyle="none",
               label="Some trajectories blew up with this closure"),
        Patch(facecolor=P.GRID, alpha=0.6, label=f"Training climate, F = {train:g}"),
        Line2D([], [], color=P.TEXT_SECONDARY, linewidth=1.3, linestyle=DASHED, label="Wide MLP trained in the test climate (reference)"),
        Line2D([], [], color=P.TEXT_SECONDARY, linewidth=1.5, linestyle=DOTTED,
               label="Full model restarted with unknown fast variables (valid time); two halves of its own data (Hellinger)")]
    P.finish(fig, OUT / f"{NAME}_summary.png", legend=handles, ncol=3,
             title=f"Two-scale Lorenz-96: closures trained at F = {train:g}, scored in five climates (mean and spread over {len(m['setup']['training_draws'])} training draws)")


def parameterization_closures(m, arrays):
    """What the closures of one input learned, beyond the range they were trained on, and the climate they give at the strongest forcing."""
    forcings, train, inputs, truth = m["setup"]["test_forcings"], m["setup"]["training_forcing"], m["setup"]["inputs"], m["truth"]
    strongest, last = forcings[-1], len(forcings) - 1
    fig, axes = plt.subplots(1, 1 + len(inputs), figsize=(6.4 + 5.2 * len(inputs), 4.9), gridspec_kw={"width_ratios": (1.25,) + (1.0,) * len(inputs)})
    ax = axes[0]
    ax.axvspan(truth[tag(train)]["x_min"], truth[tag(train)]["x_max"], color=P.GRID, alpha=0.55, linewidth=0, zorder=0)
    ax.scatter(arrays[f"scatter_x_{tag(strongest)}"], arrays[f"scatter_u_{tag(strongest)}"], s=5, color="#cfcfcf", linewidths=0, zorder=1, rasterized=True)
    ax.scatter(arrays[f"scatter_x_{tag(train)}"], arrays[f"scatter_u_{tag(train)}"], s=5, color="#8c8c8c", linewidths=0, zorder=1, rasterized=True)
    grid = arrays["grid"]
    for key in m["order"]:
        curves = arrays[f"curve_{key}"]
        ax.fill_between(grid, curves.min(0), curves.max(0), color=CLOSURE[key][0], alpha=0.16, linewidth=0, zorder=2)
        ax.plot(grid, curves.mean(0), color=CLOSURE[key][0], linewidth=1.7, zorder=3)
    u = arrays[f"scatter_u_{tag(strongest)}"]
    ax.set_xlim(truth[tag(strongest)]["x_min"] - 2.0, truth[tag(strongest)]["x_max"] + 2.0)
    ax.set_ylim(u.min() - 4.0, u.max() + 4.0)
    ax.set_xlabel("Slow variable X_k")
    ax.set_ylabel("Subgrid term U_k")
    ax.set_title("What each closure learned from X_k alone\n(line: mean of the draws; band: their range)", fontsize=10)
    edges = arrays["truth_edges"][last]
    centres, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    for ax, (name, spec) in zip(axes[1:], inputs.items()):
        ax.fill_between(centres, arrays["truth_hist"][last] / width, step="mid", color="#d9d9d9", linewidth=0, zorder=1)
        for key in m["order"]:
            ax.plot(centres, arrays[f"hist_{name}_{key}"][:, last].mean(0) / width, color=CLOSURE[key][0], linewidth=1.5, zorder=3 if key in m["gate_models"] else 2)
        ax.set_xlim(truth[tag(strongest)]["x_min"] - 5.0, truth[tag(strongest)]["x_max"] + 5.0)
        ax.set_yscale("log")  # the closures differ in the tails, where X_k is outside the training range
        ax.set_ylim(2e-5, 0.12)
        ax.set_xlabel(f"X_k in the climate at F = {strongest:g}")
        ax.set_ylabel("Probability density (log scale)")
        ax.set_title(f"Climate at F = {strongest:g} with each closure\nInputs: {spec['label']}", fontsize=10)
    handles = [Line2D([], [], color=CLOSURE[k][0], linewidth=1.8, label=CLOSURE[k][2]) for k in m["order"]] + [
        Line2D([], [], color="#8c8c8c", marker="o", markersize=4, linestyle="none", label=f"Full model at F = {train:g} (left)"),
        Line2D([], [], color="#cfcfcf", marker="o", markersize=4, linestyle="none", label=f"Full model at F = {strongest:g} (left)"),
        Patch(facecolor=P.GRID, alpha=0.55, label="Range of X_k in the training climate (left)"),
        Patch(facecolor="#d9d9d9", label=f"Full model at F = {strongest:g} (right)")]
    P.finish(fig, OUT / f"{NAME}_closures.png", legend=handles, ncol=4,
             title=f"Outside the training climate: the closures beyond the range of X_k they were trained on, and the climate they give at F = {strongest:g}")


def parameterization_forecast(m, arrays):
    """One forecast of the reduced model against the full model, in the training climate and at the strongest forcing."""
    forcings, train, inputs = m["setup"]["test_forcings"], m["setup"]["training_forcing"], m["setup"]["inputs"]
    shown, time = ("circuit", "mlp_equal", "cubic"), arrays["example_time"]
    fig, axes = plt.subplots(2, len(inputs), figsize=(7.3 * len(inputs), 6.3), sharex=True, squeeze=False)
    for r, forcing in enumerate((train, forcings[-1])):
        index = forcings.index(forcing)
        where = "the training climate" if forcing == train else "outside the training climate"
        for c, (name, spec) in enumerate(inputs.items()):
            ax = axes[r, c]
            ax.plot(time, arrays["truth_example"][index], color=TRUTH, linewidth=4.0, solid_capstyle="round")
            for key in shown:
                ax.plot(time, arrays[f"example_{name}_{key}"][index], color=CLOSURE[key][0], linewidth=1.5)
            ax.set_title(f"F = {forcing:g}, {where}. Inputs: {spec['label']}", fontsize=10)
            ax.set_ylabel("X_1")
            if r == 1:
                ax.set_xlabel("Forecast lead time (model time units)")
    handles = [Line2D([], [], color=TRUTH, linewidth=4.0, label="Full model (truth)")] + [Line2D([], [], color=CLOSURE[k][0], linewidth=1.6, label=CLOSURE[k][2]) for k in shown]
    P.finish(fig, OUT / f"{NAME}_forecast.png", legend=handles, ncol=4,
             title="Two-scale Lorenz-96: one forecast of the reduced model with three closures (first test trajectory, first training draw)")


def parameterization_shots(m, arrays):
    """The circuit called with a finite number of shots per time step, against classical noise."""
    shots, inputs, train = m["setup"]["shots"], m["setup"]["inputs"], tag(m["setup"]["training_forcing"])
    det, sto = m["per_draw"]["deterministic"], m["per_draw"]["stochastic"]
    panels = (("valid_time", "Valid time of one forecast (model time units)"), ("hellinger", "Hellinger distance of the climate"),
              ("ensemble_error_at_1", "Error of the ensemble mean at lead 1 (std of X)"), ("spread_to_error", "Ensemble spread / error of its mean"))
    lines = (("red", P.SERIES[1], DASHED, "Exact circuit + red noise fitted to its residual"),
             ("white", P.SERIES[3], DOTTED, "Exact circuit + white noise of the size of its residual"),
             ("mlp_equal_red", P.SERIES[4], DASHED, "MLP of the circuit's size + red noise"), ("cubic_red", P.NEUTRAL, DOTTED, "Cubic polynomial + red noise"))
    fig, axes = plt.subplots(len(inputs), len(panels), figsize=(4.4 * len(panels), 3.9 * len(inputs)), sharex=True, squeeze=False)
    for r, (name, spec) in enumerate(inputs.items()):
        for c, (score, title) in enumerate(panels):
            ax = axes[r, c]
            for k, (kind, colour, marker, style) in enumerate((("shots", P.SERIES[0], "o", "-"), ("gaussian", P.SERIES[2], "D", DASHED))):
                values = np.array([sto[name][f"{kind}_{n}"][score] for n in shots], dtype=float)
                ax.errorbar(P.dodge(shots, k, 2, logx=True, step=0.02), values.mean(1), yerr=values.std(1), color=colour, marker=marker, linestyle=style,
                            markeredgecolor=P.SURFACE, markeredgewidth=1.0, capsize=2.5, elinewidth=1, zorder=4)
            exact = {"valid_time": "valid_time", "hellinger": "hellinger", "ensemble_error_at_1": "error_at_1_ensemble_starts"}.get(score)
            if exact:
                ax.axhline(np.mean(det[name]["circuit"]["by_forcing"][train][exact]), color=P.TEXT, linewidth=1.2, zorder=2)
            else:
                ax.axhline(m["setup"]["reliable_spread_to_error"], color=P.TEXT, linewidth=1.2, linestyle=DOTTED, zorder=2)
            for variant, colour, style, _ in lines:
                ax.axhline(np.mean(sto[name][variant][score]), color=colour, linewidth=1.3, linestyle=style, zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(shots[0] * 0.55, shots[-1] * 1.8)
            ax.set_xticks(shots, [f"{n:,}" for n in shots])
            ax.minorticks_off()
            if score == "hellinger":
                ax.set_yscale("log")
            ax.set_title(f"{title}\nInputs: {spec['label']}", fontsize=9.5)
            if r == len(inputs) - 1:
                ax.set_xlabel("Shots per call of the circuit")
    handles = [Line2D([], [], color=P.SERIES[0], marker="o", markeredgecolor=P.SURFACE, label="Circuit with shots"),
               Line2D([], [], color=P.SERIES[2], marker="D", linestyle=DASHED, markeredgecolor=P.SURFACE, label="Exact circuit + Gaussian noise of the same variance"),
               Line2D([], [], color=P.TEXT, linewidth=1.2, label="Exact circuit, no noise (first three columns)"),
               Line2D([], [], color=P.TEXT, linewidth=1.2, linestyle=DOTTED, label="A reliable ensemble (last column)")]
    handles += [Line2D([], [], color=colour, linewidth=1.3, linestyle=style, label=label) for _, colour, style, label in lines]
    P.finish(fig, OUT / f"{NAME}_shots.png", legend=handles, ncol=4,
             title=f"Two-scale Lorenz-96 in the training climate: the circuit with a finite number of shots per time step, against classical noise")


def parameterization_paired(m, arrays):
    """The circuit minus two classical closures, with 95% intervals over the training draws."""
    forcings, train, inputs = m["setup"]["test_forcings"], m["setup"]["training_forcing"], m["setup"]["inputs"]
    scores = (("r2", "Variance explained (points)"), ("valid_time", "Valid time (model time units)"), ("hellinger", "Hellinger distance"))
    others = (("mlp_equal", "the MLP with the same parameter count"), ("cubic", "the cubic polynomial"))
    rows = [(f, name) for f in forcings for name in inputs]
    fig, axes = plt.subplots(len(others), len(scores), figsize=(15.5, 0.36 * len(rows) * len(others) + 2.6), sharey=True, squeeze=False)
    for r, (other, described) in enumerate(others):
        for c, (score, xlabel) in enumerate(scores):
            ax = axes[r, c]
            ax.axvline(0.0, color=P.TEXT_SECONDARY, linewidth=1.0, zorder=1)
            for y, (forcing, name) in enumerate(rows):
                d = m["paired_differences"][name]["circuit"][other][score][tag(forcing)]
                better = (d["mean"] > 0) == HIGHER_IS_BETTER[score]
                colour = LEVEL if abs(d["mean"]) <= d["ci95"] else AHEAD if better else BEHIND
                ax.errorbar(d["mean"], y, xerr=d["ci95"], color=colour, marker="o" if name == "stencil" else "s", markerfacecolor=colour if name == "stencil" else P.SURFACE,
                            markeredgecolor=colour, capsize=2.5, elinewidth=1.2, zorder=3)
                if forcing == train:
                    ax.axhspan(y - 0.5, y + 0.5, color=P.GRID, alpha=0.5, linewidth=0, zorder=0)
            ax.set_yticks(range(len(rows)), [f"F = {f:g}, {'two neighbours each side' if name == 'stencil' else 'X_k alone'}" for f, name in rows])
            ax.tick_params(axis="y", labelcolor=P.TEXT)
            ax.grid(axis="y", visible=False)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_title(f"Circuit minus {described}\n{xlabel}" + ("" if HIGHER_IS_BETTER[score] else " (lower is better)"), fontsize=9.5)
    handles = [Line2D([], [], color=LEVEL, marker="o", linestyle="none", label="Level: the 95% interval includes zero"),
               Line2D([], [], color=BEHIND, marker="o", linestyle="none", label="The circuit is behind"),
               Line2D([], [], color=AHEAD, marker="o", linestyle="none", label="The circuit is ahead"),
               Line2D([], [], color=P.TEXT_SECONDARY, marker="o", linestyle="none", label="Inputs: X_k and two neighbours on each side"),
               Line2D([], [], color=P.TEXT_SECONDARY, marker="s", markerfacecolor=P.SURFACE, linestyle="none", label="Inputs: X_k alone"),
               Patch(facecolor=P.GRID, alpha=0.5, label=f"Training climate, F = {train:g}")]
    P.finish(fig, OUT / f"{NAME}_paired.png", legend=handles, ncol=3,
             title=f"Two-scale Lorenz-96: the circuit closure minus a classical closure on the same inputs (paired over {len(m['setup']['training_draws'])} draws)")


def parameterization_capacity(m, arrays):
    """Capacity of the closures and what the checker's training-row diagnostics say of them."""
    checker = m["checker"]
    if not checker.get("available") or not checker.get("diagnostics"):
        return False
    inputs, train = m["setup"]["inputs"], tag(m["setup"]["training_forcing"])
    det, declared = m["per_draw"]["deterministic"], checker["declared"]
    fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.7))

    ax = axes[0]  # effective dimension from Fisher matrices
    for name, style in (("stencil", "-"), ("local", DASHED)):
        for key in ("circuit", "circuit_product", "mlp_equal"):
            curve = checker["fisher"][name]["models"][key]
            ax.plot(curve["data_counts"], curve["normalized"], color=CLOSURE[key][0], marker=CLOSURE[key][1], linestyle=style, markeredgecolor=P.SURFACE, markersize=5.5)
            ax.fill_between(curve["data_counts"], curve["low"], curve["high"], color=CLOSURE[key][0], alpha=0.12, linewidth=0)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Number of data")
    ax.set_ylabel("Effective dimension / parameters")
    ax.set_title("Capacity of the trainable models\n(solid: five inputs; dashed: X_k alone)", fontsize=9.5)

    ax = axes[1]  # capacity of the read-out against the offline score
    for name in inputs:
        for key in m["order"]:
            x = np.mean(checker["diagnostics"][name][key]["normalized_effective_dimension"])
            y = np.mean(det[name][key]["by_forcing"][train]["r2"])
            filled = name == "stencil"
            ax.scatter(x, y, s=62, marker=CLOSURE[key][1], facecolor=CLOSURE[key][0] if filled else P.SURFACE, edgecolor=CLOSURE[key][0], linewidth=1.5, zorder=3)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Effective dimension of the read-out / its features")
    ax.set_ylabel("Variance of U explained in the training climate (%)")
    ax.set_title("Capacity against the offline score\n(filled: five inputs; open: X_k alone)", fontsize=9.5)

    ax = axes[2]  # model complexity against its training-error term
    for key in m["order"]:
        curve = checker["diagnostics"]["stencil"][key]["complexity_curve"]
        ax.plot(np.mean(curve["training_share"], 0), np.mean(curve["s_k_share"], 0), color=CLOSURE[key][0], marker=CLOSURE[key][1], markeredgecolor=P.SURFACE, markersize=5.5)
    ax.axhline(1.0, color=P.TEXT_SECONDARY, linewidth=1.0, linestyle=DASHED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training-error term / rows")
    ax.set_ylabel("Model complexity s_K / rows")
    ax.set_title("Model complexity as the regularization grows\n(five inputs; dashed line: the identity kernel)", fontsize=9.5)

    ax = axes[3]  # geometric difference of each classical feature map to the circuits
    references = [key for key in m["order"] if key not in m["gate_models"]]
    labels, y = [], 0
    for name, spec in inputs.items():
        for reference in references:
            for candidate in m["gate_models"]:
                rows = [row for draw in checker["geometry"][name] for row in draw if row["reference"] == reference and row["candidate"] == candidate]
                g = np.mean([row["g_reference_vs_candidate"] / row["sqrt_rows"] for row in rows])
                within = np.mean([row["g_tra_reference_vs_candidate"] for row in rows]) <= declared["max_training_error"]
                ax.scatter(g, y, s=58, marker=CLOSURE[candidate][1], facecolor=CLOSURE[candidate][0] if within else P.SURFACE, edgecolor=CLOSURE[candidate][0], linewidth=1.5, zorder=3)
            short = {"linear": "Linear regression", "cubic": "Cubic polynomial", "mlp_equal": "MLP of the circuit's size", "mlp_wide": "MLP, 32 + 32 units"}
            labels.append(f"{short[reference]}, {'five inputs' if name == 'stencil' else 'X_k alone'}")
            y += 1
    ax.axvline(declared["g_threshold_share_of_sqrt_rows"], color=P.TEXT_SECONDARY, linewidth=1.0, linestyle=DASHED)
    ax.axvline(1.0, color=P.TEXT_SECONDARY, linewidth=1.2, linestyle=DOTTED)
    ax.set_xscale("log")
    ax.yaxis.tick_right()  # long labels on the left would push the four panels apart
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", labelcolor=P.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel("g(classical features || circuit) / sqrt(rows)")
    ax.set_title("Geometric difference from each classical closure\n(open: training-error term above the bound)", fontsize=9.5)
    handles = closure_handles(m["order"])
    P.finish(fig, OUT / f"{NAME}_capacity.png", legend=handles, ncol=6,
             title="Two-scale Lorenz-96: capacity of the closures and the checker's diagnostics on training rows (first three draws)")
    return True


def parameterization_maps(m, arrays):
    """Forecasts as fields X_k(t) beside the full model, each with its difference from the full model below it."""
    record, path = OUT / f"{NAME}_fields.json", OUT / f"{NAME}_fields.npz"
    if not record.exists() or not path.exists():
        return False
    info, fields = json.loads(record.read_text(encoding="utf-8")), np.load(path)
    forcings, train, name = m["setup"]["test_forcings"], m["setup"]["training_forcing"], info["inputs"]
    shown, time, lead = [key for key in ("circuit", "mlp_equal", "cubic") if key in info["closures"]], fields["time"], arrays["lead"]
    short = {"circuit": "Circuit, 5 qubits (simulated)", "mlp_equal": "MLP of the circuit's size", "cubic": "Cubic polynomial"}
    slow, threshold = m["setup"]["slow_variables"], info["valid_time_threshold"]
    extent = (time[0], time[-1], 0.5, slow + 0.5)
    fig, axes = plt.subplots(2 * len(info["forcings"]), 1 + len(shown), figsize=(4.3 * (1 + len(shown)), 4.5 * len(info["forcings"])), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, hspace=0.03)

    def field(ax, values, limit, title):
        image = ax.imshow(values.T, aspect="auto", origin="lower", extent=extent, cmap=P.RDBU, vmin=-limit, vmax=limit)
        ax.grid(False)
        ax.set_yticks(range(1, slow + 1))
        ax.set_title(title, fontsize=9.5)
        return image

    for block, forcing in enumerate(info["forcings"]):
        top, bottom = axes[2 * block], axes[2 * block + 1]
        truth = fields[f"truth_{tag(forcing)}"]
        limit = float(np.abs(truth).max())
        where = "the training climate" if forcing == train else "outside the training climate"
        image = field(top[0], truth, limit, f"F = {forcing:g}, {where}\nFull model (the truth)")
        top[0].set_ylabel("Slow variable k")
        for column, key in enumerate(shown, start=1):
            forecast, valid = fields[f"field_{tag(forcing)}_{key}"], info["closures"][key]["valid_time_of_this_forecast"][tag(forcing)]
            note = "valid to the end" if valid >= time[-1] - 1e-9 else f"valid for {valid:.2f} time units"
            field(top[column], forecast, limit, f"{short[key]}\n({note})")
            field(bottom[column], forecast - truth, limit, f"{short[key].split(',')[0]} minus the full model")
            for ax in (top[column], bottom[column]):
                ax.axvline(valid, color=P.TEXT, linewidth=1.1, linestyle=DASHED)
            bottom[column].set_xlabel("Forecast lead time (model time units)")
        ax = bottom[0]  # the same comparison over every test trajectory and every draw
        for key in shown:
            ax.plot(lead, arrays[f"error_{name}_{key}"][:, forcings.index(forcing)].mean(0), color=CLOSURE[key][0], linewidth=1.8)
        ax.axhline(threshold, color=P.TEXT_SECONDARY, linewidth=1.0, linestyle=DASHED)
        ax.annotate("a forecast is valid below this line", (lead[-1], threshold), xytext=(0, 4), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color=P.TEXT_SECONDARY)
        ax.set_xlim(lead[0], lead[-1])
        ax.set_ylim(0, None)
        ax.set_xlabel("Forecast lead time (model time units)")
        ax.set_ylabel("Error (standard deviations of X)")
        ax.set_title(f"Error of all {m['setup']['test_trajectories']} forecasts\n(mean of {len(m['setup']['training_draws'])} training draws)", fontsize=9.5)
        P.colourbar(fig, image, [top[-1], bottom[-1]], label="X_k (top row) and forecast minus full model (bottom row)", fraction=0.05, pad=0.02)
    handles = [Line2D([], [], color=CLOSURE[k][0], linewidth=1.8, label=f"{short[k]} (error curves)") for k in shown] + [
        Line2D([], [], color=P.TEXT, linewidth=1.1, linestyle=DASHED, label="Where this forecast stops being valid")]
    P.finish(fig, OUT / f"{NAME}_maps.png", legend=handles, ncol=4,
             title=f"Two-scale Lorenz-96: one forecast of every slow variable beside the full model (first test trajectory, first training draw; inputs: {info['input_label']})")
    return True


def parameterization_published(m, arrays):
    """The model against the closure that was published for it, and what the published target changes inside the reduced model."""
    record, path = OUT / f"{NAME}_published.json", OUT / f"{NAME}_published.npz"
    if not record.exists() or not path.exists():
        return False
    data, saved = json.loads(record.read_text(encoding="utf-8"))["metrics"], np.load(path)
    setup, theirs, ours, inside = data["setup"], data["published"]["by_c"], data["reproduced"], data["inside_the_reduced_model"]
    study, forcings, train = tag(setup["study_time_scale_ratio"]), setup["test_forcings"], setup["forcing"]
    cubic = lambda b, x: b[0] + x * (b[1] + x * (b[2] + x * b[3]))
    PUBLISHED, ARTICLE, STUDY, POINTS = P.TEXT, P.SERIES[0], P.SERIES[1], "#b9b9b9"
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.8))

    for ax, ratio in zip(axes[0, :2], sorted(ours, key=lambda r: r != study)):  # the published fit, for both ratios of the time scales
        here = ours[ratio]
        x = np.linspace(here["x_min"], here["x_max"], 200)
        ax.scatter(saved[f"scatter_x_{ratio}"], saved[f"scatter_over_one_step_{ratio}"], s=4, color=POINTS, linewidths=0, zorder=1, rasterized=True)
        ax.plot(x, cubic(theirs[ratio]["cubic"], x), color=PUBLISHED, linewidth=6.0, alpha=0.28, zorder=2)
        ax.plot(x, cubic(here["over_one_step"]["cubic"], x), color=ARTICLE, linewidth=1.7, zorder=3)
        ax.annotate(f"distance between the two curves: {here['over_one_step']['rms_from_the_published_cubic']:.2f}\n"
                    f"(the tendency itself varies by {here['over_one_step']['target_std']:.1f})", (0.97, 0.05), xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=8.5, color=P.TEXT_SECONDARY)
        ax.set_xlabel("Slow variable X_k")
        ax.set_ylabel("Subgrid tendency U_k over one forecast step")
        ax.set_title(f"Time-scale ratio c = {ratio}" + (", the one of the study" if ratio == study else ", the article's second case")
                     + "\nThe published cubic and the same fit to this model", fontsize=10)

    ax = axes[0, 2]  # the memory of what the cubic leaves, as in Figure 3 of the article
    lags = np.arange(1, setup["lags"] + 1)
    for ratio, colour, marker in ((study, ARTICLE, "o"),) + tuple((r, P.SERIES[2], "s") for r in ours if r != study):
        ax.plot(lags, theirs[ratio]["lag_one"] ** lags, color=colour, linewidth=1.3, linestyle=DASHED, zorder=2)
        ax.plot(lags, ours[ratio]["over_one_step"]["autocorrelation"], color=colour, marker=marker, markeredgecolor=P.SURFACE, linestyle="none", zorder=3,
                label=f"c = {ratio}: this model")
        ax.plot([], [], color=colour, linewidth=1.3, linestyle=DASHED, label=f"c = {ratio}: first-order process with the published value")
    ax.set_xticks(lags)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("Lag (forecast steps)")
    ax.set_ylabel("Autocorrelation of what the cubic leaves")
    ax.set_title("Memory of what the cubic leaves\n(the first marker is the published quantity)", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1, 0]  # the two targets, beyond the training range
    strongest = forcings[-1]
    low, high = m["truth"][tag(strongest)]["x_min"] - 2.0, m["truth"][tag(strongest)]["x_max"] + 2.0
    x = np.linspace(low, high, 300)
    ax.axvspan(m["truth"][tag(train)]["x_min"], m["truth"][tag(train)]["x_max"], color=P.GRID, alpha=0.55, linewidth=0, zorder=0)
    ax.scatter(arrays[f"scatter_x_{tag(strongest)}"], arrays[f"scatter_u_{tag(strongest)}"], s=5, color="#d6d6d6", linewidths=0, zorder=1, rasterized=True)
    ax.scatter(arrays[f"scatter_x_{tag(train)}"], arrays[f"scatter_u_{tag(train)}"], s=5, color="#8c8c8c", linewidths=0, zorder=1, rasterized=True)
    ax.plot(x, cubic(theirs[study]["cubic"], x), color=PUBLISHED, linewidth=6.0, alpha=0.28, zorder=2)
    ax.plot(x, cubic(ours[study]["over_one_step"]["cubic"], x), color=ARTICLE, linewidth=1.7, zorder=3)
    ax.plot(x, cubic(ours[study]["instantaneous"]["cubic"], x), color=STUDY, linewidth=1.7, zorder=3)
    u = arrays[f"scatter_u_{tag(strongest)}"]
    ax.set_xlim(low, high)
    ax.set_ylim(u.min() - 6.0, u.max() + 4.0)
    ax.set_xlabel("Slow variable X_k")
    ax.set_ylabel("Subgrid term U_k at one instant")
    ax.set_title(f"The cubic fitted to each target, beyond the training range (c = {study})\n(points: the full model at F = {train:g}, dark, and F = {strongest:g}, light)",
                 fontsize=10)

    lines = (("published", PUBLISHED, "D"), ("over_one_step", ARTICLE, "o"), ("instantaneous", STUDY, "s"))
    note_at = {"published": (-10, 26), "over_one_step": (-10, 14), "instantaneous": (-10, 0)}  # the three notes at one forcing must not touch
    for ax, score, title in ((axes[1, 1], "valid_time", "Inside the reduced model: valid time of a forecast\n(model time units; higher is better)"),
                             (axes[1, 2], "hellinger", "Inside the reduced model: distance of the climate from\nthe full model's (Hellinger; lower is better)")):
        ax.axvspan(train - 1.3, train + 1.3, color=P.GRID, alpha=0.6, linewidth=0, zorder=0)
        if score == "hellinger":
            ax.plot(forcings, [m["truth"][tag(f)]["hellinger_of_two_halves"] for f in forcings], color=P.TEXT_SECONDARY, linewidth=1.5, linestyle=DOTTED, zorder=2)
        for k, (key, colour, marker) in enumerate(lines):
            values = np.array([inside[key]["by_forcing"][tag(f)][score] for f in forcings])
            blown = np.array([inside[key]["by_forcing"][tag(f)]["blown"] for f in forcings])
            x = P.dodge(forcings, k, len(lines), step=0.012)
            ax.plot(x, values, color=colour, marker=marker, markeredgecolor=P.SURFACE, markeredgewidth=1.0, alpha=0.45 if key == "published" else 1.0,
                    linewidth=3.2 if key == "published" else 1.7, zorder=3)
            ax.scatter(x[blown > 0], values[blown > 0], s=150, marker="o", facecolor="none", edgecolor=P.WRONG, linewidth=1.6, zorder=5)
            for at, value, share in zip(x, values, blown):
                if share > 0 and score == "hellinger":  # written once; the rings mark the same points in the other panel
                    ax.annotate(f"{100 * share:.0f}% blew up", (at, value), xytext=note_at[key], textcoords="offset points", ha="right", va="center",
                                fontsize=8, color=colour)
        ax.set_yscale("log")
        if score == "valid_time":
            horizon = m["setup"]["forecast_horizon"]
            ax.set_yticks([1, 2, 4, horizon], ["1", "2", "4", f"{horizon:g} (horizon)"])
            ax.minorticks_off()
        ax.set_xticks(forcings)
        ax.set_xlabel("Forcing F of the test climate")
        ax.set_title(title, fontsize=10)
    handles = [Line2D([], [], color=PUBLISHED, linewidth=6.0, alpha=0.28, label="The cubic as published (Arnold et al. 2013)"),
               Line2D([], [], color=ARTICLE, linewidth=1.8, marker="o", markeredgecolor=P.SURFACE, label="This model, cubic fitted to the article's target (the tendency over one step)"),
               Line2D([], [], color=STUDY, linewidth=1.8, marker="s", markeredgecolor=P.SURFACE, label="This model, cubic fitted to the study's target (the subgrid term at one instant)"),
               Line2D([], [], color=POINTS, marker="o", markersize=4, linestyle="none", label="Full model"),
               Patch(facecolor=P.GRID, alpha=0.6, label=f"Training climate, F = {train:g} (bottom row)"),
               Line2D([], [], color=P.WRONG, marker="o", markersize=10, markerfacecolor="none", markeredgewidth=1.6, linestyle="none",
                      label="Some trajectories blew up with this closure"),
               Line2D([], [], color=P.TEXT_SECONDARY, linewidth=1.5, linestyle=DOTTED, label="Two halves of the full model's own data (Hellinger)")]
    P.finish(fig, OUT / f"{NAME}_published.png", legend=handles, ncol=3,
             title="Two-scale Lorenz-96: this repository's model against the closure published for it, and what the published target changes")
    return True


PARAMETERIZATION_FIGURES = {"summary": parameterization_summary, "closures": parameterization_closures, "forecast": parameterization_forecast,
                            "maps": parameterization_maps, "shots": parameterization_shots, "paired": parameterization_paired,
                            "capacity": parameterization_capacity, "published": parameterization_published}


def parameterization(only=()):
    """Draw the figures of the Lorenz-96 study; ``only`` names some of them (the part of the file name after the study's name)."""
    m, arrays = parameterization_data()
    if m is None:
        return
    for name, draw in PARAMETERIZATION_FIGURES.items():
        if not only or name in only:
            draw(m, arrays)
    print("drew the Lorenz-96 parameterization figures", flush=True)


# ----------------------------------------------------------------------------
# The encoding that cannot turn back, and the target of the fit (encoding_lorenz96.py)
# ----------------------------------------------------------------------------
ENCODING = "encoding_lorenz96"
ENCODED = {  # colour, marker, and name in a legend
    "circuit": (P.SERIES[2], "o", "Circuit, 5 qubits (simulated)"),
    "circuit_bounded": (P.SERIES[5], "D", "Circuit with bounded angles (simulated)"),
    "mlp_equal": (P.SERIES[3], "s", "MLP of the circuit's size"),
    "mlp_equal_bounded": (P.SERIES[6], "P", "MLP of the circuit's size, squashed inputs"),
    "mlp_wide": (P.NEUTRAL, "^", "MLP, two hidden layers of 32 units"),
    "mlp_wide_bounded": (P.TEXT_SECONDARY, "v", "MLP, two hidden layers of 32 units, squashed inputs"),
    "harmonics_bounded": (P.SERIES[7], "X", "Ridge regression on harmonics of the squashed inputs"),
}
TARGET_NAME = {"instant": "fitted to the subgrid term at one instant", "step": "fitted to the tendency over one forecast step"}


def encoding_data():
    record, path = OUT / f"{ENCODING}.json", OUT / f"{ENCODING}.npz"
    if not record.exists() or not path.exists():
        return None, None
    return json.loads(record.read_text(encoding="utf-8"))["metrics"], np.load(path)


def encoding_maps(e, saved, main, arrays, target):
    """One forecast with the circuit, the bounded circuit, and the MLP beside the full model, each with its difference below."""
    setup = e["setup"]
    forcings, train = setup["test_forcings"], setup["training_forcing"]
    shown = ("circuit", "circuit_bounded", "mlp_equal")
    time, lead, slow = saved["time"], saved["lead"], setup["slow_variables"]
    extent = (time[0], time[-1], 0.5, slow + 0.5)
    fig, axes = plt.subplots(2 * len(setup["field_forcings"]), 1 + len(shown), figsize=(4.3 * (1 + len(shown)), 4.5 * len(setup["field_forcings"])), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, hspace=0.03)

    def field(ax, values, limit, title):
        image = ax.imshow(values.T, aspect="auto", origin="lower", extent=extent, cmap=P.RDBU, vmin=-limit, vmax=limit)
        ax.grid(False)
        ax.set_yticks(range(1, slow + 1))
        ax.set_title(title, fontsize=9.5)
        return image

    for block, forcing in enumerate(setup["field_forcings"]):
        top, bottom = axes[2 * block], axes[2 * block + 1]
        truth = saved[f"truth_{tag(forcing)}"]
        limit = float(np.abs(truth).max())
        where = "the training climate" if forcing == train else "outside the training climate"
        image = field(top[0], truth, limit, f"F = {forcing:g}, {where}\nFull model (the truth)")
        top[0].set_ylabel("Slow variable k")
        for column, key in enumerate(shown, start=1):
            forecast = saved[f"field_{target}_{key}_{tag(forcing)}"]
            valid = e["valid_time_of_the_pictured_forecast"][target][key][tag(forcing)]
            note = "valid to the end" if valid >= time[-1] - 1e-9 else f"valid for {valid:.2f} time units"
            name = ENCODED[key][2].replace(" (simulated)", "")
            field(top[column], forecast, limit, f"{name}\n({note})")
            field(bottom[column], forecast - truth, limit, f"{name.split(',')[0]} minus the full model")
            for ax in (top[column], bottom[column]):
                ax.axvline(valid, color=P.TEXT, linewidth=1.1, linestyle=DASHED)
            bottom[column].set_xlabel("Forecast lead time (model time units)")
        ax = bottom[0]
        for key in shown:
            ax.plot(lead, saved[f"error_{target}_{key}"][:, forcings.index(forcing)].mean(0), color=ENCODED[key][0], linewidth=1.8)
        ax.axhline(setup["valid_time_threshold"], color=P.TEXT_SECONDARY, linewidth=1.0, linestyle=DASHED)
        ax.annotate("a forecast is valid below this line", (lead[-1], setup["valid_time_threshold"]), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color=P.TEXT_SECONDARY)
        ax.set_xlim(lead[0], lead[-1])
        ax.set_ylim(0, None)
        ax.set_xlabel("Forecast lead time (model time units)")
        ax.set_ylabel("Error (standard deviations of X)")
        ax.set_title(f"Error of all {setup['test_trajectories']} forecasts\n(mean of {len(setup['training_draws'])} training draws)", fontsize=9.5)
        P.colourbar(fig, image, [top[-1], bottom[-1]], label="X_k (top row) and forecast minus full model (bottom row)", fraction=0.05, pad=0.02)
    handles = [Line2D([], [], color=ENCODED[k][0], linewidth=1.8, label=f"{ENCODED[k][2]} (error curves)") for k in shown] + [
        Line2D([], [], color=P.TEXT, linewidth=1.1, linestyle=DASHED, label="Where this forecast stops being valid")]
    suffix = "" if target == "instant" else "_step"
    P.finish(fig, OUT / f"{ENCODING}_maps{suffix}.png", legend=handles, ncol=4,
             title=f"Two-scale Lorenz-96: one forecast beside the full model, closures {TARGET_NAME[target]} (first test trajectory, first training draw)")


def encoding_curves(e, saved, main, arrays):
    """What the closures of one input learn beyond their training range, and the climate each five-input closure gives at the strongest forcing."""
    setup, truth = e["setup"], main["truth"]
    forcings, train = setup["test_forcings"], setup["training_forcing"]
    strongest, last = forcings[-1], len(forcings) - 1
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9), gridspec_kw={"width_ratios": (1.25, 1.0, 1.0)})
    ax = axes[0]
    ax.axvspan(truth[tag(train)]["x_min"], truth[tag(train)]["x_max"], color=P.GRID, alpha=0.55, linewidth=0, zorder=0)
    ax.scatter(arrays[f"scatter_x_{tag(strongest)}"], arrays[f"scatter_u_{tag(strongest)}"], s=5, color="#cfcfcf", linewidths=0, zorder=1, rasterized=True)
    ax.scatter(arrays[f"scatter_x_{tag(train)}"], arrays[f"scatter_u_{tag(train)}"], s=5, color="#8c8c8c", linewidths=0, zorder=1, rasterized=True)
    grid = saved["grid"]
    curves = {"circuit": arrays["curve_circuit"], "mlp_equal": arrays["curve_mlp_equal"],  # the closures of the main study, on X_k alone
              "circuit_bounded": saved["curve_circuit_bounded"], "mlp_equal_bounded": saved["curve_mlp_equal_bounded"]}
    for key, values in curves.items():
        ax.fill_between(grid, values.min(0), values.max(0), color=ENCODED[key][0], alpha=0.16, linewidth=0, zorder=2)
        ax.plot(grid, values.mean(0), color=ENCODED[key][0], linewidth=1.9, zorder=3)
    u = arrays[f"scatter_u_{tag(strongest)}"]
    ax.set_xlim(truth[tag(strongest)]["x_min"] - 2.0, truth[tag(strongest)]["x_max"] + 2.0)
    ax.set_ylim(u.min() - 4.0, u.max() + 4.0)
    ax.set_xlabel("Slow variable X_k")
    ax.set_ylabel("Subgrid term U_k")
    ax.set_title("What each closure learned from X_k alone\n(line: mean of the draws; band: their range)", fontsize=10)
    edges = arrays["truth_edges"][last]
    centres, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
    for ax, target in zip(axes[1:], ("instant", "step")):
        ax.fill_between(centres, arrays["truth_hist"][last] / width, step="mid", color="#d9d9d9", linewidth=0, zorder=1)
        for key in ("circuit", "circuit_bounded", "mlp_equal", "mlp_equal_bounded"):
            ax.plot(centres, saved[f"hist_{target}_{key}"][:, last].mean(0) / width, color=ENCODED[key][0], linewidth=1.6, zorder=3 if key in e["gate_models"] else 2)
        ax.set_xlim(truth[tag(strongest)]["x_min"] - 5.0, truth[tag(strongest)]["x_max"] + 5.0)
        ax.set_yscale("log")
        ax.set_ylim(2e-5, 0.12)
        ax.set_xlabel(f"X_k in the climate at F = {strongest:g}")
        ax.set_ylabel("Probability density (log scale)")
        ax.set_title(f"Climate at F = {strongest:g}, five inputs\nClosures {TARGET_NAME[target]}", fontsize=10)
    handles = [Line2D([], [], color=ENCODED[k][0], linewidth=1.9, label=ENCODED[k][2]) for k in ("circuit", "circuit_bounded", "mlp_equal", "mlp_equal_bounded")] + [
        Line2D([], [], color="#8c8c8c", marker="o", markersize=4, linestyle="none", label=f"Full model at F = {train:g} (left)"),
        Line2D([], [], color="#cfcfcf", marker="o", markersize=4, linestyle="none", label=f"Full model at F = {strongest:g} (left)"),
        Patch(facecolor=P.GRID, alpha=0.55, label="Range of X_k in the training climate (left)"),
        Patch(facecolor="#d9d9d9", label=f"Full model at F = {strongest:g} (middle and right)")]
    P.finish(fig, OUT / f"{ENCODING}_curves.png", legend=handles, ncol=4,
             title=f"The encoding beyond the training range: what a closure does where it has seen no data, and the climate it gives at F = {strongest:g}")


def encoding_summary(e, saved, main, arrays):
    """Every closure at every forcing, for both targets: the offline score and the two online scores."""
    setup = e["setup"]
    forcings, train, scores = setup["test_forcings"], setup["training_forcing"], e["per_draw"]["scores"]
    panels = (("r2", "Offline: variance of the subgrid term at one instant explained (%)"), ("valid_time", "Online: valid time of a forecast (model time units)"),
              ("hellinger", "Online: Hellinger distance of the climate from the full model's"))
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.8), sharex=True, squeeze=False)
    for r, target in enumerate(("instant", "step")):
        for c, (score, title) in enumerate(panels):
            ax = axes[r, c]
            ax.axvspan(train - 1.3, train + 1.3, color=P.GRID, alpha=0.6, linewidth=0, zorder=0)
            if score == "hellinger":
                ax.plot(forcings, [main["truth"][tag(f)]["hellinger_of_two_halves"] for f in forcings], color=P.TEXT_SECONDARY, linewidth=1.5, linestyle=DOTTED, zorder=2)
            for k, key in enumerate(e["order"]):
                colour, marker, _ = ENCODED[key]
                values = over_draws(scores[target][key], forcings, score)
                ax.errorbar(P.dodge(forcings, k, len(e["order"]), step=0.014), values.mean(1), yerr=values.std(1), color=colour, marker=marker,
                            markeredgecolor=P.SURFACE, markeredgewidth=1.0, capsize=2.5, elinewidth=1, zorder=4 if key in e["gate_models"] else 3)
            if score != "r2":
                ax.set_yscale("log")
            if score == "valid_time":
                horizon = setup["forecast_horizon"]
                ax.set_yticks([0.5, 1, 2, 4, horizon], ["0.5", "1", "2", "4", f"{horizon:g} (horizon)"])
                ax.minorticks_off()
            ax.set_title(f"{title}\nClosures {TARGET_NAME[target]}", fontsize=10)
            ax.set_xticks(forcings)
            if r == 1:
                ax.set_xlabel("Forcing F of the test climate")
    handles = [Line2D([], [], color=ENCODED[k][0], marker=ENCODED[k][1], markeredgecolor=P.SURFACE, label=ENCODED[k][2]) for k in e["order"]] + [
        Patch(facecolor=P.GRID, alpha=0.6, label=f"Training climate, F = {train:g}"),
        Line2D([], [], color=P.TEXT_SECONDARY, linewidth=1.5, linestyle=DOTTED, label="Two halves of the full model's own data (Hellinger)")]
    P.finish(fig, OUT / f"{ENCODING}_summary.png", legend=handles, ncol=4,
             title=f"Two-scale Lorenz-96: the bounded encoding and the two targets, at five forcings (mean and spread over {len(setup['training_draws'])} training draws)")


def encoding_paired(e, saved, main, arrays):
    """The comparisons the study rests on, with 95% intervals over the training draws, at every forcing and for both targets."""
    setup, differences = e["setup"], e["paired_differences"]
    forcings, train = setup["test_forcings"], setup["training_forcing"]
    scores = (("r2", "Variance explained (points)"), ("valid_time", "Valid time (model time units)"), ("hellinger", "Hellinger distance"))
    pairs = (("circuit_bounded_minus_circuit", "Bounded circuit minus circuit"), ("circuit_minus_mlp_equal", "Circuit minus the MLP of its size"),
             ("circuit_bounded_minus_mlp_equal_bounded", "Bounded circuit minus the MLP on squashed inputs"))
    rows = [(f, target) for f in forcings for target in ("instant", "step")]
    fig, axes = plt.subplots(len(pairs), len(scores), figsize=(15.5, 0.36 * len(rows) * len(pairs) + 2.6), sharey=True, squeeze=False)
    for r, (pair, described) in enumerate(pairs):
        for c, (score, xlabel) in enumerate(scores):
            ax = axes[r, c]
            ax.axvline(0.0, color=P.TEXT_SECONDARY, linewidth=1.0, zorder=1)
            for y, (forcing, target) in enumerate(rows):
                d = differences[target][pair][score][tag(forcing)]
                better = (d["mean"] > 0) == HIGHER_IS_BETTER[score]
                colour = LEVEL if abs(d["mean"]) <= d["ci95"] else AHEAD if better else BEHIND
                filled = target == "instant"
                ax.errorbar(d["mean"], y, xerr=d["ci95"], color=colour, marker="o" if filled else "s", markerfacecolor=colour if filled else P.SURFACE,
                            markeredgecolor=colour, capsize=2.5, elinewidth=1.2, zorder=3)
                if forcing == train:
                    ax.axhspan(y - 0.5, y + 0.5, color=P.GRID, alpha=0.5, linewidth=0, zorder=0)
            ax.set_yticks(range(len(rows)), [f"F = {f:g}, {'one instant' if target == 'instant' else 'one forecast step'}" for f, target in rows])
            ax.tick_params(axis="y", labelcolor=P.TEXT)
            ax.grid(axis="y", visible=False)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_title(f"{described}\n{xlabel}" + ("" if HIGHER_IS_BETTER[score] else " (lower is better)"), fontsize=9.5)
    handles = [Line2D([], [], color=LEVEL, marker="o", linestyle="none", label="Level: the 95% interval includes zero"),
               Line2D([], [], color=BEHIND, marker="o", linestyle="none", label="The first model is behind"),
               Line2D([], [], color=AHEAD, marker="o", linestyle="none", label="The first model is ahead"),
               Line2D([], [], color=P.TEXT_SECONDARY, marker="o", linestyle="none", label="Closures fitted to the subgrid term at one instant"),
               Line2D([], [], color=P.TEXT_SECONDARY, marker="s", markerfacecolor=P.SURFACE, linestyle="none", label="Closures fitted to the tendency over one forecast step"),
               Patch(facecolor=P.GRID, alpha=0.5, label=f"Training climate, F = {train:g}")]
    P.finish(fig, OUT / f"{ENCODING}_paired.png", legend=handles, ncol=3,
             title=f"Two-scale Lorenz-96: what the bounded encoding changes, and the circuit against the MLP of its size (paired over {len(setup['training_draws'])} draws)")


def encoding():
    """The figures of encoding_lorenz96.py; they also use the saved arrays of the main study."""
    e, saved = encoding_data()
    main, arrays = parameterization_data()
    if e is None or main is None:
        return
    for target in e["setup"]["targets"]:
        encoding_maps(e, saved, main, arrays, target)
    encoding_curves(e, saved, main, arrays)
    encoding_summary(e, saved, main, arrays)
    encoding_paired(e, saved, main, arrays)
    print("drew the Lorenz-96 encoding figures", flush=True)


FOLLOWUPS = {
    "lorenz96_encoding": "Lorenz-96 closure targets and circuit encoding",
    "lorenz96_memory": "Lorenz-96 closure memory and rollout training",
}


def closure_followups():
    """Draw forecasts, field errors and aggregate lead-time curves from the same saved cases."""
    import textwrap

    for stem, title in FOLLOWUPS.items():
        record, path = OUT / f"{stem}.json", OUT / f"{stem}.npz"
        if not record.exists() or not path.exists():
            continue
        info = json.loads(record.read_text(encoding="utf-8"))
        cases = [(index, case) for index, case in enumerate(info["cases"]) if case.get("plot", True)]
        if not cases:
            continue
        shown = []
        for index, case in cases:
            available = {model["key"]: (pos, model) for pos, model in enumerate(case["models"])}
            keys = case.get("show", list(available)[:4])
            shown.append((index, case, [available[key] for key in keys]))
        columns = 1 + max(len(models) for _, _, models in shown)
        fig, axes = plt.subplots(2 * len(shown), columns, squeeze=False, layout="constrained",
                                 figsize=(3.55 * columns, 3.6 * len(shown)))
        field_colors = P.RDBU.with_extremes(bad=P.NOT_SCORED)
        colors = [P.TEXT_SECONDARY, P.SERIES[1], P.SERIES[2], P.SERIES[0]]
        styles = ["-", (0, (1, 2)), (0, (7, 2)), (0, (4, 2, 1, 2))]
        threshold = info.get("valid_time_threshold")
        with np.load(path) as fields:
            time, truths, predictions = fields["time"], fields["truth"], fields["forecast"]
            rmse = fields["rmse"] if "rmse" in fields else None
            for block, (index, case, models) in enumerate(shown):
                top, bottom = axes[2 * block:2 * block + 2]
                truth = truths[index]
                slow = truth.shape[1]
                extent = (time[0], time[-1], 0.5, slow + 0.5)
                limit = float(np.nanmax(np.abs(truth)))

                def field(ax, values, label, colour=P.TEXT):
                    panel = ax.imshow(values.T, aspect="auto", origin="lower", extent=extent,
                                      cmap=field_colors, vmin=-limit, vmax=limit)
                    ax.grid(False)
                    ax.set_yticks(range(1, slow + 1, max(1, slow // 4)))
                    ax.set_title(textwrap.fill(label, width=33), fontsize=9.2, color=colour)
                    return panel

                image = field(top[0], truth, f"{case['label']} · Full model reference")
                top[0].set_ylabel("Slow variable k")
                curve = bottom[0]
                for column, (pos, model) in enumerate(models, start=1):
                    colour = colors[column - 1]
                    label = model.get("short_label", model["label"])
                    prediction = predictions[index, pos]
                    field(top[column], prediction, f"{label} · mean valid time {model['valid_time']:.2f}", colour)
                    field(bottom[column], prediction - truth, "Forecast minus full model")
                    bottom[column].set_xlabel("Forecast lead (model time)")
                    if rmse is not None:
                        curve.plot(time, rmse[index, pos], color=colour, linestyle=styles[column - 1])
                if rmse is not None:
                    if threshold is not None:
                        curve.axhline(threshold, color=P.NEUTRAL, linestyle=DASHED, linewidth=1)
                    curve.set_title("Error over test trajectories", fontsize=9.2)
                    curve.set_xlabel("Forecast lead (model time)")
                    curve.set_ylabel("RMSE / s.d. of X" if threshold is not None else "RMSE")
                else:
                    curve.set_axis_off()
                for ax in (*top[len(models) + 1:], *bottom[len(models) + 1:]):
                    ax.set_axis_off()
                P.colourbar(fig, image, [top[len(models)], bottom[len(models)]], label="Slow state / error")
        legend = None
        if rmse is not None:
            names = ["Error of the closure in the second column (the classical one)", "Of the third column", "Of the fourth column", "Of the fifth column"]
            legend = [Line2D([], [], color=colour, linestyle=style, label=label)
                      for colour, style, label in zip(colors[:columns - 1], styles, names)]
            if threshold is not None:
                legend.append(Line2D([], [], color=P.NEUTRAL, linestyle=DASHED, label="Validity threshold"))
        print("wrote", P.finish(fig, OUT / f"{stem}_comparison.png", title=title, legend=legend, ncol=5), flush=True)


if __name__ == "__main__":
    P.setup()
    arguments = sys.argv[1:]
    if arguments == ["followups"]:
        closure_followups()
    elif arguments == ["encoding"]:
        encoding()
    else:
        if "parameterization" not in arguments:
            forecast_figure()
        parameterization([name for name in arguments if name in PARAMETERIZATION_FIGURES])
        if not arguments:
            closure_followups()
            encoding()
