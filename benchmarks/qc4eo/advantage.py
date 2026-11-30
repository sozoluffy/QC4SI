"""The benchmark's models, measured with the L1 learning layer of ``quantum-advantage-checker``.

The package (``quantum_advantage_checker``, version 0.3.2) is not public and is not on
PyPI: install it from its checkout with ``pip install -e <path>``. Its modules
``layers.l1_learning`` and ``layers.l1_learning_scaling`` define every quantity used here, each
taken from a published paper (the list is in ``docs/L1_LEARNING_CRITERIA.md`` of that package).
This module defines no metric of its own. It only

* turns a fitted model into what the checker takes, a feature matrix on the training rows
  (``kernel_features`` gives a kernel machine one whose Gram matrix is its kernel);
* separates the seconds a model spends on circuit work from its classical seconds
  (``quantum_clock``), because the checker compares a classical comparator's seconds with the
  classical component of a quantum model, not with the cost of simulating it;
* estimates the Fisher matrices that the checker's effective dimension needs
  (``fisher_matrices``);
* reduces the checker's records and verdicts to plain dictionaries for the result files.

Three kinds of evidence come out, one per question.

capacity          trainable parameters, numerical rank, ridge effective degrees of freedom, and
                  the effective dimension of Abbas et al. (2021)
generalization    cumulative target power and kernel-target alignment, the model complexity s_K
                  of Huang et al. (2021), and measured accuracy on rows the model has not seen
quantum advantage the geometric difference of Huang et al. against classical kernels, paired
                  tests of held-out quality against classical comparators at a declared
                  tolerance, and the fewest training labels that reach a declared accuracy

Circuits are simulated exactly and QUBOs are solved by simulated annealing, so none of this
measures hardware. The checker says the same of itself: its scaling report always carries
``practical_quantum_advantage: NOT_EVALUATED``.
"""
from __future__ import annotations

import contextlib
import math
import time
import types

import numpy as np
import torch

REGULARIZATION = 1e-3  # lambda of the regularized geometric difference and model complexity (the checker's default)
RIDGE_ALPHA = 1e-2  # alpha of the ridge effective degrees of freedom (the checker's default), on kernels of trace N
MAX_TRAINING_ERROR = 0.045  # the bound on g_tra under which Huang et al. report g_gen
SUBSET_ROWS = 1024  # the checker computes kernel geometry on at most this many rows
TOP_K = (10, 20, 50)

HINT = ("The quantum-advantage-checker package is needed for this study. It is not on PyPI: install it from its "
        "checkout with `pip install -e <path to quantum-advantage-checker>` (version 0.3.2 was used).")


def checker():
    """The checker's two L1 learning modules and its version; a clear error when it is not installed."""
    try:
        import quantum_advantage_checker
        from quantum_advantage_checker.layers import l1_learning, l1_learning_scaling
    except ImportError as problem:
        raise SystemExit(f"{HINT}\n({problem})")
    return types.SimpleNamespace(l1=l1_learning, scaling=l1_learning_scaling, version=quantum_advantage_checker.__version__)


def provenance():
    """What a result file records about the package its numbers came from."""
    c = checker()
    return {"package": "quantum-advantage-checker", "version": c.version, "modules": ["layers.l1_learning", "layers.l1_learning_scaling"],
            "definitions": "Every metric is computed by the package as defined in its source paper; see its docs/L1_LEARNING_CRITERIA.md "
                           "and docs/L1_LEARNING_SCALING.md."}


class RffControl:
    """The classical control that ``QuantumExtremeLearning`` fits beside itself, as a model of its own.

    Random Fourier features of the circuit's read-out width with the same logistic read-out and the
    same grid. It has the interface of the pixel classifiers in ``hyperspectral/methods.py``.
    """

    key, family, papers = "rff_control", "classical", ()
    label = "Random Fourier features (52) + logistic read-out"
    note = "The width and read-out of quantum extreme learning, with random Fourier features in place of the circuit."

    def __init__(self):
        self.extra = {}

    def fit(self, feats, cube, y, seed):
        from sklearn.kernel_approximation import RBFSampler
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GridSearchCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        control = make_pipeline(RBFSampler(n_components=52, random_state=seed), StandardScaler(), LogisticRegression(max_iter=3000))
        grid = {"rbfsampler__gamma": [0.05, 0.2, 1.0], "logisticregression__C": [0.1, 1, 10, 100]}
        self.model = GridSearchCV(control, grid, cv=3).fit(feats.angles(cube), y).best_estimator_
        self.extra = {"readout_features": 52}

    def predict(self, feats, cube):
        return self.model.predict(feats.angles(cube))


# ----------------------------------------------------------------------------
# Circuit seconds and classical seconds
# ----------------------------------------------------------------------------
_QSIM = ("zero_state", "basis_state", "product_state", "angle_state", "rx", "ry", "rz", "rzz", "rxx", "apply", "apply_all",
         "hadamard_all", "entangle", "probabilities", "expval_z", "expval_zz", "expval_x", "expval_y", "fidelity_kernel", "zz_feature_map")


class QuantumClock:
    """Seconds spent on work that a quantum device would do: circuit simulation and QUBO sampling."""

    def __init__(self):
        self.seconds, self.depth, self.pending = 0.0, 0, False

    def timed(self, function):
        def wrapper(*args, **kwargs):
            if self.depth:  # a call made from inside a timed call is already counted
                return function(*args, **kwargs)
            self.depth += 1
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - start
                self.depth -= 1
                self.pending = self.pending or torch.is_grad_enabled()

        return wrapper


@contextlib.contextmanager
def quantum_clock():
    """Time the simulator, the closed-form circuit, and the QUBO solver while the block runs.

    A backward pass that follows a circuit evaluation is counted too: on a device the gradient of
    a circuit is more circuit runs. For a hybrid model this puts the whole backward pass on the
    quantum side, so its classical component is understated, never overstated.
    """
    from qc4eo import anneal, circuits, closures, qsim

    clock, undo = QuantumClock(), []
    for owner, names in ((qsim, _QSIM), (anneal, ("solve_qubo",)), (circuits, ("readout_closed_form",)),
                         (closures, ("circuit_expectations",)), (closures.Circuit, ("probabilities",))):
        for name in names:
            undo.append((owner, name, getattr(owner, name)))
            setattr(owner, name, clock.timed(getattr(owner, name)))
    backward = torch.Tensor.backward

    def timed_backward(self, *args, **kwargs):
        if not clock.pending:
            return backward(self, *args, **kwargs)
        start = time.perf_counter()
        try:
            return backward(self, *args, **kwargs)
        finally:
            clock.seconds += time.perf_counter() - start
            clock.pending = False

    torch.Tensor.backward = timed_backward
    try:
        yield clock
    finally:
        torch.Tensor.backward = backward
        for owner, name, original in undo:
            setattr(owner, name, original)


def timed(function, *args):
    """``function(*args)``, its wall-clock seconds, and the part of them that was circuit work."""
    with quantum_clock() as clock:
        start = time.perf_counter()
        out = function(*args)
        total = time.perf_counter() - start
    return out, total, min(clock.seconds, total)


# ----------------------------------------------------------------------------
# What the checker takes: features on the training rows, and targets
# ----------------------------------------------------------------------------
def kernel_features(kernel):
    """A feature matrix with one column per row whose Gram matrix is ``kernel``.

    A kernel machine is a linear model in its feature space. On N training rows that space is
    spanned by N directions, and ``V sqrt(L)`` from the eigendecomposition ``K = V L V^T`` gives
    the rows' coordinates in it. Eigenvalues that are negative by roundoff are set to zero.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    values, vectors = np.linalg.eigh((kernel + kernel.T) / 2.0)
    return vectors[:, ::-1] * np.sqrt(np.clip(values[::-1], 0.0, None))


def trace_normalized(features):
    """The features scaled so that their Gram matrix has trace N, as Huang et al. normalize kernels."""
    features = np.asarray(features, dtype=np.float64)
    total = float((features**2).sum())
    return features * math.sqrt(len(features) / total) if total > 0 else features


def one_vs_rest(labels, classes):
    """One column per class: +1 where the row has that class, -1 elsewhere.

    With this coding a target column has squared length N, so the model complexity s_K is read
    against N directly: the identity kernel, which only memorizes, gives s_K = N.
    """
    labels = np.asarray(labels)
    return np.where(labels[:, None] == np.asarray(classes)[None, :], 1.0, -1.0)


# ----------------------------------------------------------------------------
# One model: the checker's record, reduced to scalars
# ----------------------------------------------------------------------------
def record(name, kind, features, inputs, targets, seed=0):
    """The checker's ``learning_model_criteria`` record of one model on its training rows.

    ``features`` are scaled to a Gram matrix of trace N first. That changes nothing the checker
    reports except the ridge effective degrees of freedom, which depend on the scale and are
    comparable between models only on a common one. The record's kernel geometry is taken against
    the checker's default reference: an RBF kernel on ``inputs`` with the median-distance width.
    """
    l1 = checker().l1
    return l1.learning_model_criteria(name, trace_normalized(features), np.asarray(inputs, dtype=np.float64), targets, model_kind=kind,
                                      ridge_alpha=RIDGE_ALPHA, regularization=REGULARIZATION, subset_rows=SUBSET_ROWS, seed=seed, top_k=TOP_K)


def scalars(rec, features, targets):
    """The numbers of one record that the result files keep, each under the name the checker uses."""
    l1 = checker().l1
    rows = rec["model_complexity"]["subset_rows"]
    reference = rec["geometry"]["references"]["rbf_inputs"]
    alignment = rec["task_model_alignment"]
    complexity = rec["model_complexity"]
    return {
        "rows": rec["rows"], "feature_count": rec["feature_count"], "rank": rec["spectrum"]["rank"],
        "condition_number": rec["spectrum"]["condition_number"],
        "effective_degrees_of_freedom": rec["spectrum"]["effective_degrees_of_freedom"],
        "effective_dimension": rec["effective_dimension"], "normalized_effective_dimension": rec["normalized_effective_dimension"],
        "kernel_target_alignment": l1.kernel_target_alignment(trace_normalized(features), targets),
        "cumulative_power_top": alignment["cumulative_power_top"], "cumulative_power_all": alignment["cumulative_power_all"],
        "explained_variance_ratio_top": alignment["explained_variance_ratio_top"],
        # s_K per class, as a share of the rows: 1 is the identity kernel, which generalizes to nothing
        "model_complexity_share": float(np.mean(complexity["model"]["s_k"]) / rows),
        "model_complexity_training_share": float(np.mean(complexity["model"]["training_error_term"]) / rows),
        "rbf_complexity_share": float(np.mean(complexity["references"]["rbf_inputs"]["s_k"]) / rows),
        "geometry_rows": rec["geometry"]["subset_rows"],
        "g_rbf_vs_model": reference["g_reference_vs_model"], "g_tra_rbf_vs_model": reference["g_tra_reference_vs_model"],
        "g_model_vs_rbf": reference["g_model_vs_reference"], "g_tra_model_vs_rbf": reference["g_tra_model_vs_reference"],
    }


def geometry(models, references, candidates, share, seed=0, paper_rule=None):
    """The checker's geometric comparison of each candidate against each classical reference.

    ``models`` maps a name to ``{"features", "record"}``. The threshold on g is declared as
    ``share`` times the square root of the rows, the scale Huang et al. read g against; the paper
    gives no cut-off. For the references named in ``paper_rule`` (all of them by default) each row
    also holds g by the paper's own reporting rule: at the largest regularization whose
    training-error term stays within 0.045. That search is the slow part.
    """
    l1 = checker().l1
    rows = min(SUBSET_ROWS, len(next(iter(models.values()))["features"]))
    report = l1.assess_l1_learning(models, reference_names=list(references), candidate_names=list(candidates),
                                   g_threshold=share * math.sqrt(rows), max_training_error=MAX_TRAINING_ERROR,
                                   subset_rows=SUBSET_ROWS, seed=seed, regularization=REGULARIZATION)
    index = np.sort(np.random.default_rng(seed).choice(len(next(iter(models.values()))["features"]), rows, replace=False))
    out = []
    for row in report["rows"]:
        entry = {key: row[key] for key in ("reference", "candidate", "status", "g_threshold", "g_reference_vs_candidate",
                                           "g_tra_reference_vs_candidate", "g_candidate_vs_reference", "g_tra_candidate_vs_reference",
                                           "sqrt_rows", "subset_rows", "regularization")}
        if paper_rule is None or row["reference"] in paper_rule:
            a, b = models[row["reference"]]["features"][index], models[row["candidate"]]["features"][index]
            rule = l1.geometric_difference_at_training_error(a @ a.T, b @ b.T, MAX_TRAINING_ERROR)
            entry.update(paper_rule_g_gen=rule["g_gen"], paper_rule_g_tra=rule["g_tra"], paper_rule_regularization=rule["regularization"])
        out.append(entry)
    return out


# ----------------------------------------------------------------------------
# Effective dimension of a trainable model (Abbas et al. 2021)
# ----------------------------------------------------------------------------
def fisher_matrices(model, x, draws, seed=0, low=-1.0, high=1.0):
    """Fisher information of a classifier at parameters drawn uniformly on ``[low, high]^d``.

    ``model`` returns one logit per class. At each draw the matrix is the mean over the rows of
    ``x`` of ``sum_y p(y|x) grad log p(y|x) grad log p(y|x)^T``, the exact Fisher matrix of the
    model's output distribution on those inputs (Abbas et al. 2021, Eq. 3). Returns an array of
    shape ``(draws, d, d)`` for ``fisher_effective_dimension``.
    """
    from torch.func import functional_call, jacrev, vmap

    x = torch.as_tensor(x, dtype=torch.float32)
    names = [name for name, _ in model.named_parameters()]
    shapes = [p.shape for _, p in model.named_parameters()]
    generator = torch.Generator().manual_seed(seed)

    def log_probabilities(parameters, row):
        return torch.log_softmax(functional_call(model, parameters, (row[None],))[0], -1)

    out = []
    for _ in range(draws):
        parameters = {name: (low + (high - low) * torch.rand(shape, generator=generator)) for name, shape in zip(names, shapes)}
        jacobian = vmap(jacrev(log_probabilities), (None, 0))(parameters, x)
        flat = torch.cat([jacobian[name].reshape(len(x), jacobian[name].shape[1], -1) for name in names], -1).double()
        with torch.no_grad():
            p = torch.softmax(functional_call(model, parameters, (x,)), -1).double()
        out.append(torch.einsum("nc,ncd,nce->de", p, flat, flat).div(len(x)).numpy())
    return np.stack(out)


def fisher_matrices_regression(model, x, draws, seed=0, low=-1.0, high=1.0):
    """Fisher information of a regression model at parameters drawn uniformly on ``[low, high]^d``.

    ``model`` returns one number per row. With a Gaussian output of unit variance around that
    number, the Fisher matrix at a parameter draw is the mean over the rows of ``x`` of
    ``grad f grad f^T`` (the same Eq. 3 of Abbas et al. 2021 for this likelihood). Returns an
    array of shape ``(draws, d, d)`` for ``fisher_effective_dimension``.
    """
    from torch.func import functional_call, jacrev, vmap

    x = torch.as_tensor(x, dtype=torch.float32)
    names = [name for name, _ in model.named_parameters()]
    shapes = [p.shape for _, p in model.named_parameters()]
    generator = torch.Generator().manual_seed(seed)

    def output(parameters, row):
        return functional_call(model, parameters, (row[None],)).reshape(())

    out = []
    for _ in range(draws):
        parameters = {name: (low + (high - low) * torch.rand(shape, generator=generator)) for name, shape in zip(names, shapes)}
        jacobian = vmap(jacrev(output), (None, 0))(parameters, x)
        flat = torch.cat([jacobian[name].reshape(len(x), -1) for name in names], -1).double()
        out.append((flat.T @ flat).div(len(x)).numpy())
    return np.stack(out)


def effective_dimensions(matrices, counts, bootstrap=50, seed=0):
    """The checker's effective dimension at each data count, normalized by the parameter count.

    The interval is a pointwise 95% bootstrap over the parameter draws, as in the checker's own
    digit-recognition example.
    """
    l1 = checker().l1
    d = matrices.shape[1]
    rng = np.random.default_rng(seed)
    resamples = [rng.integers(0, len(matrices), len(matrices)) for _ in range(bootstrap)]
    out = {"parameters": int(d), "draws": int(len(matrices)), "data_counts": [int(n) for n in counts], "normalized": [], "low": [], "high": []}
    for n in counts:
        out["normalized"].append(l1.fisher_effective_dimension(matrices, int(n)) / d)
        values = [l1.fisher_effective_dimension(matrices[index], int(n)) / d for index in resamples]
        out["low"].append(float(np.percentile(values, 2.5)))
        out["high"].append(float(np.percentile(values, 97.5)))
    return out


# ----------------------------------------------------------------------------
# Measured quality: paired comparisons and the fewest labels for a target
# ----------------------------------------------------------------------------
def evidence(name, runs, quality, quantum_resources=None):
    """One model's measured evidence in the checker's schema.

    ``runs`` maps a size to per-seed lists. The cost is the mean over seeds of the classical
    seconds: all of them for a classical model, and for a quantum model what is left after the
    circuit work is taken out.
    """
    sizes = {}
    for size, run in runs.items():
        cost = {"training_s": float(np.mean(np.subtract(run["fit_s"], run["quantum_fit_s"]))),
                "generation_s": float(np.mean(np.subtract(run["predict_s"], run["quantum_predict_s"])))}
        if quantum_resources is not None:
            cost["quantum_resources"] = dict(quantum_resources, simulated_circuit_seconds=float(np.mean(run["quantum_fit_s"]) + np.mean(run["quantum_predict_s"])))
        sizes[size] = {"quality": [float(v) for v in run[quality]], "seeds": [int(s) for s in run["seeds"]], "cost": cost}
    return {"name": name, "sizes": sizes}


def quality_comparison(contract, reference, comparators, alpha=0.05, evaluated_on=None):
    """The checker's paired comparison of one reference model with its comparators, without the bulky parts."""
    l1 = checker().l1
    verdict = l1.learning_quality_comparison(contract, reference, comparators, alpha=alpha, evaluated_on=evaluated_on)
    keep = ("status", "alpha", "accuracy_epsilon", "quality_direction", "reference_model", "comparator_models", "sizes_evaluated",
            "size_status", "per_model", "crossover_sizes", "evaluated_on")
    out = {key: verdict[key] for key in keep if key in verdict}
    out["meaning"] = verdict.get("assessment", {}).get("meaning")
    from scipy.stats import t as student

    for rows in out.get("per_model", {}).values():  # a two-sided 95% interval of each paired mean difference, for the figures
        for row in rows:
            spread, count = row.get("sample_sd"), row.get("count", 0)
            row["ci95_half_width"] = None if spread is None else float(student.ppf(0.975, count - 1) * spread / math.sqrt(count))
    return out


def frontier(contract, models):
    """The checker's scaling assessment at one data scale, reduced to each model's cheapest hit and the comparison."""
    scaling = checker().scaling
    report = scaling.assess_learning_scaling(contract, models)
    scale = report["scales"][0]

    def hit(cell):
        return None if cell is None else {"model": cell["model"], "configuration": cell["configuration"], "resource": cell["resource"],
                                          "mean_quality": cell["mean_quality"], "successes": cell["successes"], "trials": cell["trials"]}

    def comparison(item):
        return {"status": item["status"], "reason": item["reason"], "classical": hit(item["classical"]), "qml": hit(item["qml"]),
                "resource_ratio": item["resource_ratio"], "unresolved_classical_models": item["unresolved_classical_models"]}

    resource = lambda cell: None if cell is None else cell["resource"]
    return {
        "quality_target": report["contract"]["quality_target"], "multiplicity": scale["multiplicity"],
        "resources": sorted({cell["resource"] for cell in report["cells"]}),
        "models": {name: {"kind": item["kind"], "best_observed": resource(item["best_observed"]), "certified": resource(item["certified"])}
                   for name, item in scale["models"].items()},
        "observed": comparison(scale["comparison"]["observed"]), "certified": comparison(scale["comparison"]["certified"]),
        "practical_quantum_advantage": report["practical_quantum_advantage"],
    }


def rounded(value, digits=6):
    """A result with every float cut to ``digits`` significant digits, so that the saved file stays small."""
    if isinstance(value, dict):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, digits) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.{digits}g}") if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


# ----------------------------------------------------------------------------
# Running the training draws in separate processes
# ----------------------------------------------------------------------------
def save_part(folder, name, draws, diagnostic_draws, payload):
    """Save what some of the training draws produced, to be combined by ``merge_parts``.

    ``payload["per_draw"]`` and ``payload["per_diagnostic_draw"]`` are nested dictionaries whose
    leaves are lists with one entry per draw, in the order of ``draws`` (or ``diagnostic_draws``).
    """
    import json
    import pathlib

    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_draws_{'_'.join(str(d) for d in draws)}.json"
    path.write_text(json.dumps(rounded(dict(payload, draws=list(draws), diagnostic_draws=list(diagnostic_draws)), 15)), encoding="utf-8")
    return path


def load_parts(folder, name):
    import json
    import pathlib

    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(pathlib.Path(folder).glob(f"{name}_draws_*.json"))]


def _in_draw_order(values, draws):
    if isinstance(values[0], dict):
        return {key: _in_draw_order([value[key] for value in values], draws) for key in values[0]}
    pairs = sorted(((draw, item) for value, order in zip(values, draws) for draw, item in zip(order, value)), key=lambda pair: pair[0])
    return [item for _, item in pairs]


def merge_parts(parts, seeds):
    """One payload from the parts of every draw, each list in the order of the draws.

    A run that did every draw in one process goes through this too, so that both ways give the
    same structure: the result of a JSON round trip, with the training sizes as string keys.
    """
    import json

    covered = sorted(draw for part in parts for draw in part["draws"])
    if covered != sorted(seeds):
        raise SystemExit(f"the parts cover the draws {covered}, but the study declares {sorted(seeds)}")
    merged = {
        "per_draw": _in_draw_order([part["per_draw"] for part in parts], [part["draws"] for part in parts]),
        "per_diagnostic_draw": _in_draw_order([part["per_diagnostic_draw"] for part in parts], [part["diagnostic_draws"] for part in parts]),
        "static": parts[0]["static"], "seconds": float(sum(part["seconds"] for part in parts)), "processes": len(parts),
    }
    return json.loads(json.dumps(rounded(merged, 15)))


def rank_correlation(a, b):
    """Spearman's rank correlation of two equally long sequences, or ``None`` when one of them is constant."""
    from scipy.stats import spearmanr

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)
