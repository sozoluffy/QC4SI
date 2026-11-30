"""Build ``benchmarks/RESULTS.md`` from the JSON files the benchmark scripts write.

    python benchmarks/make_report.py

Every number in the report, including those in the summary sentences, is read
from a results file, so the report cannot drift from what the code produced.
"""
from __future__ import annotations

import json
import math
import pathlib

from qc4eo.layout import Results, routed

ROOT = pathlib.Path(__file__).resolve().parent
# A result file is named as "track/name"; the folder of its kind (json, arrays, plots, visuals) is found by qc4eo/layout.py.
RESULTS = Results(ROOT / "results", tracks=True)
FAMILY = {"classical": "Classical", "gate": "Gate-based", "annealing": "Annealing", "inspired": "Quantum-inspired"}


def load(path):
    path = RESULTS / path
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def image(path, alt):
    return [f"![{alt}](results/{routed(path)})", ""] if (RESULTS / path).exists() else []


def link(text, path):
    """A Markdown link to a result file named as "track/name"."""
    return f"[{text}](results/{routed(path)})"


def pm(stat):
    return f"{stat['mean']:.1f} ± {stat['std']:.1f}"


def first_papers(papers):
    return "; ".join(p.split(",")[0] for p in papers[:2]) if papers else "reference"


def row(*cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(header, rows):
    return [row(*header), "|" + "---|" * len(header)] + [row(*r) for r in rows] + [""]


# ----------------------------------------------------------------------------
# Hyperspectral
# ----------------------------------------------------------------------------
def hyperspectral(name):
    data = load(f"hyperspectral/{name}.json")
    if data is None:
        return []
    protocol = data["protocol"]
    dropped = protocol["classes_dropped"]
    lines = [
        f"### {data['scene']}",
        "",
        f"{protocol['training_pixels_per_class']} training pixels per class, drawn {protocol['training_draws']} times from the training blocks. "
        f"{protocol['held_out_pixels']:,} labelled pixels lie in the held-out blocks. {len(protocol['classes'])} classes"
        + (f"; {len(dropped)} classes with too few pixels on one side of the split were dropped ({', '.join(dropped)})." if dropped else "."),
        "",
    ]
    lines += image(f"hyperspectral/{name}_summary.png", f"{data['scene']}: accuracy summary")
    rows = []
    for record in data["methods"].values():
        control = record.get("classical_control_held_out")
        rows.append((record["label"], FAMILY[record["family"]], pm(record["held_out"]["overall_accuracy"]),
                     pm(record["in_region"]["overall_accuracy"]), pm(control["overall_accuracy"]) if control else "",
                     first_papers(record["papers"])))
    lines += table(("Method", "Family", "Held-out blocks", "Training blocks, unseen pixels", "Classical control, held-out", "Follows"), rows)
    lines += [
        "Overall accuracy in percent, mean ± standard deviation over training draws. A classical control is the same "
        "pipeline with the quantum-specific step replaced: an exact SVM solver instead of the QUBO, AdaBoost instead of "
        "QBoost, random Fourier features instead of the circuit read-out.",
        "",
    ]
    lines += image(f"hyperspectral/{name}_maps.png", f"{data['scene']}: predicted land-cover maps")
    lines += image(f"hyperspectral/{name}_errors.png", f"{data['scene']}: error maps")
    lines += image(f"hyperspectral/{name}_errors_overlay.jpg", f"{data['scene']}: the same errors on the false-colour image")
    lines += image(f"hyperspectral/{name}_per_class.png", f"{data['scene']}: held-out accuracy by class")
    return lines


def experiments(name, title):
    data = load(f"hyperspectral/{name}_experiments.json")
    if data is None:
        return []
    lines = [f"### {title}", ""]
    if "bands" in data:
        d = data["bands"]
        gap = d["qubo_energy_minus_greedy_energy"]
        lines += [f"**Band selection as a QUBO.** {d['paper']}.", ""]
        lines += image(f"hyperspectral/{name}_band_selection.png", "Band selection")
        lines += table(["Bands kept"] + d["bands_kept"], [[m] + [f"{v:.1f}" for v in values] for m, values in d["held_out_accuracy"].items()])
        lines += [f"Held-out overall accuracy (%) of an SVM trained on the selected bands; all bands give {d['all_bands_accuracy']:.1f}%. "
                  f"Value of the QUBO objective reached by simulated annealing minus the value reached by greedy selection: "
                  f"mean {gap['mean']:.3f}, worst case {gap['max']:.3f} (negative means annealing found the better solution).", ""]
    if "coresets" in data:
        d = data["coresets"]
        lines += [f"**Coresets.** {d['paper']}.", ""]
        lines += image(f"hyperspectral/{name}_coreset.png", "Coresets")
        lines += table(["Pixels kept per class"] + d["pixels_per_class"], [
            ["QUBO variables"] + d["qubo_variables"],
            ["Weighted coreset"] + [f"{v:.1f}" for v in d["weighted_coreset_accuracy"]],
            ["Uniform subset"] + [f"{v:.1f}" for v in d["uniform_subset_accuracy"]],
        ])
        lines += [f"Held-out overall accuracy (%). A classical SVM on the full training set reaches {d['classical_svm_full_training_set']:.1f}%.", ""]
    if "kernels" in data:
        d = data["kernels"]
        lines += ["**Quantum kernels and concentration.** " + "; ".join(d["papers"]) + ".", ""]
        lines += image(f"hyperspectral/{name}_quantum_kernels.png", "Quantum kernels")
        lines += table(["Qubits"] + d["qubits"], [[m] + [f"{v:.1f}" for v in values] for m, values in d["held_out_accuracy"].items()])
        spread = d["kernel_value_std"]
        lines += table(["Qubits"] + spread["qubits"], [[f"Kernel spread, {m[0].lower() + m[1:]}"] + [f"{v:.4f}" for v in values]
                                                       for m, values in spread.items() if m != "qubits"])
        lines += ["First table: held-out overall accuracy (%). Second table: standard deviation of kernel values between different pixels.", ""]
    if "tensor_train" in data:
        d = data["tensor_train"]
        lines += ["**Tensor-train compression.** " + "; ".join(d["papers"]) + ".", ""]
        lines += image(f"hyperspectral/{name}_tensor_train.png", "Tensor-train compression")
        tt, dense = d["tensor_train"], d["dense"]
        rows = [(f"Tensor train, rank {r}", f"{p:,}", f"{a:.1f}") for r, p, a in zip(tt["ranks"], tt["first_layer_parameters"], tt["held_out_accuracy"])]
        rows += [(f"Dense, {h} hidden units", f"{p:,}", f"{a:.1f}") for h, p, a in zip(dense["hidden_units"], dense["first_layer_parameters"], dense["held_out_accuracy"])]
        lines += table(("First layer", "Parameters", "Held-out accuracy (%)"), rows)
    return lines


def eurosat():
    data = load("eo/eurosat.json")
    if data is None:
        return []
    protocol, tree = data["protocol"], data["tree_cover"]
    counts = ", ".join(f"{k} {v}" for k, v in protocol["reference_patches"].items())
    lines = [
        "## EuroSAT models tested on a Sentinel-2 scene from outside every training set",
        "",
        f"Training data: {protocol['eurosat']}. Outside scene: {protocol['scene']}. "
        f"Before patches are cut, {protocol['scene_adjustment']}. Reference: {protocol['reference']} ({counts}). "
        "The reference is itself a model product with its own class definitions, so agreement with it is indicative, not a ground-truth accuracy.",
        "",
    ]
    lines += image("eo/berlin_maps.jpg", "Land-cover maps of western Berlin")
    lines += image("eo/berlin_agreement.jpg", "Agreement of each model with WorldCover on the Berlin scene")
    lines += image("eo/eurosat_summary.png", "EuroSAT accuracy and agreement on Berlin")
    rows = []
    full = load("eo/full_input_kernel.json")
    if full:
        product, control = full["models"]["product"], full["models"]["rbf"]
        rows.append(("Quantum kernel, product state, all 512 backbone features (Nyström)", FAMILY["gate"], pm(product["eurosat_accuracy"]),
                     pm(product["berlin_balanced_agreement"]), f"{sum(r['berlin_agreement'] for r in product['runs']) / len(product['runs']):.1f}",
                     f"{control['eurosat_accuracy']['mean']:.1f} / {control['berlin_balanced_agreement']['mean']:.1f}",
                     "Follow-up experiment, described near the end of this report"))
    for record in sorted(data["methods"].values(), key=lambda r: -r["berlin"]["balanced_agreement"]):
        control = record.get("classical_control")
        several = record.get("training_runs", 1) > 1
        rows.append((record["label"], FAMILY[record["family"]],
                     f"{record['eurosat_test_accuracy']:.1f}" + (f" ± {record['eurosat_test_accuracy_std']:.1f}" if several else ""),
                     f"{record['berlin']['balanced_agreement']:.1f}" + (f" ± {record['berlin_balanced_agreement_std']:.1f}" if several else ""),
                     f"{record['berlin']['agreement']:.1f}",
                     f"{control['eurosat_test_accuracy']:.1f} / {control['berlin']['balanced_agreement']:.1f}" if control else "",
                     first_papers(record["papers"])))
    lines += table(("Method", "Family", "EuroSAT test accuracy", "Berlin, mean over land-cover groups", "Berlin, all compared patches",
                    "Classical control: EuroSAT / Berlin", "Follows"), rows)
    lines += ["All values in percent. The Berlin columns give agreement with WorldCover after mapping the ten EuroSAT classes onto five land-cover groups. "
              "Models trained from scratch were run three times; their values are mean ± standard deviation. The kernel on all 512 features was run "
              "with three draws of its landmarks, and its control is an RBF kernel on the same inputs and landmarks.", ""]
    lines += ["**Tree cover (binary).** Follows: " + "; ".join(tree["papers"]) + ".", ""]
    lines += image("eo/berlin_tree_cover.jpg", "Tree cover in Berlin")
    lines += [f"The QUBO selects {tree['weak_classifiers_selected']} of {tree['weak_classifiers_available']} decision stumps. Forest against the rest on the EuroSAT "
              f"test split: QBoost {tree['eurosat_test_accuracy']:.1f}%, AdaBoost {tree['eurosat_test_accuracy_adaboost']:.1f}%. On {tree['berlin_patches_compared']:,} "
              f"Berlin patches that WorldCover puts above 90% or below 10% tree cover: QBoost {tree['berlin_agreement']:.1f}%, AdaBoost {tree['berlin_agreement_adaboost']:.1f}%.", ""]
    lines += tree_cover_boosting() + three_class()
    return lines


def tree_cover_boosting():
    data = load("eo/tree_cover_boosting.json")
    if data is None:
        return []
    p = data["protocol"]
    lines = ["**Tree cover with the whole boosting family.** The figure above shows QBoost next to conventional boosting and to AdaBoost with "
             f"four-qubit circuits as weak learners. Training: {p['training']}. EuroSAT test split: {p['eurosat_test']['patches']:,} patches, "
             f"{p['eurosat_test']['forest']} of them forest. Berlin: {p['berlin']} ({p['berlin_patches_compared']:,} patches, "
             f"{p['berlin_patches_with_tree_cover']} with tree cover).", ""]
    rows = [(m["label"], FAMILY[m["family"]], pm(m["eurosat_accuracy"]), pm(m["eurosat_balanced_accuracy"]), pm(m["berlin_agreement"]),
             pm(m["berlin_balanced_agreement"])) for m in sorted(data["models"].values(), key=lambda m: -m["berlin_balanced_agreement"]["mean"])]
    lines += table(("Model", "Family", "EuroSAT accuracy", "EuroSAT, mean of the two recalls", "Berlin agreement", "Berlin, mean of the two recalls"), rows)
    lines += ["The three rows on 8 PCA features that are neither circuits nor MLPs (trees, gradient boosting, SVM) are classical models on exactly the "
              "inputs the circuit ensembles receive.", ""]
    lines += [f"Percent, mean ± standard deviation over three training draws. Fixed in advance: {p['fixed_in_advance']}. Chosen on training data: "
              f"{p['chosen_on_training_data']}. The QBoost row here uses the same {p['training_patches']:,} patches as the other rows; the QBoost result quoted above "
              "was trained on all 21,600.", ""]
    return lines


def three_class():
    data, osm = load("eo/eurosat_three.json"), load("eo/eurosat_three_osm.json")
    if data is None:
        return []
    p, classes = data["protocol"], data["classes"]
    counts = lambda d: ", ".join(f"{k} {v:,}" for k, v in d.items())
    lines = ["### Industrial, residential, or rest", "",
             f"The same split, scene, and models, asked a narrower question: {p['task']}. Training is {p['training']} "
             f"Training images: {counts(p['training_images'])}; test images, left unbalanced: {counts(p['test_images'])}. "
             f"Balanced accuracy is the {p['balanced_accuracy']}. Boosting ensembles are added to the models of the ten-class run.", ""]
    if osm:
        q = osm["protocol"]
        lines += [f"**Reference on the Berlin scene.** WorldCover has one built-up class, so the reference for industrial and residential ground is "
                  f"OpenStreetMap land use (data as of {q['openstreetmap_data_as_of'][:10]}). A patch is industrial ({q['industrial']}), residential "
                  f"({q['residential']}), or rest ({q['rest']}). Thresholds: {q['thresholds']}. Reference patches: "
                  f"{counts(q['reference_patches'])}; {q['not_scored']:,} patches reach none of the thresholds and are not scored, "
                  f"{q['left_out_because_the_references_disagree']} of them because the two references disagree. {q['caveats']} {q['licence']}.", ""]
    lines += image("eo/berlin_land_use.jpg", "OpenStreetMap land use on the Berlin scene and the reference made from it")
    lines += image("eo/berlin_three_maps.jpg", "Industrial, residential, or rest on the Berlin scene")
    lines += image("eo/eurosat_three_summary.png", "Industrial, residential, or rest: recall by class on EuroSAT and on Berlin")
    rows = []
    for key, record in sorted(data["methods"].items(), key=lambda kv: -kv[1]["eurosat_balanced_accuracy"]):
        several = record.get("training_runs", 1) > 1
        control = record.get("classical_control")
        row_ = [record["label"], FAMILY[record["family"]], *[f"{v:.1f}" for v in record["eurosat_recall"]],
                f"{record['eurosat_balanced_accuracy']:.1f}" + (f" ± {record['eurosat_balanced_accuracy_std']:.1f}" if several else "")]
        if osm:
            score = osm["methods"][key]
            row_ += [*[f"{v:.1f}" for v in score["recall"]],
                     f"{score['balanced_agreement']:.1f}" + (f" ± {score['balanced_agreement_std']:.1f}" if score["training_runs"] > 1 else "")]
        row_ += [f"{record['berlin']['balanced_agreement']:.1f}" + (f" ± {record['berlin_balanced_agreement_std']:.1f}" if several else ""),
                 f"{control['eurosat_balanced_accuracy']:.1f} / {control['berlin']['balanced_agreement']:.1f}" if control else ""]
        rows.append(row_)
    header = ["Method", "Family", *[f"EuroSAT recall, {c}" for c in classes], "EuroSAT balanced accuracy"]
    if osm:
        header += [*[f"Berlin recall, {c}" for c in classes], "Berlin, mean of the three"]
    header += ["Berlin, built-up or not (WorldCover only)", "Classical control: EuroSAT balanced accuracy / Berlin built-up or not"]
    lines += table(header, rows)
    lines += [f"All values in percent. The EuroSAT columns are on the test split. The WorldCover-only column is the mean of two shares: built-up patches "
              f"({p['reference_patches']['Built-up']}) that the model calls industrial or residential, and other patches ({p['reference_patches']['Other land cover']}) "
              "that it calls rest. Models trained from scratch were run three times; their values are mean ± standard deviation. "
              "The two kernels on all 512 backbone features were not re-run for this task.", ""]
    if osm:
        check = osm["protocol"]["industrial_only_check"]
        shift = [abs(m["industrial_only"]["balanced_agreement"] - m["balanced_agreement"]) for m in osm["methods"].values()]
        middle = lambda values: sorted(values)[len(values) // 2]
        as_industrial = [m["residential_patches_called"]["Industrial"] for m in osm["methods"].values()]
        as_rest = [m["residential_patches_called"]["Rest"] for m in osm["methods"].values()]
        as_residential = [m["industrial_patches_called"]["Residential"] for m in osm["methods"].values()]
        lines += [f"A check on the reference: with {check['rule']} ({check['reference_patches']['Industrial']} patches instead of "
                  f"{osm['protocol']['reference_patches']['Industrial']}), the mean of the three recalls moves by {min(shift):.1f} to {max(shift):.1f} points "
                  f"across models. Where the errors go: of the residential patches, a model calls {min(as_industrial):.0f}% to {max(as_industrial):.0f}% "
                  f"industrial (median {middle(as_industrial):.0f}%) and {min(as_rest):.0f}% to {max(as_rest):.0f}% rest (median {middle(as_rest):.0f}%); "
                  f"of the industrial patches, {min(as_residential):.0f}% to {max(as_residential):.0f}% are called residential "
                  f"(median {middle(as_residential):.0f}%).", ""]
    return lines


def feature_study(name, title):
    data = load(f"hyperspectral/{name}_features.json")
    if data is None:
        return []
    sets = {k: v.replace("\n", " ") for k, v in data["feature_sets"].items()}
    lines = [f"### {title}", ""]
    lines += image(f"hyperspectral/{name}_features.png", f"{title}: accuracy of every model on every feature set")
    lines += ["The figure gathers every model and feature set that was run on this scene, including the unit-norm spectra of the previous section "
              "and the follow-up experiments described further down. Empty cells were not run.", ""]
    for protocol, heading in (("random_10", f"Random pixels, 10% for training, {data['classes']['random_10']} classes"),
                              ("blocks", f"Held-out blocks, 100 training pixels per class, {data['classes']['blocks']} classes")):
        ladder = data["ladder"][protocol]
        rows = [[label] + [pm(ladder[f"{k}/{m}"]) if f"{k}/{m}" in ladder else "" for k in sets] for m, label in data["models"].items()]
        lines += [f"**{heading}.**", ""] + table(["Model"] + list(sets.values()), rows)
        levers = data["levers"][protocol]
        names = {"svm": data["models"]["svm"], "rbf_lda": data["models"]["rbf_lda"], "zz_lda": data["models"]["zz_lda"]}
        columns = [("All features", lambda m: ladder[f"morphology/{m}"]), ("+ score smoothing", lambda m: levers[f"smoothing/{m}"])]
        if protocol == "blocks":
            columns += [("+ region alignment", lambda m: levers[f"coral/{m}"]), ("+ alignment and smoothing", lambda m: levers[f"coral+smoothing/{m}"])]
        lines += table(["Model"] + [c[0] for c in columns], [[label] + [pm(c[1](m)) for c in columns] for m, label in names.items()])
    published = ", ".join(f"{k} {v}" for k, v in data["published"].items())
    lines += [f"Overall accuracy in percent, mean ± standard deviation over training draws. Published values ({data['published_source']}): {published}.", ""]
    shown = image(f"hyperspectral/{name}_random_maps.png", f"{title}: predictions and errors under the random 10% split")
    shown += image(f"hyperspectral/{name}_random_errors_overlay.jpg", f"{title}: the errors under the random 10% split on the false-colour image")
    if shown:
        lines += shown + ["Random 10% split, first draw: the training pixels, the test pixels, and what four configurations predict on the test pixels. "
                          "It is the same layout as the figure for the Indian Pines standard sets. Training and test pixels are neighbours here, "
                          "which is why the errors nearly vanish once spatial features are used.", ""]
    lines += image(f"hyperspectral/{name}_levers.png", f"{title}: what each step adds on held-out blocks")
    lines += image(f"hyperspectral/{name}_lever_errors.png", f"{title}: errors of the key configurations on held-out blocks")
    lines += image(f"hyperspectral/{name}_lever_errors_overlay.jpg", f"{title}: the same errors on the false-colour image")
    lines += ["The chart and the error maps include the follow-up experiments on this scene, which are described further down.", ""]
    return lines


def standard_split():
    data = load("hyperspectral/indian_pines_standard.json")
    if data is None:
        return []
    protocol, results = data["protocol"], data["results"]
    sets = {k: v.replace("\n", " ") for k, v in data["feature_sets"].items()}
    published = ", ".join(f"{k} {v}" for k, v in data["published"].items() if k != "source")
    lines = ["### Indian Pines on the standard training and test sets, against a published transformer", "",
             f"{protocol['training_pixels']} training and {protocol['test_pixels']:,} test pixels in {protocol['classes']} classes. {protocol['note']}", ""]
    lines += image("hyperspectral/indian_pines_standard.png", "Indian Pines, standard sets: this repository against the published table")
    cell = lambda key: (f"{results[key]['overall_accuracy']:.1f}" + (f" ({results[key]['smoothed_overall_accuracy']:.1f})" if "smoothed_overall_accuracy" in results[key] else ""))
    lines += table(["Model"] + list(sets.values()), [[label] + [cell(f"{k}/{m}") for k in sets] for m, label in data["models"].items()])
    lines += [f"Overall accuracy in percent; in brackets, with the class scores smoothed over 7 × 7 pixels. Published overall accuracies on the same sets "
              f"({data['published']['source']}): {published}. The published numbers were checked against that table in the arXiv version of the paper. "
              "The headline configurations (all engineered features, no smoothing) were fixed before looking at test accuracy.", ""]
    same = data.get("same_eight_inputs")
    if same:
        lines += ["**Classical models on exactly the eight inputs the quantum kernel receives** (all engineered features reduced by PCA):", ""]
        lines += table(("Model", "Overall accuracy (%)"), [(k, f"{v:.1f}") for k, v in sorted(same.items(), key=lambda kv: -kv[1])])
    lines += image("hyperspectral/indian_pines_standard_maps.png", "Indian Pines, standard sets: maps and errors")
    lines += image("hyperspectral/indian_pines_standard_errors_overlay.jpg", "Indian Pines, standard sets: the errors on the false-colour image")
    return lines


def best(name, title):
    data = load(f"hyperspectral/{name}_best.json")
    if data is None:
        return []
    lines = [f"### {title}", ""]
    if "accuracy" in data:
        a = data["accuracy"]
        for protocol, heading in (("random_10", f"Random pixels, 10% for training, {a['classes']['random_10']} classes (the literature's protocol)"),
                                  ("blocks", f"Held-out blocks, 100 training pixels per class, {a['classes']['blocks']} classes")):
            lines += [f"**{heading}.**", ""]
            rows = [[label] + [pm(a["overall_accuracy"][protocol][v][key]) for v in a["variants"]] for key, label in a["models"].items()]
            lines += table(["Model"] + list(a["variants"].values()), rows)
        calibration = a["svm_30_percent_random"]
        published = ", ".join(f"{k} {v}" for k, v in a["published"].items())
        lines += [f"Published overall accuracies for comparison ({a['published_source']}): {published}. "
                  f"With 30% random training pixels and raw spectra, the SVM here reaches {pm(calibration)}% against the published {calibration['published']}%. "
                  "The published networks use 25 × 25 pixel patches; the spatial-spectral features here use windows of at most 9 × 9.", ""]
        lines += ["These accuracies are the first three columns of the feature table drawn under Feature engineering below.", ""]
    if "theory" in data:
        th = data["theory"]
        lines += ["**What theory predicts.** " + "; ".join(th["papers"]) + ".", ""]
        lines += image(f"hyperspectral/{name}_theory.png", f"{title}: theory diagnostics")
        variants = {"spectral": "Spectra", "spatial": "Spatial-spectral"}
        rows = [(variants[r["variant"]], r["label"], f"{r['alignment']:.3f}",
                 f"{r['geometric_difference_vs_rbf']:.1f}" if "geometric_difference_vs_rbf" in r else "",
                 f"{r['in_region_accuracy']:.1f}", f"{r['held_out_accuracy']:.1f}") for r in th["kernels"]]
        lines += table(("Features", "Kernel", "Alignment with labels", "Geometric difference from RBF", "Training blocks, unseen pixels (%)", "Held-out blocks (%)"), rows)
        e, real = th["engineered_labels"], th["real_labels_same_600_pixels"]
        acc = lambda d, k: f"{d[k]['mean']:.0f}%"
        lines += [f"In the test of Huang et al., a geometric difference far below √N (here {th.get('sqrt_training_size', 30):.0f}) means a classical kernel is guaranteed to predict about as well as the quantum one; a value near √N leaves room for the two to differ. "
                  f"Rank correlation between alignment and accuracy on unseen pixels: {th['alignment_accuracy_rank_correlation']:.2f}.", "",
                  f"Same 600 pixels, three labellings (ZZ quantum kernel against RBF kernel, test accuracy): real labels {acc(real, 'quantum_kernel_accuracy')} against {acc(real, 'classical_kernel_accuracy')}; "
                  f"labels engineered for the quantum kernel {acc(e['quantum'], 'quantum_kernel_accuracy')} against {acc(e['quantum'], 'classical_kernel_accuracy')}; "
                  f"labels engineered for the classical kernel {acc(e['classical'], 'quantum_kernel_accuracy')} against {acc(e['classical'], 'classical_kernel_accuracy')}.", ""]
    if "low_data" in data:
        d = data["low_data"]
        lines += ["**Few labels.** " + "; ".join(d["papers"]) + ".", ""]
        lines += image(f"hyperspectral/{name}_low_data.png", f"{title}: learning curves")
        cell = lambda v: "" if v is None else f"{v:.1f}"
        lines += table(["Training pixels per class"] + d["pixels_per_class"], [[m] + [cell(v) for v in values] for m, values in d["held_out_accuracy"].items()])
        lines += ["Held-out overall accuracy (%).", ""]
    return lines


def boosting(name):
    data, base = load(f"hyperspectral/{name}_boosting.json"), load(f"hyperspectral/{name}.json")
    if data is None:
        return []
    p, records = data["protocol"], data["methods"]
    lines = [f"### {data['scene']}", ""]
    lines += image(f"hyperspectral/{name}_boosting.png", f"{data['scene']}: boosting on held-out blocks")
    held = lambda r: r["held_out"]["overall_accuracy"]
    rate = lambda r: ", ".join(str(d["learning_rate"]) for d in r["details_per_draw"]) if "learning_rate" in r["details_per_draw"][0] else ""
    rows = [(r["label"], FAMILY[r["family"]], pm(held(r)), pm(r["in_region"]["overall_accuracy"]), r["rounds"][-1], rate(r)) for r in records.values()]
    if base:
        for key, label in (("qboost", "QBoost: stumps chosen by a QUBO, 12 selected bands"), ("circuit_classifier", "One larger circuit (8 qubits, 3 layers), no ensemble"),
                           ("svm_reduced", "Reference: SVM (RBF), 8 PCA features"), ("svm_all_bands", "Reference: SVM (RBF), all bands")):
            if key in base["methods"]:
                r = base["methods"][key]
                rows.append((label, FAMILY[r["family"]], pm(held(r)), pm(r["in_region"]["overall_accuracy"]), "", ""))
    rows.sort(key=lambda r: -float(r[2].split(" ")[0]))
    lines += table(("Model", "Family", "Held-out blocks", "Training blocks, unseen pixels", "Rounds", "Learning rate chosen in each draw"), rows)
    by_round = lambda key: " → ".join(f"{v:.1f}" for v in records[key]["held_out_by_round"]["mean"])
    lines += [f"Overall accuracy in percent, mean ± standard deviation over {p['training_draws']} training draws; the last four rows come from the main run above. "
              f"Fixed in advance: {p['fixed_in_advance']}. Chosen on training data: {p['chosen_on_training_data']}.", ""]
    if "adaboost_circuit_angles" in records:
        rounds = ", ".join(str(r) for r in records["adaboost_circuit_angles"]["rounds"])
        lines += [f"Held-out accuracy after {rounds} weak learners: boosted circuits {by_round('adaboost_circuit_angles')}; "
                  f"bagged circuits {by_round('bagged_circuit_angles')}; boosted MLPs of equal read-out width {by_round('adaboost_mlp4_angles')}; "
                  f"bagged MLPs of equal read-out width {by_round('bagged_mlp4_angles')}.", ""]
    lines += image(f"hyperspectral/{name}_boosting_maps.png", f"{data['scene']}: maps and errors of the boosting ensembles")
    lines += image(f"hyperspectral/{name}_boosting_errors_overlay.jpg", f"{data['scene']}: the errors of the boosting ensembles on the false-colour image")
    return lines


def boosting_section():
    blocks = boosting("pavia_u") + boosting("indian_pines")
    if not blocks:
        return []
    note = load("hyperspectral/pavia_u_boosting.json") or load("hyperspectral/indian_pines_boosting.json")
    return ["## Boosting: conventional algorithms, QBoost, and ensembles of small circuits", "",
            "QBoost lets a QUBO choose which decision stumps vote. This section puts it beside the algorithms it descends from, and beside a second "
            "way of bringing a quantum model into boosting: AdaBoost whose weak learners are four-qubit circuits (Schuld & Petruccione 2018; "
            "Wang et al. 2024). The circuit ensemble has classical controls on the same eight inputs: the same boosting over MLPs with the same "
            "number of parameters as the circuit (three hidden units) and over MLPs with the same read-out width (four hidden units, more "
            "parameters). Each kind of learner is also bagged with equal votes, which isolates what the reweighting of AdaBoost adds. "
            "The protocol is the one of the main run: held-out blocks, 100 training pixels per class, three draws. "
            + note["protocol"]["not_implemented"], ""] + blocks


def unmixing():
    data = load("hyperspectral/unmixing.json")
    if data is None:
        return []
    m, s = data["metrics"], data["setup"]
    lines = ["### Spectral unmixing as a QUBO", "", "Follows: " + "; ".join(data["paper"]) + ".", "", data["what_is_simulated"], ""]
    lines += image("hyperspectral/unmixing.png", "Spectral unmixing")
    lines += table(("Solver", "Abundance RMSE"), [
        ("QUBO, simulated annealing", f"{m['abundance_rmse_simulated_annealing']:.3f}"),
        ("QUBO, exact optimum (exhaustive search)", f"{m['abundance_rmse_exact_qubo_optimum']:.3f}"),
        ("Fully constrained least squares (classical)", f"{m['abundance_rmse_fully_constrained_least_squares']:.3f}"),
    ])
    floor = m["exact_optimum_rmse_by_bits"]
    lines += [f"{s['pixels']:,} pixels, {len(s['endmembers'])} endmembers, {s['bits_per_abundance']} bits per abundance "
              f"({s['qubo_variables']} QUBO variables per pixel). Simulated annealing reached the exact optimum for "
              f"{100 * m['pixels_where_annealing_reached_the_optimum']:.0f}% of pixels. RMSE of the exact QUBO optimum by bit depth: "
              + ", ".join(f"{b} bits {v:.3f}" for b, v in floor.items()) + ".", ""]
    return lines


# ----------------------------------------------------------------------------
# Climate
# ----------------------------------------------------------------------------
def climate_block(name, heading, body):
    data = load(f"climate/{name}.json")
    if data is None:
        return []
    lines = [f"### {heading}", "", "Follows: " + " ".join(data["paper"]), "", data["what_is_simulated"], ""]
    for figure in sorted((RESULTS / "climate").glob(name + "*.png"), key=lambda path: path.name):
        lines += image(f"climate/{figure.name}", heading)
    return lines + body(data["metrics"])


def hhl(m):
    cells = lambda f: [f(m["n8"]), f(m["n16"])]
    return table(("", "8 unknowns", "16 unknowns"), [
        ["Condition number"] + cells(lambda d: f"{d['condition_number']:.0f}"),
        ["Clock qubits needed for 1 − fidelity below 0.001"] + cells(lambda d: d["clock_qubits_for_infidelity_below_1e-3"]),
        ["1 − fidelity with 12 clock qubits"] + cells(lambda d: f"{d['infidelity_sine_clock'][-1]:.1e}"),
        ["Probability that post-selection succeeds"] + cells(lambda d: f"{100 * d['success_probability_at_max_clock']:.1f}%"),
        ["Qubits in total with 12 clock qubits"] + cells(lambda d: d["total_qubits_at_max_clock"]),
    ])


def carleman(m):
    names = {"weak": "Amplitude scaled down 200×", "paper": "Parameters of the paper's example", "low_viscosity": "Viscosity five times lower"}
    rows = [[label, f"{m[key]['R']:.2f}"] + [f"{e:.1e}" for e in m[key]["max_relative_error_by_order"]] for key, label in names.items()]
    return table(["Case", "R"] + [f"Order {n}" for n in m["orders"]], rows) + [
        "Largest relative error over the integration time, by Carleman truncation order. " + m["definition_of_R"], ""]


def reservoir(m):
    valid, step = m["test_valid_time_lyapunov_times"], m["test_one_step_rmse_standardized"]
    span = lambda d: f"{d['median']:.1f} ({d['min']:.1f} to {d['max']:.1f})"
    rows = [
        ("Quantum reservoir, exact expectation values", span(valid["quantum_reservoir"]), f"{step['quantum_reservoir']['median']:.1e}"),
        ("Echo state network, same number of read-out features", span(valid["echo_state_network"]), f"{step['echo_state_network']['median']:.1e}"),
        ("Persistence", f"{valid['persistence']:.2f}", f"{step['persistence']:.2f}"),
    ]
    for r in m["quantum_reservoir_finite_shots_seed0"]["results"]:
        rows.append((f"Quantum reservoir, {r['shots_per_measurement_setting']:,} shots per measurement setting (one seed)",
                     f"{r['valid_time_mean']:.1f}", f"{r['one_step_rmse']:.1e}"))
    return table(("Model", "Valid prediction time, Lyapunov times: median (range) over 5 seeds", "One-step RMSE"), rows)


def assimilation(m):
    return table(("Method", "Binary variables", "Analysis RMSE", "Cost left above the exact minimum"), [
        ("No assimilation", "", f"{m['no_assimilation']['rmse_mean']:.2f}", ""),
        ("4D-Var, L-BFGS (classical)", "", f"{m['lbfgs']['analysis_rmse_mean']:.3f}", f"{m['lbfgs']['cost_above_minimum_mean']:.0e}"),
        ("4D-Var as a QUBO, signed encoding", m["qubo_signed"]["total_bits"], f"{m['qubo_signed']['analysis_rmse_mean']:.3f}", f"{m['qubo_signed']['cost_above_minimum_mean']:.3f}"),
        ("4D-Var as a QUBO, offset binary", m["qubo_offset_binary"]["total_bits"], f"{m['qubo_offset_binary']['analysis_rmse_mean']:.3f}", f"{m['qubo_offset_binary']['cost_above_minimum_mean']:.3f}"),
    ]) + [f"Mean over {m['setup']['cycles'] - m['setup']['spinup_cycles_excluded_from_means']} daily cycles after spin-up. "
          f"Increments are quantized in steps of {m['quantization']['increment_step']}.", ""]


def flow(m):
    bonds = m["bond_dimensions"]
    rows = []
    for chi in (8, 16, 32, 64):
        i = bonds.index(chi)
        pct = lambda key, field="relative_error_by_bond_dimension": f"{100 * m[key][field][i]:.2g}%"
        rows.append((chi, f"{m['turbulence']['compression_ratio_by_bond_dimension'][i]:.1f}×", pct("turbulence"),
                     pct("turbulence", "coarser_grid_error_at_same_parameter_count"), pct("smooth"), pct("white_noise")))
    return table(("Bond dimension", "Compression", "Turbulence", "Coarser grid, same storage", "Smooth field", "White noise"), rows) + [
        "Relative error of the reconstruction.", ""]


# ----------------------------------------------------------------------------
# Summary sentences, computed from the results
# ----------------------------------------------------------------------------
def signed(difference):
    return f"{abs(difference):.1f} points {'above' if difference >= 0 else 'below'}"


def boosting_findings():
    """Summary sentences for the boosting study, the tree-cover ensembles, and the three-class task."""
    out = []
    scenes = ("pavia_u", "indian_pines")
    boosts, bases = [load(f"hyperspectral/{s}_boosting.json") for s in scenes], [load(f"hyperspectral/{s}.json") for s in scenes]
    if all(boosts) and all(bases):
        held = lambda record: record["held_out"]["overall_accuracy"]
        mean = lambda b, key: held(b["methods"][key])["mean"]
        both = lambda key: " / ".join(f"{pm(held(b['methods'][key]))}%" for b in boosts)
        base = lambda key: " / ".join(f"{mean(b, key):.1f}%" for b in bases)
        pair = lambda values: " / ".join(signed(v) for v in values)
        booster = {"adaboost_stump_all": "AdaBoost with decision stumps", "adaboost_tree_all": "AdaBoost with depth-3 trees",
                   "gradient_boosting_all": "gradient boosting", "hist_gradient_boosting_all": "histogram gradient boosting"}
        trees = [k for k, r in boosts[0]["methods"].items() if r["weak_learner"] in ("stump", "tree", "regression trees") and r["inputs"] == "all"]
        best = [max(trees, key=lambda k: mean(b, k)) for b in boosts]
        lead = " and ".join(f"{booster[k]} ({pm(held(b['methods'][k]))}%) on {b['scene']}" for b, k in zip(boosts, best))
        learners = ("circuit", "mlp", "mlp4")
        bagging_ahead = sum(mean(b, f"bagged_{l}_angles") > mean(b, f"adaboost_{l}_angles") for b in boosts for l in learners)
        best_circuit = [max(mean(b, f"{e}_circuit_angles") for e in ("adaboost", "bagged")) for b in boosts]
        best_mlp = [max(mean(b, f"{e}_{l}_angles") for e in ("adaboost", "bagged") for l in ("mlp", "mlp4")) for b in boosts]
        to_mlp = [c - m for c, m in zip(best_circuit, best_mlp)]
        to_svm = [c - mean(a, "svm_reduced") for c, a in zip(best_circuit, bases)]
        spreads = [held(b["methods"][f"{e}_{l}_angles"])["std"] for b in boosts for e in ("adaboost", "bagged") for l in learners]
        heading = ("**Boosting small circuits adds nothing that bagging them does not, and neither passes the classical models on the same inputs.**"
                   if bagging_ahead == 2 * len(learners) and max(to_svm) < 0 else "**Boosting, from decision trees to four-qubit circuits.**")
        out.append(
            f"{heading} On held-out blocks, with Pavia University before the slash and Indian Pines after it: AdaBoost over four-qubit circuits reaches "
            f"{both('adaboost_circuit_angles')}. Its classical controls, the same boosting over MLPs, reach {both('adaboost_mlp_angles')} with equal parameter "
            f"count and {both('adaboost_mlp4_angles')} with equal read-out width. Bagging the same learners with equal votes is ahead of boosting them in "
            f"{bagging_ahead} of {2 * len(learners)} cases: {both('bagged_circuit_angles')} for the circuits, and {both('bagged_mlp_angles')} and "
            f"{both('bagged_mlp4_angles')} for the two kinds of MLP. The best circuit ensemble is {pair(to_mlp)} the best MLP ensemble, with a spread over "
            f"draws of {min(spreads):.1f} to {max(spreads):.1f} points, and {pair(to_svm)} an SVM on the same eight inputs ({base('svm_reduced')}). "
            f"A single eight-qubit, three-layer circuit reaches {base('circuit_classifier')}. Among the tree-based boosters on all bands the best is {lead}; "
            f"QBoost, where a QUBO picks the stumps, reaches {base('qboost')}.")
    tree = load("eo/tree_cover_boosting.json")
    if tree:
        m = tree["models"]
        cell = lambda key: f"{pm(m[key]['eurosat_accuracy'])}% and {pm(m[key]['berlin_agreement'])}%"
        names = (("gradient_boosting_all", "gradient boosting on all 512 features"), ("adaboost_stump_all", "AdaBoost with stumps on all 512 features"),
                 ("qboost", "QBoost"), ("adaboost_circuit_angles", "boosted four-qubit circuits"), ("bagged_circuit_angles", "bagged circuits"),
                 ("adaboost_mlp4_angles", "boosted MLPs of equal read-out width"), ("bagged_mlp4_angles", "bagged MLPs of equal read-out width"),
                 ("gradient_boosting_angles", "gradient boosting on the circuits' eight inputs"), ("svm_reduced", "an SVM on the same eight inputs"))
        euro = [v["eurosat_accuracy"]["mean"] for v in m.values()]
        berlin = [v["berlin_agreement"]["mean"] for v in m.values()]
        out.append(
            f"**Tree cover with the whole boosting family.** Trained on the same {tree['protocol']['training_patches']:,} patches, the ensembles score "
            f"{min(euro):.1f}% to {max(euro):.1f}% on EuroSAT forest-against-rest and agree with WorldCover on {min(berlin):.0f}% to {max(berlin):.0f}% of the "
            "Berlin patches that are almost all or almost no tree cover. EuroSAT accuracy and Berlin agreement: "
            + "; ".join(f"{label} {cell(key)}" for key, label in names if key in m) + ".")
    three, osm = load("eo/eurosat_three.json"), load("eo/eurosat_three_osm.json")
    if three:
        m = three["methods"]
        scene = (lambda key: osm["methods"][key]["balanced_agreement"]) if osm else (lambda key: m[key]["berlin"]["balanced_agreement"])
        top = max(m, key=lambda k: m[k]["eurosat_balanced_accuracy"])
        carried = max(m, key=scene)
        cell = lambda key: f"{m[key]['eurosat_balanced_accuracy']:.1f}% and {scene(key):.0f}%"
        lower = lambda key: m[key]["label"] if m[key]["label"][:2].isupper() else m[key]["label"][0].lower() + m[key]["label"][1:]
        high = sum(r["eurosat_balanced_accuracy"] >= 95 for r in m.values())
        agreement = [scene(key) for key in m]
        named = (("quantum_transfer", "quantum transfer learning"), ("transfer_control", "its classical bottleneck"),
                 ("adaboost_circuit_angles", "boosted four-qubit circuits"), ("bagged_circuit_angles", "bagged circuits"),
                 ("bagged_mlp4_angles", "bagged MLPs of equal read-out width"))
        if osm:
            scores = osm["methods"].values()
            industrial, residential = [s["recall"][0] for s in scores], [s["recall"][1] for s in scores]
            berlin = ("the mean recall of the three classes on the Berlin scene, against OpenStreetMap land use for industrial and residential and WorldCover "
                      f"for rest, runs from {min(agreement):.0f}% to {max(agreement):.0f}%")
            closing = (f" On the Berlin scene the industrial patches are found by most models ({min(industrial):.0f}% to {max(industrial):.0f}% recall, "
                       f"median {sorted(industrial)[len(industrial) // 2]:.0f}%); the models differ on residential ground ({min(residential):.0f}% to "
                       f"{max(residential):.0f}%), part of which they call industrial. The reference is a volunteer map, so these are agreements, not accuracies.")
        else:
            share = [r["berlin"]["industrial_share_of_built_up"] for r in m.values()]
            berlin = f"agreement with WorldCover on built-up against other land cover in Berlin runs from {min(agreement):.0f}% to {max(agreement):.0f}%"
            closing = (" WorldCover has no industrial class, so the split of the built-up area cannot be scored: the share of built-up patches a model calls "
                       f"industrial runs from {min(share):.0f}% to {max(share):.0f}%.")
        out.append(
            f"**Industrial, residential, or rest.** With every model trained on a class-balanced draw, {high} of {len(m)} models reach a mean class recall of 95% "
            f"or more on the EuroSAT test split, and {berlin}. EuroSAT and Berlin: {lower(top)} {cell(top)} (the highest on EuroSAT), "
            + (f"{lower(carried)} {cell(carried)} (the highest on Berlin), " if carried != top else "")
            + ", ".join(f"{label} {cell(key)}" for key, label in named if key in m and key not in (top, carried)) + "." + closing)
    return out


def projected_check():
    """Why the projected kernel scores like an RBF kernel, and why it is sensitive to shots."""
    data, study, shot = load("hyperspectral/indian_pines_projected_check.json"), load("hyperspectral/indian_pines_projected.json"), load("hyperspectral/indian_pines_shot_aware.json")
    if not data:
        return []
    names = {"chosen_without_shot_noise": "Without shot noise", "chosen_under_shot_noise": f"Under {data['shots']:,} shots"}
    share = lambda r: 100.0 * r["mean_gap_to_nearest_rbf_kernel"] / r["kernel_value_spread"]
    rows = [(("Held-out blocks" if protocol == "blocks" else "Standard sets"), run["seed"], names[name], run[name]["encoding_scale"],
             f"{run[name]['mean_gap_to_nearest_rbf_kernel']:.4f}", f"{share(run[name]):.0f}", f"{run[name]['typical_size_of_y_expectation']:.3f}",
             f"{run[name]['signal_to_shot_noise']:.0f}") for protocol, d in data["protocols"].items() for run in d["runs"] for name in names]
    lines = ["### What the projected kernel is at the chosen settings", "",
             "A quantum-form kernel that scores like an RBF kernel can simply be one. This check uses the training pixels only. For the entangling chain, "
             "at the settings chosen on training folds, it measures how far the kernel matrix is from the nearest RBF kernel on the same inputs (the "
             "nearest over the RBF bandwidth; kernel values lie between 0 and 1), and how large a measured expectation value is. The circuit's features "
             "are ⟨X⟩ and ⟨Y⟩ of each qubit; at small encoding angles ⟨X⟩ is close to 1 for every pixel and the information sits in ⟨Y⟩.", ""]
    lines += table(("Protocol", "Training draw", "Setting chosen", "Encoding scale", "Mean gap to the nearest RBF kernel", "Gap as % of the kernel's own spread",
                    "Typical size of ⟨Y⟩", f"⟨Y⟩ in units of the shot noise at {data['shots']:,} shots"), rows)
    blocks = data["protocols"]["blocks"]["runs"]
    ideal, aware = [r["chosen_without_shot_noise"] for r in blocks], [r["chosen_under_shot_noise"] for r in blocks]
    span = lambda values, fmt="{:.0f}": (fmt.format(min(values)) if fmt.format(min(values)) == fmt.format(max(values))
                                         else f"{fmt.format(min(values))} to {fmt.format(max(values))}")
    text = (f"On the held-out blocks, the settings chosen without shot noise give a kernel that is {span([share(r) for r in ideal], '{:.1f}')}% of its own spread away "
            f"from an RBF kernel: it is an RBF kernel in another notation, which is why the two score alike. In that regime a typical ⟨Y⟩ is only "
            f"{span([r['signal_to_shot_noise'] for r in ideal])} times the shot noise of one estimate")
    if study and shot:
        noiseless = study["protocols"]["blocks"]["summary"]["chain_projection"]["mean"]
        s = shot["protocols"]["blocks"]["summary"]
        text += (f", and the accuracy falls from {noiseless:.1f}% to {s['ideal_selection']['overall_accuracy_mean']:.1f}% when the expectations are sampled. "
                 f"Chosen under shot noise, the encoding is larger: ⟨Y⟩ is {span([r['signal_to_shot_noise'] for r in aware])} times the shot noise, the kernel is "
                 f"{span([share(r) for r in aware])}% of its spread away from an RBF kernel, and the accuracy is {s['shot_aware']['overall_accuracy_mean']:.1f}%. "
                 f"The RBF kernel on the same inputs reaches {s['raw_rbf']['overall_accuracy_mean']:.1f}% and needs no measurements.")
    else:
        text += "."
    lines += [text + " The circuit has one qubit per input (197 or 200), one layer, and a closed form, so none of this is a statement about hardware.", ""]
    return lines


def deep_depths(data):
    return [(d, f"depth_{d}") for d in data["depths"]]


def deep_departure(data, threshold=10.0):
    """For every depth, the smallest encoding scale at which the kernel is more than ``threshold`` % of its spread from an RBF kernel."""
    out = {}
    for depth, key in deep_depths(data):
        cells = data["sweep"][key]
        away = [float(s) for s in data["grid"]["encoding_scales"] if cells[str(s)]["gap_percent_of_spread"]
                and cells[str(s)]["gap_percent_of_spread"]["mean"] > threshold]
        out[depth] = min(away) if away else None
    return out


def deep_projected():
    """A layered version of the projected kernel's circuit, with no closed form from the second layer on."""
    blocks, standard = load("hyperspectral/indian_pines_deep_projected_blocks.json"), load("hyperspectral/indian_pines_deep_projected_standard.json")
    if not blocks:
        return []
    shots = blocks["shots"]
    scales = [str(s) for s in blocks["grid"]["encoding_scales"]]
    listed = lambda values: ", ".join(f"{v:g}" for v in values)
    lines = ["### A deeper circuit, without a closed form", "",
             "The projected kernel above has one layer, a closed form, and is an RBF kernel at the settings validation chooses. This experiment repeats "
             "the layer: each layer is a Hadamard on every qubit followed by the same nearest-neighbour phase unitary, on one qubit per input "
             f"({blocks['runs'][0]['inputs']} on the held-out blocks" + (f", {standard['runs'][0]['inputs']} on the standard sets" if standard else "") + "). "
             "From the second layer on no closed form is known. The one-qubit expectation values ⟨X⟩, ⟨Y⟩, ⟨Z⟩ are computed with an exact matrix "
             "product state, whose bond dimension is 2 to the power of the depth, so nothing is truncated. Inputs, training draws, folds, the grids of "
             "kernel width and C, and the two classical controls are those of the projected-kernel study. The grid of encoding scales is that study's "
             f"({listed(blocks['grid']['encoding_scales_of_the_earlier_study'])}) with "
             f"{' and '.join(f'{v:g}' for v in blocks['grid']['encoding_scales'] if v not in blocks['grid']['encoding_scales_of_the_earlier_study'])} "
             "added between its steps, where the validation accuracy of the deeper circuits peaks. For every depth the setting is "
             "chosen by cross-validation on the training pixels and saved before a test pixel is scored. "
             f"With shots, every expectation value is an independent binomial estimate from {shots:,} shots, without device noise.", ""]
    lines += image("hyperspectral/indian_pines_deep_projected.png", "Layered projected kernel on Indian Pines")
    labels = {"raw_rbf": "RBF kernel on the same inputs (control)", "polynomial_rbf": "RBF kernel with products of adjacent inputs (control)"}
    labels.update({key: ("Projected kernel, 1 layer (closed form)" if depth == 1 else f"Projected kernel, {depth} layers (bond dimension {2 ** depth})")
                   for depth, key in deep_depths(blocks)})
    rows = []
    for key, label in labels.items():
        b = blocks["summary"][key]
        s = standard["summary"].get(key) if standard else None
        rows.append((label, listed(b["chosen_scales"]) if "with_shots" in b else "–", pm(b), pm(b["with_shots"]) if "with_shots" in b else "–",
                     (listed(s["chosen_scales"]) if "with_shots" in s else "–") if s else "not run", f"{s['mean']:.1f}" if s else "not run",
                     (f"{s['with_shots']['mean']:.1f}" if "with_shots" in s else "–") if s else "not run"))
    lines += table(("Model", "Held-out blocks: encoding scale chosen in each draw", "Held-out blocks, overall accuracy (%), 3 draws",
                    f"The same with {shots:,} shots", "Standard sets: encoding scale chosen", "Standard sets, overall accuracy (%)",
                    f"The same with {shots:,} shots"), rows)
    lines += ["Every encoding scale on the held-out blocks, each with the kernel width and C that cross-validation chose for it (mean of 3 draws). "
              "The distance from an RBF kernel and the difference between pixels are measured on the training pixels. A difference between pixels of 1 "
              "means that the expectation values of two pixels differ by about as much as the shot noise of one estimate.", ""]
    rows = []
    for depth, key in deep_depths(blocks):
        for s in scales:
            c = blocks["sweep"][key][s]
            gap = c["gap_percent_of_spread"]
            rows.append((depth if s == scales[0] else "", f"{float(s):g}", pm(c["accuracy"]), pm(c["accuracy_with_shots"]),
                         f"{gap['mean']:.0f}" if gap else "kernel is constant", f"{c['variation_in_units_of_shot_noise']['mean']:.1f}"))
    lines += table(("Layers", "Encoding scale", "Overall accuracy (%)", f"With {shots:,} shots (%)", "Gap to the nearest RBF kernel (% of the kernel's spread)",
                    f"Difference between pixels (shot noise at {shots:,} shots = 1)"), rows)
    control = blocks["summary"]["raw_rbf"]
    deeper = [(depth, key) for depth, key in deep_depths(blocks) if depth > 1]
    if deeper:
        chosen = ", ".join(f"{pm(blocks['summary'][key])}% ({depth} layers)" for depth, key in deeper)
        best = max(deeper, key=lambda item: blocks["summary"][item[1]]["mean"])
        margin = blocks["summary"][best[1]]["mean"] - control["mean"]
        text = (f"At the settings validation chose, the deeper circuits score {chosen} on the held-out blocks, against {pm(control)}% for the RBF kernel on "
                f"the same inputs and {pm(blocks['summary']['depth_1'])}% for one layer. The best of them is {abs(margin):.1f} points "
                f"{'above' if margin > 0 else 'below'} the control, and the spread over training draws is "
                f"{min(control['std'], blocks['summary'][best[1]]['std']):.1f} to {max(control['std'], blocks['summary'][best[1]]['std']):.1f} points")
        text += ", so this is a tie. " if abs(margin) <= max(control["std"], blocks["summary"][best[1]]["std"]) else ". "
        departure = deep_departure(blocks)
        text += ("The kernel leaves the neighbourhood of an RBF kernel (more than 10% of its own spread away) from encoding scale "
                 + ", ".join(f"{departure[depth]:g} at {depth} layer{'s' if depth > 1 else ''}" if departure[depth] is not None
                             else f"never at {depth} layer{'s' if depth > 1 else ''}" for depth, _ in deep_depths(blocks)) + ". ")
        # The best any scale reaches where the kernel is no longer an RBF kernel, for the deeper circuits; chosen after the fact, so an upper bound.
        away = [(blocks["sweep"][key][s]["accuracy"]["mean"], depth, float(s)) for depth, key in deeper for s in scales
                if departure[depth] is not None and float(s) >= departure[depth]]
        if away:
            top = max(away)
            text += (f"Among those settings of the deeper circuits, the best held-out accuracy is {top[0]:.1f}% ({top[1]} layers, scale {top[2]:g}), "
                     f"{abs(top[0] - control['mean']):.1f} points {'above' if top[0] > control['mean'] else 'below'} the control. That figure is picked "
                     "after the test pixels were scored and is an upper bound on what the regime away from the RBF kernel gives here. ")
        largest = max(float(s) for s in scales)
        tail = ", ".join(f"{blocks['sweep'][key][str(largest) if str(largest) in blocks['sweep'][key] else scales[-1]]['accuracy']['mean']:.1f}% at {depth}"
                         for depth, key in deep_depths(blocks))
        text += f"At the largest scale ({largest:g}) the accuracy is {tail} layers."
        lines += [text, ""]
        # Shots: what sampling costs at the validated settings, and whether the expectation values concentrate.
        layer = lambda depth: f"{depth} layer{'s' if depth > 1 else ''}"
        at_choice = {depth: [r["sweep"][key][str(r["parameters"][key]["encoding_scale"])]["variation_in_units_of_shot_noise"] for r in blocks["runs"]]
                     for depth, key in deep_depths(blocks)}
        span = lambda values: f"{min(values):.0f}" if round(min(values)) == round(max(values)) else f"{min(values):.0f} to {max(values):.0f}"
        sampled = ", ".join(f"{pm(blocks['summary'][key]['with_shots'])}% at {layer(depth)}" for depth, key in deep_depths(blocks))
        most = max(deeper, key=lambda item: blocks["summary"][item[1]]["with_shots"]["mean"])
        gap = blocks["summary"][most[1]]["with_shots"]["mean"] - control["mean"]
        text = (f"With {shots:,} shots per expectation value the validated settings give {sampled}. Validation puts the deeper circuits at larger angles: "
                "at their chosen settings the expectation values of two pixels differ by "
                + ", ".join(f"{span(at_choice[depth])} ({layer(depth)})" for depth, _ in deep_depths(blocks))
                + f" times the shot noise. The best sampled result of the deeper circuits is {abs(gap):.1f} points {'above' if gap > 0 else 'below'} the RBF control, which needs no "
                "measurements. ")
        plateau = [blocks["sweep"][key][scales[-1]]["variation_in_units_of_shot_noise"]["mean"] for _, key in deep_depths(blocks)]
        text += (f"The one-qubit expectation values do not concentrate at these depths: at the largest encoding scale they still differ between pixels by "
                 f"{span(plateau)} times the shot noise. The loss of accuracy at large scales is therefore not a measurement problem; it is the same with "
                 "exact expectation values. ")
        cells = [blocks["sweep"][key][s] for _, key in deep_depths(blocks) for s in scales if blocks["sweep"][key][s]["gap_percent_of_spread"]]
        near = [c["accuracy"]["mean"] for c in cells if c["gap_percent_of_spread"]["mean"] <= 10.0]
        far = [c["accuracy"]["mean"] for c in cells if c["gap_percent_of_spread"]["mean"] > 100.0]
        if near and far:
            text += (f"It follows the distance from the RBF kernel: over all depths and scales, the settings within 10% of the kernel's spread score "
                     f"{min(near):.1f} to {max(near):.1f}%, and those more than 100% away {min(far):.1f} to {max(far):.1f}%.")
        lines += [text, ""]
    if standard:
        s = standard["summary"]
        lines += [f"On the standard sets (one training set) the validated settings give " + ", ".join(
                  f"{s[key]['mean']:.1f}% at {depth} layer{'s' if depth > 1 else ''}" for depth, key in deep_depths(standard))
                  + f", against {s['raw_rbf']['mean']:.1f}% for the RBF kernel on the same inputs.", ""]
    same = blocks["reproduces_projected_study"]
    lines += [("As a check, restricted to the encoding scales of the projected-kernel study, one layer and the two controls reproduce its numbers on the "
               "same draws and folds" + (" exactly. " if all(same.values()) else f" for {sum(same.values())} of {len(same)} models. ")) +
              "The simulation is exact and classical: a circuit of fixed depth on a chain costs a factor of 8 per layer and per qubit, with or without "
              "a closed form. The experiment asks whether leaving the closed-form, RBF-like regime helps the classifier; it says nothing about hardware "
              f"or quantum advantage. The projected kernels search {len(scales)} encoding scales that the RBF controls do not have.", ""]
    return lines


PHYSICS_SCENES = ("indian_pines", "pavia_u", "salinas")
PHYSICS_ROWS = ("spectra", "pca", "free", "mixture", "rebuilt", "class_mixture", "spectra_mixture", "shape", "shape_brightness", "chosen")


def physics_paired_sentence():
    """The cost of the two constraints with the components held fixed, for the summary at the top."""
    found = [load(f"hyperspectral/{name}_physics_constraints.json") for name in PHYSICS_SCENES]
    found = [d for d in found if d]
    if not found:
        return ""
    parts = []
    for d in found:
        costs = [d["summary"]["mixture"][str(p)]["gain_over_no_constraint_same_components"]["mean"] for p in d["components"]]
        parts.append(f"{min(costs):+.1f} to {max(costs):+.1f} on {d['scene']}")
    chosen = [(d["scene"], d["summary"]["mixture_residual"]["chosen_by_validation"]["gain_over_spectra"]) for d in found]
    return ("With the same components fitted with and without the two constraints, the constraints change the SVM, in points, by "
            + ", ".join(parts) + ", depending on the number of components. Keeping the residual beside the constrained coefficients, with "
            "the size chosen on the training folds, changes the SVM by " + ", ".join(f"{g['mean']:+.1f} ± {g['std']:.1f} on {scene}" for scene, g in chosen)
            + "; the same construction without the constraints gives "
            + ", ".join(f"{d['summary']['free_both']['chosen_by_validation']['gain_over_spectra']['mean']:+.1f}" for d in found) + ". ")


def physics_results():
    found = {name: load(f"hyperspectral/{name}_physics.json") for name in PHYSICS_SCENES}
    return {name: data for name, data in found.items() if data}


def physics_variant(data, key):
    """The variant validation chose for one representation in each training draw, as text."""
    if key == "chosen":
        return "; ".join(data["families"][r["chosen_family"]].split(" (")[0].lower() for r in data["runs"])
    variants = [r["choices"][key]["variant"] for r in data["runs"]]
    if "components" in variants[0]:
        return ", ".join(str(v["components"]) for v in variants) + " components"
    if "brightness" in variants[0]:
        return "brightness weight " + ", ".join(f"{v['brightness']:g}" for v in variants)
    return "–"


def physics_best(data, model="svm", exclude=("spectra", "chosen", "rebuilt")):
    """The fixed representation with the largest mean gain over the spectra for one model."""
    key = max((k for k in data["summary"] if k not in exclude), key=lambda k: data["summary"][k][model]["gain_over_spectra"]["mean"])
    return key, data["summary"][key][model]["gain_over_spectra"]


def physics_features():
    """Mixture coefficients, and spectral shape apart from brightness, as inputs on held-out blocks."""
    results = physics_results()
    if not results:
        return []
    first = next(iter(results.values()))
    label = lambda data, key: "Chosen by validation" if key == "chosen" else data["families"][key]
    gain = lambda g: f"{g['mean']:+.1f} ± {g['std']:.1f}"
    lines = ["### Physics-guided inputs: mixtures, and spectral shape apart from brightness", "",
             "Does an input that follows how a spectrum is formed carry over to unseen ground better than the spectrum itself, and does it help a quantum "
             "kernel more than a classical one? Two descriptions are tested. In the linear mixing model a spectrum is a mixture x = M a of component "
             "spectra with a ≥ 0 and Σa = 1, and the classifier is given the mixture coefficients a; the components are extreme pixels of the training "
             "sample or the mean spectra of the training classes. In the second, a spectrum is split into its shape (unit length) and its brightness "
             "(log length), because illumination scales a spectrum; brightness is offered at a weight chosen by validation, since it can also be "
             "information. Controls: principal components of the same size (compression without physical meaning), and the least-squares coefficients on "
             "the same components without the two constraints, which are a linear map of the spectrum.", "",
             "Every representation is computed from 3 × 3 means that do not cross block borders, and every fitted step is refitted on the training "
             "pixels of each fold. Three models run on each: an SVM, the same SVM followed by edge-aware voting (guide taken from the spectra in every "
             "row), and the projected quantum kernel (one-layer chain, one qubit per input, exact closed form), whose control is the SVM in the same "
             "row. Folds are grouped by block; all choices are saved before a test pixel is scored. The components are spectra of pixels, not of "
             "laboratory materials, so the coefficients are called mixture coefficients and not abundances.", ""]
    lines += image("hyperspectral/physics_features.png", "Physics-guided inputs on held-out blocks")
    for name, data in results.items():
        summary = data["summary"]
        rows = [(label(data, key), physics_variant(data, key), pm(summary[key]["svm"]),
                 "–" if key == "spectra" else gain(summary[key]["svm"]["gain_over_spectra"]),
                 pm(summary[key]["voting"]), "–" if key == "spectra" else gain(summary[key]["voting"]["gain_over_spectra"]),
                 pm(summary[key]["pqk"]), gain(summary[key]["pqk"]["gain_over_the_svm_on_the_same_inputs"]),
                 f"{summary[key]['svm']['mean_class_accuracy']['mean']:.1f}") for key in PHYSICS_ROWS]
        lines += [f"**{data['scene']}**, held-out blocks, {len(data['classes'])} classes, {data['runs'][0]['training_pixels']} training pixels, 3 draws. "
                  "Overall accuracy (%); gains are paired over the training draws.", ""]
        lines += table(("Input representation", "Chosen in each draw", "SVM", "SVM: gain over spectra", "SVM + voting", "SVM + voting: gain over spectra",
                        "Projected quantum kernel", "Quantum kernel minus SVM, same inputs", "SVM, mean class accuracy"), rows)
    lines += image("hyperspectral/physics_per_class.png", "Gain of each representation over the spectra, class by class")
    # What the mixture model fits.
    rows = []
    for name, data in results.items():
        m = data["mixture"]
        auc = lambda key: f"{m[key]['mean']:.2f}" if key in m else "–"
        rows.append((data["scene"], ", ".join(str(c) for c in m["components"]), f"{100 * m['relative_error_on_training_pixels']['mean']:.2f}",
                     f"{100 * m['relative_error_on_held_out_pixels']['mean']:.2f}",
                     f"{m['held_out_pixels_above_the_95th_percentile_of_training_percent']['mean']:.0f}",
                     auc("auc_error_flags_mistakes_of_the_mixture_svm"), auc("auc_error_flags_mistakes_of_the_spectra_svm")))
    lines += ["Where the mixture model fits. The reconstruction error is the part of a spectrum that the constrained mixture does not explain, as a share "
              "of the spectrum's length. It is a diagnostic and never an input. If the model held as well on unseen ground as on the training pixels, "
              "5% of the held-out pixels would lie above the 95th percentile of the training error. The last two columns ask whether a large error flags "
              "a misclassified pixel: 0.5 is no better than chance, 1 is a perfect flag.", ""]
    lines += table(("Scene", "Components in each draw", "Error on training pixels (%)", "Error on held-out pixels (%)",
                    "Held-out pixels above the 95th percentile of training (%)", "Error flags mistakes of the SVM on mixtures (AUC)",
                    "Error flags mistakes of the SVM on spectra (AUC)"), rows)
    for stem, alt in (("indian_pines", "Indian Pines"), ("pavia_u", "Pavia University"), ("salinas", "Salinas")):
        lines += image(f"hyperspectral/{stem}_physics_errors.png", f"{alt}: errors of the SVM on each input representation")
    lines += physics_reading(results)
    lines += physics_constraints()
    return lines


def physics_constraints():
    """The paired comparison that isolates the constraints, and the softer use of the mixture that keeps the residual."""
    found = {name: load(f"hyperspectral/{name}_physics_constraints.json") for name in PHYSICS_SCENES}
    results = {name: data for name, data in found.items() if data}
    if not results:
        return []
    scenes = lambda text: " and ".join(text) if len(text) < 3 else ", ".join(text[:-1]) + ", and " + text[-1]
    each = lambda fn: scenes([f"{fn(data)} on {data['scene']}" for data in results.values()])
    signed = lambda d: f"{d['mean']:+.1f} ± {d['std']:.1f}"
    span = lambda values: f"{min(values):+.1f} to {max(values):+.1f}"
    cell = lambda d, key, p: d["summary"][key][str(p)]
    lines = ["#### The constraints, isolated, and a softer use of the mixture", "",
             "The comparison above between constrained and unconstrained coefficients was not like for like, because each chose its own number of "
             "components. A review of the study pointed this out, together with a proposal: let the mixture describe the pixel and keep "
             "what it cannot explain, instead of replacing the spectrum. Here the same extreme pixels are used for every fit at each number of "
             "components. Protocol, training draws, folds, and grids are those of the study above; only the kernel width and C are chosen, and every "
             "number of components is reported.", ""]
    lines += image("hyperspectral/physics_constraints.png", "The same components fitted with and without the constraints, and with the residual kept")
    lines += ["**The constraints.** The same components fitted with no constraint, with non-negative coefficients, and with coefficients that are "
              "non-negative and sum to one. Overall accuracy (%) of an SVM on the coefficients; costs are paired over the training draws.", ""]
    for data in results.values():
        s = data["summary"]
        rows = [(p, pm(cell(data, "free", p)["overall_accuracy"]), pm(cell(data, "nonneg", p)["overall_accuracy"]), pm(cell(data, "mixture", p)["overall_accuracy"]),
                 signed(cell(data, "nonneg", p)["gain_over_no_constraint_same_components"]),
                 signed(cell(data, "mixture", p)["gain_over_no_constraint_same_components"])) for p in data["components"]]
        lines += [f"{data['scene']} (SVM on the spectra: {pm(s['spectra']['overall_accuracy'])}):", ""]
        lines += table(("Components", "No constraint", "Non-negative", "Non-negative, summing to one", "Change from non-negativity",
                        "Change from both constraints"), rows)
    cost = lambda d, key: [cell(d, key, p)["gain_over_no_constraint_same_components"] for p in d["components"]]
    loss = lambda d, key: sum(-c["mean"] > c["std"] for c in cost(d, key))
    gain = lambda d, key: sum(c["mean"] > c["std"] for c in cost(d, key))
    verdict = lambda d, key: f"{span([c['mean'] for c in cost(d, key)])} (a loss beyond its spread at {loss(d, key)} of {len(d['components'])} sizes, a gain at {gain(d, key)})"
    lines += ["With the components held fixed, the two constraints together change the SVM, in points, by " + each(lambda d: verdict(d, "mixture"))
              + ". Non-negativity alone changes it by " + each(lambda d: verdict(d, "nonneg"))
              + ". " + constraint_verdict(results), ""]

    lines += ["**Keeping what the fit leaves out.** The residual is the spectrum minus its reconstruction, standardized band by band. Coefficients and "
              "residual together determine the spectrum, and each block gets the same total weight. The two controls make the same construction "
              "without physics, as linear maps of the spectrum: the unconstrained fit on the same components, and the same number of principal "
              "components. In brackets, the paired gain over the SVM on the spectra.", ""]
    both = lambda d, key, p: f"{pm(cell(d, key, p)['overall_accuracy'])} ({signed(cell(d, key, p)['gain_over_spectra'])})"
    for data in results.values():
        rows = [(p, pm(cell(data, "mixture", p)["overall_accuracy"]), pm(cell(data, "residual", p)["overall_accuracy"]), both(data, "mixture_residual", p),
                 both(data, "free_both", p), both(data, "pca_both", p)) for p in data["components"]]
        chosen = "; ".join(f"{label} {pm(data['summary'][key]['chosen_by_validation']['overall_accuracy'])}% "
                           f"({signed(data['summary'][key]['chosen_by_validation']['gain_over_spectra'])})"
                           for key, label in (("mixture_residual", "constrained"), ("free_both", "unconstrained"), ("pca_both", "principal components")))
        lines += [f"{data['scene']} (SVM on the spectra: {pm(data['summary']['spectra']['overall_accuracy'])}):", ""]
        lines += table(("Components", "Constrained coefficients alone", "Their residual alone", "Constrained coefficients and residual",
                        "Unconstrained coefficients and residual (control)", "Principal components and the rest (control)"), rows)
        lines += [f"Chosen on the training folds between the spectra and the four sizes: {chosen}.", ""]
    def ahead(d):
        """Sizes at which constrained coefficients with residual beat the unconstrained control by more than the spread of the paired difference."""
        count = 0
        for p in d["components"]:
            a, b = cell(d, "mixture_residual", p)["gain_over_spectra"]["values"], cell(d, "free_both", p)["gain_over_spectra"]["values"]
            diff = [x - y for x, y in zip(a, b)]
            mean = sum(diff) / len(diff)
            count += mean > (sum((x - mean) ** 2 for x in diff) / len(diff)) ** 0.5
        return count

    mean_gain = lambda d, key: sum(cell(d, key, p)["gain_over_spectra"]["mean"] for p in d["components"]) / len(d["components"])
    clear = lambda d, key: sum(cell(d, key, p)["gain_over_spectra"]["mean"] > cell(d, key, p)["gain_over_spectra"]["std"] for p in d["components"])
    lines += ["Against the SVM on the spectra, and in points across the four sizes, the residual of the constrained mixture on its own changes the "
              "result by " + each(lambda d: span([cell(d, "residual", p)["gain_over_spectra"]["mean"] for p in d["components"]]))
              + ", where the constrained coefficients alone change it by "
              + each(lambda d: span([cell(d, "mixture", p)["gain_over_spectra"]["mean"] for p in d["components"]]))
              + ". On the scenes where the residual alone comes close to the spectra and the coefficients alone do not, what separates the classes is "
              "in the part of the spectrum that the mixture does not explain.", ""]
    lines += ["Constrained coefficients and residual together change the SVM, in points, by "
              + each(lambda d: f"{mean_gain(d, 'mixture_residual'):+.1f} on average over the sizes (a gain beyond its spread at {clear(d, 'mixture_residual')} of {len(d['components'])})")
              + ". The same construction without constraints gives " + each(lambda d: f"{mean_gain(d, 'free_both'):+.1f} ({clear(d, 'free_both')} of {len(d['components'])})")
              + ", and with principal components " + each(lambda d: f"{mean_gain(d, 'pca_both'):+.1f} ({clear(d, 'pca_both')} of {len(d['components'])})")
              + ". Against the unconstrained control, the constrained version is ahead by more than the spread of the paired difference at "
              + each(lambda d: f"{ahead(d)} of {len(d['components'])} sizes") + ". Where a control without physics gains as much as the constrained "
              "version, the gain comes from rescaling the spectrum (taking out its dominant part and standardizing the rest) and not from the "
              "constraints.", ""]
    chosen = lambda d: d["summary"]["mixture_residual"]["chosen_by_validation"]
    picked = sum(pick != "spectra" for d in results.values() for pick in chosen(d)["picks"])
    draws = sum(len(chosen(d)["picks"]) for d in results.values())
    helps = [d["scene"] for d in results.values() if chosen(d)["gain_over_spectra"]["mean"] > chosen(d)["gain_over_spectra"]["std"]]
    hurts = [d["scene"] for d in results.values() if -chosen(d)["gain_over_spectra"]["mean"] > chosen(d)["gain_over_spectra"]["std"]]
    lines += ["Chosen on the training folds between the spectra and the four sizes, the constrained coefficients with their residual change the SVM, "
              "in points, by "
              + each(lambda d: signed(chosen(d)["gain_over_spectra"])) + f". Validation picked the new representation in {picked} of {draws} draws"
              + (f"; it is a gain beyond its spread on {scenes(helps)}" if helps else "")
              + (f" and a loss beyond its spread on {scenes(hurts)}" if hurts else "")
              + ". The training folds therefore do not tell where this representation helps and where it harms. The rule that chooses between the "
              "spectra and the four sizes was defined after the paired rows had been scored.", ""]
    shares = lambda d: " / ".join(("0" if not v.get("share") else f"{v['share']:g} with {v['components']} components") for v in d["summary"]["guide"]["chosen"])
    lines += ["**The mixture beside the unchanged spectrum.** Given the standardized spectrum with the constrained coefficients beside it, at a weight "
              "chosen by validation between 0 and the weight of all bands together, the SVM changes, in points, by "
              + each(lambda d: signed(d["summary"]["guide"]["gain_over_spectra"])) + ". Validation chose weights of " + each(shares)
              + " in the three draws; a weight of 0 is the spectrum itself.", ""]
    same = {name: data["reproduces_physics_features"] for name, data in results.items()}
    lines += [("As a check, the SVM on the spectra and the rows that overlap with the study above reproduce its scores"
               + (" exactly on every scene. " if all(all(v.values()) for v in same.values()) else
                  " except: " + "; ".join(f"{name} {[k for k, ok in v.items() if not ok]}" for name, v in same.items() if not all(v.values())) + ". "))
              + "One partition per scene and three draws; with nine representations at four sizes on three scenes, a single cell that stands out "
              "should not be read on its own. Not tested here: component spectra that vary from pixel to pixel, as in perturbed linear mixing models.", ""]
    return lines


def constraint_verdict(results):
    """One sentence on whether the two constraints cost accuracy when the components are held fixed."""
    always, never, mixed = [], [], []
    for d in results.values():
        costs = [d["summary"]["mixture"][str(p)]["gain_over_no_constraint_same_components"] for p in d["components"]]
        losses, gains = sum(-c["mean"] > c["std"] for c in costs), sum(c["mean"] > c["std"] for c in costs)
        (always if losses == len(costs) else never if losses == 0 else mixed).append(d["scene"])
    join = lambda names: " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + ", and " + names[-1]
    parts = []
    if always:
        parts.append(f"On {join(always)} the constraints cost accuracy at every number of components")
    if mixed:
        parts.append(f"on {join(mixed)} at some" if parts else f"On {join(mixed)} the constraints cost accuracy at some numbers of components")
    if never:
        parts.append((f"on {join(never)} they do not" if parts else f"On {join(never)} the constraints do not cost accuracy")
                     + ": there the unconstrained coefficients fall as components are added and the constrained ones are level with them or ahead")
    return "; ".join(parts) + ". The effect of the constraints depends on the scene."


def physics_reading(results):
    """What the physics-guided inputs did, in sentences computed from the result files."""
    scenes = lambda text: " and ".join(text) if len(text) < 3 else ", ".join(text[:-1]) + ", and " + text[-1]
    each = lambda fn: scenes([f"{fn(data)} on {data['scene']}" for data in results.values()])
    g = lambda data, key, model="svm": data["summary"][key][model]["gain_over_spectra"]
    signed = lambda d: f"{d['mean']:+.1f} ± {d['std']:.1f}"
    out = []
    # 1. mixtures and their controls
    heading = ("Mixture coefficients alone lose information." if all(g(d, "mixture")["mean"] < 0 for d in results.values())
               else "Mixture coefficients in place of the spectra.")
    counts = lambda d, key: "/".join(str(r["choices"][key]["variant"]["components"]) for r in d["runs"])
    text = (f"**{heading}** Gains are in points of overall accuracy against the same model on the spectra. Replacing the spectra with constrained "
            f"mixture coefficients on extreme pixels changes the SVM by {each(lambda d: signed(g(d, 'mixture')))}. Coefficients on extreme pixels "
            f"without the constraints give {each(lambda d: signed(g(d, 'free')))}, and principal components {each(lambda d: signed(g(d, 'pca')))}. ")
    text += ("These rows each chose their own number of components by validation ("
             + each(lambda d: f"{counts(d, 'mixture')} for the constrained and {counts(d, 'free')} for the unconstrained coefficients")
             + " in the three draws), so the gap between the two is the effect of the constraints only where those numbers agree. The paired comparison "
             "at the end of this section holds the components fixed. Spectra rebuilt from the constrained mixture, in the original band coordinates, "
             f"give {each(lambda d: signed(g(d, 'rebuilt')))}. The constrained fit leaves out "
             + each(lambda d: f"{100 * d['mixture']['relative_error_on_held_out_pixels']['mean']:.1f}%")
             + " of a held-out spectrum's length. Where the rebuilt spectra lose about as much as the coefficients, the loss lies in what the fit keeps "
             "and not in the coordinates; which part of the spectrum carries the class information is tested directly in the paired comparison. "
             f"Coefficients on class-mean spectra give {each(lambda d: signed(g(d, 'class_mixture')))}. ")
    both = [g(d, "spectra_mixture")["mean"] for d in results.values()]
    text += (f"Spectra and mixture coefficients together give {each(lambda d: signed(g(d, 'spectra_mixture')))}"
             + ("; none of these is larger than its spread over the training draws." if all(abs(g(d, "spectra_mixture")["mean"]) <= g(d, "spectra_mixture")["std"]
                                                                                          for d in results.values()) else "."))
    out.append(text)
    # 2. shape and brightness
    text = (f"**Spectral shape.** The unit-length spectrum changes the SVM by {each(lambda d: signed(g(d, 'shape')))}, and shape with brightness by "
            f"{each(lambda d: signed(g(d, 'shape_brightness')))}. Validation chose a brightness weight of "
            + each(lambda d: " / ".join(f"{r['choices']['shape_brightness']['variant']['brightness']:g}" for r in d["runs"])) + " in the three draws. ")
    swings = []
    for data in results.values():
        delta = [a - b for a, b in zip(data["summary"]["shape"]["svm"]["per_class_accuracy"], data["summary"]["spectra"]["svm"]["per_class_accuracy"])]
        swings.append(f"on {data['scene']} the largest gain is {max(delta):+.0f} points ({data['classes'][delta.index(max(delta))]}) and the largest loss "
                      f"{min(delta):+.0f} ({data['classes'][delta.index(min(delta))]})")
    text += "Class by class the effect is uneven: " + "; ".join(swings) + "."
    out.append(text)
    # 2b. where overall accuracy and the mean of the class accuracies disagree
    cases = []
    for data in results.values():
        base = data["summary"]["spectra"]["svm"]
        for key in PHYSICS_ROWS:
            if key in ("spectra", "chosen", "rebuilt"):
                continue
            cell = data["summary"][key]["svm"]
            rise = cell["mean_class_accuracy"]["mean"] - base["mean_class_accuracy"]["mean"]
            if cell["gain_over_spectra"]["mean"] < 0 and rise >= 1.0:
                delta = [a - b for a, b in zip(cell["per_class_accuracy"], base["per_class_accuracy"])]
                cases.append(f"on {data['scene']}, {data['families'][key].split(' (')[0].lower()} lower overall accuracy by "
                             f"{-cell['gain_over_spectra']['mean']:.1f} points and raise the mean of the class accuracies from "
                             f"{base['mean_class_accuracy']['mean']:.1f}% to {cell['mean_class_accuracy']['mean']:.1f}% (largest class gain "
                             f"{max(delta):+.0f} points, {data['classes'][delta.index(max(delta))]}; largest loss {min(delta):+.0f}, "
                             f"{data['classes'][delta.index(min(delta))]})")
    if cases:
        text = "; ".join(cases)
        out.append("**Overall accuracy hides a trade between classes.** " + text[0].upper() + text[1:] + ". A representation can help small or hard "
                   "classes while costing pixels of a large one, which overall accuracy counts as a loss. This is one partition and three draws.")
    # 3. chosen by validation
    worse = sum(g(d, "chosen")["mean"] < 0 for d in results.values())
    text = (f"**Chosen by validation{': worse than keeping the spectra on every scene' if worse == len(results) else ''}.** "
            "Letting the training folds pick the representation gives ") + each(
        lambda d: f"{pm(d['summary']['chosen']['svm'])}% against {pm(d['summary']['spectra']['svm'])}% for the spectra ({signed(g(d, 'chosen'))})") + ". "
    best = [(d["scene"], *physics_best(d)) for d in results.values()]
    text += ("The best fixed representation, picked after the test pixels were scored and therefore an upper bound, is "
             + scenes([f"{d['families'][key].split(' (')[0].lower()} on {scene} ({signed(gain)})" for (scene, key, gain), d in zip(best, results.values())]) + ".")
    out.append(text)
    # 4. voting
    text = ("**With voting.** Edge-aware voting adds " + each(lambda d: f"{d['summary']['spectra']['voting']['mean'] - d['summary']['spectra']['svm']['mean']:+.1f}")
            + " to the SVM on the spectra. On top of it, the chosen representation changes the voted result by "
            + each(lambda d: signed(g(d, "chosen", "voting"))) + ", and the best fixed one by "
            + each(lambda d: signed(physics_best(d, "voting")[1]) + f" ({d['families'][physics_best(d, 'voting')[0]].split(' (')[0].lower()})") + ".")
    out.append(text)
    # 5. quantum kernel against its control
    pairs = [d["summary"][key]["pqk"]["gain_over_the_svm_on_the_same_inputs"] for d in results.values() for key in PHYSICS_ROWS if key != "chosen"]
    differences = [pair["mean"] for pair in pairs]
    ahead, behind = sum(pair["mean"] > pair["std"] for pair in pairs), sum(-pair["mean"] > pair["std"] for pair in pairs)
    spectra = each(lambda d: f"{d['summary']['spectra']['pqk']['gain_over_the_svm_on_the_same_inputs']['mean']:+.1f}")
    text = (f"**The quantum kernel follows its inputs.** On the spectra the projected quantum kernel is {spectra} from the SVM. Over all "
            f"{len(differences)} pairs of scene and representation, the difference between the quantum kernel and the SVM on the same inputs runs from "
            f"{min(differences):+.1f} to {max(differences):+.1f} points, with a mean of {round(sum(differences) / len(differences), 1) + 0.0:+.1f}. The quantum kernel is "
            f"ahead by more than the spread of the paired difference in {ahead} pairs and behind in {behind}. "
            + ("The physical representations do not move the balance towards the quantum kernel. " if ahead <= behind else
               "Before reading anything into the pairs where it is ahead, note that the SVM and the quantum kernel are tuned on the same folds and that "
               "the quantum kernel has five times as many candidates. ")
            + "The kernel is evaluated exactly on a classical computer.")
    out.append(text)
    # 6. the mixture model on unseen ground
    text = ("**Where the mixture model fits, and what its error tells.** The share of held-out pixels above the 95th percentile of the training error is "
            + each(lambda d: f"{d['mixture']['held_out_pixels_above_the_95th_percentile_of_training_percent']['mean']:.0f}%")
            + ", where 5% would mean an equal fit on both sides. As a flag for the mistakes of the SVM on the spectra, the error has an AUC of "
            + each(lambda d: f"{d['mixture']['auc_error_flags_mistakes_of_the_spectra_svm']['mean']:.2f}") + ", where 0.5 is chance.")
    out.append(text)
    top = max(next(iter(results.values()))["grids"]["components"])
    draws = sum(len(d["runs"]) for d in results.values())
    largest = sum(r["choices"]["mixture"]["variant"]["components"] == top for d in results.values() for r in d["runs"])
    out.append("Limits. One partition per scene, three training draws, and all three scenes have been scored by earlier experiments. The folds are reused "
               "for the variant, the SVM, the voting setting, and the quantum kernel, so validation scores are optimistic; test scores are untouched by "
               "any choice. Representations with several variants have more candidates than those with one. For the mixture coefficients, validation "
               f"asked for the largest number of components on offer in {largest} of {draws} draws, which points back towards the full spectrum. "
               "Indian Pines and Salinas are at-sensor radiance, so no "
               "physical quantity is retrieved here; a radiative-transfer inversion would need calibration and acquisition metadata that these files "
               "do not carry.")
    return [paragraph for item in out for paragraph in (item, "")]


def every_model_sentence():
    """What the vote does to the saved maps of all hyperspectral models, for the summary at the top."""
    data = load("hyperspectral/voting_models.json")
    if not data:
        return ""
    blocks = [p for name, p in data["protocols"].items() if "standard" not in name]
    scenes = " and ".join(f"{p['summary']['mean_gain']:+.1f} points on {p['title'].split(',')[0]} ({p['summary']['models_gaining']} of "
                          f"{p['summary']['models']} models gain)" for p in blocks)
    gain = lambda key: " / ".join(f"{p['models'][key]['gain']:+.1f}" for p in blocks if key in p["models"])
    return (f"On the saved maps of every hyperspectral model, voted with the setting chosen for the SVM, the mean gain on held-out blocks is {scenes}. "
            f"What a model gains follows its inputs, not its family: on the same eight PCA inputs the SVM gains {gain('svm_reduced')} points and the "
            f"quantum kernel without entanglement {gain('quantum_kernel_product')}. ")


def voting_everywhere():
    """Edge-aware voting on every dataset and protocol: one table, the cases added last, and the Berlin scene."""
    indian, partitions = load("hyperspectral/indian_pines_bilateral_vote.json"), load("hyperspectral/indian_pines_bilateral_partitions.json")
    standard, berlin = load("hyperspectral/indian_pines_standard_voting.json"), load("eo/berlin_voting.json")
    every_model = load("hyperspectral/voting_models.json")
    pavia, pavia_random, salinas = (load("hyperspectral/pavia_bilateral_transfer.json"), load("hyperspectral/pavia_bilateral_random.json"),
                                    load("hyperspectral/salinas_transfer.json"))
    if not any((indian, partitions, standard, berlin, pavia, pavia_random, salinas)):
        return []
    lines = ["## Edge-aware voting on every dataset", "",
             "The voting method of the sections above lets each prediction take the weighted majority of the predictions around it, with weights "
             "that fall with distance and with dissimilarity in a guide image (after the bilateral filter of Tomasi and Manduchi, 1998). It is "
             "classical post-processing. This section gathers every scene and protocol it was run on, adds the two that were missing "
             "(the Indian Pines standard sets and the Berlin scene), and says where it cannot be applied.", ""]
    lines += image("hyperspectral/voting_summary.png", "Edge-aware voting on every hyperspectral scene and protocol")
    rows = []
    def add(scene, protocol, draws, before, after, gain, chosen, note):
        rows.append((scene, protocol, draws, before, after, gain, chosen, note))
    stat = lambda mean, std: f"{mean:.1f} ± {std:.1f}"
    if indian:
        for protocol, label in (("blocks", "Held-out blocks"), ("random_10", "Random 10%")):
            s = indian["protocols"][protocol]["summary"]
            add("Indian Pines", label, 3, stat(s["baseline_mean"], s["baseline_std"]), stat(s["selected_mean"], s["selected_std"]),
                f"{s['paired_delta_mean']:+.1f} ± {s['paired_delta_std']:.1f}", "Training folds" + (", grouped by block" if protocol == "blocks" else ""),
                "`bilateral_vote.py`")
    if partitions:
        for number, part in enumerate(partitions["partitions"].values(), start=2):
            s = part["summary"]
            add("Indian Pines", f"Held-out blocks, partition {number}", 3, stat(s["baseline_mean"], s["baseline_std"]),
                stat(s["selected_mean"], s["selected_std"]), f"{s['paired_delta_mean']:+.1f} ± {s['paired_delta_std']:.1f}",
                "Training folds, grouped by block", "`bilateral_partitions.py`; the same scene, not a new one")
    if standard:
        add("Indian Pines", "Standard sets", "1 training set", f"{standard['svm']['overall_accuracy']:.1f}", f"{standard['voting']['overall_accuracy']:.1f}",
            f"{standard['gain']['overall_accuracy']:+.1f}", "Training folds", "`voting_standard.py`; added here")
    for data, protocol, note in ((pavia, "Held-out blocks", "`pavia_bilateral_transfer.py`; exploratory, a first score had been seen"),
                                 (pavia_random, "Random 10%", "`pavia_bilateral_random.py`; exploratory")):
        if data:
            s = data["summary"]["overall_accuracy"]
            add("Pavia University", protocol, 3, stat(s["baseline_mean"], s["baseline_std"]), stat(s["selected_mean"], s["selected_std"]),
                f"{s['paired_delta_mean']:+.1f} ± {s['paired_delta_std']:.1f}", "Training folds" + (", grouped by block" if "blocks" in protocol else ""), note)
    if salinas:
        for protocol, label in (("blocks", "Held-out blocks"), ("random_10", "Random 10%")):
            s = salinas["protocols"][protocol]["summary"]["overall_accuracy"]
            add("Salinas", label, 3, pm(s["svm"]), pm(s["voting"]), f"{s['voting_minus_svm']['mean']:+.1f} ± {s['voting_minus_svm']['std']:.1f}",
                "Training folds" + (", grouped by block" if protocol == "blocks" else ""), "`salinas_transfer.py`; protocol fixed before the scene was scored")
    if every_model:
        for p in every_model["protocols"].values():
            s = p["summary"]
            scene, protocol = p["title"].split(", ")
            add(scene, f"{protocol[0].upper() + protocol[1:]}, the saved maps of {s['models']} models", "1", f"{s['mean_before']:.1f}", f"{s['mean_after']:.1f}",
                f"{s['mean_gain']:+.1f} ({s['models_gaining']} of {s['models']} models gain)", "Carried over from the SVM", "`voting_models.py`; added here")
    if berlin:
        for task in berlin["tasks"].values():
            s = task["summary"]
            add("Berlin scene", f"{task['title']}, {s['models']} models", "1 scene", f"{s['mean_before']:.1f}", f"{s['mean_after']:.1f}",
                f"{s['mean_gain']:+.1f} ({s['models_gaining']} of {s['models']} models gain)", "Fixed in advance", "`eo/voting.py`; added here")
    lines += table(("Data", "Protocol", "Training draws", "Without voting (%)", "With voting (%)", "Paired gain (points)", "Voting setting chosen on", "Script and note"), rows)
    lines += ["Hyperspectral rows: overall accuracy of one SVM on the test pixels, mean ± standard deviation over training draws; in the rows "
              "on saved maps, the mean over all models of one training draw. Berlin rows: agreement with a reference map, averaged over all models of the task. Under the random 10% split and on the standard sets, training "
              "pixels lie among the test pixels and votes reach across them, so those gains say less about unseen ground than the held-out blocks do.", ""]
    if standard:
        p, s = standard["protocol"], standard["selected"]
        lines += ["### Indian Pines, standard sets", "",
                  f"{p['training_pixels']} training and {p['test_pixels']:,} test pixels, {p['classes']} classes. {p['selection']} Chosen: {s['feature']} features, "
                  f"voting radius {s['voting'][0]} pixels, range scale {s['voting'][1]}; validation accuracy {standard['validation']['without_voting']:.1f}% without "
                  f"voting and {standard['validation']['with_voting']:.1f}% with it. On the test pixels the SVM reaches {standard['svm']['overall_accuracy']:.1f}% "
                  f"overall and {standard['svm']['average_accuracy']:.1f}% mean class accuracy, and with voting {standard['voting']['overall_accuracy']:.1f}% and "
                  f"{standard['voting']['average_accuracy']:.1f}%. {p['neighbours']}", ""]
        lines += image("hyperspectral/indian_pines_voting_standard_maps.png", "Indian Pines, standard sets: the SVM's map before and after voting")
        lines += image("hyperspectral/indian_pines_voting_standard_errors.png", "Indian Pines, standard sets: errors before and after voting")
        lines += image("hyperspectral/indian_pines_voting_standard_errors_overlay.jpg", "Indian Pines, standard sets: the same errors on the false-colour image")
    drawn = [(stem, title) for stem, title in (("indian_pines_voting_blocks", "Indian Pines, held-out blocks"), ("pavia_u_voting_blocks", "Pavia University, held-out blocks"),
                                               ("pavia_u_voting_random_10", "Pavia University, random 10%")) if (RESULTS / "hyperspectral" / f"{stem}_maps.png").exists()]
    if drawn:
        lines += ["### Maps for the scenes that had none", "",
                  "The Salinas maps are in the section above. These are the same three figures (the maps, the errors, and the errors on the "
                  "false-colour image) for the first training draw of the other runs.", ""]
        for stem, title in drawn:
            lines += image(f"hyperspectral/{stem}_maps.png", f"{title}: the SVM's map before and after voting")
            lines += image(f"hyperspectral/{stem}_errors.png", f"{title}: errors before and after voting")
            lines += image(f"hyperspectral/{stem}_errors_overlay.jpg", f"{title}: the same errors on the false-colour image")
    if every_model:
        protocols = every_model["protocols"]
        lines += ["### Every hyperspectral model, with the setting chosen for the SVM", "",
                  "The runs above vote one SVM. Here the same vote is applied to every map that was saved for a whole scene: the 13 methods of the "
                  "main run and the 12 boosting and bagging ensembles on held-out blocks, and three models on the Indian Pines standard sets. "
                  f"{every_model['rule']} {every_model['caveats']} As a check, the script first votes the SVM map of the run that chose each "
                  "setting and reproduces that run's voted map exactly.", ""]
        lines += image("hyperspectral/voting_models.png", "Edge-aware voting on the saved map of every hyperspectral model")
        lines += table(("Scene and protocol", "Voting setting", "Models", "Mean before (%)", "Mean after (%)", "Mean gain (points)", "Smallest and largest gain", "Models that gain / lose"),
                       [(p["title"], f"radius {p['setting']['radius_in_pixels']} pixels, range scale {p['setting']['range_scale']}, from {p['setting']['chosen_by']}",
                         p["summary"]["models"], f"{p['summary']['mean_before']:.1f}", f"{p['summary']['mean_after']:.1f}", f"{p['summary']['mean_gain']:+.1f}",
                         f"{p['summary']['smallest_gain']:+.1f} to {p['summary']['largest_gain']:+.1f}",
                         f"{p['summary']['models_gaining']} / {p['summary']['models_losing']}") for p in protocols.values()])
        families = list(dict.fromkeys(f for p in protocols.values() for f in p["by_family"]))
        cell = lambda p, f: (f"{p['by_family'][f]['mean_gain']:+.1f} ({p['by_family'][f]['models_gaining']} of {p['by_family'][f]['models']} gain)"
                             if f in p["by_family"] else "")
        lines += ["Mean gain by family of model, in points:", ""]
        lines += table(["Family"] + [p["title"] for p in protocols.values()], [[FAMILY[f]] + [cell(p, f) for p in protocols.values()] for f in families])
        held = [p for name, p in protocols.items() if "standard" not in name]
        same = lambda key: " / ".join(f"{p['models'][key]['gain']:+.1f}" for p in held if key in p["models"])
        after = lambda key: " / ".join(f"{p['models'][key]['after']:.1f}%" for p in held if key in p["models"])
        lines += ["The family means are not a ranking of families. Every gate-based model here works on eight PCA inputs, where a map is noisier from "
                  "pixel to pixel and a vote has more to repair. Classical models on those same inputs gain as much: on "
                  + " / ".join(p["title"].split(",")[0] for p in held) + f", the SVM gains {same('svm_reduced')} points and the MLP {same('mlp_reduced')}, against "
                  f"{same('quantum_kernel_product')} for the quantum kernel without entanglement and {same('quantum_kernel_zz')} for the ZZ kernel. After the "
                  f"vote the SVM stands at {after('svm_reduced')} and the quantum kernel without entanglement at {after('quantum_kernel_product')}.", ""]
        blocks = [p for name, p in protocols.items() if "standard" not in name]
        if blocks:
            keys = list(blocks[0]["models"])
            per_model = lambda p, k: (f"{p['models'][k]['before']:.1f}", f"{p['models'][k]['after']:.1f}", f"{p['models'][k]['gain']:+.1f}") if k in p["models"] else ("", "", "")
            header = ["Model", "Family"] + [f"{p['title'].split(',')[0]}: {c}" for p in blocks for c in ("before", "after", "gain")]
            lines += table(header, [[blocks[0]["models"][k]["label"], FAMILY[blocks[0]["models"][k]["family"]]] + [v for p in blocks for v in per_model(p, k)]
                                    for k in sorted(keys, key=lambda k: -blocks[0]["models"][k]["after"])])
            lines += ["Overall accuracy on the held-out blocks in percent, training draw 0, and the change in points.", ""]
        fixed = protocols.get("indian_pines_standard")
        if fixed:
            lines += ["On the Indian Pines standard sets: " + "; ".join(f"{m['label'][0].lower() + m['label'][1:] if not m['label'][:3].isupper() else m['label']} "
                                                                     f"{m['before']:.1f}% to {m['after']:.1f}%" for m in fixed["models"].values()) + ".", ""]
        for name, title in (("pavia_u", "Pavia University"), ("indian_pines", "Indian Pines")):
            lines += image(f"hyperspectral/{name}_voting_models_errors.png", f"{title}: errors of four models before and after voting")
            lines += image(f"hyperspectral/{name}_voting_models_errors_overlay.jpg", f"{title}: the same errors on the false-colour image")
    if berlin:
        setting = berlin["setting"]
        lines += ["### The Berlin scene: every EuroSAT model, before and after", "",
                  f"{berlin['adaptations']} The setting could not be chosen on training data. {setting['fixed_how']} It is a radius of "
                  f"{setting['radius_in_patches']} patches and a range scale of {setting['range_scale']}. {berlin['caveats']}", ""]
        lines += image("eo/berlin_voting.png", "Edge-aware voting on the Berlin scene: every model before and after")
        lines += table(("Task", "Scored on", "Models", "Mean before (%)", "Mean after (%)", "Mean gain (points)", "Smallest and largest gain", "Models that gain / lose"),
                       [(t["title"], t["scored_on"], t["summary"]["models"], f"{t['summary']['mean_before']:.1f}", f"{t['summary']['mean_after']:.1f}",
                         f"{t['summary']['mean_gain']:+.1f}", f"{t['summary']['smallest_gain']:+.1f} to {t['summary']['largest_gain']:+.1f}",
                         f"{t['summary']['models_gaining']} / {t['summary']['models_losing']}") for t in berlin["tasks"].values()])
        tree = berlin["tasks"].get("tree")
        if tree and tree["summary"]["models_gaining"] == 0:
            lines += [f"**Voting lowers agreement on tree cover for all {tree['summary']['models']} models.** These models already call too few patches forest; "
                      "a majority vote then removes the small groups of forest patches and trims the edge of the large one, as the maps below show. "
                      "The result is kept as it is.", ""]
        lines += ["Mean gain over the models of each task at the nine settings around the fixed one, which is marked. None of them was selected; "
                  "they show how much the outcome depends on the setting.", ""]
        names = list(berlin["tasks"])
        cells = {}
        for name in names:
            for n in berlin["tasks"][name]["neighbouring_settings"]:
                cells.setdefault((n["radius_in_patches"], n["range_scale"]), {})[name] = f"{n['mean_gain']:+.1f} ({n['models_gaining']})"
        mark = lambda key: " (fixed)" if key == (setting["radius_in_patches"], setting["range_scale"]) else ""
        lines += table(["Radius in patches", "Range scale"] + [f"{berlin['tasks'][n]['title']}: mean gain (models gaining)" for n in names],
                       [(key[0], f"{'none' if key[1] == 'inf' else key[1]}{mark(key)}", *[row.get(n, "") for n in names]) for key, row in cells.items()])
        for name, title in (("ten", "Ten classes"), ("three", "Industrial, residential, or rest"), ("tree", "Tree cover")):
            lines += image(f"eo/berlin_voting_{name}.jpg", f"{title} on the Berlin scene before and after voting")
        lines += ["**Where the method does not apply.** " + "; ".join(f"{k}: {v}" for k, v in berlin["not_applicable"].items()) + ".", ""]
    return lines


def findings():
    out = []
    bilateral = load('hyperspectral/indian_pines_bilateral_vote.json')
    if bilateral:
        d = bilateral['protocols']['blocks']['summary']
        out.append(f"**Edge-aware voting improves the original Indian Pines held-out split.** The SVM increases from "
                   f"{d['baseline_mean']:.2f} ± {d['baseline_std']:.2f}% to {d['selected_mean']:.2f} ± {d['selected_std']:.2f}% "
                   f"over three training draws. It uses unlabeled pixels within each held-out block; the split is previously examined. "
                   "On the random split, mean per-class accuracy decreases even though overall accuracy increases.")
    partitions = load('hyperspectral/indian_pines_bilateral_partitions.json')
    if partitions:
        improvements = [d['summary']['paired_delta_mean'] for d in partitions['partitions'].values()]
        out.append(f"**The edge-aware gain persists across additional partitions of the same scene.** The mean paired improvements "
                   f"range from {min(improvements):.2f} to {max(improvements):.2f} percentage points over the three "
                   "predeclared class-eligible partitions. These overlapping partitions are not independent scenes.")
    berlin_votes, standard_votes = load('eo/berlin_voting.json'), load('hyperspectral/indian_pines_standard_voting.json')
    if berlin_votes and standard_votes:
        t = berlin_votes['tasks']
        part = lambda name: (f"{t[name]['summary']['mean_gain']:+.1f} points on average, with {t[name]['summary']['models_gaining']} of "
                             f"{t[name]['summary']['models']} models gaining")
        gains = {name: t[name]['summary']['mean_gain'] for name in t}
        heading = ("Applied to all the data, edge-aware voting helps where the classes form regions and hurts where it erodes a rare class."
                   if gains.get('ten', 0) > 0 and gains.get('three', 0) > 0 and gains.get('tree', 0) < 0 else "Edge-aware voting applied to all the data.")
        out.append(f"**{heading}** "
                   f"On the Indian Pines standard sets it lifts the SVM from {standard_votes['svm']['overall_accuracy']:.1f}% to "
                   f"{standard_votes['voting']['overall_accuracy']:.1f}%. On the Berlin scene, at one setting fixed in advance, it changes agreement with the "
                   f"reference by {part('ten')} for ten classes, {part('three')} for industrial, residential, or rest, and {part('tree')} for tree cover. "
                   + every_model_sentence() + "It is classical post-processing and treats quantum and classical models alike.")
    projected = load('hyperspectral/indian_pines_projected.json')
    if projected:
        d = projected['protocols']['blocks']
        out.append(f"**Projected quantum features remain competitive but are sensitive to measurement shots.** "
                   f"The projected chain reaches {pm(d['summary']['chain_projection'])}% against "
                   f"{pm(d['summary']['raw_rbf'])}% for the matched RBF; simulated independent estimates with 10,000 shots "
                   f"per observable reach {pm(d['shot_summary']['10000'])}%. Parameters were selected without shot noise; "
                   "the result is not a full correlated-device simulation.")
    check = load('hyperspectral/indian_pines_projected_check.json')
    if check:
        runs = check['protocols']['blocks']['runs']
        share = lambda r: 100.0 * r['mean_gap_to_nearest_rbf_kernel'] / r['kernel_value_spread']
        ideal = [r['chosen_without_shot_noise'] for r in runs]
        out.append(f"**Where the projected quantum kernel matches the RBF kernel, it is the RBF kernel.** At the settings chosen without shot noise on the "
                   f"Indian Pines held-out blocks, its kernel matrix is at most {max(share(r) for r in ideal):.1f}% of its own "
                   f"spread away from an RBF kernel on the same inputs, and a typical measured expectation is only "
                   f"{min(r['signal_to_shot_noise'] for r in ideal):.0f} to {max(r['signal_to_shot_noise'] for r in ideal):.0f} times the shot noise at "
                   f"{check['shots']:,} shots. The small encoding angles that make it equal to the classical kernel are the ones a device could not resolve.")
    deep = load('hyperspectral/indian_pines_deep_projected_blocks.json')
    if deep and any(d > 1 for d in deep['depths']):
        control, summary = deep['summary']['raw_rbf'], deep['summary']
        deeper = [(d, key) for d, key in deep_depths(deep) if d > 1]
        best = max(summary[key]['mean'] for _, key in deeper)
        ahead = best - control['mean'] > max(control['std'], max(summary[key]['std'] for _, key in deeper))
        heading = ("A deeper circuit without a closed form scores above the RBF kernel on the same inputs; check the control before reading anything into it."
                   if ahead else "A deeper circuit without a closed form does not do better than the RBF kernel on the same inputs.")
        departure = deep_departure(deep)
        left = [d for d, _ in deeper if departure[d] is not None]
        out.append(f"**{heading}** The one-layer projected kernel was repeated up to {max(d for d, _ in deeper)} layers on all "
                   f"{deep['runs'][0]['inputs']} inputs of the Indian Pines held-out blocks and simulated exactly as a matrix product state. At the settings "
                   f"validation chose, the deeper circuits reach " + ", ".join(f"{pm(summary[key])}% ({d} layers)" for d, key in deeper)
                   + f" against {pm(control)}% for the RBF control and {pm(summary['depth_1'])}% for one layer. "
                   + (f"With more layers the kernel does leave the RBF regime (from encoding scale "
                      + ", ".join(f"{departure[d]:g} at {d} layers" for d in left) + "), but accuracy there is no higher. " if left else
                      "At no depth does the kernel move more than 10% of its own spread away from an RBF kernel. ")
                   + "The simulation is classical and cheap at these depths, so this is a statement about the feature map, not about hardware.")
    physics = physics_results()
    if len(physics) > 1:
        g = lambda d, key, model='svm': d['summary'][key][model]['gain_over_spectra']
        listed = lambda key, model='svm': ", ".join(f"{g(d, key, model)['mean']:+.1f}" for d in physics.values())
        fixed = ('mixture', 'class_mixture', 'spectra_mixture', 'shape', 'shape_brightness')
        better = [(d['scene'], key) for d in physics.values() for key in fixed if g(d, key)['mean'] > g(d, key)['std']]
        pairs = [d['summary'][key]['pqk']['gain_over_the_svm_on_the_same_inputs']['mean'] for d in physics.values() for key in PHYSICS_ROWS if key != 'chosen']
        paired = [load(f"hyperspectral/{name}_physics_constraints.json") for name in PHYSICS_SCENES]
        soft = [d["summary"]["mixture_residual"]["chosen_by_validation"]["gain_over_spectra"] for d in paired if d]
        helped, harmed = any(g["mean"] > g["std"] for g in soft), any(-g["mean"] > g["std"] for g in soft)
        heading = ("Inputs built on how a spectrum is formed do not replace the spectrum; kept beside what they leave out, they help on one scene and "
                   "harm on another." if helped and harmed and not better else
                   "Inputs built on how a spectrum is formed do not carry over to unseen ground better than the spectrum itself." if not better and not helped
                   else "Inputs built on how a spectrum is formed help on some scenes and not on others.")
        out.append(f"**{heading}** On the held-out blocks of {', '.join(d['scene'] for d in physics.values())}, an SVM given constrained mixture "
                   f"coefficients in place of the spectra changes by {listed('mixture')} points, given the spectral shape (unit length) by "
                   f"{listed('shape')}, and given shape with brightness by {listed('shape_brightness')}. "
                   + physics_paired_sentence() +
                   f"A representation chosen on the training folds scores {listed('chosen')} "
                   f"against the spectra. The projected quantum kernel stays within {min(pairs):+.1f} to {max(pairs):+.1f} points of the SVM on the same "
                   f"inputs (mean {round(sum(pairs) / len(pairs), 1) + 0.0:+.1f}), so no representation helps the quantum model more than the classical one.")
    full = load('hyperspectral/full_input_kernel.json')
    original = load('hyperspectral/indian_pines_standard.json')
    if full and original:
        s = full['protocols']['standard']['summary']
        r = full['protocols']['random_10']['summary']
        b = full['protocols']['blocks']['summary']
        out.append(f"**Using every input closes the gap to the all-feature SVM, for quantum-form and classical kernels alike.** On the fixed Indian Pines standard sets, "
                   f"the product kernel reaches {s['product']['mean']:.2f}% and the entangling-chain kernel {s['chain']['mean']:.2f}%, "
                   f"against {original['headline']['quantum_kernel']['overall_accuracy']:.2f}% for the original eight-input ZZ kernel. "
                   f"The matched full-input RBF reaches {s['rbf']['mean']:.2f}%. Over three draws the product kernel reaches "
                   f"{pm(r['product'])}% on random pixels and {pm(b['product'])}% on held-out blocks, using protocol-specific "
                   "features fixed before evaluation. At the small angles the tuning selects, the product kernel is close to an RBF kernel, and the "
                   "matched RBF control scores the same on every protocol, so this is a result about using all the features. "
                   "These structured quantum maps are exactly classically evaluable; their gains do not show quantum advantage.")
    full_eo = load('eo/full_input_kernel.json')
    if full_eo:
        p = full_eo['models']['product']
        r = full_eo['models']['rbf']
        out.append(f"**The full-backbone kernel improves EuroSAT and Berlin.** The product-state kernel with Nyström approximation reaches "
                   f"{pm(p['eurosat_accuracy'])}% on EuroSAT and {pm(p['berlin_balanced_agreement'])}% balanced agreement with WorldCover "
                   f"on Berlin across three landmark draws. The matched RBF scores {pm(r['eurosat_accuracy'])}% and "
                   f"{pm(r['berlin_balanced_agreement'])}%, respectively. Berlin never enters tuning; its agreement metric is not ground-truth accuracy.")
    euro = load("eo/eurosat.json")
    if euro:
        m, tree = euro["methods"], euro["tree_cover"]
        e = lambda key: m[key]["eurosat_test_accuracy"]
        b = lambda key: m[key]["berlin"]["balanced_agreement"]
        backbone = ("logistic", "tt_mlp", "transfer_control", "quantum_transfer")
        out.append(
            f"**In the original EuroSAT suite, the classical backbone sets the level.** A linear classifier on frozen ResNet18 features scores "
            f"{e('logistic'):.1f}% on the EuroSAT test split and agrees with WorldCover on {b('logistic'):.0f}% of clear Berlin patches (mean over land-cover groups). "
            f"Quantum transfer learning with eight qubits scores {e('quantum_transfer'):.1f}% and {b('quantum_transfer'):.0f}%; the same network with a classical "
            f"eight-unit bottleneck scores {e('transfer_control'):.1f}% and {b('transfer_control'):.0f}%. For the four models built on the backbone, agreement on Berlin is "
            f"{min(e(k) - b(k) for k in backbone):.0f} to {max(e(k) - b(k) for k in backbone):.0f} points below EuroSAT accuracy. The two measures differ "
            f"(ten classes against five land-cover groups), so the gap is indicative.")
        out.append(
            f"**The 17-qubit readout circuit is limited by its 16-bit input, and a linear model on the same bits does better.** It reaches {e('readout_circuit'):.1f}% "
            f"on EuroSAT and {b('readout_circuit'):.0f}% on Berlin; logistic regression on the same 16 bits reaches "
            f"{m['readout_circuit']['classical_control']['eurosat_test_accuracy']:.1f}% and {m['readout_circuit']['classical_control']['berlin']['balanced_agreement']:.0f}%.")
        out.append(
            f"**Entanglement inside a CNN did not help here.** Over three training runs, the CNN with an entangling four-qubit layer scores "
            f"{e('hybrid_cnn_entangled'):.1f} ± {m['hybrid_cnn_entangled']['eurosat_test_accuracy_std']:.1f}%, without entanglement "
            f"{e('hybrid_cnn_product'):.1f} ± {m['hybrid_cnn_product']['eurosat_test_accuracy_std']:.1f}%, and with a classical four-unit layer "
            f"{e('cnn_control'):.1f} ± {m['cnn_control']['eurosat_test_accuracy_std']:.1f}%. This is the opposite ordering to the one reported by Sebastianelli et al. "
            f"and may reflect the circuit and training budget chosen here. Quanvolutional filters ({e('quanvolution'):.1f}%) match random classical filters ({e('random_filter_control'):.1f}%).")
        out.append(
            f"**Tree cover with QBoost carries over about as well as AdaBoost.** Choosing {tree['weak_classifiers_selected']} of {tree['weak_classifiers_available']} stumps by QUBO gives "
            f"{tree['eurosat_test_accuracy']:.1f}% on EuroSAT forest-versus-rest (AdaBoost {tree['eurosat_test_accuracy_adaboost']:.1f}%) and {tree['berlin_agreement']:.0f}% agreement "
            f"with WorldCover tree cover on Berlin (AdaBoost {tree['berlin_agreement_adaboost']:.0f}%).")
    out += boosting_findings()
    std = load("hyperspectral/indian_pines_standard.json")
    if std:
        r, h, pub = std["results"], std["headline"], std["published"]
        out.append(
            f"**With engineered features, both classical and quantum-kernel models pass a published transformer on its own split.** On the standard Indian Pines sets "
            f"({std['protocol']['training_pixels']} training pixels), the SVM rises from {r['spectra/svm']['overall_accuracy']:.1f}% on spectra to "
            f"{h['classical']['overall_accuracy']:.1f}% with multi-scale context and morphological profiles, the tensor-train network reaches "
            f"{h['tensor_train']['overall_accuracy']:.1f}%, and the eight-qubit ZZ quantum kernel rises from {r['spectra/zz_pca']['overall_accuracy']:.1f}% to "
            f"{h['quantum_kernel']['overall_accuracy']:.1f}%. The published values on those sets are {pub['SVM']}% for an SVM, {pub['Vision transformer']}% for a vision transformer, "
            f"and {pub['SpectralFormer, 7 x 7 patches']}% for SpectralFormer. Caveats: the features use windows up to 27 pixels where SpectralFormer uses 7, "
            f"and the engineered features carry the result: the quantum kernel on eight of them "
            f"is {h['classical']['overall_accuracy'] - h['quantum_kernel']['overall_accuracy']:.1f} points below the SVM on all of them.")
        same = std.get("same_eight_inputs")
        if same:
            rivals = {k: v for k, v in same.items() if not k.startswith("Quantum")}
            best_rival = max(rivals, key=rivals.get)
            out.append(
                f"**On the same eight inputs the quantum kernel is competitive with classical models, not clearly better.** On the standard sets it scores "
                f"{same['Quantum kernel (ZZ)']:.1f}%; the best of five classical models tried on those inputs ({best_rival.lower()}) scores {rivals[best_rival]:.1f}%. "
                f"Under the random split a nearest-neighbour classifier matched it. The eight-qubit kernel is computed classically here, so this is a statement "
                f"about the shape of the kernel, not about quantum hardware.")
        out.append(
            f"**On spectra alone, what the eight qubits are fed decides the quantum result.** PCA inputs give the quantum kernel {r['spectra/zz_pca']['overall_accuracy']:.1f}%; "
            f"discriminant-analysis inputs give {r['spectra/zz_lda']['overall_accuracy']:.1f}%, and training the input scales on kernel-target alignment "
            f"{r['spectra/zz_aligned']['overall_accuracy']:.1f}%, level with the SVM on all 200 bands ({r['spectra/svm']['overall_accuracy']:.1f}%). "
            f"The classical RBF kernel gains the same way ({r['spectra/rbf_pca']['overall_accuracy']:.1f}% to {r['spectra/rbf_lda']['overall_accuracy']:.1f}%).")
    fi, fp = load("hyperspectral/indian_pines_features.json"), load("hyperspectral/pavia_u_features.json")
    if fi and fp:
        lad = lambda d, protocol, key: d["ladder"][protocol][key]["mean"]
        lev = lambda d, key: d["levers"]["blocks"][key]["mean"]
        out.append(
            f"**Under the random split, engineered features match the best published network.** With 10% training pixels the SVM on all features reaches "
            f"{lad(fi, 'random_10', 'morphology/svm'):.1f}% on Indian Pines and {lad(fp, 'random_10', 'morphology/svm'):.1f}% on Pavia University "
            f"(published HybridSN: {fi['published']['HybridSN, 10% training']}% and {fp['published']['HybridSN, 10% training']}%); the quantum kernel on eight PCA inputs reaches "
            f"{lad(fi, 'random_10', 'morphology/zz_pca'):.1f}% and {lad(fp, 'random_10', 'morphology/zz_pca'):.1f}%.")
        def held(d):
            entries = {k: v["mean"] for k, v in d["ladder"]["blocks"].items()}
            entries.update({k: v["mean"] for k, v in d["levers"]["blocks"].items()})
            return entries
        hp, hi = held(fp), held(fi)
        out.append(
            f"**With discriminant inputs the eight-qubit kernel reaches the same level.** Under the random split the ZZ quantum kernel on eight discriminant-analysis "
            f"inputs of the engineered features scores {lad(fp, 'random_10', 'morphology/zz_lda'):.1f}% on Pavia University, against {lad(fp, 'random_10', 'morphology/rbf_lda'):.1f}% "
            f"for the RBF kernel on the same inputs and {lad(fp, 'random_10', 'morphology/svm'):.1f}% for the SVM on all features.")
        nested = load("hyperspectral/pavia_nested.json")
        nested_note = (" (a fully nested re-tuning, which refits every preprocessing step inside the validation folds, gives "
                       + pm(nested["protocols"]["blocks"]["summary"]) + "%, the safer figure)") if nested else ""
        out.append(
            f"**The original large-window study helps Pavia University but not Indian Pines.** On Pavia University the SVM goes from {hp['spectra/svm']:.1f}% on spectra to "
            f"{hp['morphology/svm']:.1f}% on all features; an RBF kernel on eight discriminant inputs with the unseen region's statistics aligned to the training region reaches "
            f"{hp['coral/rbf_lda']:.1f}%, the best held-out result{nested_note}, and the quantum kernel with alignment-trained scales reaches {hp['morphology/zz_aligned']:.1f}%. "
            f"The spread over training draws is large there (5 to 9 points). On Indian Pines, where blocks are about 14 pixels wide, no configuration in that study beats the SVM on "
            f"spectra ({hi['spectra/svm']:.1f}%); with all features it falls to {hi['morphology/svm']:.1f}%.")
    local = load('hyperspectral/indian_pines_local_context.json')
    if local:
        d = local['protocols']['blocks']
        out.append(f"**Small neighbourhoods improve Indian Pines held-out accuracy.** Training-only selection reaches "
                   f"{pm(d['selected_score'])}% against {pm(d['baseline_score'])}% for the reproduced spectral SVM, "
                   f"a paired change of {pm(d['paired_delta'])} percentage points over three draws. "
                   "All draws select 3×3 averages using block-grouped validation; this remains a single fixed scene partition.")
    pavia = load("hyperspectral/pavia_u.json")
    if pavia:
        m = pavia["methods"]
        oa = lambda key, split="held_out": m[key][split]["overall_accuracy"]["mean"]
        gaps = [oa(k, "in_region") - oa(k) for k in m]
        out.append(
            f"**Where the test pixels are matters more than which model is used.** On Pavia University the tuned all-bands SVM scores "
            f"{oa('svm_all_bands', 'in_region'):.1f}% on unseen pixels inside the training blocks and {oa('svm_all_bands'):.1f}% on blocks it never saw. "
            f"Across the {len(m)} methods the drop averages {sum(gaps) / len(gaps):.0f} points. The spread between methods on held-out blocks "
            f"({min(oa(k) for k in m):.0f}% to {max(oa(k) for k in m):.0f}%) is smaller than that.")
        out.append(
            f"**Quantum kernels: entanglement did not help.** The fidelity kernel without entanglement ({oa('quantum_kernel_product'):.1f}%) matches the "
            f"classical RBF kernel on the same eight features ({oa('svm_reduced'):.1f}%); the entangling ZZ feature map is lower ({oa('quantum_kernel_zz'):.1f}%).")
        pines = load("hyperspectral/indian_pines.json")
        if pines:
            q = lambda key: pines["methods"][key]["held_out"]["overall_accuracy"]["mean"]
            out[-1] += (f" Indian Pines gives the same ordering: {q('quantum_kernel_product'):.1f}%, {q('svm_reduced'):.1f}%, and {q('quantum_kernel_zz'):.1f}%."
                        f" There the all-bands SVM is best ({q('svm_all_bands'):.1f}%), ahead of every model restricted to eight features.")
        out.append(
            f"**Circuit models sit at parity with small classical models.** The eight-qubit circuit classifier reaches {oa('circuit_classifier'):.1f}% against "
            f"{oa('mlp_reduced'):.1f}% for an MLP with the same number of parameters, a difference inside the spread over training draws. "
            f"The quantum extreme-learning read-out reaches {oa('quantum_extreme_learning'):.1f}%; random Fourier features of the same width reach "
            f"{m['quantum_extreme_learning']['classical_control_held_out']['overall_accuracy']['mean']:.1f}%.")
        out.append(
            f"**The annealing formulations reproduce their classical counterparts, no more.** SVMs trained as QUBOs score {oa('qubo_svm_ensemble'):.1f}% "
            f"against {m['qubo_svm_ensemble']['classical_control_held_out']['overall_accuracy']['mean']:.1f}% for an exact solver on the same subsets; "
            f"QBoost scores {oa('qboost'):.1f}% against {m['qboost']['classical_control_held_out']['overall_accuracy']['mean']:.1f}% for AdaBoost.")
    bp, bi = load("hyperspectral/pavia_u_best.json"), load("hyperspectral/indian_pines_best.json")
    if bp and bi:
        acc = lambda d, protocol, variant, model: d["accuracy"]["overall_accuracy"][protocol][variant][model]["mean"]
        pub = lambda d, key: d["accuracy"]["published"][key]
        out.append(
            f"**Under the literature's protocol the results reach the published range.** With 10% random training pixels and spatial-spectral "
            f"features, the SVM reaches {acc(bp, 'random_10', 'spatial', 'svm'):.1f}% on Pavia University and {acc(bi, 'random_10', 'spatial', 'svm'):.1f}% on Indian Pines, "
            f"and the eight-qubit ZZ quantum kernel {acc(bp, 'random_10', 'spatial', 'zz'):.1f}% and {acc(bi, 'random_10', 'spatial', 'zz'):.1f}%. "
            f"Published values at that training fraction: 2D-CNN {pub(bp, '2D-CNN, 10% training')} and {pub(bi, '2D-CNN, 10% training')}, "
            f"3D-CNN {pub(bp, '3D-CNN, 10% training')} and {pub(bi, '3D-CNN, 10% training')}, HybridSN {pub(bp, 'HybridSN, 10% training')} and {pub(bi, 'HybridSN, 10% training')}. "
            f"The pixel-wise SVM with 30% training reaches {bp['accuracy']['svm_30_percent_random']['mean']:.1f}% and {bi['accuracy']['svm_30_percent_random']['mean']:.1f}% "
            f"against the published {pub(bp, 'SVM, 30% training')} and {pub(bi, 'SVM, 30% training')}. The best published network stays ahead of everything here, "
            f"by {pub(bp, 'HybridSN, 10% training') - acc(bp, 'random_10', 'spatial', 'svm'):.1f} points on Pavia University and "
            f"{pub(bi, 'HybridSN, 10% training') - acc(bi, 'random_10', 'spatial', 'svm'):.1f} on Indian Pines.")
        out.append(
            f"**The feature set matters far more than the model family, and the quantum kernel never separates from the classical one on the same inputs.** "
            f"Spatial-spectral features lift the classical RBF kernel on eight inputs from {acc(bp, 'random_10', 'spectral', 'rbf8'):.1f}% to {acc(bp, 'random_10', 'spatial', 'rbf8'):.1f}% "
            f"on Pavia University, and the ZZ quantum kernel from {acc(bp, 'random_10', 'spectral', 'zz'):.1f}% to {acc(bp, 'random_10', 'spatial', 'zz'):.1f}%. "
            f"On held-out blocks the same features give {acc(bp, 'blocks', 'spatial', 'svm'):.1f}% at best: accuracy near 99% under the random split does not carry over to unseen ground.")
        tp, ti = bp["theory"], bi["theory"]
        g = lambda th, kernel: " and ".join(f"{r['geometric_difference_vs_rbf']:.1f}" for r in th["kernels"] if r["kernel"] == kernel)
        e = lambda th, side, key: th["engineered_labels"][side][key]["mean"]
        out.append(
            f"**Theory predicts the outcome before any test label is seen.** Kernel-target alignment ranks the kernels as their accuracy does "
            f"(rank correlation {tp['alignment_accuracy_rank_correlation']:.2f} on Pavia University, {ti['alignment_accuracy_rank_correlation']:.2f} on Indian Pines). "
            f"The geometric difference of Huang et al. between the entanglement-free quantum kernel and the RBF kernel is {g(tp, 'product')} "
            f"(Pavia University) against a ceiling near {tp['sqrt_training_size']:.0f}: a classical kernel is guaranteed to match it, and it does. "
            f"For the ZZ kernel it is {g(tp, 'zz')}, so a gap is possible in principle.")
        out.append(
            f"**A quantum kernel does win, on labels built for it.** Keeping the same 600 pixels and replacing the labels by the direction along which "
            f"the two kernels differ most, the ZZ quantum kernel scores {e(tp, 'quantum', 'quantum_kernel_accuracy'):.0f}% against {e(tp, 'quantum', 'classical_kernel_accuracy'):.0f}% "
            f"for the RBF kernel on Pavia University ({e(ti, 'quantum', 'quantum_kernel_accuracy'):.0f}% against {e(ti, 'quantum', 'classical_kernel_accuracy'):.0f}% on Indian Pines). "
            f"On the real land-cover labels of those pixels it scores {tp['real_labels_same_600_pixels']['quantum_kernel_accuracy']['mean']:.0f}% against "
            f"{tp['real_labels_same_600_pixels']['classical_kernel_accuracy']['mean']:.0f}%. This is the small-scale demonstration theory allows: "
            f"an advantage exists for some labelling of these pixels, and land cover is not that labelling.")
        low_p, low_i = bp["low_data"]["held_out_accuracy"], bi["low_data"]["held_out_accuracy"]
        out.append(
            f"**Few labels do not favour the small models consistently.** With 5 training pixels per class the rank-1 tensor-train network leads on Pavia University "
            f"({low_p['Tensor-train MLP, rank 1'][0]:.1f}% against {low_p['SVM (RBF), all bands'][0]:.1f}% for the SVM) but trails on Indian Pines "
            f"({low_i['Tensor-train MLP, rank 1'][0]:.1f}% against {low_i['SVM (RBF), all bands'][0]:.1f}%); the 153-parameter circuit classifier is last on both "
            f"({low_p['Circuit classifier'][0]:.1f}% and {low_i['Circuit classifier'][0]:.1f}%).")
    ex = load("hyperspectral/pavia_u_experiments.json")
    if ex:
        k, b, t = ex["kernels"]["kernel_value_std"], ex["bands"], ex["tensor_train"]
        zz = k["ZZ feature map, unscaled features"]
        i12 = b["bands_kept"].index(12)
        acc = b["held_out_accuracy"]
        out.append(
            f"**Kernel values concentrate.** The spread of ZZ-kernel values between pixels falls from {zz[0]:.2f} at {k['qubits'][0]} qubits to "
            f"{zz[-1]:.4f} at {k['qubits'][-1]} qubits, the exponential concentration predicted by Thanasilp et al.; the product feature map decays far more slowly.")
        out.append(
            f"**Band selection: the redundancy term is what matters, not the solver.** With 12 bands, the QUBO ({acc['QUBO (simulated annealing)'][i12]:.1f}%) "
            f"and greedy mRMR ({acc['Greedy mRMR'][i12]:.1f}%) both beat the 12 most relevant bands ({acc['Top-k relevance'][i12]:.1f}%), which cluster in one "
            f"part of the spectrum. Random bands do as well ({acc['Random bands'][i12]:.1f}%).")
        out.append(
            f"**Tensor trains compress.** A rank-1 tensor-train layer with {t['tensor_train']['first_layer_parameters'][0]} parameters reaches "
            f"{t['tensor_train']['held_out_accuracy'][0]:.1f}%; a dense layer with {t['dense']['first_layer_parameters'][0]} parameters reaches "
            f"{t['dense']['held_out_accuracy'][0]:.1f}%, and the full {t['dense']['first_layer_parameters'][-1]:,}-parameter layer {t['dense']['held_out_accuracy'][-1]:.1f}%.")
    un = load("hyperspectral/unmixing.json")
    if un:
        u = un["metrics"]
        out.append(
            f"**Unmixing: the encoding, not the solver, sets the error.** Simulated annealing finds the exact QUBO optimum for "
            f"{100 * u['pixels_where_annealing_reached_the_optimum']:.0f}% of pixels, yet the abundance error ({u['abundance_rmse_simulated_annealing']:.3f}) "
            f"is well above classical constrained least squares ({u['abundance_rmse_fully_constrained_least_squares']:.3f}) because abundances are held to 4 bits.")
    carl, res, da, tt = (load(f"climate/{n}.json") for n in ("carleman_burgers", "reservoir_lorenz", "annealing_4dvar_lorenz96", "tensor_train_flow"))
    if carl:
        c = carl["metrics"]
        out.append(
            f"**Carleman linearization converges only while dissipation holds.** At R = {c['weak']['R']:.2f} the error falls by a factor of about "
            f"{1 / c['weak']['mean_error_ratio_per_order']:.0f} per truncation order; at R = {c['paper']['R']:.0f} it only halves; at R = {c['low_viscosity']['R']:.0f} it grows.")
    if res:
        v = res["metrics"]["test_valid_time_lyapunov_times"]
        shots = res["metrics"]["quantum_reservoir_finite_shots_seed0"]["results"][0]
        out.append(
            f"**Quantum reservoir forecasting matches a classical reservoir, with exact expectation values.** Valid prediction time on held-out Lorenz-63 "
            f"segments is {v['quantum_reservoir']['median']:.1f} Lyapunov times against {v['echo_state_network']['median']:.1f} for an echo state network "
            f"of the same size. With {shots['shots_per_measurement_setting']:,} shots per measurement it falls to {shots['valid_time_mean']:.1f}.")
    dynamics = load('climate/polynomial_lorenz.json')
    if dynamics:
        out.append(f"**A learned quadratic dynamics control exceeds both reservoirs on noiseless Lorenz-63.** "
                   f"All forecasts stay valid through the {dynamics['horizon_lyapunov_times']:.2f}-Lyapunov-time horizon "
                   "over three training draws. This is a lower bound, with a quadratic dynamics prior and an RK4 "
                   "integrator matched to the generator; it is not evidence for noisy or partially observed climate systems.")
    if da:
        d = da["metrics"]
        out.append(
            f"**Data assimilation as a QUBO reaches the classical analysis.** On 40-variable Lorenz-96 the QUBO solution has analysis RMSE "
            f"{d['qubo_signed']['analysis_rmse_mean']:.3f} against {d['lbfgs']['analysis_rmse_mean']:.3f} for L-BFGS, using {d['qubo_signed']['total_bits']} binary variables.")
    if tt:
        f = tt["metrics"]
        i = f["bond_dimensions"].index(64)
        out.append(
            f"**Tensor-train compression of turbulence is real but modest at this size.** At bond dimension 64 a 256 × 256 vorticity field is rebuilt with "
            f"{100 * f['turbulence']['relative_error_by_bond_dimension'][i]:.1f}% error from {f['turbulence']['compression_ratio_by_bond_dimension'][i]:.1f}× fewer numbers; "
            f"a coarser grid with the same storage is more accurate on this field.")
    return out


def local_context():
    data = load('hyperspectral/indian_pines_local_context.json')
    if not data:
        return []
    lines = ['## Indian Pines: small neighbourhoods with training-only selection', '',
             'A classical SVM selects raw spectra, 3×3 averages, 5×5 averages, or spectra plus adjacent-band differences. '
             'Feature choice and SVM parameters use three-fold training-only validation. Held-out experiments use block-grouped '
             'validation; random-pixel experiments use stratified validation. Scaling is fitted separately in each fold. '
             'Spatial averages never cross a block boundary in the held-out protocol. All six configurations are selected '
             'and saved before test evaluation. The control reproduces the original spectral SVM tuning.', '']
    lines += table(['Protocol', 'Original spectral SVM OA (%)', 'Selected local SVM OA (%)', 'Paired change (points)'], [
        [protocol, pm(d['baseline_score']), pm(d['selected_score']), pm(d['paired_delta'])]
        for protocol, d in data['protocols'].items()])
    lines += ['Mean ± population standard deviation over three training draws. '
              'Blocks use nine classes; random_10 uses sixteen classes and 10% training (minimum five per class). '
              'The random protocol permits overlapping spatial neighbourhoods. The existing block partition was chosen '
              'using label counts and is retained for comparability; these are repeated draws on one partition, '
              'not evidence of generalization to independent scenes. This experiment changes both features and validation, '
              'so it does not isolate their individual effects. No quantum advantage is tested.', '']
    lines += table(['Protocol', 'Draw', 'Selected features', 'Validation OA (%)', 'Test OA (%)'], [
        [protocol, r['seed'], r['selected'], f"{r['validation_accuracy']:.1f}", f"{r['selected_score']['overall_accuracy']:.1f}"]
        for protocol, d in data['protocols'].items() for r in d['runs']])
    lines += ['The selected model is drawn with the others in the Indian Pines feature table, lever chart, and error maps above.', '']
    return lines


def broader_followups():
    lines = ['## Further tests: ensembles, more kernel inputs, and learned dynamics', '']
    ensemble = load('hyperspectral/pavia_ensemble.json')
    if ensemble:
        lines += ['### Pavia: a bootstrap ensemble did not improve the original model', '',
                  'Five equally weighted members use the same labeled pixels: the original CORAL/LDA SVM and four '
                  'class-stratified bootstrap fits. The engineered features and CORAL transform are shared; LDA and '
                  'angle ranges are refitted in each bootstrap. SVM parameters come from the original training-only '
                  'search. This retains its limitation that LDA is fitted before inner SVM CV. The ensemble rule '
                  'was fixed before evaluation; no failed runs are omitted.', '']
        lines += table(['Protocol', 'Original OA (%)', 'Ensemble OA (%)', 'Paired change (points)'], [
            [p, pm(d['baseline']), pm(d['ensemble']), pm(d['paired_delta'])]
            for p,d in ensemble['protocols'].items()])
        lines += ['Mean ± population standard deviation over three training draws. '
                  'The held-out experiment retains the existing fixed partition and uses unlabeled target statistics for CORAL.', '']
        lines += ['The ensemble is drawn in the Pavia University lever chart and error maps above.', '']
    block = load('hyperspectral/block_kernel.json')
    if block:
        lines += ['### Indian Pines: 32 inputs through four separate eight-qubit kernels', '',
                  'The new kernel averages four ZZ fidelity kernels on consecutive blocks of eight PCA inputs. '
                  'Each block is simulated exactly; there is no entanglement between blocks and no quantum hardware. '
                  'Averaging preserves positive semidefiniteness and avoids multiplying all four fidelities. '
                  'Feature scale and SVM regularization are chosen on training-only CV. Controls include an eight-input '
                  'ZZ kernel and RBF kernels on the same 32 inputs, with and without angle-range clipping.', '']
        names = {'zz_8': 'ZZ, 8 inputs', 'zz_32_additive': 'Additive ZZ, 32 inputs',
                 'rbf_32_clipped': 'RBF, 32 clipped inputs', 'rbf_32_unclipped': 'RBF, 32 unclipped inputs'}
        lines += table(['Model', 'Standard sets OA (%)', 'Held-out blocks OA (%)', 'Random 10% OA (%)'], [
            [label] + [pm(block['protocols'][p]['summary'][key]) for p in ('standard','blocks','random_10')]
            for key,label in names.items()])
        lines += ['One deterministic standard-set run; three training draws for each other protocol. '
                  'Standard and random protocols have 16 classes; held-out blocks have nine. '
                  'Unsupervised features, PCA and ranges are fitted on all training pixels before inner CV, '
                  'so inner validation is not fully nested. No test labels enter tuning. Pixel-wise CV matches the '
                  'original kernel experiment; it does not mimic geographic shift. Random and standard spatial windows overlap.', '']
        lines += ['Both 32-input results are drawn in the standard-set bar chart above.', '']
    dynamics = load('climate/polynomial_lorenz.json')
    if dynamics:
        q = dynamics['existing_baselines']['quantum_reservoir']['median']
        e = dynamics['existing_baselines']['echo_state_network']['median']
        lines += ['### Lorenz: a stronger classical dynamics control', '',
                  'Fit a 30-coefficient quadratic vector field to observed training transitions through a four-substep '
                  'RK4 integrator. No Lorenz coefficients or right-hand-side evaluations are supplied to fitting. '
                  'The polynomial degree and integration scheme are fixed in advance. Evaluation uses the original '
                  'trajectory, normalization, held-out starts, error threshold, and horizon.', '']
        lines += table(['Model', 'Mean valid forecast duration (Lyapunov times)'], [
            ['Original quantum reservoir (median across five reservoir seeds)', f'{q:.2f}'],
            ['Original echo-state network (median across five reservoir seeds)', f'{e:.2f}'],
            ['Learned quadratic dynamics (three 80% training-transition draws)', f">= {dynamics['valid_time']['mean']:.2f}"]])
        lines += [f"All held-out forecasts in all three draws remain valid through the {dynamics['horizon_lyapunov_times']:.3f}-Lyapunov-time "
                  'evaluation horizon, so the duration is a lower bound, not a measured failure time. '
                  'This is a noiseless, fully observed three-dimensional system with a quadratic dynamics prior and an '
                  'integrator matched to the data generator. It does not establish a gain on noisy observations or '
                  'general climate modeling. Training draws reuse one trajectory; reservoir seed variation measures '
                  'a different source of uncertainty.', '']
        lines += ['Its forecast is drawn with the two reservoirs in the Lorenz-63 forecast figure above.', '']
    return lines


def scalable_followups():
    lines = ['## Full-input quantum kernels and stricter spatial tuning', '']
    high = load('hyperspectral/full_input_kernel.json')
    if high:
        old = load('hyperspectral/indian_pines_standard.json')
        s = high['protocols']['standard']['summary']
        gap = s['chain']['mean'] - old['headline']['quantum_kernel']['overall_accuracy']
        lines += ['### Indian Pines: removing the eight-input bottleneck', '',
                  f"The exact entangling-chain kernel reaches {s['chain']['mean']:.2f}% on the fixed standard sets, "
                  f"a {gap:.2f}-point increase over the original eight-input ZZ headline "
                  f"({old['headline']['quantum_kernel']['overall_accuracy']:.2f}%). This changes the feature map as well "
                  'as its input dimension; it does not isolate feature count. The product kernel and matched classical '
                  'controls reach essentially the same level. No quantum advantage is established.', '',
                  'The feature state is H on every wire followed by diagonal single-wire Z phases and, for the chain, '
                  'nearest-neighbour ZZ phases. A two-state transfer recurrence evaluates its fidelity exactly in '
                  'linear time per input dimension and pixel pair; the product case reduces to a product of squared '
                  'cosines. This is an efficiently classically simulable family, not a large full-state simulation.', '']
        labels = {'product': 'Exact product-state kernel', 'chain': 'Exact entangling-chain kernel',
                  'rbf': 'RBF, identical inputs', 'rbf_pairs': 'RBF, inputs plus matching adjacent products'}
        lines += table(['Model', 'Standard sets OA (%)', 'Held-out blocks OA (%)', 'Random 10% OA (%)'], [
            [label] + [pm(high['protocols'][p]['summary'][m]) for p in ('standard','blocks','random_10')]
            for m,label in labels.items()])
        dimensions = {p:d['runs'][0]['dimensions'] for p,d in high['protocols'].items()}
        lines += [f"Standard/random runs use all {dimensions['standard']} engineered features; held-out runs use "
                  f"all {dimensions['blocks']} spectral bands averaged in 3×3 windows confined to individual blocks. "
                  'The latter choice follows the preceding training-only local-context selection. Every control receives '
                  'the identical inputs. Scaling is fitted inside each CV fold; held-out tuning groups whole blocks. '
                  'Standard/random engineered PCA is fitted on the training set before CV, so that part of tuning is '
                  'not fully nested. The standard run is deterministic; other protocols use three training draws. '
                  'These remain previously examined scenes and partitions, not independent confirmation.', '']
        lines += ['These kernels are drawn in the standard-set bar chart and maps, and in the Indian Pines feature table, lever chart, and error maps above.', '']
    nested = load('hyperspectral/pavia_nested.json')
    baseline = load('hyperspectral/pavia_ensemble.json')
    if nested:
        lines += ['### Pavia: fully nested spatial tuning did not beat the earlier best', '',
                  'Inner folds refit PCA, spatial features, scaling, discriminant reduction, and CORAL from their '
                  'own training pixels and unlabeled domains. Three separate spatial masks keep source, validation, '
                  'and outer-test windows apart. The search covers zero, half and full alignment, three LDA '
                  'shrinkages, clipped/unclipped inputs, and SVM parameters. Random-split tuning uses at most 100 '
                  'pixels/class; the final fit uses the full 10% training set.', '']
        lines += table(['Protocol', 'Original CORAL/LDA OA (%)', 'Nested selection OA (%)'], [
            [p, pm(baseline['protocols'][p]['baseline']) if baseline else '', pm(d['summary'])]
            for p,d in nested['protocols'].items()])
        lines += ['Mean ± population standard deviation over three training draws. Improved tuning discipline '
                  'does not guarantee higher test accuracy; this negative result is retained.', '']
        lines += ['The nested result is drawn in the Pavia University lever chart and error maps above.', '']
    eo = load('eo/full_input_kernel.json')
    if eo:
        lines += ['### EuroSAT and Berlin: a full-backbone product-state kernel', '',
                  f"All {eo['dimensions']} frozen ResNet18 inputs feed a product-state quantum feature map. Its "
                  f"pairwise kernel is exact, but the classifier uses an approximate {eo['landmarks']}-landmark "
                  'Nyström representation and a ridge readout. The RBF control uses the same inputs, landmarks, '
                  'validation split and tuning budget. Hyperparameters use only a held-out portion of EuroSAT '
                  'training data; scaling and landmarks are refitted on the full training set before evaluation. '
                  'Berlin is never used for tuning.', '']
        lines += table(['Model', 'EuroSAT accuracy (%)', 'Berlin balanced agreement (%)'], [
            [name, pm(eo['models'][key]['eurosat_accuracy']), pm(eo['models'][key]['berlin_balanced_agreement'])]
            for key,name in [('logistic','Reproduced logistic baseline'),('product','Full-input product kernel, Nyström'),('rbf','Matched RBF, Nyström')]])
        lines += ['Kernel rows summarize three landmark draws on one fixed split; logistic regression is deterministic. '
                  'This uses all training labels, whereas the original eight-input EuroSAT kernel used a subset, '
                  'so changes cannot be attributed solely to input dimension. Berlin measures agreement with coarse '
                  'WorldCover groups, with few minority-group reference patches, not contemporary ground-truth accuracy. '
                  'The quantum feature map is separable and efficiently classically evaluable.', '']
        lines += ['Both kernels are drawn with the other models in the Berlin maps and the summary chart above.', '']
    return lines


def literature_followups():
    lines = []
    bilateral = load('hyperspectral/indian_pines_bilateral_vote.json')
    projected = load('hyperspectral/indian_pines_projected.json')
    partitions = load('hyperspectral/indian_pines_bilateral_partitions.json')
    if not (bilateral or projected or partitions):
        return lines
    lines += ['## General ML and QML follow-ups', '']
    if bilateral:
        lines += ['### Edge-aware spatial voting', '',
                  'Inspired by [bilateral filtering](https://vision.soe.ucsc.edu/node/77) (Tomasi and Manduchi, 1998), '
                  'each pixel aggregates SVM predictions from nearby pixels using spatial distance and spectral similarity. '
                  'The method uses unlabeled target-region pixels but no target labels; block predictions are never mixed '
                  'with other blocks. The original SVM settings were selected on the same inner folds, and the '
                  'voting parameters are then chosen on those folds, so the reported inner validation accuracy is optimistic. '
                  'The outer test scores were not used to select parameters.', '']
        lines += table(['Protocol', 'Original SVM OA (%)', 'Edge-aware voting OA (%)', 'Paired change (points)'], [
            [p, f"{d['summary']['baseline_mean']:.2f} ± {d['summary']['baseline_std']:.2f}",
             f"{d['summary']['selected_mean']:.2f} ± {d['summary']['selected_std']:.2f}",
             f"{d['summary']['paired_delta_mean']:.2f} ± {d['summary']['paired_delta_std']:.2f}"]
            for p,d in bilateral['protocols'].items()])
        lines += table(['Protocol', 'Original SVM mean per-class accuracy (%)', 'Voting mean per-class accuracy (%)'], [
            [p, f"{sum(r['baseline']['average_accuracy'] for r in d['runs']) / len(d['runs']):.2f}",
             f"{sum(r['selected']['average_accuracy'] for r in d['runs']) / len(d['runs']):.2f}"]
            for p,d in bilateral['protocols'].items()])
        lines += ['Mean ± population standard deviation over three labeled-pixel draws. The random protocol allows '
                  'overlapping neighborhoods and should not be interpreted as an independent-ground test. '
                  'Mean per-class accuracy can move differently from overall accuracy when rare classes are smoothed away. '
                  'The held-out partition and scene have been examined before; an independent scene is needed to '
                  'confirm transfer.', '']
    if partitions:
        lines += ['### Three additional block partitions', '',
                  'The same training-only procedure is repeated for three predeclared 30/70 spatial partitions, '
                  'with three labeled-pixel draws per partition. Partition eligibility uses label counts to ensure '
                  'each of the same nine classes has at least 100 labeled pixels on each side; no model scores are '
                  'used to choose partitions. Feature, SVM, and filter choices use grouped training folds. '
                  'Training folds are reused for the two-stage feature and filter selection, so their internal '
                  'scores can be optimistic. The outer test labels never select the model.', '']
        lines += table(['Partition seed', 'SVM OA (%)', 'Voting OA (%)', 'Paired change (points)',
                        'SVM mean class accuracy (%)', 'Voting mean class accuracy (%)'], [
            [p, f"{d['summary']['baseline_mean']:.2f} ± {d['summary']['baseline_std']:.2f}",
             f"{d['summary']['selected_mean']:.2f} ± {d['summary']['selected_std']:.2f}",
             f"{d['summary']['paired_delta_mean']:.2f} ± {d['summary']['paired_delta_std']:.2f}",
             f"{sum(r['baseline']['average_accuracy'] for r in d['runs'])/len(d['runs']):.2f}",
             f"{sum(r['selected']['average_accuracy'] for r in d['runs'])/len(d['runs']):.2f}"]
            for p,d in partitions['partitions'].items()])
        lines += ['The partitions overlap each other and the earlier split within the same image; they are not independent '
                  'scenes. Filtering uses all unlabeled pixels inside each held-out block, including pixels outside '
                  'the nine scored classes. Some selected SVM gamma values remain at the edge of the expanded grid.', '']
    if projected:
        lines += ['### Projected quantum kernels and shot sensitivity', '',
                  'Following the projected-kernel idea of [Huang et al. (2021)](https://www.nature.com/articles/s41467-021-22539-9), '
                  'an RBF kernel operates on the X and Y expectation values of each qubit rather than global fidelity. '
                  'The circuit is the repository’s diagonal nearest-neighbor chain, with exact local expectations '
                  'computed by a verified classical formula. This is a classically efficient circuit family and '
                  'does not demonstrate quantum advantage. The product projection removes the ZZ couplings; '
                  'the RBF control uses the same original features and a second RBF control also includes '
                  'adjacent feature products. Every model uses the same C and kernel-width grid; projected models '
                  'also tune encoding scale. All feature PCA and standardization are refitted in each inner fold.', '']
        labels = {'raw_rbf':'RBF, same inputs', 'polynomial_rbf':'RBF, inputs and adjacent products',
                  'product_projection':'Projected product kernel', 'chain_projection':'Projected chain kernel'}
        lines += table(['Model', 'Held-out blocks OA (%)', 'Random 10% OA (%)', 'Standard sets OA (%)'], [
            [name]+[pm(projected['protocols'][p]['summary'][key]) for p in ('blocks','random_10','standard')]
            for key,name in labels.items()])
        lines += table(['Model', 'Held-out mean per-class accuracy (%)', 'Random mean per-class accuracy (%)', 'Standard mean per-class accuracy (%)'], [
            [name]+[f"{projected['protocols'][p]['summary'][key]['average_accuracy_mean']:.2f}"
                    for p in ('blocks','random_10','standard')]
            for key,name in labels.items()])
        lines += ['Three draws for held-out and random protocols; one fixed standard set. The 3×3 block features '
                  'use 200 averaged spectral bands. Random/standard experiments use engineered features and allow '
                  'overlapping spatial neighborhoods. The saved JSON also contains mean per-class accuracy. '
                  'The fixed partition was selected using labels and previously examined; these results are exploratory. '
                  'Some optimum parameters may lie at the limits of the search grid; selected values are saved in JSON.', '']
        lines += table(['Shots per X/Y observable', 'Held-out blocks OA (%)', 'Random 10% OA (%)', 'Standard sets OA (%)'], [
            [shots]+[pm(projected['protocols'][p]['shot_summary'][shots]) for p in ('blocks','random_10','standard')]
            for shots in ('100','1000','10000')])
        lines += ['Shot rows use the noiseless-selected chain parameters and simulate independent binomial estimates '
                  'of each X/Y observable, on both training and test features, with three measurement draws per '
                  'training draw. These are per-observable shot counts, not a shared-shot hardware simulation; '
                  'noise, gate errors, and correlations are not modeled.', '']
    return lines


def adaptation_followups():
    shift = load('hyperspectral/pavia_label_shift.json')
    selftrain = load('hyperspectral/indian_pines_self_training.json')
    shot = load('hyperspectral/indian_pines_shot_aware.json')
    transfer = load('hyperspectral/pavia_bilateral_transfer.json')
    transfer_random = load('hyperspectral/pavia_bilateral_random.json')
    salinas = load('hyperspectral/salinas_transfer.json')
    if not any((shift, selftrain, shot, transfer, transfer_random, salinas)):
        return []
    lines = ['## Adaptation and shot-aware follow-ups', '']
    if salinas:
        lines += ['### Salinas: spatial voting and self-training on a new scene', '',
                  'This Salinas scene had not informed development of the voting method. All six '
                  'training-only selections were recorded before the outer test scores were computed. '
                  'The SVM and feature choice, voting parameters, and pseudo-label cap are selected '
                  'sequentially using the same training folds; no target labels are used for those choices. '
                  'Self-training has a no-adaptation option and sees unlabeled target pixels including '
                  'background. Each row is a mean ± population standard deviation over three training draws.', '']
        lines += table(['Protocol', 'Metric', 'SVM', 'With voting', 'Selected self-training', 'Voting − SVM'], [
            [protocol, label, *[f"{s[k]['mean']:.2f} ± {s[k]['std']:.2f}"
                                for k in ('svm', 'voting', 'self_training', 'voting_minus_svm')]]
            for protocol, d in salinas['protocols'].items()
            for metric, label in [('overall_accuracy', 'Overall accuracy (%)'),
                                  ('average_accuracy', 'Mean per-class accuracy (%)')]
            for s in [d['summary'][metric]]])
        held = salinas['protocols']['blocks']
        class_deltas = [sum(run['voting']['per_class_accuracy'][i] - run['svm']['per_class_accuracy'][i]
                            for run in held['runs']) / len(held['runs'])
                        for i in range(len(held['classes']))]
        worse = [f"{name} ({delta:+.2f} points)" for name, delta in zip(held['classes'], class_deltas)
                 if delta < -0.005]
        if worse:
            lines += ['Held-out voting decreased mean recall for ' + ', '.join(worse) + '.', '']
        lines += ['All six validation choices selected no pseudo-labels, so self-training equals the voting '
                  'baseline in this experiment. Salinas is one new scene, not a set of independent test '
                  'acquisitions; all three held-out draws share a single spatial partition. The partition and '
                  'class eligibility use label counts from the whole scene, and the random protocol has '
                  'overlapping train/test neighborhoods. Reusing folds for sequential choices can make inner '
                  'validation optimistic; one held-out and one random SVM choice hit the C-grid boundary. '
                  'Data: [Salinas archive](https://doi.org/10.5281/zenodo.15771735), NASA/JPL AVIRIS; '
                  'the archive credits NASA as the original source.', '']
        lines += ['Visual results: ' + link('held-out predictions', 'hyperspectral/salinas_blocks_maps.png') + ', '
                  + link('held-out errors', 'hyperspectral/salinas_blocks_errors.png') + ', '
                  + link('held-out error overlay', 'hyperspectral/salinas_blocks_errors_overlay.jpg') + ', '
                  + link('random-split predictions', 'hyperspectral/salinas_random_10_maps.png') + ', '
                  + link('random-split errors', 'hyperspectral/salinas_random_10_errors.png') + ', and '
                  + link('random-split error overlay', 'hyperspectral/salinas_random_10_errors_overlay.jpg') + '.', '']
    if transfer:
        lines += ['### Pavia: transfer of edge-aware voting', '',
                  'The edge-aware SVM experiment uses block-grouped training folds for held-out blocks and '
                  'stratified pixel folds for the random split to choose features, SVM, and spatial voting '
                  'settings on Pavia. Inference uses unlabeled pixels throughout the target region, without '
                  'target labels. The same folds are reused for model and filter selection, '
                  'so inner validation is optimistic. A preliminary test score from the first draw was observed '
                  'before widening the validation search, making the final experiment exploratory.', '']
        transfers = [('Held-out blocks', transfer)]
        if transfer_random:
            transfers.append(('Random 10%', transfer_random))
        lines += table(['Protocol', 'Metric', 'Paired SVM', 'With edge-aware voting', 'Paired change'], [
            [protocol, label, f"{v['baseline_mean']:.2f} ± {v['baseline_std']:.2f}",
             f"{v['selected_mean']:.2f} ± {v['selected_std']:.2f}",
             f"{v['paired_delta_mean']:.2f} ± {v['paired_delta_std']:.2f}"]
            for protocol, experiment in transfers
            for key,label in [('overall_accuracy','Overall accuracy (%)'),('average_accuracy','Mean per-class accuracy (%)')]
            for v in [experiment['summary'][key]]])
        lines += ['Mean ± population standard deviation over three training draws. The held-out partition '
                  'was selected using class counts; random train and test neighbourhoods overlap. The random '
                  'protocol selects using at most 100 training pixels per class in each fold, then trains on '
                  'the full 10% draw; its search also reused validation folds. Pavia is a different scene from '
                  'Indian Pines but has been examined extensively here. '
                  'This paired SVM baseline is weaker than the nested CORAL/discriminant Pavia pipeline; '
                  'the result is not a new Pavia best. Expanded-grid SVM choices remain at the C boundary '
                  '(one held-out draw and two random draws); the widest voting radii were tested at one '
                  'spectral range scale.', '']
    if shift:
        lines += ['### Pavia: conservative class-shift correction', '',
                  'Inspired by [black-box shift estimation](https://proceedings.mlr.press/v80/lipton18a.html), '
                  'a cross-fitted soft confusion matrix and unlabeled target predictions estimate class proportions '
                  'through a regularized constrained mixture fit. A confidence gate is tested as a heuristic for '
                  'unknown pixels; this is not an open-set shift estimator. The classifier, spatial features, and '
                  'alignment are fixed to the previous nested Pavia selection; a no-correction option competes with '
                  'several correction strengths and shrinkages using the same grouped training folds. Both baseline '
                  'and corrected rows use calibrated SVM probabilities.', '']
        lines += table(['Protocol', 'Original SVM OA (%)', 'Calibrated SVM OA (%)', 'Validation-selected correction OA (%)', 'Paired change vs calibrated'], [
            [p, pm(d['uncalibrated']), pm(d['calibrated']), pm(d['selected']), pm(d['paired_delta'])]
            for p,d in shift['protocols'].items()])
        lines += table(['Protocol', 'Original SVM mean class accuracy (%)', 'Calibrated mean class accuracy (%)', 'Selected mean class accuracy (%)'], [
            [p]+[f"{d[k]['average_accuracy_mean']:.2f}" for k in ('uncalibrated','calibrated','selected')]
            for p,d in shift['protocols'].items()])
        lines += ['Three training draws, mean ± population standard deviation. Target-prior estimation uses only '
                  'unlabeled geometrically selected pixels, including unknown/background pixels. Some source folds '
                  'lack a class; no missing class is assigned an invented probability. Confusion matrices can be '
                  'ill-conditioned and the closed-set class-shift assumption may fail. The PCA used by the '
                  'calibration subfolds is fitted once on the enclosing training fold; SVM probability calibration '
                  'uses internal random rather than grouped folds. The prior correction and base configuration '
                  'reuse validation folds, so validation is optimistic. This is an exploratory test on the previously '
                  'examined Pavia scene; it does not establish that class-shift correction is generally ineffective.', '']
    if selftrain:
        lines += ['### Indian Pines: confidence-controlled self-training', '',
                  'Inspired by [confidence-regularized self-training](https://openaccess.thecvf.com/content_ICCV_2019/html/Zou_Confidence_Regularized_Self-Training_ICCV_2019_paper.html), '
                  'one pseudo-label iteration retrains the SVM with downweighted, class-capped target predictions '
                  'ranked by decision margin, then applies the previously selected edge-aware voting. This is '
                  'a simple SVM procedure, not a reproduction of CRST. The unlabeled pool contains all target-region '
                  'pixels, including background and excluded classes. A no-pseudo-label option competes in training-only '
                  'validation. Earlier feature, SVM and vote selection reused these folds, so the resulting inner '
                  'validation is sequential rather than fully nested.', '']
        lines += table(['Protocol', 'Metric', 'Edge-aware baseline (%)', 'Selected self-training (%)', 'Paired change'], [
            [p, label, f"{v['baseline_mean']:.2f} ± {v['baseline_std']:.2f}",
             f"{v['selected_mean']:.2f} ± {v['selected_std']:.2f}",
             f"{v['paired_delta_mean']:.2f} ± {v['paired_delta_std']:.2f}"]
            for p,d in selftrain['protocols'].items()
            for key,label in [('overall_accuracy','Overall accuracy'),('average_accuracy','Mean per-class accuracy')]
            for v in [d['summary'][key]]])
        lines += ['Means and population standard deviations over three training draws. Decision margins are '
                  'uncalibrated confidence proxies, class caps cannot guarantee rare-class recall, and the test '
                  'scene and spatial partition were examined before this experiment.', '']
    if shot:
        lines += ['### Indian Pines: selecting the projected kernel under simulated shots', '',
                  'The projected chain kernel is selected with 10,000-shot measurement estimates inside '
                  'each training fold, then compared with an ideal-measurement-selected kernel evaluated under '
                  'the same shot budget. Both use the same expanded encoding, width and SVM grids; two '
                  'independent measurement replicates per fold inform shot-aware selection. The classical '
                  'controls use the same inputs and expanded width and SVM grids.', '']

        def shot_value(item, metric, standard):
            mean = item[f'{metric}_mean']
            spread = item[f'{metric}_training_draw_std']
            return f'{mean:.2f}' if standard else f'{mean:.2f} ± {spread:.2f}'

        for metric, title in [('overall_accuracy', 'Overall accuracy (%)'),
                              ('average_accuracy', 'Mean per-class accuracy (%)')]:
            lines += [f'**{title}**', '']
            lines += table(['Protocol', 'Ideal-selected, noisy', 'Shot-aware, noisy',
                            'Raw RBF control', 'Polynomial RBF control'], [
                [p, *[shot_value(d['summary'][m], metric, p == 'standard')
                           for m in ('ideal_selection', 'shot_aware', 'raw_rbf', 'polynomial_rbf')]]
                for p,d in shot['protocols'].items()])
        lines += ['For blocks and random pixels, values are mean ± population standard deviation over three '
                  'training draws after averaging three independent shot replicates within each draw. The '
                  'standard set has one fixed training set; its value averages three shot replicates and '
                  'does not measure training-draw variation. The held-out paired improvement averages '
                  f"{shot['protocols']['blocks']['summary']['paired_gain']['mean']:.2f} points. "
                  'The shot model independently samples each X/Y observable and ignores cross-qubit '
                  'correlations, hardware noise and readout errors. In the idealized circuit, all X '
                  'measurements share one setting and all Y another: 20,000 circuit preparations per input '
                  'per measurement replicate. Cross-validation uses 720,000 preparations per training pixel '
                  'across its six encoding scales, three folds and two replicates, before final evaluations. '
                  'The circuit is simulated using an efficient classical formula, not run on quantum hardware. '
                  'One shot-aware held-out choice still hits both the smallest width and largest C, and a '
                  'polynomial control hits the smallest width. These results are exploratory: the scene '
                  'and spatial partition were previously examined, and random/standard neighbourhoods overlap.', '']
    return lines


# ----------------------------------------------------------------------------
# Capacity, generalization, and the case for a quantum advantage (quantum-advantage-checker)
# ----------------------------------------------------------------------------
ADVANTAGE_SCENES = ("indian_pines", "pavia_u", "salinas")
SIZE_WORDS = {"matched": "as good, no slower", "quality": "as good, slower", "open": "undecided", "ahead": "ahead"}
OVERALL_WORDS = {"NO_ADVANTAGE_AT_MATCHED_QUALITY": "no advantage at matched quality", "CONDITIONAL_CROSSOVER": "ahead at some size",
                 "INCONCLUSIVE": "open", "NOT_EVALUATED": "not evaluated"}
FRONTIER_WORDS = {"CLASSICAL_MATCHES_OR_BETTERS": "classical needs no more", "EMPIRICAL_QML_RESOURCE_SAVING": "quantum needs fewer", "INCONCLUSIVE": "open"}
DIAGNOSTICS = (("kernel_target_alignment", "Kernel-target alignment"), ("cumulative_power_top_10", "Share of the labels in the 10 leading directions"),
               ("effective_dimension", "Effective dimension"), ("normalized_effective_dimension", "Effective dimension / parameters"),
               ("effective_degrees_of_freedom", "Ridge effective degrees of freedom"),
               ("model_complexity_share", "Model complexity s_K / N at regularization 0.001"))


def adv_mean(values):
    return sum(values) / len(values)


def adv_std(values):
    mean = adv_mean(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def adv_pm(values, digits=1):
    return f"{adv_mean(values):.{digits}f} ± {adv_std(values):.{digits}f}"


def adv_span(values, fmt="{:.1f}"):
    low, high = fmt.format(min(values)), fmt.format(max(values))
    return low if low == high else f"{low} to {high}"


def adv_sizes(data):
    return sorted(next(iter(data["runs"].values())), key=int)


def adv_criterion(data, key, size, field):
    return [entry[field] for entry in data["criteria"][key][size]]


def adv_join(parts):
    parts = list(parts)
    return " and ".join(parts) if len(parts) < 3 else ", ".join(parts[:-1]) + ", and " + parts[-1]


def adv_sentence(text):
    """The text with its first letter in upper case and the rest untouched."""
    return text[:1].upper() + text[1:]


def adv_times(count):
    return "once" if count == 1 else f"{count} times"


def adv_figure(path, alt, lead, items):
    """A figure with its reading guide: what the figure is for, then what each group of panels shows and what a high and a low value mean."""
    figure = image(path, alt)
    if not figure:
        return []
    return figure + ["**How to read the figure.** " + lead, ""] + [f"- **{title}** {text}" for title, text in items] + [""]


def adv_bound(data, key, size):
    """The prediction-error bound of Huang et al. (2021, Eq. D1) without its constant: the square root of the model complexity plus the
    square root of its training-error term, both as a share of the rows, at the strength of regularization where their sum is smallest.
    The identity kernel has 1 at every strength."""
    curves = [entry["complexity_curve"] for entry in data["criteria"][key][size]]
    steps = range(len(curves[0]["regularization"]))
    return min(adv_mean([c["s_k_share"][i] for c in curves]) ** 0.5 + adv_mean([c["training_share"][i] for c in curves]) ** 0.5 for i in steps)


def adv_bound_sentence(results, size, kernels, quality, where, unit):
    """The complexity curves of a few kernels read as a bound, beside the accuracy that was measured."""
    scenes = [d["scene"] for d in results.values()] if len(results) > 1 else []
    accuracy = lambda d, key: adv_mean(d["runs"][key][size][quality])
    slash = lambda value, key: " / ".join(value(d, key) for d in results.values())
    bound = adv_join(slash(lambda d, k: f"{adv_bound(d, k, size):.2f}", key) + f" for {name}" for key, name in kernels)
    measured = adv_join(slash(lambda d, k: f"{accuracy(d, k):.1f}", key) + f"% for {name}" for key, name in kernels)
    keys = [key for key, _ in kernels]
    agree = sum(min(keys, key=lambda k: adv_bound(d, k, size)) == max(keys, key=lambda k: accuracy(d, k)) for d in results.values())
    spread = max(max(adv_bound(d, k, size) for k in keys) - min(adv_bound(d, k, size) for k in keys) for d in results.values())
    if scenes:
        ranking = f"The kernel with the smallest sum is the most accurate of these kernels on {agree} of {len(scenes)} scenes"
    else:
        ranking = f"The kernel with the smallest sum is {'also' if agree else 'not'} the most accurate of these kernels"
    if agree < len(results):  # the bound holds up to a constant, so sums this close do not order the kernels
        ranking += f": the sums lie within {spread:.2f} of each other, and a bound that holds only up to a constant does not order kernels that close"
    ranking += "."
    on = f", on {' / '.join(scenes)}," if scenes else ""
    return (f"Read this way at {size} training {unit} per class: the sum of the two square roots, which is 1 for the identity kernel at every strength "
            f"of regularization, is at its smallest{on} {bound}. A smaller sum is a stronger guarantee, not a measured accuracy. Measured {where}, the "
            f"accuracy is{on} {measured}. {ranking}")


def adv_complexity_items(curve, where, row):
    """How to read the panel of model complexity against its training-error term; ``curve`` holds the strengths of regularization."""
    return (
        (f"{where}: what the two axes are.",
         f"Each curve is one model, and its {len(curve)} points are {len(curve)} strengths of regularization, from {curve[0]:g} at its left end "
         f"to {curve[-1]:g} at its right end. The height of a point is the model complexity s_K / N: how complicated, by the kernel's own measure, "
         "the function is that the model uses for the training labels. Its place from left to right is the training-error term: the part of the "
         "training labels which that function does not reproduce. The bound of Huang et al. (2021) on the prediction error is, up to a constant, "
         "the sum of the square roots of the two, so a model is good where its curve is low and to the left at once."),
        (f"{where}: when the model complexity is high.",
         "At or above the dashed line at 1, the labels lie along directions to which the kernel gives little weight, so fitting them takes a "
         f"function that changes sharply between {row}s the kernel calls similar. The dashed line is the identity kernel, for which every training "
         f"{row} is unlike every other: it fits every label and says nothing about a new {row}. A point at or above the line therefore carries no "
         "guarantee. The fit may still be right, but it is the kind of fit that follows noise. Regularization moves a model down its curve, to a "
         "simpler function, and to the right, because the simpler function reproduces fewer of the training labels."),
        (f"{where}: the three corners.",
         "Lower left, low complexity with a small training-error term: the kernel explains the labels with a simple function, which is the case the "
         "bound rewards. Lower right, low complexity with a large training-error term: the function is simple because it has stopped fitting the "
         "labels, and every curve ends there. Upper left, high complexity with a small training-error term: the labels are fitted by memorizing; a "
         "curve that starts far to the left and close to the dashed line is a kernel close to the identity. What separates a good kernel from a "
         "poor one is how far to the left its curve still is when it drops below 1."),
    )


def adv_alignment_item(title, row):
    return (title,
            f"The filled dot is the kernel-target alignment. It is 1 if two training {row}s are similar for the model exactly when they have the "
            "same class, and 0 if what the model calls similar has nothing to do with the classes. The open circle is the share of the labels that "
            "lies in the ten leading directions of the model's kernel. A kernel model learns its leading directions first and from few examples, so a "
            "high share means the classes can be learned from few labels, and a low share means the class information sits in directions the model "
            "reaches only with many labels. For both, higher is better.")


def adv_capacity_item(title, ridge_alpha, row):
    return (title,
            "The filled dot is the effective dimension of the model's read-out divided by the number of its parameters. The open circle is the same "
            f"share for the ridge effective degrees of freedom: the directions that a ridge penalty of {ridge_alpha:g} leaves in use. A dot near 1 "
            f"means the training {row}s spread evenly over every direction the read-out has: all of its parameters are in use, and it is as "
            "flexible as a read-out of its size can be. A dot near 0 means a few directions hold nearly everything: most parameters are idle, and "
            "the read-out can only fit labelings that vary along those few directions, which is a built-in preference for simple functions. The "
            "share is of the read-out's own parameters, which the table gives, so 0.8 of 8 features is far less capacity than 0.6 of 900 training "
            f"{row}s. A kernel machine has one parameter per training {row}; for it a share near 1 means a kernel matrix close to the identity, in "
            f"which every {row} resembles only itself, and such a model can fit any labeling of its training {row}s, noise included.")


def adv_geometry_item(title, declared, reference, row):
    return (title,
            f"g compares two kernels on the same training {row}s without looking at the labels: here {reference} and the kernel of a gate model. It "
            f"is drawn as a share of sqrt(N) against the number N of training {row}s. A small g means that whatever the gate model can fit simply, "
            "the classical kernel fits about as simply: for every possible labeling a classical model is guaranteed to predict about as well, so no "
            f"advantage is possible on these inputs. Below the dashed line, the declared threshold of {declared['g_threshold_share_of_sqrt_rows']:g} "
            f"sqrt(N), this report calls the two comparable. A g near sqrt(N) or above it, the dotted line at 1, means the two kernels arrange the {row}s so "
            "differently that some labeling exists which the gate model would learn and the classical kernel would not. That is room for an "
            "advantage, not an advantage: the real labels need not be of that kind. A filled marker means the training-error term of g is within "
            f"{declared['max_training_error']:g}, the bound under which Huang et al. read it. An open marker means it is above, and then the value "
            "of g says nothing in either direction.")


def adv_paired_item(title, declared, draws, what):
    return (title,
            f"For each gate model, {what} minus that of its strongest classical comparator, paired over the {draws} training draws, with a 95% "
            f"interval. The grey band is the tolerance of {declared['accuracy_epsilon']:g} points. A point with its whole interval above the band "
            "would be a gate model ahead of that comparator, and so of every comparator. Inside the band the two are level for the purpose of this "
            "study. Below the band the classical model is ahead by more than the tolerance.")


def adv_frontier_item(title, declared, unit):
    return (title,
            f"For each accuracy target on the horizontal axis, the smallest training set, in {unit} over all classes, with which the best model of "
            f"each kind reaches the target in at least {100 * (1 - declared['max_failure_probability']):g}% of the draws. A lower line is a model "
            "that needs fewer labels. A cross at the top means that no training size that was run reached the target. A gate line below the "
            "classical line at some target would be a saving in labels.")


def adv_seconds_item(title, size, unit):
    return (title,
            f"For each quantum model at {size} training {unit} per class. The filled coloured dot is its classical seconds: its whole run with the "
            "simulated quantum work taken out. The open dot is that simulated work, the simulation of the circuits or, for an annealing formulation, "
            "the simulated annealing of its QUBO: it is the cost of imitating a device on a classical computer and not the time a device would "
            "take. The grey dot is the whole run of its cheapest classical comparator. A grey dot to the "
            "left of the filled dot means the classical model is done before the quantum model has finished its classical part, so the quantum "
            "model cannot be the faster one. A grey dot to the right leaves a margin: the quantum model would be faster only if a device did all "
            "of its quantum work within the gap between the two dots.")


def adv_verdict_item(title, draws):
    return (title,
            "\"As good, no slower\" (dark grey): some classical comparator is within the tolerance of the model, or better, and its whole run costs "
            "no more classical seconds than the model's classical part. Nothing is left for the quantum model to win. \"As good, but slower\" (light "
            "grey): the comparator is as accurate, but its run takes longer than the model's classical part. Accuracy does not favour the quantum "
            "model; only the run time of a device, which is not measured here, could. \"Undecided\" (nearly white): "
            f"with {draws} draws the tests show neither that a comparator is within the tolerance nor that the model is ahead of all of them. "
            "\"Ahead\" (blue): every comparator is behind the model by more than the tolerance. It is the only outcome that would count towards an "
            "advantage.")


def adv_size_verdict(entry, size):
    """The checker's rows of one training size, read together (the same reading as ``advantage_plots.size_verdict``)."""
    statuses = [next(r for r in rows if str(r["size"]) == str(size))["status"] for rows in entry["per_model"].values()]
    if "MATCHED" in statuses:
        return "matched"
    if "MATCHED_QUALITY_HIGHER_CLASSICAL_COST" in statuses:
        return "quality"
    if statuses and all(s == "REFERENCE_BETTER_BEYOND_EPSILON" for s in statuses):
        return "ahead"
    return "open"


def adv_comparable(counts, models, unit):
    """To which gate models the classical kernel is guaranteed comparable, from (comparable, total) counts per model."""
    some = [f"{models[key]['label']} in {ok} of {n} {unit}" for key, (ok, n) in counts.items() if ok]
    rest = len(counts) - len(some)
    if not some:
        return f"none of the {len(counts)} gate models in any of the {unit}"
    return adv_join(some) + (f", and to none of the other {rest}" if rest > 1 else ", and not to the other one" if rest == 1 else "")


def adv_first_pass(first, now, models_of):
    """Which models the first pass called ahead, and which of them still are with the added comparators."""
    was, still, leads = [], [], []
    for name, entries in first.items():
        for key, entry in entries.items():
            label = models_of(name)[key]["label"]
            before = [str(size) for size in entry["sizes_evaluated"] if adv_size_verdict(entry, size) == "ahead"]
            after = [str(size) for size in entry["sizes_evaluated"] if adv_size_verdict(now[name][key], size) == "ahead"]
            if before:
                was.append(f"{label} at {adv_join(before)} on {name}")
                leads += [f"{adv_lead(now[name][key], size)} for {label} at {size} on {name}" for size in before]
            if after:
                still.append(f"{label} at {adv_join(after)} on {name}")
    return was, still, leads


def adv_group(data, group):
    return [key for key, model in data["models"].items() if model["group"] == group]


def adv_capacity_rows(results, top):
    """One row per model: what its read-out is, and its effective dimension per parameter on each dataset."""
    first = next(iter(results.values()))
    keys = [key for key in first["criteria"] if first["criteria"][key][top]]
    order = sorted(keys, key=lambda k: -adv_mean([adv_mean(adv_criterion(d, k, top, "normalized_effective_dimension")) for d in results.values()]))
    rows = []
    for key in order:
        entry = first["criteria"][key][top][0]
        readout = "kernel machine, one per training row" if entry["representation"] == "kernel" else f"{entry['feature_count']} features"
        rows.append((first["models"][key]["label"], FAMILY[first["models"][key]["family"]], readout,
                     *[adv_pm(adv_criterion(d, key, top, "normalized_effective_dimension"), 2) for d in results.values()]))
    return order, rows


def adv_extreme(results, top, order, pick, word):
    """Which model has the largest (or smallest) effective dimension per parameter, in words."""
    value = lambda d, k: adv_mean(adv_criterion(d, k, top, "normalized_effective_dimension"))
    chosen = {name: pick(order, key=lambda k: value(d, k)) for name, d in results.items()}
    first = next(iter(results.values()))
    if len(set(chosen.values())) == 1:
        key = next(iter(chosen.values()))
        where = "every dataset" if len(results) > 1 else "this dataset"
        return f"{first['models'][key]['label']} has the {word} on {where} ({adv_span([value(d, key) for d in results.values()], '{:.2f}')})"
    return f"the {word} belongs to " + adv_join(f"{first['models'][k]['label']} on {results[name]['scene']} ({value(results[name], k):.2f})"
                                                for name, k in chosen.items())


def adv_correlation_table(results, columns):
    """Spearman rank correlation, over the models, between each training-only diagnostic and each measured accuracy."""
    cell = lambda value: "n/a" if value is None else f"{value:+.2f}"
    header = ["Diagnostic, from the training rows alone"] + [f"{d.get('scene', 'EuroSAT')}: {label}" for d in results.values() for _, label in columns]
    rows = [(label, *[cell(d["diagnostic_rank_correlation"][field][where]) for d in results.values() for where, _ in columns])
            for field, label in DIAGNOSTICS]
    return table(header, rows)


def adv_best_diagnostic(results, where):
    scores = {label: [d["diagnostic_rank_correlation"][field][where] for d in results.values()] for field, label in DIAGNOSTICS}
    scores = {label: adv_mean(values) for label, values in scores.items() if all(v is not None for v in values)}
    best = max(scores, key=lambda label: abs(scores[label]))
    return best, scores[best]


def adv_geometry_rows(data, size, reference, candidates, name=None):
    """Per gate model: g / sqrt(N) from a classical kernel, its training-error term, the status, and g by the paper's rule."""
    rows, counts = [], {}
    bound = data["protocol"]["declared"]["max_training_error"]
    for key in candidates:
        found = [row for draw in data["geometry"][size] for row in draw if row["reference"] == reference and row["candidate"] == key]
        if not found:
            continue
        dependent = sum(row["status"] == "LABEL_DEPENDENT" for row in found)
        counts[key] = (len(found) - dependent, len(found))
        status = "comparable" if dependent == 0 else "label-dependent" if dependent == len(found) else f"label-dependent in {dependent} of {len(found)} draws"
        paper = [row.get("paper_rule_g_gen") for row in found]
        rule = "not computed" if "paper_rule_g_gen" not in found[0] else (
            "unbounded" if any(p is None for p in paper) else adv_pm([p / row["sqrt_rows"] for p, row in zip(paper, found)], 2))
        term = adv_mean([row["g_tra_reference_vs_candidate"] for row in found])
        rows.append(((name + ": " if name else "") + data["models"][key]["label"], adv_pm([row["g_reference_vs_candidate"] / row["sqrt_rows"] for row in found], 2),
                     f"{term:.3f}" + ("" if term <= bound else " (above the bound)"), status, rule))
    return rows, counts


def adv_lead(entry, size):
    """Reference minus its strongest comparator at one size: the mean paired difference and its 95% half-width."""
    rows = [next(r for r in rows if str(r["size"]) == str(size)) for rows in entry["per_model"].values()]
    rows = [r for r in rows if r.get("mean") is not None]
    if not rows:
        return "n/a"
    hardest = min(rows, key=lambda r: r["mean"])
    return f"{hardest['mean']:+.1f}" + (f" ± {hardest['ci95_half_width']:.1f}" if hardest.get("ci95_half_width") is not None else "")


def adv_verdict_rows(sets, top):
    """One row per reference model: its comparators, then for each dataset the overall status at both tolerances and its lead."""
    first = next(iter(sets.values()))
    rows = []
    for key, entry in first["comparisons"].items():
        cells = []
        for item in sets.values():
            e = item["comparisons"][key]
            strict = e["at_strict_tolerance"]
            cells += ["; ".join(SIZE_WORDS[adv_size_verdict(e, size)] for size in e["sizes_evaluated"]), adv_lead(e, top)]
        models = first["models"]
        rows.append((models[key]["label"], FAMILY[models[key]["family"]], "; ".join(models[c]["label"] for c in entry["comparator_keys"]), *cells))
    return rows


def adv_tally(sets, keys):
    """How many (dataset, size) cells of the given reference models are matched, of the same quality, open, and ahead."""
    counts = {"matched": 0, "quality": 0, "open": 0, "ahead": 0}
    ahead = []
    for name, item in sets.items():
        for key in keys:
            entry = item["comparisons"][key]
            for size in entry["sizes_evaluated"]:
                verdict = adv_size_verdict(entry, size)
                counts[verdict] += 1
                if verdict == "ahead":
                    ahead.append(f"{item['models'][key]['label']} at {size} on {name}")
    return counts, ahead


def adv_tally_sentence(sets, keys, what):
    counts, ahead = adv_tally(sets, keys)
    return (f"Of the {sum(counts.values())} cells of {what}, {counts['matched']} have a classical comparator that is as good and no slower, "
            f"{counts['quality']} one that is as good but slower, {counts['open']} are undecided, and {counts['ahead']} show the model ahead"
            + (": " + adv_join(ahead) + "." if ahead else "."))


def adv_strict_sentence(sets, keys, epsilon):
    """How the package's status of a size changes at the stricter tolerance."""
    main = [status for item in sets.values() for key in keys for status in item["comparisons"][key]["size_status"].values()]
    strict = [status for item in sets.values() for key in keys for status in item["comparisons"][key]["at_strict_tolerance"]["size_status"].values()]
    count = lambda values, status: sum(v == status for v in values)
    matched, ahead = [(count(strict, status), count(main, status)) for status in ("MATCHED", "REFERENCE_BETTER_BEYOND_EPSILON")]
    if matched[0] == matched[1] and ahead[0] == ahead[1]:
        return (f"At the stricter tolerance of {epsilon:g} point nothing changes: the package's own status of a size is MATCHED in "
                f"{matched[0]} of these cells and the model is ahead in {ahead[0]}.")
    change = lambda pair: f"{pair[0]} (instead of {pair[1]})" if pair[0] != pair[1] else f"{pair[0]} (unchanged)"
    return (f"At the stricter tolerance of {epsilon:g} point the package's own status of a size is MATCHED in {change(matched)} of these cells, "
            f"and the model is ahead in {change(ahead)}.")


def adv_frontier_table(results, groups, unit, quality="held_out"):
    """Fewest labels at which the best classical model and the best quantum model of each group reach each accuracy target."""
    first = next(iter(results.values()))
    hit = lambda h: "–" if h is None else f"{h['resource']:,}"
    header = ["Accuracy target (%)"] + [f"{d.get('scene', 'EuroSAT')}: classical / " + " / ".join(short for short, _ in groups.values()) for d in results.values()]
    rows = []
    for i, target in enumerate(f["quality_target"] for f in first["frontiers"][next(iter(groups))]):
        cells = []
        for d in results.values():
            base = d["frontiers"][next(iter(groups))][i]["observed"]["classical"]
            cells.append(" / ".join([hit(base)] + [hit(d["frontiers"][g][i]["observed"]["qml"]) for g in groups]))
        rows.append((f"{target:g}", *cells))
    statuses = {g: [f["observed"]["status"] for d in results.values() for f in d["frontiers"][g]] for g in groups}
    certified = sum(f["certified"]["classical"] is not None or f["certified"]["qml"] is not None for d in results.values() for g in groups for f in d["frontiers"][g])
    needed = sorted({f["multiplicity"]["trials_required_all_success"] for d in results.values() for g in groups for f in d["frontiers"][g]})
    draws = first["protocol"]["training_draws"]
    saving = []
    for d in results.values():  # every case the package reads in favour of the quantum side, with the counts behind it
        classical = [key for key, model in d["models"].items() if model["kind"] == "classical"]
        for g in groups:
            for f in d["frontiers"][g]:
                if f["observed"]["status"] != "EMPIRICAL_QML_RESOURCE_SAVING":
                    continue
                hit, target = f["observed"]["qml"], f["quality_target"]
                size = hit["configuration"].split()[0]
                reached = {key: sum(v >= target for v in d["runs"][key][size][quality]) for key in classical}
                closest = max(reached, key=reached.get)
                saving.append(f"on {d.get('scene', 'EuroSAT')} at {target:g}%, {hit['model']} reaches the target in {hit['successes']} of {hit['trials']} "
                              f"draws with {size} per class, and the classical model closest to that, {d['models'][closest]['label']}, in "
                              f"{reached[closest]} of {hit['trials']}")
    lines = table(header, rows)
    lines += [f"Training {unit} over all classes; a dash means that no size reached the target in enough draws. "
              + " ".join(f"For the {label}, over all datasets and targets the package's status is "
                         + adv_join(f"\"{FRONTIER_WORDS[s]}\" {adv_times(statuses[g].count(s))}" for s in FRONTIER_WORDS if statuses[g].count(s)) + "."
                         for g, (_, label) in groups.items())
              + f" These are observed frontiers. The package also certifies a frontier with exact binomial bounds, corrected over all configurations of a "
              f"dataset; that needs {adv_span(needed, '{:d}')} draws that all reach the target, and with {draws} draws "
              + ("nothing is certified." if certified == 0 else f"{certified} frontier entries are certified."), ""]
    if saving:
        allowed = int(first["protocol"]["declared"]["max_failure_probability"] * draws)
        lines += ["Where the status is \"quantum needs fewer\": " + "; ".join(saving) + f". A size counts when at most {allowed} of {draws} draws miss "
                  "the target, so one or two draws on either side of that limit decide such a case, and the package certifies neither frontier.", ""]
    return lines


def adv_seconds_sentence(results, top, keys, unit):
    total = lambda d, k: adv_mean(d["runs"][k][top]["fit_s"]) + adv_mean(d["runs"][k][top]["predict_s"])
    circuit = lambda d, k: adv_mean(d["runs"][k][top]["quantum_fit_s"]) + adv_mean(d["runs"][k][top]["quantum_predict_s"])
    own = [total(d, k) - circuit(d, k) for d in results.values() for k in keys]
    simulated = [circuit(d, k) for d in results.values() for k in keys]
    other = [min(total(d, c) for c in d["models"][k]["comparators"]) for d in results.values() for k in keys]
    room = [o - q for o, q in zip(other, own) if o > q]
    text = (f"At {top} training {unit} per class, fitting and predicting cost the gate models {adv_span(own, '{:.2f}')} classical seconds and "
            f"{adv_span(simulated, '{:.2f}')} seconds of simulated circuit work; their cheapest classical comparator takes {adv_span(other, '{:.2f}')} "
            f"seconds in full. In {len(own) - len(room)} of {len(own)} cases the comparator's whole run costs no more than the classical part of the "
            "quantum model alone, so the quantum model cannot be the faster one whatever the device.")
    if room:
        text += (f" In the other {len(room)} the quantum model would be faster only if a device did all of its circuit work, every repetition included, "
                 f"in less than the difference: {adv_span(room, '{:.2f}')} seconds. The package calls a size matched only in the first case and leaves "
                 "the second to the device's run time, which is not estimated here.")
    return text


def advantage_hyperspectral():
    found = {name: load(f"hyperspectral/{name}_advantage.json") for name in ADVANTAGE_SCENES}
    results = {name: data for name, data in found.items() if data}
    if not results:
        return []
    first = next(iter(results.values()))
    steps = adv_sizes(first)
    top, low = steps[-1], steps[0]
    protocol, declared = first["protocol"], first["protocol"]["declared"]
    scenes = [d["scene"] for d in results.values()]
    gate, annealing = adv_group(first, "gate"), adv_group(first, "annealing")
    same_inputs = [key for key in ("svm_reduced", "mlp_reduced", "rff_control") if key in first["models"]]
    lines = ["### Hyperspectral scenes, held-out blocks", "",
             f"{len(first['models'])} models on {adv_join(scenes)}: the 13 methods of the hyperspectral tables above and five classical controls. "
             f"Training sizes of {adv_join(steps)} pixels per class, {protocol['training_draws']} training draws each; the feature diagnostics use the "
             f"first {protocol['diagnostic_draws']} draws. "
             "The gate models are the two quantum kernels, quantum extreme learning, and the circuit classifier, all on eight PCA features. "
             "Their classical comparators get the same eight features: an RBF SVM, an MLP with the circuit's parameter count, and random Fourier "
             "features with the read-out of quantum extreme learning. The annealing formulations and the tensor networks get all bands. Each is compared "
             "with the SVM on all bands and with its like-for-like control: the uncompressed MLP for the two tensor networks, the same ensemble and the "
             "same coreset with an exact solver in place of the QUBO for the two QUBO SVMs, and greedy selection by the same criterion for the "
             "band-selection QUBO. QBoost is compared with the SVM on all bands only.", ""]

    # capacity
    lines += ["#### Capacity", ""]
    lines += adv_figure(
        "hyperspectral/advantage_capacity.png", "Capacity of every model's read-out on three hyperspectral scenes",
        "Capacity is how rich a set of functions a model can represent: how many different labelings of its training pixels it could fit. It is a "
        "property of the model and its inputs, and says nothing yet about whether the model fits the right one. One column of panels per scene.",
        (adv_capacity_item("Top row, one line per model.", declared["ridge_alpha"], "pixel"),
         ("Middle row, one point per model.",
          "The same share against overall accuracy on the held-out blocks. If capacity decided accuracy, the points would rise or fall from left to "
          "right. A cloud without a slope means capacity does not tell which model generalizes."),
         ("Bottom row, the two networks that are trainable throughout.",
          "Their effective dimension per parameter from Fisher matrices, as Abbas et al. (2021) define it, against the number of data n in the "
          "definition. The band is a 95% bootstrap interval over the parameter draws. Both curves rise with n, because more data tell more "
          "directions of the parameter space apart. The higher curve is the model with more capacity at that n. Abbas et al. report quantum "
          "networks above classical ones of equal size; a circuit curve on or below the MLP curve means that does not hold for this circuit.")))
    order, rows = adv_capacity_rows(results, top)
    lines += table(["Model", "Family", "Read-out parameters"] + [f"{s}: effective dimension / parameters" for s in scenes], rows)
    value = lambda d, k: adv_mean(adv_criterion(d, k, top, "normalized_effective_dimension"))
    corr = lambda field: adv_join(f"{d['diagnostic_rank_correlation'][field]['held_out']:+.2f} on {d['scene']}" for d in results.values())
    lines += [f"Effective dimension of Abbas et al. (2021) of each read-out on its training pixels, as a share of the read-out's parameters, at {top} "
              f"training pixels per class (mean ± s.d. over {protocol['diagnostic_draws']} draws). A value near 1 means the training pixels excite every "
              "direction the read-out has; a value near 0 means a few directions carry everything. "
              + adv_sentence(adv_extreme(results, top, order, max, "largest share")) + "; " + adv_extreme(results, top, order, min, "smallest share") + ". "
              f"Over the {len(order)} models, the rank correlation between this share and accuracy on the held-out blocks is {corr('normalized_effective_dimension')}; "
              f"for the effective dimension itself it is {corr('effective_dimension')}. A model with more capacity is not a model that generalizes better here.", ""]
    fisher = lambda d, k: d["fisher"]["models"][k]
    last = fisher(first, "circuit_classifier")["data_counts"][-1]
    gaps = [fisher(d, "circuit_classifier")["normalized"][-1] - fisher(d, "mlp_reduced")["normalized"][-1] for d in results.values()]
    accuracy = lambda d, k: adv_mean(d["runs"][k][top]["held_out"])
    lines += ["The circuit classifier and the MLP are trainable throughout, so their capacity is taken from Fisher matrices at "
              f"{fisher(first, 'circuit_classifier')['draws']} parameter draws, uniform on [-1, 1], as Abbas et al. do for networks with equal parameter "
              f"counts. At n = {last:,} the effective dimension per parameter is "
              + adv_join(f"{fisher(d, 'circuit_classifier')['normalized'][-1]:.2f} for the circuit against {fisher(d, 'mlp_reduced')['normalized'][-1]:.2f} "
                         f"for the MLP on {d['scene']} ({fisher(d, 'circuit_classifier')['parameters']} parameters each)" for d in results.values())
              + f". Circuit minus MLP, that is {adv_span(gaps, '{:+.2f}')}. Held-out accuracy at {top} pixels per class is "
              + adv_join(f"{accuracy(d, 'circuit_classifier'):.1f}% against {accuracy(d, 'mlp_reduced'):.1f}% on {d['scene']}" for d in results.values())
              + ", circuit first.", ""]

    # generalization, measured
    lines += ["#### Generalization, measured", ""]
    lines += adv_figure(
        "hyperspectral/advantage_generalization.png", "Accuracy on training pixels, on unseen pixels beside them, and on held-out blocks",
        "This figure holds what was measured. A model generalizes if its accuracy stays when it leaves its training pixels: first to pixels beside "
        "them, then to ground it has never seen.",
        (("Top row, one line per model, the most accurate on the held-out blocks first.",
          "All three marks are the mean of the class accuracies. The tick is the accuracy on the model's own training pixels, the open circle on "
          "unseen pixels of the training blocks, and the filled dot, with its number and a bar of one standard deviation over the draws, on the "
          "held-out blocks. The stretch from the tick to the open circle is what the model memorized: accuracy that exists only on the pixels it was "
          "trained on. A tick near 100 with the circle far to its left is a model that reproduces its training labels and has learned less than "
          "that suggests. The stretch from the open circle to the filled dot is what unseen ground costs. That is not overfitting in the usual "
          "sense: the model was right on new pixels beside its training pixels and is wrong farther away, where the same class looks different. A "
          "model whose three marks lie close together and far to the left fits little and loses little; it is too weak, not too flexible."),
         ("Bottom row.",
          "Overall accuracy on the held-out blocks against the number of training pixels per class, on a logarithmic axis, with one standard "
          "deviation over the draws. The slope is what more labels buy. Where two curves cross, which model is better depends on how many labels "
          "there are. A curve that flattens belongs to a model that labels no longer limit.")))
    three =lambda d, k: " / ".join(f"{adv_mean(d['runs'][k][top][f]):.1f}" for f in ("train", "in_region_average", "held_out_average"))
    by_far = sorted(first["models"], key=lambda k: -adv_mean([adv_mean(d["runs"][k][top]["held_out_average"]) for d in results.values()]))
    lines += table(["Model", "Family"] + [f"{s}: training pixels / unseen pixels in the training blocks / held-out blocks" for s in scenes],
                   [(first["models"][k]["label"], FAMILY[first["models"][k]["family"]], *[three(d, k) for d in results.values()]) for k in by_far])
    fit = lambda d, k: adv_mean(d["runs"][k][top]["train"]) - adv_mean(d["runs"][k][top]["in_region_average"])
    move = lambda d, k: adv_mean(d["runs"][k][top]["in_region_average"]) - adv_mean(d["runs"][k][top]["held_out_average"])
    over = lambda fn, keys: adv_span([fn(d, k) for d in results.values() for k in keys])
    drop = lambda keys: adv_span([adv_mean(d["runs"][k][top]["held_out"]) - adv_mean(d["runs"][k][low]["held_out"]) for d in results.values() for k in keys])
    lines += [f"Mean of the class accuracies in percent, at {top} training pixels per class, mean over {protocol['training_draws']} draws. The training pixels "
              "are class-balanced, so the class-averaged accuracy is the one that compares across the three columns. From the training pixels to unseen pixels "
              f"of the same blocks the gate models lose {over(fit, gate)} points and the classical models on the same inputs {over(fit, same_inputs)}. From there "
              f"to the held-out blocks the gate models lose a further {over(move, gate)} points and those classical models {over(move, same_inputs)}. "
              f"Going from {low} to {top} training pixels per class adds {drop(gate)} points of held-out overall accuracy for the gate models and "
              f"{drop(same_inputs)} for the classical models on the same inputs.", ""]

    # generalization, predicted
    lines += ["#### Generalization, predicted from the training pixels alone", ""]
    curve = first["criteria"]["svm_reduced"][top][0]["complexity_curve"]["regularization"]
    three_kernels = (("svm_reduced", "the RBF kernel on eight features"), ("quantum_kernel_product", "the quantum kernel without entanglement"),
                     ("quantum_kernel_zz", "the ZZ kernel"))
    lines += adv_figure(
        "hyperspectral/advantage_diagnostics.png", "Kernel-target alignment, label power, and model complexity on three hyperspectral scenes",
        "Everything in this figure is computed from the training pixels and their labels; no other pixel enters. These are predictions of how a "
        "model will generalize, to be held against what the figure before this one measured.",
        (adv_alignment_item("Top row, one line per model.", "pixel"),) + adv_complexity_items(curve, "Bottom row", "pixel"))
    lines += [adv_bound_sentence(results, top, three_kernels, "in_region_average", "on unseen pixels of the training blocks, as the mean of the class "
                                 "accuracies", "pixels"), ""]
    lines += adv_correlation_table(results, (("in_region", "unseen pixels in the training blocks"), ("held_out", "held-out blocks")))
    best_near, best_far = adv_best_diagnostic(results, "in_region"), adv_best_diagnostic(results, "held_out")
    share = lambda k: adv_join(f"{adv_mean(adv_criterion(d, k, top, 'model_complexity_share')):.1f} on {d['scene']}" for d in results.values())
    lines += [f"Spearman rank correlation over the {len(order)} models with a feature map or a kernel, at {top} training pixels per class. No test pixel "
              f"enters a diagnostic. Averaged over the scenes, the diagnostic with the strongest rank correlation, of either sign, with accuracy on unseen "
              f"pixels of the training blocks is {best_near[0].lower()} ({best_near[1]:+.2f}), and with accuracy on the held-out blocks "
              f"{best_far[0].lower()} ({best_far[1]:+.2f}). "
              "The model complexity s_K of Huang et al. (2021) bounds the prediction error by a multiple of the square root of s_K / N, so it says "
              "something only where it is well below 1; the identity kernel, which memorizes, has exactly 1. At regularization 0.001 it is "
              f"{share('svm_reduced')} for the RBF kernel on eight features, {share('quantum_kernel_product')} for the quantum kernel without entanglement, "
              f"and {share('quantum_kernel_zz')} for the ZZ kernel. The lower panels of the figure follow it as the regularization grows.", ""]

    # the case for a quantum advantage
    lines += ["#### The case for a quantum advantage", ""]
    lines += adv_figure(
        "hyperspectral/advantage_quantum.png", "Geometric difference, paired differences, labels needed, and seconds on three hyperspectral scenes",
        "The figure asks one question four ways: does a gate model do anything here that a classical model on the same inputs does not? The first "
        "row asks it for any labels at all, the second for the real labels, the third in labels saved, and the fourth in seconds.",
        (adv_geometry_item("First row: the geometric difference.", declared, "the RBF kernel that the SVM on the same eight features chose", "pixel"),
         adv_paired_item("Second row: the real labels.", declared, protocol["training_draws"], "its overall accuracy on the held-out blocks"),
         adv_frontier_item("Third row: labels needed.", declared, "pixels"),
         adv_seconds_item("Fourth row: seconds.", top, "pixels")))
    rows, counts = [], {}
    for name, d in results.items():
        new, found = adv_geometry_rows(d, top, "svm_reduced", gate, d["scene"])
        rows += new
        for key, (ok, n) in found.items():
            counts[key] = (counts.get(key, (0, 0))[0] + ok, counts.get(key, (0, 0))[1] + n)
    lines += table(["Scene and gate model", "g / sqrt(N) from the RBF kernel on the same inputs", "Its training-error term",
                    f"Status at g <= {declared['g_threshold_share_of_sqrt_rows']:g} sqrt(N)", "g / sqrt(N) by the paper's rule"], rows)
    lines += [f"Geometric difference of Huang et al. (2021) at {top} training pixels per class, from the RBF kernel that the SVM on the same eight features "
              f"chose to each gate model's kernel, at regularization {declared['regularization']:g}; mean ± s.d. over {protocol['diagnostic_draws']} draws. "
              "When g is small against sqrt(N) and its training-error term is small, a model on the classical kernel is guaranteed to predict about as well "
              "as the quantum one for any labels. The paper gives no cut-off, so one was declared: "
              f"g at most {declared['g_threshold_share_of_sqrt_rows']:g} sqrt(N) with a training-error term of at most {declared['max_training_error']:g}. "
              "The last column is the paper's own way of reporting g, at the largest regularization that keeps the training-error term within that bound; "
              "\"unbounded\" means no regularization does. Over all scenes and draws the classical kernel is guaranteed comparable to "
              + adv_comparable(counts, first["models"], "cases")
              + ". \"Label-dependent\" is not an advantage. It says that labels exist on which the quantum model would do better, and the paired "
              "tests below ask whether the real labels are of that kind.", ""]
    lines += adv_figure(
        "hyperspectral/advantage_verdicts.png", "Verdict of quantum-advantage-checker for every model with classical comparators",
        "Each cell is one model at one training size on one scene, and holds the outcome of the paired comparison with its classical comparators. "
        "The training size grows from left to right within a scene.",
        (adv_verdict_item("The four outcomes.", protocol["training_draws"]),
         ("Reading along a line.",
          "A line whose cells change from left to right is a model whose standing depends on the number of labels. A model that was ahead only "
          "at the smallest sizes would have an advantage in labels and not in accuracy.")))
    sets ={d["scene"]: {"comparisons": d["quality_comparisons"], "models": d["models"]} for d in results.values()}
    lines += table(["Model", "Family", "Compared with"] + [f"{s}: {c}" for s in scenes for c in (f"at {adv_join(steps)} per class", f"lead at {top}")],
                   adv_verdict_rows(sets, top))
    lines += [f"Paired comparison of overall accuracy on the held-out blocks. A comparator is within the tolerance when a one-sided paired t test over the "
              f"{protocol['training_draws']} draws rejects, at level {declared['alpha']:g} after Holm's correction over the {len(steps)} sizes, that it is "
              f"{declared['accuracy_epsilon']:g} points or more behind; such a comparator is \"as good\" here, whether it is level with the model or far "
              "ahead of it. \"As good, no slower\": the whole run of some such comparator costs no more classical seconds than the classical part of the "
              "model, which the package calls MATCHED and counts as no advantage. \"As good, slower\": it costs more classical seconds, so whether the "
              "quantum model is faster depends on a device. \"Ahead\": every comparator is behind the model by more than the tolerance. \"Undecided\": "
              "the tests settle neither. The table lists the sizes in increasing order. The lead is the model minus its strongest comparator, in points, "
              "with a 95% interval. "
              "The draws share one set of held-out pixels, which the package treats as exploratory evidence. "
              + adv_tally_sentence(sets, gate, "the gate models (model, scene, training size)") + " "
              + adv_tally_sentence(sets, annealing, "the annealing formulations") + " "
              + adv_tally_sentence(sets, [k for k in sets[scenes[0]]["comparisons"] if k not in gate + annealing], "the two tensor networks, which are classical models") + " "
              + adv_strict_sentence(sets, gate, declared["accuracy_epsilon_strict"]), ""]
    earlier = {d["scene"]: d.get("first_pass_comparisons", {}).get("held_out", {}) for d in results.values()}
    was, still, leads = adv_first_pass(earlier, {d["scene"]: d["quality_comparisons"] for d in results.values()},
                                       lambda name: next(d["models"] for d in results.values() if d["scene"] == name))
    if was:
        lines += ["As first run, the tensor networks and the annealing formulations were compared with the SVM on all bands only, and the package found "
                  "these ahead: " + adv_join(was) + ". One comparator behind a model does not put the model ahead, so each got its like-for-like control before "
                  "the result was used. With both comparators, " + (adv_join(still) + " remain ahead" if still else "the package finds none of them ahead at any size")
                  + ". Against the stronger of the two comparators the leads at those sizes are now " + adv_join(leads) + ", in points with a 95% interval, "
                  "which the paired tests leave undecided where they are positive. Both verdicts are saved. The added controls were timed in a second pass on a less loaded machine, which favours them in the "
                  "comparison of seconds and does not enter the comparison of accuracy.", ""]
    lines += adv_frontier_table(results, {"gate": ("gate", "gate models"), "annealing": ("annealing", "annealing formulations")}, "pixels")
    rows = lambda d: int(top) * len(d["protocol"]["classes"])
    lines += [adv_seconds_sentence(results, top, gate, "pixels") + " For scale, the entries of a fidelity kernel, each a circuit that a device has to "
              "repeat for every shot, for each of the four encoding scales the model tries: "
              + adv_join(f"{rows(d) * (rows(d) - 1) // 2:,} to fit on the {rows(d):,} training pixels of {d['scene']} and "
                         f"{d['protocol']['labelled_pixels'] * rows(d):,} to classify its {d['protocol']['labelled_pixels']:,} labelled pixels" for d in results.values())
              + ".", ""]
    return lines


def advantage_eurosat():
    data = load("eo/eurosat_advantage.json")
    if data is None:
        return []
    results = {"eurosat": data}
    steps = adv_sizes(data)
    top, low = steps[-1], steps[0]
    protocol, declared = data["protocol"], data["protocol"]["declared"]
    gate = adv_group(data, "gate")
    classical = [key for key, model in data["models"].items() if model["kind"] == "classical"]
    lines = ["### EuroSAT and the Berlin scene", "",
             f"{len(data['models'])} models: those of the EuroSAT table at the top of this report, and two classical controls that `run.py` fits inside a "
             "quantum model and that are models of their own here (the logistic regression on the 16 bits of the readout circuit, and the random Fourier "
             f"features of quantum extreme learning). Every model is trained on the same class-balanced draws of {adv_join(steps)} images per class, "
             f"{protocol['training_draws']} draws each, so the accuracies differ from that table, where each model has its own training size. "
             f"Each model is scored on its training images, on the {protocol['test_images']:,} images of the test split, and on the Berlin scene, where the "
             "score is the agreement with WorldCover averaged over land-cover groups.", ""]

    lines += ["#### Capacity", ""]
    lines += adv_figure(
        "eo/eurosat_advantage_capacity.png", "Capacity of every EuroSAT model's read-out",
        "The panels are those of the capacity figure for the hyperspectral scenes, side by side.",
        (adv_capacity_item("Left, one line per model.", declared["ridge_alpha"], "image"),
         ("Centre and right, one point per model.",
          "The same share against accuracy on the test split and against agreement on the Berlin scene. If capacity decided accuracy, the points "
          "would rise or fall from left to right; a cloud without a slope means it does not. There is no panel from Fisher matrices on this track.")))
    order, rows = adv_capacity_rows(results, top)
    lines += table(["Model", "Family", "Read-out parameters", "Effective dimension / parameters"], rows)
    corr = lambda field, where: data["diagnostic_rank_correlation"][field][where]
    lines += [f"At {top} training images per class, mean ± s.d. over {protocol['diagnostic_draws']} draws. "
              + adv_sentence(adv_extreme(results, top, order, max, "largest share")) + "; " + adv_extreme(results, top, order, min, "smallest share") + ". "
              f"Over the {len(order)} models the rank correlation between this share and accuracy is {corr('normalized_effective_dimension', 'test'):+.2f} on the "
              f"test split and {corr('normalized_effective_dimension', 'berlin_balanced'):+.2f} on the Berlin scene; for the effective dimension itself, "
              f"{corr('effective_dimension', 'test'):+.2f} and {corr('effective_dimension', 'berlin_balanced'):+.2f}. The Fisher-matrix comparison of trainable "
              "networks was not run on this track: the networks here have thousands of parameters in their input layer.", ""]

    lines += ["#### Generalization, measured", ""]
    lines += adv_figure(
        "eo/eurosat_advantage_generalization.png", "Accuracy on training images, on the EuroSAT test split, and on the Berlin scene",
        "This figure holds what was measured: how much of a model's accuracy stays when it leaves its training images.",
        (("Left, one line per model, the best on the Berlin scene first.",
          "The tick is the accuracy on the model's own training images, the open circle on the EuroSAT test split, and the filled dot, with its "
          "number and a bar of one standard deviation over the draws, the agreement with WorldCover on the Berlin scene. The stretch from the tick "
          "to the open circle is what the model memorized. The stretch from the open circle to the filled dot is what the move from EuroSAT "
          "patches to another scene costs, measured against a reference that is itself a map with other classes; it is a larger step than the "
          "one to held-out blocks of the same hyperspectral scene."),
         ("Centre and right.",
          "Accuracy on the test split and agreement on the Berlin scene against the number of training images per class, on a logarithmic axis. "
          "The slope is what more labels buy; a curve that rises on the test split and stays flat on the Berlin scene is a model whose extra "
          "labels teach it EuroSAT and not the other scene.")))
    by_test =sorted(data["models"], key=lambda k: -adv_mean(data["runs"][k][top]["test"]))
    cell = lambda k, f: adv_pm(data["runs"][k][top][f])
    lines += table(["Model", "Family", "Training images", "EuroSAT test split", "Berlin scene", f"Test split at {low} per class"],
                   [(data["models"][k]["label"], FAMILY[data["models"][k]["family"]], cell(k, "train"), cell(k, "test"), cell(k, "berlin_balanced"),
                     adv_pm(data["runs"][k][low]["test"])) for k in by_test])
    fit = lambda k: adv_mean(data["runs"][k][top]["train"]) - adv_mean(data["runs"][k][top]["test"])
    move = lambda k: adv_mean(data["runs"][k][top]["test"]) - adv_mean(data["runs"][k][top]["berlin_balanced"])
    lines += [f"Percent, at {top} training images per class unless stated, mean ± s.d. over {protocol['training_draws']} draws. From the training images to the "
              f"test split the gate models lose {adv_span([fit(k) for k in gate])} points and the classical models {adv_span([fit(k) for k in classical])}. "
              f"From the test split to the Berlin scene the gate models lose {adv_span([move(k) for k in gate])} points and the classical models "
              f"{adv_span([move(k) for k in classical])}; a negative number is a model that agrees with WorldCover more often than it is right on the "
              "test split, which happens for models that are near chance on ten classes, because the Berlin score merges them into five groups.", ""]

    lines += ["#### Generalization, predicted from the training images alone", ""]
    curve = data["criteria"]["svm_reduced"][top][0]["complexity_curve"]["regularization"]
    three_kernels = (("svm_reduced", "the RBF kernel on eight PCA features"), ("quantum_kernel_product", "the quantum kernel without entanglement"),
                     ("quantum_kernel_zz", "the ZZ kernel"))
    lines += adv_figure(
        "eo/eurosat_advantage_diagnostics.png", "Kernel-target alignment, label power, and model complexity on EuroSAT",
        "Everything in this figure is computed from the training images and their labels. These are predictions of how a model will generalize, "
        "to be held against what the figure before this one measured.",
        (adv_alignment_item("Left, one line per model.", "image"),) + adv_complexity_items(curve, "Right", "image"))
    lines += [adv_bound_sentence(results, top, three_kernels, "test", "on the test split", "images"), ""]
    lines += adv_correlation_table(results, (("test", "test split"), ("berlin_balanced", "Berlin scene")))
    best_near, best_far = adv_best_diagnostic(results, "test"), adv_best_diagnostic(results, "berlin_balanced")
    lines += [f"Spearman rank correlation over the {len(order)} models, at {top} training images per class. The diagnostic with the strongest rank "
              f"correlation with accuracy on the test split is {best_near[0].lower()} ({best_near[1]:+.2f}), and with agreement on the Berlin scene "
              f"{best_far[0].lower()} ({best_far[1]:+.2f}).", ""]

    lines += ["#### The case for a quantum advantage", ""]
    paired = adv_paired_item("Centre and right columns: the real labels.", declared, protocol["training_draws"],
                             "its accuracy on the test split (top panels) or its agreement on the Berlin scene (bottom panels)")
    paired = (paired[0], "The centre column holds the gate models that work on backbone features, the right column those that work on the image. "
              + paired[1])
    lines += adv_figure(
        "eo/eurosat_advantage_quantum.png", "Geometric difference, paired differences, and labels needed on EuroSAT",
        "The same question as for the hyperspectral scenes: does a gate model do anything here that a classical model does not? The left column "
        "asks it for any labels and in labels saved; the other two columns ask it for the real labels.",
        (adv_geometry_item("Top left: the geometric difference.", declared, "the RBF kernel that the SVM on eight PCA features chose", "image"),
         paired, adv_frontier_item("Bottom left: labels needed.", declared, "images")))
    rows, counts = adv_geometry_rows(data, top, "svm_reduced", gate)
    lines += table(["Gate model", "g / sqrt(N) from the RBF kernel on 8 PCA features", "Its training-error term",
                    f"Status at g <= {declared['g_threshold_share_of_sqrt_rows']:g} sqrt(N)", "g / sqrt(N) by the paper's rule"], rows)
    other, other_counts = adv_geometry_rows(data, top, "logistic", gate)
    lines += [f"At {top} training images per class, on a random subset of at most {data['geometry'][top][0][0]['subset_rows']:,} of them; mean ± s.d. over "
              f"{protocol['diagnostic_draws']} draws. The classical kernel is guaranteed comparable to "
              + adv_comparable(counts, data["models"], "draws")
              + ". The linear kernel on the 512 backbone features, which is the kernel of the logistic regression, is guaranteed comparable to "
              + adv_comparable(other_counts, data["models"], "draws")
              + ". The models on the image and on 16 bits do not get the eight PCA features, so for them the RBF kernel is a reference, not a control "
              "on the same inputs.", ""]
    lines += adv_figure(
        "eo/eurosat_advantage_verdicts.png", "Verdict of quantum-advantage-checker for every EuroSAT model with classical comparators",
        "Each cell of the two grids is one model at one training size and holds the outcome of the paired comparison with its classical "
        "comparators: on the test split at the left, on the Berlin scene in the centre.",
        (adv_verdict_item("The four outcomes.", protocol["training_draws"]),
         adv_seconds_item("Right: seconds.", top, "images")))
    sets ={name: {"comparisons": data["quality_comparisons"][quality], "models": data["models"]}
            for quality, name in (("test", "EuroSAT test split"), ("berlin_balanced", "Berlin scene"))}
    lines += table(["Model", "Family", "Compared with"] + [f"{s}: {c}" for s in sets for c in (f"at {adv_join(steps)} per class", f"lead at {top}")],
                   adv_verdict_rows(sets, top))
    first = data.get("first_pass_comparisons", {})
    earlier = ""
    if first.get("test"):
        parts, still = [], []
        for quality, name in (("test", "the test split"), ("berlin_balanced", "the Berlin scene")):
            for key, entry in first[quality].items():
                was = [str(size) for size in entry["sizes_evaluated"] if adv_size_verdict(entry, size) == "ahead"]
                still += [f"{size} on {name}" for size in entry["sizes_evaluated"] if adv_size_verdict(data["quality_comparisons"][quality][key], size) == "ahead"]
                if was:
                    parts.append(f"at {adv_join(was)} images per class on {name}")
        if parts:
            control = data["runs"]["random_filter_control"][low]["test"]
            rows = {name: next(r for r in rows if str(r["size"]) == top) for name, rows in data["quality_comparisons"]["test"]["quanvolution"]["per_model"].items()}
            leads = adv_join(f"{r['mean']:+.1f} ± {r['ci95_half_width']:.1f} points over {name}" for name, r in rows.items())
            small = [adv_mean(data["runs"][k][top]["test"]) for k in ("quanvolution", "random_filter_control", "cnn_control")]
            earlier = ("As first run, quanvolution was compared only with the control `run.py` gives it, random classical filters before the same CNN, and "
                       "the package found it ahead " + adv_join(parts) + f". That control scores {adv_pm(control)}% on the test split at {low} images per "
                       "class, which is chance for ten classes, so a second classical comparator was added before the result was used: the CNN with a "
                       "classical layer, trained on the same images. With both comparators the package finds quanvolution ahead "
                       + (f"at {adv_join(still)}" if still else "at no size") + f". At {top} images per class its lead on the test split is {leads}, "
                       "with a 95% interval; a lead that the test cannot separate from the tolerance for one comparator leaves the size undecided. All "
                       f"three are small networks trained from scratch that reach {adv_span(small)}% there, where logistic regression on backbone "
                       f"features reaches {adv_pm(data['runs']['logistic'][top]['test'])}% from the same images, so this is a difference between weak "
                       "models and not a case for the task. Both verdicts are saved. ")
    lines += [f"The same paired comparison as for the hyperspectral scenes, at a tolerance of {declared['accuracy_epsilon']:g} points and level "
              f"{declared['alpha']:g}, once for accuracy on the test split and once for agreement on the Berlin scene. " + earlier + ""
              + adv_tally_sentence({"the test split": sets["EuroSAT test split"]}, gate, "the gate models on the test split (model, training size)") + " "
              + adv_tally_sentence({"the Berlin scene": sets["Berlin scene"]}, gate, "the gate models on the Berlin scene") + " On the test split, "
              + adv_strict_sentence({"the test split": sets["EuroSAT test split"]}, gate, declared["accuracy_epsilon_strict"]).replace("At the", "at the", 1), ""]
    lines += adv_frontier_table(results, {"gate": ("gate", "gate models")}, "images", "test")
    lines += [adv_seconds_sentence(results, top, gate, "images") + " The whole backward pass of a hybrid network counts as circuit work here, which "
              "understates the classical part of the three models with a CNN.", ""]
    return lines


def advantage_check():
    hyper, euro = advantage_hyperspectral(), advantage_eurosat()
    if not hyper and not euro:
        return []
    source = next(d for d in [load(f"hyperspectral/{name}_advantage.json") for name in ADVANTAGE_SCENES] + [load("eo/eurosat_advantage.json")] if d)
    lines = ["## Capacity, generalization, and the case for a quantum advantage", "",
             f"The `quantum-advantage-checker` package (version {source['checker']['version']}) asks of a quantum method whether it does a matched "
             "task better or faster than a classical one, and records what each conclusion rests on. Its L1 learning layer treats every model, quantum "
             "or classical, as a feature map with a read-out and applies published metrics to it. Here that layer is applied to the models of this "
             "benchmark. The package computes every metric; `qc4eo/advantage.py` hands it models and data, and `hyperspectral/advantage_check.py` and "
             "`eo/advantage_check.py` run the study. The package is not on PyPI, so these two scripts need it installed from its own checkout.", "",
             "Three questions, each with the quantities the package offers for it:", "",
             "- **Capacity.** Numerical rank, ridge effective degrees of freedom (Hastie, Tibshirani and Friedman 2009), and the effective dimension of "
             "Abbas et al. (2021): for the linear read-out of each model on its training rows, and for trainable networks from Fisher matrices at "
             "random parameters. A kernel machine enters as the N-column feature matrix whose Gram matrix is its kernel, so its read-out has one "
             "parameter per training row.",
             "- **Generalization.** Measured: accuracy on the training rows, on unseen rows of the same kind, and on rows far from them. Predicted from "
             "the training rows alone: kernel-target alignment (Cortes, Mohri and Rostamizadeh 2012), the share of the labels in the kernel's leading "
             "directions (Canatar, Bordelon and Pehlevan 2021), and the model complexity s_K of Huang et al. (2021).",
             "- **A quantum advantage.** The geometric difference of Huang et al. (2021) from a classical kernel to the quantum model, which says whether "
             "a classical model is guaranteed to do as well for any labels; paired tests of held-out quality against classical comparators on the same "
             "inputs; and the fewest labels at which each side reaches a declared accuracy.", "",
             "What this cannot show. Circuits are simulated exactly and QUBOs are solved by simulated annealing, so nothing here is a hardware result. "
             "The seconds are classical seconds: a quantum model's are what is left when its simulated circuit work is taken out, and the time a device "
             "would need for that work is not estimated. The package reports `practical_quantum_advantage: NOT_EVALUATED` in every case. The tolerance "
             "of the paired tests, the accuracy targets, and the threshold on the geometric difference were fixed in the scripts before the study was "
             "run, but after the accuracies of the earlier studies were known; every per-draw score is saved, so another tolerance can be applied.", ""]
    return lines + hyper + euro


def advantage_findings():
    """Summary sentences of the advantage check, for the list at the top of the report."""
    out = []
    found = {name: load(f"hyperspectral/{name}_advantage.json") for name in ADVANTAGE_SCENES}
    results = {name: data for name, data in found.items() if data}
    euro = load("eo/eurosat_advantage.json")
    if not results and not euro:
        return out
    sets, gate_cells = {}, []
    if results:
        first = next(iter(results.values()))
        top = adv_sizes(first)[-1]
        gate = adv_group(first, "gate")
        sets = {d["scene"]: {"comparisons": d["quality_comparisons"], "models": d["models"]} for d in results.values()}
        counts, ahead = adv_tally(sets, gate)
        value = lambda d, k: adv_mean(adv_criterion(d, k, top, "normalized_effective_dimension"))
        accuracy = lambda d, k: adv_mean(d["runs"][k][top]["held_out"])
        zz = [(value(d, "quantum_kernel_zz"), value(d, "svm_reduced"), accuracy(d, "quantum_kernel_zz"), accuracy(d, "svm_reduced")) for d in results.values()]
        out.append(
            "**Capacity is not accuracy.** By the effective dimension of Abbas et al. (2021), computed with the quantum-advantage-checker "
            f"package, the read-out of the ZZ quantum kernel uses {adv_span([z[0] for z in zz], '{:.2f}')} of its parameters on the {len(results)} "
            f"hyperspectral scenes and the RBF kernel on the same eight inputs {adv_span([z[1] for z in zz], '{:.2f}')}; on the held-out blocks the ZZ kernel "
            f"scores {adv_span([z[2] for z in zz])}% and the RBF kernel {adv_span([z[3] for z in zz])}%. Over all models the rank correlation between "
            "that share and held-out accuracy is "
            + adv_join(f"{d['diagnostic_rank_correlation']['normalized_effective_dimension']['held_out']:+.2f} on {d['scene']}" for d in results.values()) + ".")
        total = sum(counts.values())
        heading = ("The checker finds no case for a quantum advantage on the hyperspectral scenes." if counts["ahead"] == 0
                   else "The checker's paired tests on the hyperspectral scenes.")
        frontier = [f["observed"]["status"] for d in results.values() for f in d["frontiers"]["gate"]]
        out.append(
            f"**{heading}** Held-out accuracy of the four gate models was compared, paired over {first['protocol']['training_draws']} training draws, with "
            f"classical models on the same eight inputs at a tolerance of {first['protocol']['declared']['accuracy_epsilon']:g} points. Of {total} cells "
            f"(model, scene, training size), {counts['matched']} have a classical model that is as good (within the tolerance, or better) and whose whole "
            f"run costs no more classical seconds than the classical part of the quantum model, {counts['quality']} have a classical model that is as good "
            f"but costs more classical seconds, {counts['open']} are undecided, and {counts['ahead']} show the gate model ahead"
            + (f" ({adv_join(ahead)})" if ahead else "")
            + f". To reach a given held-out accuracy, a classical model needs no more labelled pixels than the best gate model in "
            f"{frontier.count('CLASSICAL_MATCHES_OR_BETTERS')} of {len(frontier)} scene-target pairs, and the gate model needs fewer in "
            f"{frontier.count('EMPIRICAL_QML_RESOURCE_SAVING')}. Circuits are simulated; hardware run time is not estimated.")
    if euro:
        gate = adv_group(euro, "gate")
        parts = []
        for quality, name in (("test", "the EuroSAT test split"), ("berlin_balanced", "the Berlin scene")):
            counts, ahead = adv_tally({name: {"comparisons": euro["quality_comparisons"][quality], "models": euro["models"]}}, gate)
            parts.append(f"on {name}, {counts['matched']} of {sum(counts.values())} cells (model, training size) have a classical comparator that is as "
                         f"good and no slower, {counts['quality']} one that is as good but slower, {counts['open']} are undecided, and {counts['ahead']} "
                         "show the gate model ahead" + (f" ({adv_join(ahead)})" if ahead else ""))
        out.append(f"**The same check on EuroSAT, with every model on equal training draws.** For the {len(gate)} gate models against their classical "
                   f"comparators: {'; '.join(parts)}.")
    return out


# ----------------------------------------------------------------------------
# A learned parameterization inside a running model (two-scale Lorenz-96)
# ----------------------------------------------------------------------------
PAR = "climate/parameterization_lorenz96"
PAR_SCORES = (("r2", "variance of U explained (%)", 1), ("valid_time", "valid time of a forecast (model time units)", 2),
              ("hellinger", "Hellinger distance of the climate", 3))
PAR_BETTER = {"r2": 1, "valid_time": 1, "hellinger": -1}  # the sign of a difference that favours the first model
PAR_SHORT = {"linear": "linear regression", "cubic": "the cubic polynomial", "mlp_equal": "the MLP of the circuit's size", "mlp_wide": "the wide MLP",
             "circuit": "the circuit", "circuit_product": "the circuit without entanglement"}
PAR_NAME = {"linear": "Linear regression", "cubic": "Cubic polynomial", "mlp_equal": "MLP with the circuit's parameter count",
            "mlp_wide": "MLP, two hidden layers of 32 units", "circuit": "Circuit, 5 qubits", "circuit_product": "Circuit, 5 qubits, no entanglement"}


def par_tag(forcing):
    return f"{forcing:g}"


def par_pm(values, digits):
    values = [v for v in values if v is not None]
    return f"{adv_mean(values):.{digits}f} ± {adv_std(values):.{digits}f}" if values else ""


def par_difference(d, digits):
    """A paired difference with its 95% interval; bold when the interval excludes zero."""
    text = f"{d['mean']:+.{digits}f} ± {d['ci95']:.{digits}f}"
    return f"**{text}**" if abs(d["mean"]) > d["ci95"] else text


def par_verdict(d, score):
    """ahead, behind, or level: whether the 95% interval of a paired difference excludes zero, and on which side."""
    if abs(d["mean"]) <= d["ci95"]:
        return "level"
    return "ahead" if d["mean"] * PAR_BETTER[score] > 0 else "behind"


def par_family(m, key):
    return "Gate-based (simulated)" if key in m["gate_models"] else "Classical"


def par_training_table(m, name):
    s, truth, det = m["setup"], m["truth"], m["per_draw"]["deterministic"][name]
    train = par_tag(s["training_forcing"])
    rows = []
    for key in m["order"]:
        here = det[key]["by_forcing"][train]
        rows.append((m["labels"][name][key], par_family(m, key), det[key]["parameters"][0], par_pm(det[key]["train_r2"], 1), par_pm(here["r2"], 1),
                     par_pm(here["valid_time"], 2), par_pm(here["hellinger"], 3)))
    base = truth[train]
    rows += [("Reduced model without a closure", "", "", "", "", f"{base['no_closure']['valid_time']:.2f}", f"{base['no_closure']['hellinger']:.3f}"),
             ("Full model restarted with the fast variables of another trajectory", "", "", "", "",
              f"{base['full_model_with_unknown_fast_variables_valid_time']:.2f}", ""),
             ("Two halves of the full model's own trajectories (floor of the distance)", "", "", "", "", "", f"{base['hellinger_of_two_halves']:.3f}")]
    return table(("Closure", "Family", "Parameters", "Training rows: variance of U explained (%)", "Test trajectories: variance of U explained (%)",
                  "Valid time of a forecast (time units)", "Hellinger distance of the climate"), rows)


def par_forcing_table(m, score, digits):
    s, det, ref = m["setup"], m["per_draw"]["deterministic"], m["per_draw"]["reference"]
    forcings = s["test_forcings"]

    def cell(entry):
        """Mean and spread of the score; for an online score, also the share of trajectories that blew up, when there is one."""
        blown = adv_mean(entry["blown"])
        return par_pm(entry[score], digits) + (f" ({100 * blown:.0f}% blew up)" if blown > 0 and score != "r2" else "")

    rows = []
    for name, spec in s["inputs"].items():
        for key in m["order"]:
            rows.append([spec["label"], m["labels"][name][key]] + [cell(det[name][key]["by_forcing"][par_tag(f)]) for f in forcings])
        rows.append([spec["label"], "Wide MLP trained in the test climate (reference)"] + [cell(ref[name][par_tag(f)]) for f in forcings])
    header = ["Inputs", "Closure"] + [f"F = {f:g}" + (" (training climate)" if f == s["training_forcing"] else "") for f in forcings]
    return table(header, rows)


def par_paired_table(m, key):
    s, differences = m["setup"], m["paired_differences"]
    train, strongest = par_tag(s["training_forcing"]), par_tag(s["test_forcings"][-1])
    rows = []
    for name, spec in s["inputs"].items():
        for other in [k for k in m["order"] if k != key]:
            d = differences[name][key][other]
            rows.append([spec["label"], m["labels"][name][other]] + [par_difference(d[score][f], digits) for score, _, digits in PAR_SCORES for f in (train, strongest)])
    header = ["Inputs", "Minus this closure"] + [f"{adv_sentence(title.split(' (')[0])}, F = {f}" for _, title, _ in PAR_SCORES for f in (train, strongest)]
    return table(header, rows)


def par_shots_table(m, name):
    s, sto, det = m["setup"], m["per_draw"]["stochastic"][name], m["per_draw"]["deterministic"][name]
    exact = det["circuit"]["by_forcing"][par_tag(s["training_forcing"])]
    rows = [("Circuit, exact expectation values (no noise)", "0", par_pm(exact["valid_time"], 2), par_pm(exact["hellinger"], 3),
             par_pm(exact["error_at_1_ensemble_starts"], 2), "no spread")]
    for variant in m["variants"]:
        v = sto[variant]
        rows.append((m["variant_labels"][variant], f"{adv_mean(v['noise_deviation']):.2f}", par_pm(v["valid_time"], 2), par_pm(v["hellinger"], 3),
                     par_pm(v["ensemble_error_at_1"], 2), par_pm(v["spread_to_error"], 2)))
    return table(("Closure", "Noise per call (std, units of U)", "Valid time of one forecast", "Hellinger distance of the climate",
                  "Error of the ensemble mean at lead 1 (std of X)", "Ensemble spread / error of its mean"), rows)


def par_capacity_table(m):
    s, checker = m["setup"], m["checker"]
    rows = []
    for name, spec in s["inputs"].items():
        for key in m["order"]:
            c = checker["diagnostics"][name][key]
            g = adv_mean([a / b ** 0.5 for a, b in zip(c["g_rbf_vs_model"], c["geometry_rows"])])
            rows.append((spec["label"], m["labels"][name][key], c["feature_count"][0], f"{adv_mean(c['normalized_effective_dimension']):.2f}",
                         f"{adv_mean(c['kernel_target_alignment']):.2f}", f"{adv_mean(c['model_complexity_share']):.3f}",
                         f"{adv_mean(c['model_complexity_training_share']):.3f}", f"{g:.2f}"))
    return table(("Inputs", "Closure", "Features of the read-out", "Effective dimension / features", "Kernel-target alignment",
                  "Model complexity s_K / rows", "Its training-error term / rows", "Geometric difference from an RBF kernel on the inputs to the closure, g / sqrt(rows)"), rows)


def par_fisher_table(m):
    s, fisher = m["setup"], m["checker"]["fisher"]
    counts = next(iter(fisher.values()))["models"]["circuit"]["data_counts"]
    rows = []
    for name, spec in s["inputs"].items():
        for key in ("circuit", "circuit_product", "mlp_equal"):
            curve = fisher[name]["models"][key]
            rows.append([spec["label"], m["labels"][name][key], curve["parameters"]] + [f"{v:.2f}" for v in curve["normalized"]])
    return table(["Inputs", "Model", "Parameters"] + [f"{n:,} data" for n in counts], rows)


PAR_WHAT = {"r2": "the variance of U explained", "valid_time": "the valid time", "hellinger": "the Hellinger distance"}


def par_mean(m, name, key, forcing, score):
    return adv_mean(m["per_draw"]["deterministic"][name][key]["by_forcing"][forcing][score])


def par_pair(m, name, a, b, forcing):
    """Closure ``a`` against closure ``b`` on the same inputs at one forcing, score by score, as one clause."""
    d = m["paired_differences"][name][a][b]
    parts = []
    for score, _, digits in PAR_SCORES:
        here = d[score][forcing]
        parts.append(f"{PAR_WHAT[score]} is {par_mean(m, name, a, forcing, score):.{digits}f} against {par_mean(m, name, b, forcing, score):.{digits}f} "
                     f"({here['mean']:+.{digits}f} ± {here['ci95']:.{digits}f}, {par_verdict(here, score)})")
    return adv_join(parts)


def par_tally(m, key, forcings):
    """One circuit against each classical closure, over input sets, scores, and forcings: the verdicts, and the cells where it leads all of them."""
    classical = [k for k in m["order"] if k not in m["gate_models"]]
    counts, by_other, ahead_of_all, cells = {"level": 0, "ahead": 0, "behind": 0}, {"ahead": {}, "behind": {}}, [], 0
    for name, spec in m["setup"]["inputs"].items():
        for score, _, _ in PAR_SCORES:
            for f in forcings:
                verdicts = {other: par_verdict(m["paired_differences"][name][key][other][score][par_tag(f)], score) for other in classical}
                cells += 1
                for other, verdict in verdicts.items():
                    counts[verdict] += 1
                    if verdict != "level":
                        by_other[verdict][other] = by_other[verdict].get(other, 0) + 1
                if all(verdict == "ahead" for verdict in verdicts.values()):
                    ahead_of_all.append(f"{PAR_WHAT[score]} at F = {f:g} with {spec['label']}")
    return counts, by_other, ahead_of_all, cells


def par_tally_sentence(m, key, forcings, where):
    counts, by_other, ahead_of_all, cells = par_tally(m, key, forcings)
    split = lambda verdict: (" (" + adv_join(f"{n} against {PAR_SHORT[other]}" for other, n in by_other[verdict].items()) + ")") if by_other[verdict] else ""
    text = (f"{where}, {PAR_SHORT[key]} is level with a classical closure on the same inputs in {counts['level']} of {sum(counts.values())} comparisons, "
            f"behind in {counts['behind']}{split('behind')}, and ahead in {counts['ahead']}{split('ahead')}")
    text += f". It is ahead of all four classical closures at once in {len(ahead_of_all)} of the {cells} cells of input set, score, and forcing"
    return text + (": " + adv_join(ahead_of_all) + "." if ahead_of_all else ".")


def par_counterpart(m, forcings):
    """Verdicts of the circuit against the MLP with the same number of parameters, over input sets, scores, and the given forcings."""
    counts = {"level": 0, "ahead": 0, "behind": 0}
    for name in m["setup"]["inputs"]:
        for score, _, _ in PAR_SCORES:
            for f in forcings:
                counts[par_verdict(m["paired_differences"][name]["circuit"]["mlp_equal"][score][par_tag(f)], score)] += 1
    return counts


def par_summary(m):
    """The findings of the study as short bullet points, each computed from the result file."""
    s, sto, gain = m["setup"], m["per_draw"]["stochastic"]["stencil"], m["gain_from_the_neighbours"]
    forcings = s["test_forcings"]
    train, strongest = par_tag(s["training_forcing"]), par_tag(forcings[-1])
    beyond = [f for f in forcings if f > s["training_forcing"]]
    mean = lambda key, forcing, score: par_mean(m, "stencil", key, forcing, score)
    here, away = par_counterpart(m, [s["training_forcing"]]), par_counterpart(m, beyond)
    wide = m["paired_differences"]["stencil"]["circuit"]["mlp_wide"]["r2"][train]
    det = m["per_draw"]["deterministic"]
    times = det["stencil"]["mlp_wide"]["parameters"][0] / det["stencil"]["circuit"]["parameters"][0]
    blown = max(adv_mean(det[name]["cubic"]["by_forcing"][strongest]["blown"]) for name in s["inputs"])
    published = par_published_blown(strongest)
    others = max(adv_mean(det[name][key]["by_forcing"][par_tag(f)]["blown"]) for name in s["inputs"] for key in m["order"] if key != "cubic" for f in forcings)
    few, some, many = s["shots"][0], s["shots"][1], s["shots"][2]
    shots = lambda n, score: adv_mean(sto[f"shots_{n}"][score])
    exact = m["per_draw"]["deterministic"]["stencil"]["circuit"]["by_forcing"][train]
    counts = {"matched": 0, "quality": 0, "open": 0, "ahead": 0}
    if m["checker"].get("available"):
        for per_circuit in m["checker"]["comparisons"].values():
            for per_score in per_circuit.values():
                for per_forcing in per_score.values():
                    for entry in per_forcing.values():
                        counts[adv_size_verdict(entry, str(s["training_rows"]))] += 1
    out = [
        f"- **In the climate it was trained in, the circuit is as good as the MLP with the same number of parameters.** With five inputs it explains "
        f"{mean('circuit', train, 'r2'):.1f}% of the variance of U against {mean('mlp_equal', train, 'r2'):.1f}%, and the reduced model forecasts for "
        f"{mean('circuit', train, 'valid_time'):.2f} against {mean('mlp_equal', train, 'valid_time'):.2f} time units. Paired over the draws, the two are level "
        f"in {here['level']} of {sum(here.values())} comparisons (two input sets, three scores). The MLP with {times:.0f} times as many parameters "
        f"explains {-wide['mean']:.1f} points more than the circuit.",
        f"- **A better offline score is not a better forecast.** The neighbours of X_k raise the variance the circuit explains by "
        f"{gain['circuit']['r2'][train]['mean']:.1f} points and change its valid time by {gain['circuit']['valid_time'][train]['mean']:+.2f} ± "
        f"{gain['circuit']['valid_time'][train]['ci95']:.2f} time units; for the MLP of its size it is {gain['mlp_equal']['r2'][train]['mean']:.1f} points and "
        f"{gain['mlp_equal']['valid_time'][train]['mean']:+.2f} ± {gain['mlp_equal']['valid_time'][train]['ci95']:.2f}.",
        f"- **Outside the training climate the circuit loses more than the MLP.** At F = {strongest} with five inputs it explains "
        f"{mean('circuit', strongest, 'r2'):.1f}% against {mean('mlp_equal', strongest, 'r2'):.1f}%, and by the Hellinger distance its climate is "
        f"{mean('circuit', strongest, 'hellinger') / mean('mlp_equal', strongest, 'hellinger'):.0f} times as far from the full model's. At the "
        f"{len(beyond)} forcings above the training one the circuit is behind that MLP in {away['behind']} of {sum(away.values())} comparisons. A circuit "
        "is periodic in its inputs: beyond the range it was trained on it turns back, where an MLP levels off as the full model does.",
        f"- **A cubic closure can blow up there; a circuit or an MLP does not.** With the cubic polynomial as this study fits it, up to "
        f"{100 * blown:.0f}% of the trajectories at F = {strongest} blow up"
        + ("" if published is None else f"; with the coefficients published for this model, {100 * published:.0f}% do") + ". "
        + ("The output of a circuit and of an MLP is bounded, and no trajectory blew up with any other closure." if others == 0 else
           f"With the other closures at most {100 * others:.1f}% do."),
        f"- **The circuit needs few shots.** Called with {many} shots per time step the reduced model forecasts for {shots(many, 'valid_time'):.2f} time units, "
        f"against {adv_mean(exact['valid_time']):.2f} with exact expectation values; with {few} shot it is {shots(few, 'valid_time'):.2f}. The mean of "
        f"{s['ensemble_members']} forecasts with {some} shots each is as accurate as the forecast without noise "
        f"({shots(some, 'ensemble_error_at_1'):.2f} against {adv_mean(exact['error_at_1_ensemble_starts']):.2f} standard deviations of X at lead 1). "
        "Gaussian noise of the same variance does the same, so this is a property of the noise, not of its quantum origin.",
    ]
    if m["checker"].get("available"):
        out.append(f"- **No circuit is ahead of the classical closures.** By the checker's paired test at a declared tolerance, {counts['ahead']} of "
                   f"{sum(counts.values())} cells (two circuits, two input sets, three scores, {len(forcings)} forcings) show a circuit ahead of all four "
                   f"classical closures; in {counts['matched'] + counts['quality']} a classical closure is as good or better.")
    check = load(f"{PAR}_published.json")
    if check is not None:
        fits = check["metrics"]["reproduced"]
        out.append("- **The test bed is the published one.** Fitted as Arnold et al. (2013) fit it, the cubic closure of this repository's model is "
                   f"the one they print, for both of their settings: the curves differ by {max(f['over_one_step']['rms_from_the_published_cubic'] for f in fits.values()):.2f} "
                   f"at most, where the quantity itself varies by {min(f['over_one_step']['target_std'] for f in fits.values()):.1f} or more. The question "
                   "of the study comes from one article and the test bed from another; which part comes from where is in the table below.")
    return out + [""]


def par_neighbours_table(m):
    s, gain = m["setup"], m["gain_from_the_neighbours"]
    train, strongest = par_tag(s["training_forcing"]), par_tag(s["test_forcings"][-1])
    rows = [[PAR_NAME[key]] + [par_difference(gain[key][score][f], digits) for score, _, digits in PAR_SCORES for f in (train, strongest)] for key in m["order"]]
    return table(["Closure"] + [f"{adv_sentence(title.split(' (')[0])}, F = {f}" for _, title, _ in PAR_SCORES for f in (train, strongest)], rows)


def par_shift_sentences(m):
    """What leaving the training climate costs, against the wide MLP that was trained in the test climate."""
    s, ref, cost = m["setup"], m["per_draw"]["reference"], m["cost_of_leaving_the_training_climate"]
    strongest, weakest = par_tag(s["test_forcings"][-1]), par_tag(s["test_forcings"][0])
    out = []
    for forcing, where in ((strongest, "where X_k leaves the range of the training climate"), (weakest, "where X_k stays inside that range")):
        parts = []
        for name, spec in s["inputs"].items():
            scores = {key: par_mean(m, name, key, forcing, "r2") for key in m["order"]}
            low, high = min(scores, key=scores.get), max(scores, key=scores.get)
            parts.append(f"with {spec['label']}, the closures trained at F = {par_tag(s['training_forcing'])} explain between {scores[low]:.1f}% "
                         f"({PAR_SHORT[low]}) and {scores[high]:.1f}% ({PAR_SHORT[high]}) of the variance of U, and the wide MLP trained at F = {forcing} "
                         f"explains {adv_mean(ref[name][forcing]['r2']):.1f}%")
        behind = {score: sum(par_verdict(cost[name][key][score][forcing], score) == "behind" for name in s["inputs"] for key in m["order"])
                  for score, _, _ in PAR_SCORES}
        total = len(s["inputs"]) * len(m["order"])
        out.append(f"At F = {forcing}, {where}: " + "; ".join(parts) + ". "
                   f"Of the {total} closures, {behind['r2']} are behind that reference in the variance explained, {behind['valid_time']} in the valid time, and "
                   f"{behind['hellinger']} in the Hellinger distance (paired over the draws, 95% interval).")
    blown = [(spec["label"], key, f, adv_mean(m["per_draw"]["deterministic"][name][key]["by_forcing"][par_tag(f)]["blown"]))
             for name, spec in s["inputs"].items() for key in m["order"] for f in s["test_forcings"]]
    blown = [b for b in blown if b[3] > 0]
    if blown:
        out.append("Share of the test trajectories on which the reduced model blew up, mean over the draws: "
                   + adv_join(f"{100 * share:.1f}% with {PAR_SHORT[key]} on {inputs} at F = {f:g}" for inputs, key, f, share in blown)
                   + ". No other closure blew up at any forcing. The online scores of a closure that blew up are taken over the values that stayed finite, "
                   "so its Hellinger distance understates how far its climate is from the full model's.")
    else:
        out.append("No trajectory of any closure blew up at any forcing.")
    return out


def par_order_sentence(m):
    s, orders = m["setup"], m["rank_correlation_of_offline_and_online_scores"]
    train, strongest = par_tag(s["training_forcing"]), par_tag(s["test_forcings"][-1])
    show = lambda value: "n/a" if value is None else f"{value:+.2f}"
    return (f"Does the offline score order the closures as the online scores do? Over the {len(s['inputs']) * len(m['order'])} closures, the rank correlation of the "
            f"variance explained with the valid time is {show(orders[train]['r2_against_valid_time'])} in the training climate and "
            f"{show(orders[strongest]['r2_against_valid_time'])} at F = {strongest}; with the Hellinger distance, where lower is better, it is "
            f"{show(orders[train]['r2_against_hellinger'])} and {show(orders[strongest]['r2_against_hellinger'])}.")


def par_shots_sentences(m):
    s, sto, det = m["setup"], m["per_draw"]["stochastic"], m["per_draw"]["deterministic"]
    train, shots = par_tag(s["training_forcing"]), s["shots"]
    out = []
    for name, spec in s["inputs"].items():
        exact = det[name]["circuit"]["by_forcing"][train]
        mean = lambda variant, score: adv_mean(sto[name][variant][score])
        gap = {score: max(abs(mean(f"shots_{n}", score) - mean(f"gaussian_{n}", score)) for n in shots) for score in ("valid_time", "ensemble_error_at_1")}
        out.append(
            f"With {spec['label']}: the valid time of one forecast is {adv_mean(exact['valid_time']):.2f} with exact expectation values and "
            + adv_join(f"{mean(f'shots_{n}', 'valid_time'):.2f} with {n:,} shot{'s' if n > 1 else ''}" for n in shots) + " per call. "
            f"The error of the mean of {s['ensemble_members']} forecasts at lead 1 is {adv_mean(exact['error_at_1_ensemble_starts']):.2f} standard deviations of X "
            "without noise and " + adv_join(f"{mean(f'shots_{n}', 'ensemble_error_at_1'):.2f} with {n:,}" for n in shots) + " shots; with red noise fitted "
            f"to the residual it is {mean('red', 'ensemble_error_at_1'):.2f}. The spread of such an ensemble is "
            + adv_join(f"{mean(f'shots_{n}', 'spread_to_error'):.2f} of the error with {n:,}" for n in shots) + f" shots and {mean('red', 'spread_to_error'):.2f} "
            f"with red noise; a reliable ensemble has {s['reliable_spread_to_error']:.2f}. The Hellinger distance of the climate is "
            f"{adv_mean(exact['hellinger']):.3f} without noise, " + adv_join(f"{mean(f'shots_{n}', 'hellinger'):.3f} with {n:,}" for n in shots)
            + f" shots, and {mean('red', 'hellinger'):.3f} with red noise. With Gaussian noise of the same variance in place of the shots, the valid "
            f"time differs by at most {gap['valid_time']:.2f} time units and the error of the ensemble mean by at most {gap['ensemble_error_at_1']:.2f}.")
    return out


def par_checker_sentences(m):
    s, checker = m["setup"], m["checker"]
    size = str(s["training_rows"])
    counts, strict = {"matched": 0, "quality": 0, "open": 0, "ahead": 0}, {"matched": 0, "quality": 0, "open": 0, "ahead": 0}
    ahead = []
    for name, spec in s["inputs"].items():
        for key in m["gate_models"]:
            for score, _, _ in PAR_SCORES:
                for forcing, entry in checker["comparisons"][name][key][score].items():
                    verdict = adv_size_verdict(entry, size)
                    counts[verdict] += 1
                    if verdict == "ahead":
                        ahead.append(f"{PAR_SHORT[key]} on {PAR_WHAT[score]} at F = {forcing} with {spec['label']}")
                    status = entry["at_strict_tolerance"]["size_status"][size]
                    strict["matched" if status == "MATCHED" else "ahead" if status == "REFERENCE_BETTER_BEYOND_EPSILON" else "open"] += 1
    declared = checker["declared"]
    eps = declared["accuracy_epsilon"]
    return [f"The checker's paired comparison asks more than the 95% intervals above: a circuit counts as ahead only if it beats every classical closure by "
            f"more than a declared tolerance ({eps['r2']:g} point of variance explained, {eps['valid_time']:g} time units of valid time, {eps['hellinger']:g} of "
            f"Hellinger distance; one-sided paired tests at level {declared['alpha']:g}). Of the {sum(counts.values())} cells (two circuits, two input sets, "
            f"three scores, {len(s['test_forcings'])} forcings), {counts['matched']} have a classical closure that is as good and costs no more classical "
            f"seconds than the classical part of the circuit, {counts['quality']} one that is as good but costs more, {counts['open']} are undecided, and "
            f"{counts['ahead']} show the circuit ahead" + (": " + adv_join(ahead) + "." if ahead else ".")
            + f" At half the tolerances the package's status is MATCHED in {strict['matched']} cells and the circuit is ahead in {strict['ahead']}. "
            "The circuits are simulated, so the seconds say nothing about a device."]


def par_capacity_guide(m):
    s, checker = m["setup"], m["checker"]
    declared, curve = checker["declared"], next(iter(checker["diagnostics"]["stencil"].values()))["complexity_curve"]["regularization"][0]
    fisher = next(iter(checker["fisher"].values()))
    return adv_figure(
        f"{PAR}_capacity.png", "Two-scale Lorenz-96: capacity of the closures and the checker's diagnostics",
        "The four panels ask whether a closure has more capacity than another, whether capacity shows in the score, and whether the circuit's features "
        f"differ from classical ones in a way a target could use. All four are computed on training rows of the first {len(checker['diagnostic_draws'])} "
        "draws, without a test trajectory.",
        (("First panel: capacity of the trainable models.",
          f"The effective dimension of Abbas et al. (2021) as a share of the parameters, for the two circuits and the MLP with the same number of "
          f"parameters, before training, from Fisher matrices at {fisher['models']['circuit']['draws']} parameter draws uniform on [-1, 1]. It is drawn "
          "against the number of data it is evaluated for, and the band is a 95% bootstrap interval over the parameter draws. Near 1: every parameter "
          "changes the output in a way of its own. Near 0: most parameters repeat what others do. A circuit line above the MLP line is more capacity at "
          "equal size, which the second panel then compares with the score."),
         ("Second panel: capacity of the read-out against the offline score.",
          "One point per closure. From left to right: the effective dimension of its read-out as a share of the read-out's features, which are the "
          "expectation values of a circuit, the last hidden layer of an MLP, or the monomials of a polynomial. Near 1 means the training rows spread "
          "evenly over all features, near 0 that a few directions hold nearly everything. From bottom to top: the variance of U the closure explains on "
          "test trajectories in the training climate. If capacity made a closure better, the points would rise to the right."),
         ("Third panel: model complexity against its training-error term.",
          f"Each curve is one closure on five inputs at {len(curve)} strengths of regularization, from {curve[0]:g} at its left end to {curve[-1]:g} at "
          "its right end. The height is the model complexity s_K / N of Huang et al. (2021): how complicated, by the closure's own kernel, the function "
          "is that reproduces the training targets. The place from left to right is the part of the targets which that function does not reproduce. Low "
          "and to the left is good: a simple function that fits. At or above the dashed line, which is the identity kernel, the bound of that paper gives "
          "no guarantee."),
         ("Fourth panel: geometric difference.",
          "g compares the feature kernel of a classical closure with that of a circuit on the same training rows, without looking at the targets, as a "
          f"share of sqrt(N). Left of the dashed line at {declared['g_threshold_share_of_sqrt_rows']:g}: whatever the circuit fits simply, the classical "
          "closure fits about as simply, so no advantage is possible on these inputs. Near the dotted line at 1 or beyond: some target exists that the "
          "circuit would learn and the classical closure would not, which is room for an advantage and not an advantage. An open marker: the "
          f"training-error term of g is above {declared['max_training_error']:g}, and then g says nothing in either direction.")))


def par_capacity_sentences(m):
    s, checker = m["setup"], m["checker"]
    last = lambda name, key: checker["fisher"][name]["models"][key]["normalized"][-1]
    counts = checker["fisher"]["stencil"]["models"]["circuit"]["data_counts"]
    parts = [f"with {spec['label']}, {last(name, 'circuit'):.2f} for the circuit, {last(name, 'circuit_product'):.2f} without entanglement, and "
             f"{last(name, 'mlp_equal'):.2f} for the MLP" for name, spec in s["inputs"].items()]
    train = par_tag(s["training_forcing"])
    scores = [f"with {spec['label']}, {par_mean(m, name, 'circuit', train, 'r2'):.1f}%, {par_mean(m, name, 'circuit_product', train, 'r2'):.1f}%, and "
              f"{par_mean(m, name, 'mlp_equal', train, 'r2'):.1f}%" for name, spec in s["inputs"].items()]
    rows = [row for name in s["inputs"] for draw in checker["geometry"][name] for row in draw]
    within = sum(row["g_tra_reference_vs_candidate"] <= checker["declared"]["max_training_error"] for row in rows)
    return [f"Capacity is not the score. Effective dimension as a share of the parameters at {counts[-1]:,} data: " + "; ".join(parts) + ". "
            "The variance of U that the same three explain in the training climate: " + "; ".join(scores) + ". "
            f"Over the {len(s['inputs']) * len(m['order'])} closures, the rank correlation between the capacity of the read-out and the variance explained is "
            + ("n/a" if checker.get("capacity_against_offline_score") is None else f"{checker['capacity_against_offline_score']:+.2f}") + ".", "",
            f"The geometric difference decides nothing here. Its training-error term is within the bound of {checker['declared']['max_training_error']:g} in "
            f"{within} of the {len(rows)} pairs of classical closure, circuit, input set, and draw; in the others the value of g says nothing in either "
            "direction. The paired comparisons above are what the conclusion rests on."]


def par_settings_table(m):
    s, det = m["setup"], m["per_draw"]["deterministic"]
    rows = []
    for name, spec in s["inputs"].items():
        for key in m["order"]:
            chosen = det[name][key]["setting"]
            rows.append((spec["label"], m["labels"][name][key], ", ".join(f"{v:g}" for v in chosen), sum(det[name][key]["setting_at_edge_of_grid"])))
    return table(("Inputs", "Closure", "Learning rate chosen in each draw", "Draws with the choice at an edge of its grid"), rows)


PAR_TARGET = {"published": "The cubic as published", "over_one_step": "This model, fitted to the article's target",
              "instantaneous": "This model, fitted to the study's target"}


def par_published_blown(forcing):
    """Share of the trajectories that blow up with the published cubic at one forcing, or None without that result file."""
    data = load(f"{PAR}_published.json")
    return None if data is None else data["metrics"]["inside_the_reduced_model"]["published"]["by_forcing"][forcing]["blown"]


def par_sources():
    """Which part of the study comes from which article, and which part is this repository's own design. No number of the study is here."""
    doi = lambda identifier: f"[doi](https://doi.org/{identifier})"
    rows = [
        ("The question: a circuit as a parameterization against a network with the same number of parameters, its capacity, and shots",
         "Pastori, Grundner, Eyring, Schwabe (2026), on the reading list",
         "Data re-uploading circuits against networks of about equal size; the effective dimension from Fisher matrices; calls with a finite number of shots",
         "The article learns cloud cover from output of the ICON model and scores it offline, on data from the distribution of its training data. Here "
         "the closure runs inside a model and is tested outside its training climate. The article's data, circuits, and numbers are not reproduced."),
        ("The test bed and its classical closures",
         f"Lorenz (1996); Arnold, Moroz, Palmer (2013), {doi('10.1098/rsta.2011.0479')}, who build on Wilks (2005), {doi('10.1256/qj.04.03')}",
         "8 slow and 256 fast variables with h = 1, b = c = 10, F = 20; time steps of 0.001 and 0.005; forecasts from the true slow variables; a cubic "
         "polynomial of X_k as the closure; red noise with the autocorrelation of the residual after one step; the Hellinger distance for the climate",
         "The closures are fitted to the subgrid term at one instant and not to the tendency over one forecast step (next part). The article has one "
         "forcing. Wilks (2005) was not read; it is cited through that article."),
        ("The circuit, and why it turns back outside its training range",
         "Pérez-Salinas et al. (2020); Schuld, Sweke, Meyer (2021); both on the reading list",
         "Data re-uploading; a circuit of this kind is a sum of sines and cosines of its inputs, so it is periodic in them",
         "Five qubits, three layers, and a ring of CNOT gates are choices of this study."),
        ("Capacity, model complexity, geometric difference, paired tests",
         "Abbas et al. (2021); Huang et al. (2021); both on the reading list, through the checker package of the capacity study",
         "The definitions", "They are applied to a regression target."),
        ("A learned closure scored inside this model and not only offline",
         f"Classical work on the same test bed, for example Rasp (2020), {doi('10.5194/gmd-13-2185-2020')}, and Gagne et al. (2020), "
         f"{doi('10.1029/2019MS001896')}",
         "The idea", "Neither protocol is followed and no number of theirs is reproduced."),
        ("Everything else", "No article",
         "",
         "Training at one forcing and testing at four others; the neighbours of X_k as inputs; the circuit with and without entanglement; shots against "
         "Gaussian noise of the same variance; the tolerances, the grids, and the ten draws. The rules are those of the Earth-observation tracks of "
         "this repository: a classical control of the same size on the same inputs, a test outside the training region, and paired tests over draws."),
    ]
    return ["#### Where each part comes from", "",
            "The five climate checks above each implement one article. This study does not: it takes its question from one article and its test bed "
            "from another, and puts them together.", ""] + table(("Part of the study", "Source", "What is taken from it", "What differs here"), rows) + [
            "No article reports the numbers of this study, so they cannot be set beside a published table. What can be checked against a "
            "publication is the test bed itself, which the next part does. A search for an article that runs a circuit inside this model found none; "
            "it was one search and not a review of the literature, and no claim of novelty is made.", ""]


def par_maps(m):
    """The forecasts as fields beside the full model, with the reading guide."""
    info = load(f"{PAR}_fields.json")
    if info is None:
        return []
    s = m["setup"]
    train, strongest = par_tag(s["training_forcing"]), par_tag(s["test_forcings"][-1])
    gap = max(v for entry in info["closures"].values() for v in entry["largest_difference_from_the_saved_forecast"].values())
    valid = lambda key, forcing: info["closures"][key]["valid_time_of_this_forecast"][forcing]
    lines = adv_figure(
        f"{PAR}_maps.png", "Two-scale Lorenz-96: one forecast of every slow variable beside the full model, with the difference below",
        "The figure is to this study what a class map beside its reference is to the Earth-observation tracks: what the reduced model does, set beside "
        "the full model, with the difference drawn below it.",
        (("Top row of each block.",
          f"One forecast as a field: the lead time from left to right, the {s['slow_variables']} slow variables from bottom to top, blue for positive "
          "and red for negative values. The first panel is the full model, which is the truth here. A closure is good for as long as its panel looks "
          "like the first."),
         ("Bottom row.",
          "The forecast minus the full model, on the colour scale of the top row. Pale means that the forecast agrees with the full model. A colour "
          "as strong as in the top row means an error as large as the variable itself. The dashed line is where the error of this forecast first "
          f"exceeds {info['valid_time_threshold']:g} standard deviations of X, which is the valid time of this one forecast."),
         ("Bottom left panel.",
          f"The same comparison over all {s['test_trajectories']} test trajectories and {len(s['training_draws'])} training draws: the error of the "
          "forecasts against the lead time. The valid time in the tables is where a forecast crosses the dashed line."),
         ("What a difference between closures looks like.",
          "The model is chaotic, so every forecast leaves the truth in the end, and the bottom row always fills with colour. A better closure keeps it "
          "pale for longer. One forecast is an example; the tables give the means.")))
    lines += [f"In this forecast the reduced model stays valid for {valid('circuit', train):.2f} time units with the circuit, {valid('mlp_equal', train):.2f} "
              f"with the MLP of its size, and {valid('cubic', train):.2f} with the cubic polynomial at F = {train}, and for {valid('circuit', strongest):.2f}, "
              f"{valid('mlp_equal', strongest):.2f}, and {valid('cubic', strongest):.2f} at F = {strongest}. The draws did not save their trained closures, "
              "so the three closures of this figure were fitted again with the setting and the seed of the first draw; their forecasts agree with the "
              "ones the draw saved " + ("exactly." if gap == 0 else f"to {gap:.0e}."), ""]
    return lines


def par_published(m):
    """The model against the cubic closure that was published for it, and what the published target changes."""
    data = load(f"{PAR}_published.json")
    if data is None:
        return []
    p = data["metrics"]
    setup, theirs, ours, inside = p["setup"], p["published"]["by_c"], p["reproduced"], p["inside_the_reduced_model"]
    study = par_tag(setup["study_time_scale_ratio"])
    other = [r for r in ours if r != study]
    train, strongest = par_tag(setup["forcing"]), par_tag(setup["test_forcings"][-1])
    number = lambda v: f"{v:.{max(0, 2 - math.floor(math.log10(abs(v))))}f}"  # three significant digits, as the article prints them
    blew = lambda share: f" ({100 * share:.0f}% blew up)" if share >= 0.01 else f" ({100 * share:.1f}% blew up)" if share > 0 else ""
    lines = ["#### The model against the published closure", "",
             "Follows: " + " ".join(data["paper"]), "", data["what_is_simulated"], "",
             f"The article prints the cubic closure U = b0 + b1 X + b2 X^2 + b3 X^3 of this model for two ratios of the time scales, c = {study} and "
             f"c = {adv_join(other)}, and the size and the memory of what the cubic leaves. These are published numbers of the test bed, and this "
             f"repository can be checked against them. The same cubic is fitted here to {setup['trajectories']} trajectories of {setup['time_units']:g} "
             "time units of this repository's model. A model that differed from the article's would not return its coefficients.", ""]
    lines += adv_figure(
        f"{PAR}_published.png", "Two-scale Lorenz-96: this repository's model against the closure published for it",
        "The top row asks whether this repository's model is the model of the article. The bottom row asks what changes when a closure is fitted to "
        "the article's target instead of the target of this study.",
        (("Top left and top middle: the published cubic and the same fit to this model.",
          "The points are the full model: the subgrid tendency against the slow variable. The thick grey line is the cubic as the article prints it, "
          "and the thin blue line is the cubic fitted to this model in the same way. If the model is the same, the blue line lies on the grey one."),
         ("Top right: the memory of what the cubic leaves.",
          "How alike the part that the cubic does not explain is to itself a number of forecast steps later. The first marker of each colour is the "
          "quantity the article publishes; it lies on the dashed line if this model reproduces it. The dashed line is a first-order process with that "
          "value, which is what the red noise of this model assumes. The markers fall below it: the residual forgets faster than the noise that is "
          "fitted to it, in the article's model as in this one."),
         ("Bottom left: the cubic fitted to each target, drawn beyond the training range.",
          f"The points are the subgrid term of the full model at F = {train} (dark) and at F = {strongest} (light). The blue line is the cubic fitted to "
          "the article's target and the red line the cubic fitted to the target of this study. Inside the shaded range, where the training data lie, "
          "the two are close. Beyond it they part, and a closure that leaves the points there is what makes trajectories blow up."),
         ("Bottom middle and bottom right: inside the reduced model.",
          "The reduced model of this study with each of the three cubics, at every forcing: how long a forecast stays valid (higher is better) and how "
          "far the climate is from the full model's (lower is better; the dotted line is the distance between two halves of the full model's own "
          "data). A ring marks a closure with which trajectories blew up, and the note beside it says how many.")))
    rows = []
    for ratio in [study] + other:
        rows.append((ratio, PAR_TARGET["published"]) + tuple(number(v) for v in theirs[ratio]["cubic"])
                    + (f"{theirs[ratio]['deviation']:.2f}", f"{theirs[ratio]['lag_one']:.3f}"))
        for key in ("over_one_step",) + (("instantaneous",) if ratio == study else ()):
            fit = ours[ratio][key]
            rows.append((ratio, PAR_TARGET[key]) + tuple(number(v) for v in fit["cubic"]) + (f"{fit['deviation']:.2f}", f"{fit['lag_one']:.3f}"))
    lines += table(("Ratio c", "Cubic", "b0", "b1", "b2", "b3", "What the cubic leaves: its spread", "And how alike it is to itself one step later"), rows)
    here, there = ours[study]["over_one_step"], ours[other[0]]["over_one_step"]
    lines += [f"Fitted as the article fits it, the cubic of this model is the published one. Over the states the model visits, the two curves differ "
              f"by {here['rms_from_the_published_cubic']:.2f} for c = {study} and by {there['rms_from_the_published_cubic']:.2f} for c = {other[0]} "
              f"(root mean square), where the tendency itself varies by {here['target_std']:.1f} and {there['target_std']:.1f}. The spread and the memory "
              "of what the cubic leaves agree with the published values as well. " + p["published"]["note"], ""]
    both = ours[study]
    lines += [f"**The target of this study is not the target of the article.** The article estimates the subgrid tendency from the series of X alone: "
              f"the tendency of the resolved terms minus the change of X_k over one forecast step of {setup['forecast_step']:g} time units (its eq. 3.3). "
              "This study takes the subgrid term itself at one instant, which the full model supplies: (h c / b) times the sum of the fast variables of "
              f"X_k. The two have a correlation of {both['correlation_of_the_two_targets']:.2f} and differ by "
              f"{both['rms_difference_of_the_two_targets']:.2f} (root mean square), because the resolved terms change within the step. Every closure "
              "of this study, classical or circuit, is fitted to the same target, so the comparisons between them are like for like. The row of the cubic "
              "polynomial in the tables below is the article's form of closure fitted to this study's target.", ""]
    rows = []
    for key in ("published", "over_one_step", "instantaneous"):
        cells = []
        for f in setup["test_forcings"]:
            entry = inside[key]["by_forcing"][par_tag(f)]
            cells.append(f"{entry['valid_time']:.2f} / {entry['hellinger']:.3f}" + blew(entry["blown"]))
        rows.append([PAR_TARGET[key]] + cells)
    det = m["per_draw"]["deterministic"]["local"]["cubic"]["by_forcing"]
    rows.append(["The cubic of this study (X_k alone, mean of the training draws)"]
                + [f"{adv_mean(det[par_tag(f)]['valid_time']):.2f} / {adv_mean(det[par_tag(f)]['hellinger']):.3f}" + blew(adv_mean(det[par_tag(f)]["blown"]))
                   for f in setup["test_forcings"]])
    lines += ["**Inside the reduced model.** Valid time of a forecast (time units) / Hellinger distance of the climate, at each forcing of the test "
              "climate; the closures are functions of X_k alone and are fitted at F = " + train + ".", ""]
    lines += table(["Cubic closure"] + [f"F = {par_tag(f)}" for f in setup["test_forcings"]], rows)
    pub, own = inside["published"]["by_forcing"], inside["instantaneous"]["by_forcing"]
    lines += [f"In the training climate the target of this study gives the better cubic: forecasts stay valid for {own[train]['valid_time']:.2f} time "
              f"units against {pub[train]['valid_time']:.2f} with the published cubic, and the climate is at a distance of {own[train]['hellinger']:.3f} "
              f"against {pub[train]['hellinger']:.3f}. At F = {strongest} it is the other way round: {100 * own[strongest]['blown']:.0f}% of the "
              f"trajectories blow up with the cubic of this study and {100 * pub[strongest]['blown']:.0f}% with the published one. The cubic control of "
              "this study is therefore not handicapped in the training climate, and its blow-ups outside it are larger than the published closure's. "
              "The last row is the check that the cubic fitted here to the study's target is the cubic of the ten draws.", "",
              "The circuits and the MLPs of this study were trained on its own target only. The study of the encoding, further below, trains them "
              "on the article's target as well.", ""]
    return lines


def parameterization_findings():
    data = load(f"{PAR}.json")
    if data is None:
        return []
    m = data["metrics"]
    s = m["setup"]
    train, strongest = par_tag(s["training_forcing"]), par_tag(s["test_forcings"][-1])
    others = [f for f in s["test_forcings"] if f != s["training_forcing"]]
    beyond = [f for f in s["test_forcings"] if f > s["training_forcing"]]
    here, away = par_counterpart(m, [s["training_forcing"]]), par_counterpart(m, beyond)
    _, _, all_here, cells_here = par_tally(m, "circuit", [s["training_forcing"]])
    _, _, all_away, cells_away = par_tally(m, "circuit", others)
    mean = lambda key, forcing, score: par_mean(m, "stencil", key, forcing, score)
    stencil = m["per_draw"]["stochastic"]["stencil"]
    exact = adv_mean(m["per_draw"]["deterministic"]["stencil"]["circuit"]["by_forcing"][train]["valid_time"])
    few, many = s["shots"][0], s["shots"][2]
    blown = max(adv_mean(m["per_draw"]["deterministic"][name]["cubic"]["by_forcing"][strongest]["blown"]) for name in s["inputs"])
    published = par_published_blown(strongest)
    return [
        f"**A circuit as a parameterization inside a running model is as good as a network of its size, in the climate it was trained in.** In the "
        f"two-scale Lorenz-96 model a five-qubit circuit estimates the effect of the {s['slow_variables'] * s['fast_variables_per_slow']} unresolved "
        f"variables on the {s['slow_variables']} resolved ones, and the reduced model runs with it. At the training forcing it explains "
        f"{mean('circuit', train, 'r2'):.1f}% of the variance of that term against {mean('mlp_equal', train, 'r2'):.1f}% for the MLP with the same number of "
        f"parameters, and the two are level in {here['level']} of {sum(here.values())} paired comparisons (two input sets; variance explained, valid time of a "
        f"forecast, distance of the climate). It is ahead of all four classical closures at once in {len(all_here) + len(all_away)} of "
        f"{cells_here + cells_away} cells over five forcings.",
        f"**Outside the training climate the circuit loses more than the network.** At a forcing of {strongest}, where the resolved variables leave the range "
        f"they had in training, the circuit explains {mean('circuit', strongest, 'r2'):.1f}% against {mean('mlp_equal', strongest, 'r2'):.1f}%, and it is behind "
        f"that MLP in {away['behind']} of {sum(away.values())} comparisons at the forcings above the training one. A circuit is periodic in its inputs and turns "
        "back beyond the range it was trained on, where the MLP levels off as the full model does."
        + (f" The cubic polynomial, the usual form of closure for this model, is worse than both there: fitted as in this study, up to {100 * blown:.0f}% "
           "of the trajectories blow up with it" + ("" if published is None else f", and with the coefficients published for the model {100 * published:.0f}%")
           + "." if blown > 0 else ""),
        f"**Inside the model, the circuit needs few shots.** Called with {many} shots per time step, the reduced model forecasts for "
        f"{adv_mean(stencil['shots_' + str(many)]['valid_time']):.2f} time units against {exact:.2f} with exact expectation values; with {few} shot it is "
        f"{adv_mean(stencil['shots_' + str(few)]['valid_time']):.2f}. Gaussian noise of the same variance does the same. Only sampling noise is simulated; "
        "nothing here measures hardware."]


def parameterization():
    data = load(f"{PAR}.json")
    if data is None:
        return []
    m = data["metrics"]
    s, truth, det, differences = m["setup"], m["truth"], m["per_draw"]["deterministic"], m["paired_differences"]
    forcings, draws = s["test_forcings"], len(s["training_draws"])
    train, strongest = par_tag(s["training_forcing"]), par_tag(forcings[-1])
    inside = [f for f in forcings if f < s["training_forcing"]]
    outside = [f for f in forcings if f > s["training_forcing"]]
    lines = ["### A learned parameterization inside a running model: the two-scale Lorenz-96 system", "",
             "Follows: " + " ".join(data["paper"]), "", data["what_is_simulated"], "",
             f"A weather or climate model resolves the large scales and estimates the effect of the small ones with a parameterization. In the "
             f"two-scale Lorenz-96 model the {s['slow_variables']} slow variables X_k stand for the resolved scales and the "
             f"{s['slow_variables'] * s['fast_variables_per_slow']} fast variables for the unresolved ones. The term U_k that the fast variables add to "
             "the equation of X_k is what a parameterization has to supply. A closure is a model that estimates U_k from the slow variables, and the "
             "reduced model is the slow equation with the closure in place of the fast variables. Every closure gets one of two sets of inputs: "
             + adv_join(spec["label"] for spec in s["inputs"].values()) + ".", "",
             f"Each closure is trained on {s['training_rows']:,} rows from {s['training_trajectories']} trajectories of the full model at the forcing "
             f"F = {train} and is scored three ways on {s['test_trajectories']} test trajectories that were generated with other seeds. Offline: the "
             "share of the variance of U_k that it explains. Online, with the reduced model started from the true slow variables: the valid time of "
             f"a forecast, which is the time until its root-mean-square error exceeds {s['valid_time_threshold']:g} standard deviations of X, and the "
             "Hellinger distance between the distribution of X_k in the reduced model and in the full model, which is 0 for equal distributions "
             f"and 1 for distributions that do not overlap. The same scores are taken at {len(forcings) - 1} forcings that no closure was trained on: "
             f"F = {adv_join(par_tag(f) for f in inside)} keep X_k inside the range of the training climate, and F = {adv_join(par_tag(f) for f in outside)} "
             f"take it outside. There are {draws} training draws; a draw is a new set of training trajectories and a new random start of every "
             f"network. Learning rates ({', '.join(f'{r:g}' for r in s['learning_rates'])}, the same grid for the circuits and the MLPs) and ridge "
             f"strengths are chosen on {s['folds']} folds grouped by trajectory. The design and the tolerances were fixed on development trajectories, "
             "generated with seeds of their own, before the run that is reported here.", ""]
    lines += ["**What it shows.**", ""] + par_summary(m)
    lines += image(f"{PAR}_summary.png", "Two-scale Lorenz-96: every closure at every test forcing")
    lines += ["Each line is one closure; the points are the means over the draws and the bars their standard deviations. Left: the offline score. "
              "Middle and right: the two scores of the reduced model that runs with the closure, on logarithmic axes. The shaded band is the forcing "
              "the closures were trained at.", ""]
    lines += par_maps(m)
    lines += par_sources()
    lines += par_published(m)

    lines += [f"#### In the training climate (F = {train})", ""]
    for name, spec in s["inputs"].items():
        lines += [f"**Inputs: {spec['label']}.**", ""] + par_training_table(m, name)
    lines += [f"Mean ± standard deviation over {draws} training draws. The test trajectories are the same for every draw. The full model restarted "
              "with the fast variables of another trajectory is a reference for the valid time and not a ceiling: fast variables that do not fit the "
              "slow ones disturb them at once.", ""]
    lines += ["**What the neighbours add.** The same closure on five inputs minus on X_k alone, paired over the draws (bold: the 95% interval excludes zero).", ""]
    lines += par_neighbours_table(m)
    lines += [par_order_sentence(m), ""]

    lines += ["#### Outside the training climate", ""]
    lines += image(f"{PAR}_closures.png", "Two-scale Lorenz-96: the closures beyond their training range, and the climate at the strongest forcing")
    lines += ["Left: what each closure of one input learned, drawn beyond the range of X_k it was trained on (shaded). The polynomials keep "
              "rising or falling, an MLP levels off, and a circuit is periodic in its input, so it turns back. Middle and right: the distribution of "
              f"X_k at F = {strongest} in the full model and in the reduced model with each closure, on a logarithmic axis, because the closures differ "
              "in the tails.", ""]
    for score, title, digits in PAR_SCORES:
        lines += [f"**{adv_sentence(title)}, by forcing of the test climate.**", ""] + par_forcing_table(m, score, digits)
    lines += [f"Mean ± standard deviation over {draws} training draws. The reference row is a wide MLP that was trained on trajectories of the test "
              "climate itself, which a closure for an unseen climate cannot have; the gap to it is what leaving the training climate costs.", ""]
    lines += [sentence for text in par_shift_sentences(m) for sentence in (text, "")]
    weakest = par_tag(forcings[0])
    far = [par_mean(m, name, key, weakest, "hellinger") for name in s["inputs"] for key in m["order"]]
    far += [adv_mean(m["per_draw"]["reference"][name][weakest]["hellinger"]) for name in s["inputs"]]
    lines += [f"The weakest forcing is a different regime. At F = {weakest} the slow variables of the full model follow a regular wave: the autocorrelation "
              f"of X_k after 10 time units is {truth[weakest]['autocorrelation_after_10_time_units']:+.2f}, against "
              f"{truth[train]['autocorrelation_after_10_time_units']:+.2f} at F = {train}, and the full model restarted with other fast variables stays valid "
              f"for {truth[weakest]['full_model_with_unknown_fast_variables_valid_time']:.2f} of the {s['forecast_horizon']:g} time units of the horizon. A "
              "forecast there either stays in phase to the end of the horizon, which caps its valid time, or drifts slowly out of phase, so the valid times "
              f"at F = {weakest} are set by the cap or by that drift and say little about a closure. The distribution of X_k has sharp peaks in that regime, and every "
              f"reduced model, the reference included, is far from it: Hellinger distances of {min(far):.2f} to {max(far):.2f}, where two halves of the "
              f"full model's own trajectories differ by {truth[weakest]['hellinger_of_two_halves']:.3f}.", ""]
    lines += image(f"{PAR}_forecast.png", "Two-scale Lorenz-96: one forecast with three closures")

    lines += ["#### The circuit against the classical closures on the same inputs", ""]
    lines += image(f"{PAR}_paired.png", "Two-scale Lorenz-96: the circuit minus a classical closure, paired over the training draws")
    lines += par_paired_table(m, "circuit")
    lines += [f"The circuit minus another closure on the same inputs and the same training draws: mean paired difference ± the half-width of its 95% "
              f"interval over {draws} draws. Bold: the interval excludes zero. A positive difference favours the circuit for the variance explained and "
              "the valid time, and a negative one for the Hellinger distance.", ""]
    others = [f for f in forcings if f != s["training_forcing"]]
    lines += [par_tally_sentence(m, "circuit", [s["training_forcing"]], "In the training climate") + " "
              + par_tally_sentence(m, "circuit", others, f"At the {len(others)} other forcings"), ""]
    lines += ["Against the MLP with the same number of parameters in the training climate: "
              + "; ".join(f"with {spec['label']}, {par_pair(m, name, 'circuit', 'mlp_equal', train)}" for name, spec in s["inputs"].items()) + ".", ""]
    lines += ["Entanglement, as the circuit minus the same circuit without its CNOT ring, in the training climate: "
              + "; ".join(f"with {spec['label']}, {par_pair(m, name, 'circuit', 'circuit_product', train)}" for name, spec in s["inputs"].items())
              + ". Without the ring every qubit sees one input and the read-out adds the qubits up, so that circuit is a sum of functions of single "
              "inputs and cannot use a product of two of them.", ""]
    if m["checker"].get("available"):
        lines += par_checker_sentences(m) + [""]

    lines += [f"#### Shots: the circuit called with a finite number of measurements per time step (F = {train})", ""]
    lines += ["The circuit is trained with exact expectation values. Here it is called inside the reduced model with a finite number of shots, a new "
              "sample at every time step and for every X_k. Two controls take the place of the shots: Gaussian noise with the variance the shots have at "
              "each input, which differs from them only in the shape of the distribution, and noise fitted to the residual of the closure on the training "
              "trajectories, white or with the memory of a first-order autoregressive process (red), which is the usual stochastic parameterization of this "
              f"model. An ensemble is {s['ensemble_members']} forecasts from the same start that differ only in the noise; if the noise stands for what the "
              "closure does not know, the spread of the ensemble matches the error of its mean.", ""]
    lines += image(f"{PAR}_shots.png", "Two-scale Lorenz-96: the circuit with shots against classical noise")
    for name, spec in s["inputs"].items():
        lines += [f"**Inputs: {spec['label']}.**", ""] + par_shots_table(m, name)
    lines += [sentence for text in par_shots_sentences(m) for sentence in (text, "")]
    memory = m["checks"]["residual_memory"]
    lines += [f"One call is one evaluation of the circuit for one X_k at one time step: {s['slow_variables']} calls per time step and "
              f"{s['slow_variables'] / s['time_step_reduced_model']:,.0f} per time unit and trajectory. The model adds up many calls, which is why noise that is "
              "large in one call matters little to the forecast. The reservoir forecast earlier in this section is the opposite case: its read-out needs "
              "every expectation value to many digits, and it loses most of its valid time at 10,000 shots.", ""]
    lines += [f"On the red noise. Its memory is fitted as the usual recipe fits it, from the autocorrelation of the residual after one time step, which is "
              f"{memory['autocorrelation'][0]:.2f} for the {memory['closure']}. A first-order process with that value still has "
              f"{memory['first_order_process'][1]:.2f} after {memory['time_units'][1]:g} time units and {memory['first_order_process'][2]:.2f} after "
              f"{memory['time_units'][2]:g}; the residual itself has {memory['autocorrelation'][1]:.2f} and {memory['autocorrelation'][2]:.2f}. The fitted "
              "noise therefore remembers for longer than the residual does, and its ensembles spread more than their error here, where the slow variables "
              "are known exactly at the start. The rows with red noise show that recipe as it is. They are not a tuned stochastic parameterization, and "
              "the shots are not ranked against them: what the shots do, Gaussian noise of the same variance does.", ""]

    if m["checker"].get("available") and m["checker"].get("diagnostics"):
        lines += ["#### Capacity, and the checker's diagnostics on training rows", ""]
        lines += par_capacity_guide(m)
        lines += par_capacity_table(m) + par_fisher_table(m)
        lines += ["First table: mean over the diagnostic draws, on 1,024 training rows. Second table: effective dimension as a share of the parameters, "
                  "by the number of data it is evaluated for.", ""]
        lines += par_capacity_sentences(m) + [""]

    checks = m["checks"]
    once = checks["closure_once_per_step_against_every_stage"]
    lines += ["#### Checks and limits", ""]
    lines += par_settings_table(m)
    lines += [f"For the polynomials the setting is the ridge strength, and its smallest value means no regularization. Checks: the NumPy evaluation of "
              f"the trained circuits agrees with the gate-by-gate simulator to {checks['fast_evaluation_against_gate_by_gate']:.0e}. The closure is called "
              f"once per time step; called at every stage of the step instead, the {once['model']} gives a valid time of {once['valid_time'][1]:.3f} "
              f"against {once['valid_time'][0]:.3f} and a Hellinger distance of {once['hellinger'][1]:.4f} against {once['hellinger'][0]:.4f}.", ""]
    lines += ["What was seen before the run. A trial of the pipeline with a training budget of three epochs printed test scores of barely trained "
              "closures. After it the learning-rate grid gained its largest value, decided on the validation errors of development trajectories; "
              "nothing else that enters a score was changed.", ""]
    lines += ["Limits. One test bed in one configuration, and the slow variables are known exactly at the start of a forecast. Every closure is "
              "fitted to the subgrid term at one instant, where the article that published the cubic closure fits the tendency over one forecast "
              "step; the study of the encoding, further below, repeats the comparison of the circuit with the MLPs on that target. A closure sees the "
              "present state only; memory enters only through the red noise. With shots, only sampling noise is simulated: no device noise, and the "
              "read-out was trained with exact expectation values. The shot study is run in the training climate only. The ten draws share one set of "
              "test trajectories. A five-qubit circuit is simulated at no cost, so nothing here bears on a quantum advantage; the study compares function "
              "families of equal size inside a running model.", ""]
    return lines


# ----------------------------------------------------------------------------
# Further studies: closures with memory, voting on calibrated probabilities, and transfer to other cities
# ----------------------------------------------------------------------------
T_QUANTILE = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}
MIN_SCORED = 30  # a score is printed only when it rests on at least this many reference samples


def draw_difference(a, b):
    """Mean paired difference a - b over the draws, and the half-width of its 95% interval from Student's t (None for one draw)."""
    d = [x - y for x, y in zip(a, b)]
    mean = sum(d) / len(d)
    if len(d) < 2:
        return {"mean": mean, "ci95": None, "count": len(d)}
    spread = (sum((v - mean) ** 2 for v in d) / (len(d) - 1)) ** 0.5
    return {"mean": mean, "ci95": T_QUANTILE[len(d) - 1] * spread / len(d) ** 0.5, "count": len(d)}


def difference_text(d, digits=1):
    """A paired difference with its interval; bold when the interval excludes zero."""
    if d["ci95"] is None:
        return f"{d['mean']:+.{digits}f}"
    text = f"{d['mean']:+.{digits}f} ± {d['ci95']:.{digits}f}"
    return f"**{text}**" if abs(d["mean"]) > d["ci95"] else text


def difference_verdict(d, higher_is_better=True):
    if d["ci95"] is None or abs(d["mean"]) <= d["ci95"]:
        return "level"
    return "ahead" if (d["mean"] > 0) == higher_is_better else "behind"


def tally(verdicts):
    counts = {name: sum(v == name for v in verdicts) for name in ("ahead", "level", "behind")}
    return counts, f"ahead in {counts['ahead']}, level in {counts['level']}, and behind in {counts['behind']} of {len(verdicts)}"


def climate_closure_followups():
    """The two pilots on the Lorenz-96 closures: the target and the encoding on three draws, and closures with memory."""
    lines = []
    full = load("climate/encoding_lorenz96.json")
    enc = load("climate/lorenz96_encoding.json")
    if enc is not None:
        setup = enc["setup"]
        cases = {case["forcing"]: {m["key"]: m for m in case["models"]} for case in enc["cases"]}
        train, strongest = int(setup["training_forcing"]), max(cases)
        pair = lambda forcing, a, b, score: draw_difference(cases[forcing][a]["per_draw"][score], cases[forcing][b]["per_draw"][score])
        lines += ["### The pilot of the target and the encoding", "",
                  "This pilot came before the study of the encoding below and asked its two questions first: what changes "
                  "when a closure is fitted to the tendency over one forecast step, as in the [article that published the cubic closure]"
                  "(https://doi.org/10.1098/rsta.2011.0479), and whether a circuit with bounded angles keeps its skill outside the training "
                  f"climate. It has {len(setup['draws'])} training draws, {setup['training_trajectories']} training trajectories per draw at "
                  f"F = {setup['training_forcing']:g}, and {setup['test_trajectories']} test trajectories per forcing, which are not those of the "
                  "main study. Two things separate it from the protocol of this report. The learning rates are fixed and not chosen by "
                  f"validation, and the circuits train for {setup['circuit_epochs']} epochs where the networks train for {setup['network_epochs']}. "
                  "The study below repeats the comparison on ten draws with equal budgets and validated learning rates, and its numbers are the "
                  "ones to use. The pilot is kept because it came first, and because it has two controls that the study below does not have: a "
                  "ridge regression on Fourier features of the inputs, and the circuit without entanglement.", "",
                  f"{setup['bounds']}. {setup['circuits']}.", ""]
        lines += image("climate/lorenz96_encoding_comparison.png", "The pilot: one forecast beside the full model for four closures, with the difference from the full model below")
        lines += ["The first column is the full model, which is the truth. Each further column is one closure: its forecast above and the "
                  "forecast minus the full model below, on one colour scale. The curves at the lower left are the error of all test forecasts "
                  "against the lead time, in the colours of the column titles.", ""]
        bounded = {score: pair(strongest, "circuit_bounded_instant", "circuit_linear_instant", score) for score in ("valid_time", "hellinger")}
        here = {score: pair(train, "circuit_bounded_instant", "circuit_linear_instant", score) for score in ("valid_time", "hellinger")}
        step = {score: pair(train, "circuit_linear_step", "mlp_equal_step", score) for score in ("valid_time", "hellinger")}
        text = ("**What the pilot shows.** On the target of the main study and at F = "
                f"{strongest}, the bounded circuit minus the circuit is {difference_text(bounded['valid_time'], 2)} time units of valid time and "
                f"{difference_text(bounded['hellinger'], 3)} of Hellinger distance (paired over the draws, with the half-width of the 95% interval; "
                f"bold when the interval excludes zero). In the training climate it is {difference_text(here['valid_time'], 2)} and "
                f"{difference_text(here['hellinger'], 3)}. On the target of the article and in the training climate, the circuit minus the MLP "
                f"of its size is {difference_text(step['valid_time'], 2)} time units and {difference_text(step['hellinger'], 3)}.")
        if full is not None:
            after = full["metrics"]["paired_differences"]["step"]["circuit_minus_mlp_equal"]
            text += (" The last comparison does not carry over to the study below, where both models choose their learning rate by "
                     f"validation: there the difference in valid time is {par_difference(after['valid_time'][str(train)], 2)}."
                     if difference_verdict(step["valid_time"]) != par_verdict(after["valid_time"][str(train)], "valid_time") else
                     " The study below, where both models choose their learning rate by validation, finds the same.")
        lines += [text, ""]
        for case in enc["cases"]:
            lines += [f"**{case['label']}.** Mean ± standard deviation over the {len(setup['draws'])} draws.", ""]
            rows = []
            for model in case["models"]:
                name = f"**{model['label']}**" if model["key"] == case["baseline"] else model["label"]
                draws = model["per_draw"]
                rows.append((name, adv_pm(draws["valid_time"], 2), adv_pm(draws["hellinger"], 3), f"{model['blown']:.1%}"))
            lines += table(("Closure", "Valid time of a forecast (time units)", "Hellinger distance of the climate", "Trajectories that blew up"), rows)
        lines += ["Bold: the classical closure with the fewest blown-up trajectories, then the longest valid time, which is the one the figure "
                  "shows; it is picked on these test scores and is a description, not a selection. The Hellinger distance is taken over the "
                  "trajectories that stayed finite.", ""]

    mem = load("climate/lorenz96_memory.json")
    if mem is not None:
        setup = mem["setup"]
        lags = ", ".join(f"{lag:g}" for lag in setup["memory_lags"])
        lines += ["### Closures with memory, and training through the model", "",
                  "A second pilot, with classical closures only. A closure with memory reads X_k and its neighbours at "
                  f"the present time and at {len(setup['memory_lags']) - 1} earlier times (lags of {lags} time units). Training through the "
                  f"model means {setup['refine_updates']} further updates in which the reduced model is run for {setup['rollout_duration']:g} "
                  "time units with the closure inside and the error of that short forecast is the loss; its control gets the same number of "
                  "updates on the error of the closure alone. The small MLP with memory has as many parameters as the small MLP without. "
                  f"{setup['history_initialization']} The protocol is that of the pilot above: {len(setup['draws'])} draws and fixed learning "
                  "rates. The ratio of the time scales c = 4 is the case in which the fast variables are not much faster than the slow ones, "
                  "so that the present state says less about them.", ""]
        lines += image("climate/lorenz96_memory_comparison.png", "Closures with memory: one forecast beside the full model for four closures, with the difference from the full model below")
        rows, verdicts = [], {"memory": [], "rollout": []}
        for case in mem["cases"]:
            models = {m["key"]: m for m in case["models"]}
            memory = draw_difference(models["mlp_history_one_step"]["per_draw"]["valid_time"], models["mlp_present_one_step"]["per_draw"]["valid_time"])
            rollout = draw_difference(models["mlp_present_rollout"]["per_draw"]["valid_time"], models["mlp_present_one_step"]["per_draw"]["valid_time"])
            verdicts["memory"].append(difference_verdict(memory)), verdicts["rollout"].append(difference_verdict(rollout))
            rows.append((case["label"], adv_pm(models["mlp_present_one_step"]["per_draw"]["valid_time"], 2), difference_text(memory, 2), difference_text(rollout, 2)))
        lines += table(("Case", "Small MLP without memory: valid time (time units)", "With memory minus without", "Trained through the model minus its control"), rows)
        lines += [f"Paired over the draws, with the half-width of the 95% interval; bold when the interval excludes zero. Memory is "
                  f"{tally(verdicts['memory'])[1]} cases, and training through the model is {tally(verdicts['rollout'])[1]}. With three draws "
                  "an interval is wide, so this pilot does not settle either question; it shows no large effect.", ""]
        for case in mem["cases"]:
            lines += [f"**{case['label']}.** Mean ± standard deviation over the {len(setup['draws'])} draws.", ""]
            rows = [((f"**{m['label']}**" if m["key"] == case["baseline"] else m["label"]), adv_pm(m["per_draw"]["valid_time"], 2),
                     adv_pm(m["per_draw"]["hellinger"], 3), f"{m['blown']:.1%}") for m in case["models"]]
            lines += table(("Closure", "Valid time of a forecast (time units)", "Hellinger distance of the climate", "Trajectories that blew up"), rows)
    return lines


def context_voting_followups():
    """Mixture representations with voting on four scenes, with the calibration that keeps the predicted class."""
    records = [p for p in sorted((RESULTS / "hyperspectral").glob("*_context_voting.json"))]
    if not records:
        return []
    data = {p.stem: load(f"hyperspectral/{p.name}") for p in records}
    first = next(iter(data.values()))
    lines = ["## Hyperspectral context, spectral mixtures, and probability voting", "",
             "A study on the held-out blocks of four scenes, with two questions. Does the representation that helped on "
             "Indian Pines, the constrained mixture kept beside its residual, help on other partitions and other scenes? And does a vote among "
             "neighbouring pixels do better on calibrated class probabilities than on the predicted classes? Kennedy Space Center is a new "
             "scene here; the model is trained and tested on separate blocks of it, as on the others.", "",
             "Five representations get the same support vector machine, the same training draws, and the same folds grouped by block: the "
             "spectra; the 3 × 3 means that stay inside a block; and three that keep a fit beside what it leaves, with free coefficients, with "
             "principal components, and with the constrained mixture. The first row of each table is the representation that validation chose "
             "among the four without the constraints. Three ways to read a map are scored on the same fitted model: the model's own classes, "
             "a hard vote (each neighbour votes with its class), and a soft vote (the neighbours' calibrated probabilities are added, with more "
             "weight where the pixel itself is unsure, and a pixel that is more than 90% sure is left alone). Each vote has a setting without "
             "any smoothing among its candidates, and settings are chosen on the training folds.", "",
             f"**Calibration.** {first.get('calibration', '')} A first version of this study used a logistic regression on the scores of the "
             "fold models in its place and reported large losses of accuracy under the name of calibration. That was a fault of the regression "
             "and not a finding: the folds are grouped by block, a fold model has not seen every class, and the regression learned from the "
             "filler score of the classes a fold model had not seen."]
    broken = load("hyperspectral/ksc_context_voting_logistic.json")
    if broken is not None:
        b = broken["partitions"]["original"]["summary"]["baseline"]
        lines[-1] += (f" On Kennedy Space Center it lowered the overall accuracy from {b['raw']['overall_accuracy']['mean']:.0f}% to "
                      f"{b['calibrated']['overall_accuracy']['mean']:.0f}%. That run is kept as a result file and as a test.")
    lines += [""]

    def values(partition, family, vote, score="overall_accuracy"):
        return [run["models"][run["baseline_family"] if family == "baseline" else family]["scores"][vote][score] for run in partition["runs"]]

    rows, verdicts, boundary = [], {"hard": [], "soft": [], "mixture": []}, []
    for stem, d in data.items():
        for key, partition in d["partitions"].items():
            label = d["scene"] + ("" if key == "original" else f", partition {key}")
            hard = draw_difference(values(partition, "baseline", "hard"), values(partition, "baseline", "raw"))
            soft = draw_difference(values(partition, "baseline", "soft"), values(partition, "baseline", "raw"))
            mixture = draw_difference(values(partition, "mixture_residual", "raw"), values(partition, "context", "raw"))
            for name, d_ in (("hard", hard), ("soft", soft), ("mixture", mixture)):
                verdicts[name].append(difference_verdict(d_))
            boundary.append(partition["runs"][0]["models"]["spectra"]["scores"]["raw"].get("boundary_pixels", 0))
            rows.append((label, f"{partition['runs'][0]['test_pixels']:,}", adv_pm(values(partition, "baseline", "raw")), difference_text(hard), difference_text(soft),
                         adv_pm(values(partition, "context", "raw")), difference_text(mixture)))
    lines += ["**What it shows.** Overall accuracy on the held-out blocks, in percent, and paired differences in points with the half-width of "
              "their 95% interval over three draws (bold: the interval excludes zero).", ""]
    lines += table(("Scene and partition", "Held-out pixels", "Chosen representation, no vote", "Hard vote minus no vote", "Soft vote minus no vote",
                    "3 × 3 means, no vote", "Constrained mixture with residual minus 3 × 3 means"), rows)
    lines += [f"The hard vote is {tally(verdicts['hard'])[1]} rows, and the soft vote is {tally(verdicts['soft'])[1]}: adding up calibrated "
              "probabilities does no better than counting classes. The constrained mixture with its residual is "
              f"{tally(verdicts['mixture'])[1]} rows against the 3 × 3 means. The four Indian Pines rows share one scene and their partitions "
              "overlap, so they are one piece of evidence seen four times, not four.", "",
              f"A score on pixels at a class boundary was part of the first version. The held-out blocks have between {min(boundary)} and "
              f"{max(boundary)} such pixels, because the labelled fields of these scenes rarely touch, so that score is not reported.", ""]
    for stem, d in data.items():
        lines += [f"### {d['scene']}", ""]
        source = d["data_source"]
        if isinstance(source, dict):
            lines += [f"[Scene cube and labels]({source['archive']}); the checksums of both files are in the result file.", ""]
        for key, partition in d["partitions"].items():
            label = "Original partition" if key == "original" else f"Partition {key}"
            rows = []
            for family, name in (("baseline", "Chosen by validation"), *d["method_labels"].items()):
                cells = [f"{adv_mean(values(partition, family, vote, score)):.1f} ± {adv_std(values(partition, family, vote, score)):.1f}"
                         for score in ("overall_accuracy", "macro_f1") for vote in ("raw", "hard", "soft")]
                rows.append((name, *cells))
            run = partition["runs"][0]
            lines += [f"**{label}.** {run['test_pixels']:,} held-out pixels in {len(partition['classes'])} classes. Mean ± standard deviation "
                      f"over {len(partition['runs'])} draws, in percent.", ""]
            lines += table(("Representation", "Overall accuracy: no vote", "Hard vote", "Soft vote", "Macro-F1: no vote", "Hard vote", "Soft vote"), rows)
            if "classical_reference" in run:
                archived = run["classical_reference"]
                lines += [f"The best map of the earlier studies of this scene scores {archived['overall_accuracy']:.1f}% overall accuracy on the "
                          "same pixels in the pictured draw.", ""]
            suffix = "" if key == "original" else f"_{key}"
            lines += image(f"hyperspectral/{stem}{suffix}_comparison_overlay.jpg", f"{d['scene']}, {label.lower()}: predictions and errors beside the reference labels")
    return lines


def eo_transfer_followups():
    """Voting on probabilities on the Berlin scene, and transfer to other cities with nine bands."""
    lines = []
    voting = load("eo/berlin_soft_voting.json")
    if voting is not None:
        lines += ["### Voting on calibrated probabilities on the Berlin scene", "",
                  "The edge-aware vote of the earlier section lets each neighbouring patch vote with its class. "
                  "Here the neighbours' calibrated class probabilities are added instead, with more weight where the patch itself is unsure, "
                  "and a patch that is more than 90% sure is left alone. The probabilities are calibrated on EuroSAT scores that were held out "
                  "of the fit, and the radius and the scales of the vote were fixed before the Berlin scene was scored, because EuroSAT patches "
                  "have no neighbours to choose them on. Two classical models are voted, the strongest by their EuroSAT accuracy: logistic "
                  "regression on backbone features for the three-class task, and boosted decision stumps for tree cover. No quantum model "
                  "is part of this study.", ""]
        lines += image("eo/berlin_soft_voting_comparison.jpg", "Berlin: each model's map and its agreement with the reference, without a vote, with a hard vote, and with a soft vote")
        sentences = []
        for task, record in voting["tasks"].items():
            label = "Tree cover" if task == "tree" else "Industrial, residential, or rest"
            draws = len(record["runs"])
            edge = record["runs"][0]["scores"]["baseline"].get("boundary_pixels", 0)
            spread = f"Mean ± standard deviation over {draws} training draws" if draws > 1 else "One training set, so there is no spread"
            lines += [f"**{label}.** {record['reference_patches']:,} reference patches from {record['reference']}. {spread}; in percent.", ""]
            columns = {"overall_accuracy": "Overall agreement", "average_accuracy": "Balanced agreement", "macro_f1": "Macro-F1",
                       "forest_precision": "Forest precision", "forest_recall": "Forest recall"}
            if edge >= MIN_SCORED:
                columns["boundary_accuracy"] = f"Agreement on the {edge} patches at a class boundary"
            available = [(key, title) for key, title in columns.items() if all(key in row for row in record["summary"].values())]
            cell = (lambda stat: pm(stat)) if draws > 1 else (lambda stat: f"{stat['mean']:.1f}")
            rows = [(record["map_model_labels"][key], *[cell(metrics[metric]) for metric, _ in available]) for key, metrics in record["summary"].items()]
            lines += table(("Model", *(title for _, title in available)), rows)
            value = lambda kind, score="average_accuracy": [run["scores"][kind][score] for run in record["runs"]]
            soft, hard = draw_difference(value("soft"), value("baseline")), draw_difference(value("hard"), value("baseline"))
            sentences.append(f"on {label[0].lower() + label[1:]}, the soft vote changes the balanced agreement by {difference_text(soft)} points and the "
                             f"hard vote by {difference_text(hard)}")
        lines += ["Paired with the same model without a vote: " + "; ".join(sentences) + ". A difference with an interval is the mean over the "
                  "draws with the half-width of its 95% interval. The hard vote of the earlier study lowered the agreement on tree cover for "
                  "every model; the soft vote does not lower it, and does not raise it.", ""]

    transfer = load("eo/multispectral_transfer.json")
    if transfer is not None:
        labels, classes = transfer["models"], transfer["classes"]
        baseline, top = transfer["strongest_baseline"], str(max(transfer["label_budgets"]))
        minimum = transfer.get("min_support", 1)
        source_sites = ", ".join(f"{site['city']} ({site['date']})" for site in transfer["train_sites"])
        lines += ["### Transfer to other cities and dates with nine Sentinel-2 bands", "",
                  "A study of the loss between EuroSAT and the Berlin scene, with new data and classical models only. The "
                  f"training patches are {transfer['patch_size']} × {transfer['patch_size']} pixels of Sentinel-2 L2A windows of {source_sites}, "
                  "labelled with the five land-cover groups of ESA WorldCover 2021. The test cases are windows of cities and dates that supply "
                  "no training patch. Four models read a patch: statistics of the three visible bands, a ResNet-18 on the true-colour image, "
                  "statistics of nine bands with three band ratios, and DOFA, a frozen foundation model for Earth observation that takes the "
                  f"nine bands with their wavelengths ([article](https://arxiv.org/abs/2403.15356)). Each gets {' or '.join(map(str, transfer['label_budgets']))} "
                  f"labelled patches per class on the same {len(transfer['draws'])} draws, and its classifier is chosen by leaving one training "
                  "city out at a time.", "",
                  "The score is agreement with WorldCover on the patches that are at least "
                  f"{100 * transfer['label_purity']:.0f}% one group. WorldCover is from 2021 and the images are newer, so it is a proxy. "
                  f"The balanced agreement is the mean of the class recalls over the classes with at least {minimum} reference patches in a test "
                  "case. The first version averaged over every class with at least one patch; in Berlin one class has a single reference patch, "
                  "which moved that average by a third from draw to draw.", ""]
        if all("radiometry_checks" in site for site in transfer["train_sites"] + transfer["cases"]):
            lines += ["The reflectance of every band was checked against the matching Collection 1 product before fitting "
                      "([collection notes](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md)). "
                      + transfer.get("coverage_extension", ""), ""]
        rows, ahead = [], {"dofa": 0, "spectral": 0, "level": 0}
        for case in transfer["cases"]:
            results = case["learning"][top]
            scored = [name.lower() for name, keep in zip(classes, results[baseline]["scored_classes"]) if keep]
            d = draw_difference(results["dofa"]["balanced_accuracy"]["values"], results["spectral"]["balanced_accuracy"]["values"]) if "dofa" in results else None
            if d is not None:
                ahead["level" if difference_verdict(d) == "level" else "dofa" if d["mean"] > 0 else "spectral"] += 1
            rows.append((f"{case['city']}, {case['date']}", f"{len(scored)}: {', '.join(scored)}",
                         *[pm(results[key]["balanced_accuracy"]) for key in labels], "" if d is None else difference_text(d)))
        lines += [f"**What it shows.** Balanced agreement with {top} labelled patches per class, mean ± standard deviation over "
                  f"{len(transfer['draws'])} draws, in percent.", ""]
        lines += table(("Test case", "Classes scored", *labels.values(), "Foundation model minus nine-band statistics"), rows)
        if "dofa" in labels:
            lines += [f"Paired over the draws, the frozen foundation model is ahead of the nine-band statistics in {ahead['dofa']} of "
                      f"{len(transfer['cases'])} test cases, behind in {ahead['spectral']}, and level in {ahead['level']} (95% interval of the paired "
                      "difference). Four of the five cases have only two classes with enough reference patches, tree cover and built-up, so they "
                      "say little about the other three. The two cases of one city share the window and the reference.", ""]
        for case in transfer["cases"]:
            label = f"{case['city']}, {case['date']}"
            first = case["learning"][top][baseline]
            support = ", ".join(f"{name.lower()} {count:,}" for name, count in zip(classes, first["support"]))
            lines += [f"**{label}.** {case['valid_count']:,} scored patches, {case['valid_fraction']:.0%} of the window. Reference patches: {support}.", ""]
            lines += image(f"eo/multispectral_transfer_{case['key']}_comparison.jpg", f"{label}: each model's map and its agreement beside the WorldCover reference")
            rows = []
            for budget, results in case["learning"].items():
                for key, scores in results.items():
                    display = f"**{labels[key]}**" if key == baseline else labels[key]
                    f1 = ["–" if value is None else f"{value:.0f}" if keep else f"({value:.0f})"
                          for value, keep in zip(scores["f1"], scores["scored_classes"])]
                    rows.append((budget, display, pm(scores["accuracy"]), pm(scores["balanced_accuracy"]), *f1))
            lines += table(("Labels per class", "Model", "Overall agreement", "Balanced agreement", *(f"F1: {name.lower()}" for name in classes)), rows)
        lines += [f"Bold: the model without a foundation backbone that validation on the training cities ranked first. An F1 in brackets is "
                  f"of a class with fewer than {minimum} reference patches, which the balanced agreement leaves out.", ""]
    return lines


# ----------------------------------------------------------------------------
# An encoding that cannot turn back: from Earth observation to climate
# ----------------------------------------------------------------------------
ENC = "climate/encoding_lorenz96"
ENC_SCENES = ("indian_pines", "pavia_u", "salinas")
ENC_TARGET = {"instant": "the subgrid term at one instant", "step": "the tendency over one forecast step"}
ENC_SHORT = {"circuit": "Circuit", "circuit_bounded": "Circuit, bounded angles", "mlp_equal": "MLP of the circuit's size",
             "mlp_equal_bounded": "MLP of the circuit's size, squashed inputs", "mlp_wide": "MLP, two hidden layers of 32 units",
             "mlp_wide_bounded": "MLP, two hidden layers of 32 units, squashed inputs",
             "harmonics_bounded": "Ridge regression on harmonics of the squashed inputs"}
ENC_PAIRS = (("circuit_bounded_minus_circuit", "Bounded circuit minus circuit"), ("circuit_minus_mlp_equal", "Circuit minus the MLP of its size"),
             ("circuit_bounded_minus_mlp_equal_bounded", "Bounded circuit minus the MLP of its size on squashed inputs"),
             ("mlp_equal_bounded_minus_mlp_equal", "MLP on squashed inputs minus the MLP"))
HYP_SHORT = {"circuit_clipped": "Circuit classifier, clipped angles (the benchmark's)", "circuit_squashed": "Circuit classifier, bounded angles",
             "circuit_linear": "Circuit classifier, linear angles", "mlp_clipped": "MLP of equal size, clipped inputs (the benchmark's)",
             "mlp_squashed": "MLP of equal size, squashed inputs", "mlp_linear": "MLP of equal size, standardized inputs"}
HYP_PAIRS = (("circuit_squashed_minus_circuit_clipped", "Bounded angles minus clipped angles (circuit)"),
             ("circuit_linear_minus_circuit_clipped", "Linear angles minus clipped angles (circuit)"),
             ("circuit_squashed_minus_circuit_linear", "Bounded angles minus linear angles (circuit)"),
             ("circuit_clipped_minus_mlp_clipped", "Circuit minus MLP, clipped"), ("circuit_squashed_minus_mlp_squashed", "Circuit minus MLP, bounded"),
             ("circuit_linear_minus_mlp_linear", "Circuit minus MLP, linear"), ("mlp_squashed_minus_mlp_clipped", "Squashed minus clipped inputs (MLP)"))


def enc_verdicts(m, target, pair, forcings):
    """ahead, level, or behind for the first model of a pair, over the three scores and the given forcings."""
    d = m["paired_differences"][target][pair]
    return [par_verdict(d[score][par_tag(f)], score) for score, _, _ in PAR_SCORES for f in forcings]


def enc_mean(m, target, key, forcing, score):
    """Mean over the draws; ``forcing`` is a number or the text a result file uses for it."""
    forcing = forcing if isinstance(forcing, str) else par_tag(forcing)
    return adv_mean(m["per_draw"]["scores"][target][key]["by_forcing"][forcing][score])


def enc_scenes():
    return {name: data for name in ENC_SCENES if (data := load(f"hyperspectral/{name}_encoding.json")) is not None}


def encoding_findings():
    """The cross-track finding for the list at the top of the report."""
    data, scenes = load(f"{ENC}.json"), enc_scenes()
    if data is None:
        return []
    m = data["metrics"]
    s = m["setup"]
    beyond = [f for f in s["test_forcings"] if f > s["training_forcing"]]
    strongest = par_tag(s["test_forcings"][-1])
    gain = tally(enc_verdicts(m, "instant", "circuit_bounded_minus_circuit", beyond))[0]
    against = tally(enc_verdicts(m, "instant", "circuit_bounded_minus_mlp_equal_bounded", beyond))[0]
    total = 3 * len(beyond)
    text = ("**What a circuit does outside its training range is set by how it reads its inputs.** A circuit with free input scales is periodic in "
            "its inputs. With the inputs squashed to (-1, 1) and the scales limited to one radian it cannot run through a period. As the "
            f"parameterization of the Lorenz-96 model, the bounded circuit is ahead of the circuit in {gain['ahead']} of {total} paired comparisons at the "
            f"forcings above the training one and behind in {gain['behind']}: at a forcing of {strongest} the Hellinger distance of its climate from the "
            f"full model's is {enc_mean(m, 'instant', 'circuit_bounded', strongest, 'hellinger'):.3f} against "
            f"{enc_mean(m, 'instant', 'circuit', strongest, 'hellinger'):.3f}. Against the MLP of its size on the same squashed inputs it is ahead in "
            f"{against['ahead']}, level in {against['level']}, and behind in {against['behind']}.")
    euler = m.get("step_target_with_euler_steps")
    if euler is not None:
        ahead = enc_cells(m, "step", beyond)[0]
        d = euler["paired_differences"]["circuit_bounded_minus_mlp_equal_bounded"]["hellinger"][strongest]
        if ahead and par_verdict(d, "hellinger") != "ahead":
            text += (f" Fitted to the target of the article that published the usual closure, the bounded circuit was ahead of every classical closure "
                     f"in {ahead} cells above the training forcing. That target is exact for another time step than the one the study uses, and with "
                     "that time step the lead is gone: it came from two errors that cancel.")
    if scenes:
        verdicts = [difference_verdict(d["paired_differences"]["circuit_squashed_minus_circuit_clipped"]["held_out"]) for d in scenes.values()]
        counts = tally(verdicts)[0]
        near = adv_mean([adv_mean(d["inputs_outside_the_training_range"]["in_region_any"]) for d in scenes.values()])
        far = adv_mean([adv_mean(d["inputs_outside_the_training_range"]["held_out_any"]) for d in scenes.values()])
        text += (f" On the held-out blocks of {len(scenes)} hyperspectral scenes the same encoding is ahead of the benchmark's circuit classifier in "
                 f"{counts['ahead']} scenes, level in {counts['level']}, and behind in {counts['behind']}. Unseen ground is a shift of another kind: "
                 f"{far:.0f}% of the held-out pixels have an input outside the range of the training pixels, against {near:.0f}% of the pixels beside "
                 "them, so a bound has little to act on there.")
    return [text]


def enc_score_table(m, target, score, digits):
    s = m["setup"]
    rows = [[ENC_SHORT[key]] + [par_pm(m["per_draw"]["scores"][target][key]["by_forcing"][par_tag(f)][score], digits) for f in s["test_forcings"]]
            for key in m["order"]]
    return table(["Closure"] + [f"F = {par_tag(f)}" + (" (training)" if f == s["training_forcing"] else "") for f in s["test_forcings"]], rows)


def enc_paired_table(m, forcings):
    rows = []
    for target, described in ENC_TARGET.items():
        for pair, label in ENC_PAIRS:
            d = m["paired_differences"][target][pair]
            rows.append([label, "one instant" if target == "instant" else "one forecast step"]
                        + [par_difference(d[score][par_tag(f)], digits) for score, _, digits in PAR_SCORES for f in forcings])
    return table(["Comparison", "Closures fitted to"] + [f"{adv_sentence(title.split(' (')[0])}, F = {par_tag(f)}" for _, title, _ in PAR_SCORES for f in forcings], rows)


def enc_settings_table(m):
    scores = m["per_draw"]["scores"]
    rows = [(ENC_SHORT[key], "one instant" if target == "instant" else "one forecast step", ", ".join(f"{v:g}" for v in scores[target][key]["setting"]),
             sum(scores[target][key]["setting_at_edge_of_grid"])) for target in ENC_TARGET for key in m["order"]]
    return table(("Closure", "Fitted to", "Learning rate chosen in each draw", "Draws with the choice at an edge of its grid"), rows)


def enc_cells(m, target, forcings):
    """Cells (forcing, score) in which the bounded circuit is ahead of every classical closure, and in which it is behind at least one."""
    standing = m["bounded_circuit_against_every_classical_closure"][target]
    cells = [standing[par_tag(f)][score] for f in forcings for score, _, _ in PAR_SCORES]
    return sum(all(v == "ahead" for v in cell.values()) for cell in cells), sum(any(v == "behind" for v in cell.values()) for cell in cells), len(cells)


def enc_climate(data):
    m = data["metrics"]
    s, checks = m["setup"], m["checks"]
    forcings, train = s["test_forcings"], s["training_forcing"]
    beyond = [f for f in forcings if f > train]
    strongest = par_tag(forcings[-1])
    draws = len(s["training_draws"])
    controls = m.get("controls_added_after_the_first_run", [])
    euler = m.get("step_target_with_euler_steps")
    lines = ["### In a climate model: the parameterization of the two-scale Lorenz-96 system", "",
             " ".join(data["paper"]), "", data["what_is_simulated"], "",
             "The study of the learned parameterization above left two questions open, and a pilot, above, asked them "
             f"first on three draws. This is the full run, under the protocol of that study: its {draws} training draws, its test trajectories, "
             f"{s['epochs']} epochs for every network, and a learning rate chosen on {s['folds']} folds grouped by trajectory, over one grid for the "
             f"circuits and the MLPs. All closures read {s['inputs']}.", "",
             f"**The encoding.** The bounded circuit is the circuit of that study with two changes. Each input is standardized and then squashed: "
             f"{s['squash']}, which lies in (-1, 1) for any input. And each trainable input scale goes through a tanh, so that it is at most "
             f"{s['phase_limit']:g} radian. The angle an input adds in a layer therefore stays within one radian, and the circuit cannot run through a "
             "period of its input. Its control is the MLP of the same size on the same squashed inputs.", "",
             "**The target.** The main study fits every closure to the subgrid term at one instant. The article that published the cubic closure fits "
             "the tendency that one forecast step leaves unexplained. Every closure here is fitted to each of the two. The offline score is in both "
             "cases the share of the variance of the subgrid term at one instant that the closure explains on test trajectories, so a closure fitted to "
             "the other target is scored on a quantity it was not fitted to.", ""]
    if controls:
        lines += ["**Two further classical closures.** " + adv_join(ENC_SHORT[key] for key in controls) + " were added after the first run, because "
                  "that run had the bounded circuit ahead of the three networks in one group of cells (fourth point below). The second is a classical "
                  "model of the form a bounded circuit has: a sum of sines and cosines of the squashed inputs with free coefficients. Both are fitted on "
                  "the same rows, draws, and folds.", ""]

    gain_out = tally(enc_verdicts(m, "instant", "circuit_bounded_minus_circuit", beyond))
    gain_in = tally(enc_verdicts(m, "instant", "circuit_bounded_minus_circuit", [train]))
    versus = tally(enc_verdicts(m, "instant", "circuit_bounded_minus_mlp_equal_bounded", beyond))
    mlp = tally(enc_verdicts(m, "instant", "mlp_equal_bounded_minus_mlp_equal", beyond))
    mean = lambda target, key, forcing, score: enc_mean(m, target, key, forcing, score)
    pair = lambda target, name, forcing, score, digits: par_difference(m["paired_differences"][target][name][score][par_tag(forcing)], digits)
    ahead_instant, behind_instant, cells = enc_cells(m, "instant", beyond)
    ahead_step, behind_step, _ = enc_cells(m, "step", beyond)
    classical = len(m["classical_closures"])
    lines += ["**What it shows.**", "",
              f"- **The bounded circuit keeps most of the skill that the circuit loses outside the training climate.** Fitted to the term at one "
              f"instant, the bounded circuit minus the circuit is {gain_out[1]} paired comparisons at the {len(beyond)} forcings above the training one "
              f"(three scores each). At F = {strongest} it explains {mean('instant', 'circuit_bounded', strongest, 'r2'):.1f}% of the variance against "
              f"{mean('instant', 'circuit', strongest, 'r2'):.1f}%, and the Hellinger distance of its climate is "
              f"{mean('instant', 'circuit_bounded', strongest, 'hellinger'):.3f} against {mean('instant', 'circuit', strongest, 'hellinger'):.3f}.",
              f"- **In the training climate the bound costs little.** There the bounded circuit minus the circuit is "
              f"{pair('instant', 'circuit_bounded_minus_circuit', train, 'r2', 1)} points of variance explained, "
              f"{pair('instant', 'circuit_bounded_minus_circuit', train, 'valid_time', 2)} time units of valid time, and "
              f"{pair('instant', 'circuit_bounded_minus_circuit', train, 'hellinger', 3)} of Hellinger distance.",
              f"- **With the bound, the circuit is close to the MLP of its size outside the training climate, and not ahead of it.** The bounded "
              f"circuit minus the MLP on squashed inputs is {versus[1]} comparisons there. At F = {strongest} its forecasts stay valid for "
              f"{mean('instant', 'circuit_bounded', strongest, 'valid_time'):.2f} time units against "
              f"{mean('instant', 'mlp_equal_bounded', strongest, 'valid_time'):.2f}, and the two climates are at "
              f"{mean('instant', 'circuit_bounded', strongest, 'hellinger'):.3f} and {mean('instant', 'mlp_equal_bounded', strongest, 'hellinger'):.3f}. "
              f"Squashing is not what the MLP needs: the MLP on squashed inputs minus the MLP is {mlp[1]} comparisons. An MLP with tanh units levels "
              "off without help; the circuit is the model that turns back.",
              f"- **On the article's target the bounded circuit looked ahead of every classical closure, and the time step explains it.** Fitted to the "
              f"tendency over a step and run with the Runge-Kutta step of this study, the bounded circuit is ahead of all {classical} classical "
              f"closures in {ahead_step} of the {cells} cells above the training forcing (two forcings, three scores), where on the term at one "
              f"instant it is ahead of all of them in {ahead_instant} and behind at least one in {behind_instant}."]
    if euler is not None:
        e = euler["per_draw"]
        span = lambda forcing, score, fmt: adv_span([adv_mean(e[key][par_tag(forcing)][score]) for key in euler["closures"] if key != "circuit"], fmt)
        rk = adv_span([mean("step", key, par_tag(train), "hellinger") for key in euler["closures"] if key != "circuit"], "{:.3f}")
        d = euler["paired_differences"]["circuit_bounded_minus_mlp_equal_bounded"]
        blown, bounded = adv_mean(e["circuit"][strongest]["blown"]), adv_mean(e["circuit_bounded"][strongest]["blown"])
        networks = max(adv_mean(e[key][par_tag(f)]["blown"]) for key in euler["closures"] if not key.startswith("circuit") for f in euler["forcings"])
        percent = lambda share: f"{100 * share:.0f}%" if share >= 0.01 else f"{100 * share:.1f}%"
        lines[-1] += (" That target is the closure with which one explicit Euler step of the reduced model lands on the full model, so inside a "
                      "Runge-Kutta step it is a target of one scheme used in another. Run with Euler steps, the same fitted closures put the bounded "
                      f"circuit behind the MLP on squashed inputs at F = {strongest}: {par_difference(d['valid_time'][strongest], 2)} time units of valid "
                      f"time and {par_difference(d['hellinger'][strongest], 3)} of Hellinger distance. The mismatch also shows in the training climate, "
                      f"where these closures have a Hellinger distance of {rk} with the Runge-Kutta step and {span(train, 'hellinger', '{:.3f}')} with "
                      "Euler steps. The lead came from two errors that cancel, not from the circuit.")
        plain = euler["paired_differences"]["circuit_minus_mlp_equal"]
        here = [par_verdict(plain[score][par_tag(train)], score) for score in ("valid_time", "hellinger")]
        away = [par_verdict(plain[score][par_tag(f)], score) for score in ("valid_time", "hellinger") for f in beyond]
        lines += [f"- **With the time step that fits it, the article's target gives the order of the main study.** With Euler steps, the circuit minus the MLP of its size is "
                  f"{tally(here)[1]} comparisons in the training climate (valid time and Hellinger distance) and {tally(away)[1]} above it"
                  + (f". At F = {strongest}, {percent(blown)} of the trajectories blow up with the circuit, "
                     + (f"{percent(bounded)} with the bounded circuit" if bounded > 0 else "none with the bounded circuit")
                     + (", and none with an MLP." if networks == 0 else ".") if blown > 0 else ".")]
    lines += [""]
    lines += adv_figure(
        f"{ENC}_curves.png", "Two-scale Lorenz-96: what a closure does beyond its training range, with and without the bounded encoding",
        "The figure shows the mechanism and its consequence. The left panel is to this study what a class map beside its reference is to the "
        "Earth-observation tracks: what each closure does, drawn over the full model.",
        (("Left panel: closures of one input, beyond the training range.",
          f"The points are the subgrid term of the full model against the slow variable, at the training forcing (dark) and at F = {strongest} (light). "
          "The shaded range is where the training data lie. Each line is one closure, the mean of the draws, and its band is their range. Inside the "
          "shaded range all four follow the points. Outside it, the circuit turns back towards zero and away from the points, the bounded circuit "
          "levels off, and so do the two MLPs."),
         ("Middle and right panels: the climate at the strongest forcing.",
          f"The grey area is the distribution of X_k in the full model at F = {strongest}, and each line is the distribution in the reduced model with "
          "one closure on five inputs, on a logarithmic axis because the closures differ in the tails. A line that leaves the grey area on the outside "
          "is a reduced model that visits states the full model never visits.")))
    lines += image(f"{ENC}_maps.png", "Two-scale Lorenz-96: one forecast beside the full model for the circuit, the bounded circuit, and the MLP, with the difference below; closures fitted to the term at one instant")
    lines += ["The first column is the full model, which is the truth. Each further column is one closure: its forecast above and the forecast minus the "
              "full model below, on one colour scale, with a dashed line where this forecast stops being valid. The curves at the lower left are the "
              f"error of all {s['test_trajectories']} test forecasts against the lead time.", ""]
    lines += image(f"{ENC}_maps_step.png", "The same for closures fitted to the tendency over one forecast step")
    lines += adv_figure(
        f"{ENC}_paired.png", "Two-scale Lorenz-96: what the bounded encoding changes, and the circuit against the MLP of its size, with 95% intervals",
        f"Each row of marks is one forcing and one target; a mark is a mean difference over the {draws} draws and its bar the 95% interval. The "
        "shaded rows are the training climate. All marks are from runs with the Runge-Kutta step of the study.",
        (("Top row of panels: the bounded circuit minus the circuit.",
          "What the encoding changes, with everything else the same. Blue marks to the right of zero in the first two panels and to the left in the "
          "third are gains from the bound."),
         ("Middle row: the circuit minus the MLP of its size.", "The comparison of the main study, on both targets (filled: one instant; open: one forecast step)."),
         ("Bottom row: the bounded circuit minus the MLP of its size on squashed inputs.",
          "The same comparison with the bound on both sides. Grey marks mean the two are level: the interval includes zero. The blue open marks at "
          "the two strongest forcings are the lead that the check with Euler steps removes.")))
    lines += image(f"{ENC}_summary.png", "Two-scale Lorenz-96: every closure of the encoding study at every forcing, for both targets")
    for target, described in ENC_TARGET.items():
        lines += [f"#### Closures fitted to {described}", ""]
        for score, title, digits in PAR_SCORES:
            lines += [f"**{adv_sentence(title)}.**", ""] + enc_score_table(m, target, score, digits)
    lines += [f"Mean ± standard deviation over {draws} training draws, with the Runge-Kutta step of the study. The variance explained is that of the "
              "subgrid term at one instant for both targets.", ""]
    lines += ["#### Paired comparisons", ""]
    lines += enc_paired_table(m, [train, forcings[-1]])
    lines += [f"The first model minus the second on the same training draws: mean ± the half-width of the 95% interval over {draws} draws. Bold: "
              "the interval excludes zero. A positive difference favours the first model for the variance explained and the valid time, and a negative "
              "one for the Hellinger distance.", ""]
    if euler is not None:
        lines += ["#### The article's target with the time step it is exact for", ""]
        rows = []
        for key in euler["closures"]:
            cells_ = []
            for f in euler["forcings"]:
                entry = euler["per_draw"][key][par_tag(f)]
                share = adv_mean(entry["blown"])
                note = f" ({100 * share:.0f}% blew up)" if share >= 0.01 else f" ({100 * share:.1f}% blew up)" if share > 0 else ""
                cells_.append(f"{par_pm(entry['valid_time'], 2)} / {par_pm(entry['hellinger'], 3)}" + note)
                run = m["per_draw"]["scores"]["step"][key]["by_forcing"][par_tag(f)]
                cells_.append(f"{adv_mean(run['valid_time']):.2f} / {adv_mean(run['hellinger']):.3f}")
            rows.append([ENC_SHORT[key]] + cells_)
        lines += table(["Closure fitted to the tendency over a step"] + [f"F = {par_tag(f)}, {scheme}" for f in euler["forcings"] for scheme in ("Euler steps", "Runge-Kutta steps")], rows)
        lines += [f"Valid time of a forecast (time units) / Hellinger distance of the climate; mean ± standard deviation over {draws} draws for the Euler "
                  "steps, and the means of the run for the Runge-Kutta steps. The closures are the same fits: each was fitted again with the learning "
                  "rate that validation chose in the run and the seed of its draw, and its scores with the Runge-Kutta step agree with the saved "
                  f"ones to {euler['largest_difference_from_the_saved_run']:.0e}.", ""]
        rows = [[label] + [par_difference(euler["paired_differences"][name][score][par_tag(f)], digits) for score, digits in (("valid_time", 2), ("hellinger", 3))
                           for f in euler["forcings"]]
                for name, label in (("circuit_bounded_minus_mlp_equal_bounded", "Bounded circuit minus the MLP of its size on squashed inputs"),
                                    ("circuit_bounded_minus_mlp_equal", "Bounded circuit minus the MLP of its size"),
                                    ("circuit_bounded_minus_mlp_wide", "Bounded circuit minus the wide MLP"), ("circuit_minus_mlp_equal", "Circuit minus the MLP of its size"))]
        lines += table(["Comparison, with Euler steps"] + [f"{name}, F = {par_tag(f)}" for name in ("Valid time", "Hellinger distance") for f in euler["forcings"]], rows)
    lines += ["#### Checks and limits", ""]
    lines += enc_settings_table(m)
    gaps = checks["largest_difference_from_the_main_study"]
    lines += [f"Checks. On the term at one instant the circuit, the MLP of its size, and the wide MLP are closures of the main study, fitted again "
              f"here; their scores differ from the saved ones by at most {max(gaps.values()):.0e} over all draws, forcings, and scores. The NumPy "
              f"evaluation of the trained circuits agrees with the gate-by-gate simulator to {checks['fast_evaluation_against_gate_by_gate']:.0e}, and "
              f"the largest input scale of a bounded circuit is {checks['largest_input_scale_of_a_bounded_circuit']:.2f} radian.", "",
              "Limits. One test bed in one configuration. The bound is one choice of two numbers, the squashing function and the limit of one radian, "
              "and neither was varied. The scores of the pilot were known before this run, and the test trajectories are those the main study has scored "
              "many times; nothing was chosen on them here. The two further classical closures and the check with Euler steps were added after the "
              "first results of this run were seen, which is on record above. A closure fitted to the tendency over a step is scored offline on a "
              "quantity it was not fitted to. The circuits are simulated without shots or noise, so nothing here bears on hardware or on a quantum "
              "advantage.", ""]
    return lines


def enc_hyperspectral(scenes):
    first = next(iter(scenes.values()))
    setup = first["setup"]
    draws = len(setup["seeds"])
    titles = [d["scene"] for d in scenes.values()]
    held = lambda d, pair: d["paired_differences"][pair]["held_out"]
    lines = ["### On unseen ground: the circuit classifier on held-out blocks", "",
             "Follows: " + " ".join(first["paper"]), "", first["what_is_simulated"], "",
             "The held-out blocks of a hyperspectral scene put a classifier where a stronger forcing puts a closure: in front of inputs that partly lie "
             "outside the range of its training data. The circuit classifier of this benchmark has always had a bound of another kind. Its eight inputs "
             "are rescaled with the 1st and 99th percentile of the training pixels and clipped there, so an input from outside that range arrives as "
             "the edge of the range. Three encodings are compared, each for the circuit classifier and for the MLP with the same number of parameters:", "",
             f"- **clipped**: {setup['encodings']['clipped']}; the encoding of the benchmark so far;",
             f"- **bounded**: {setup['encodings']['squashed']}; the encoding of the climate study above;",
             f"- **linear**: {setup['encodings']['linear']}; the encoding the climate circuit had at first.", "",
             f"The protocol is that of the capacity study: held-out blocks, {setup['training_pixels_per_class']} training pixels per class, and its "
             f"{draws} training draws. The training settings are those of the benchmark for every encoding ({setup['training'].split(';')[0]}; "
             f"{setup['training'].split(';')[1].split('(')[0].strip()}), and nothing is tuned or chosen on a test pixel.", ""]
    squashed = [difference_verdict(held(d, "circuit_squashed_minus_circuit_clipped")) for d in scenes.values()]
    linear = [difference_verdict(held(d, "circuit_linear_minus_circuit_clipped")) for d in scenes.values()]
    versus = {name: [difference_verdict(held(d, f"circuit_{name}_minus_mlp_{name}")) for d in scenes.values()] for name in ("clipped", "squashed", "linear")}
    share = lambda field: adv_join(f"{adv_mean(d['inputs_outside_the_training_range'][field]):.0f}%" for d in scenes.values())
    spread = max(adv_mean(d["inputs_outside_the_training_range"]["held_out_any"]) - adv_mean(d["inputs_outside_the_training_range"]["in_region_any"])
                 for d in scenes.values())
    mlp = {name: [difference_verdict(held(d, f"mlp_{name}_minus_mlp_clipped")) for d in scenes.values()] for name in ("squashed", "linear")}
    fit = [adv_mean(d["runs"]["circuit_squashed"]["train"]) - adv_mean(d["runs"]["circuit_clipped"]["train"]) for d in scenes.values()]
    lines += ["**What it shows.**", "",
              f"- **{'Unseen ground keeps most inputs inside the training range' if spread < 15 else 'Unseen ground takes many inputs outside the training range'}.** "
              f"A pixel with at least one of its eight inputs outside the range of the training pixels: {share('in_region_any')} of the unseen pixels "
              f"of the training blocks and {share('held_out_any')} of the pixels of the held-out blocks ({adv_join(titles)}). The range is from the 1st "
              "to the 99th percentile, so a few percent lie outside it by construction. A stronger forcing moves the slow variables of the Lorenz-96 "
              "model out of their training range as a whole; a held-out block changes which inputs go with which class and leaves their range nearly as "
              "it was.",
              f"- **The bounded encoding does not improve on clipping here.** For the circuit classifier on the held-out blocks, bounded angles minus "
              f"clipped angles is {tally(squashed)[1]} scenes, and linear angles minus clipped angles is {tally(linear)[1]}. The bound also limits what "
              f"the circuit can fit: on the training pixels its accuracy changes by {adv_span(fit, '{:+.1f}')} points.",
              f"- **The circuit against the MLP of its size.** On the held-out blocks the circuit is {tally(versus['clipped'])[1]} scenes with clipped "
              f"inputs, {tally(versus['squashed'])[1]} with bounded inputs, and {tally(versus['linear'])[1]} with linear inputs.",
              f"- **Clipping does not help the MLP control.** The MLP on squashed inputs minus the MLP on clipped inputs is {tally(mlp['squashed'])[1]} "
              f"scenes, and the MLP on standardized inputs minus the MLP on clipped inputs is {tally(mlp['linear'])[1]}. A classical control that is "
              "given the inputs of the quantum model inherits the clipping that angle encoding needs; an earlier study of this benchmark found that "
              "this can cost a kernel a few points.", ""]
    lines += adv_figure(
        "hyperspectral/encoding_summary.png", "Three encodings of the circuit classifier and of its MLP control on the held-out blocks of three scenes",
        "The first three panels are the accuracy of the six models on each scene; the last one shows how far the pixels leave the training range.",
        (("Filled dot with a bar.", f"Overall accuracy on the held-out blocks: the mean of {draws} training draws and one standard deviation. This is the test on unseen ground."),
         ("Open dot.", "Overall accuracy on the unseen pixels of the training blocks. The bar between the two dots is what unseen ground costs that model."),
         ("Last panel.", "The share of pixels with at least one input outside the range of the training pixels: open bar for the unseen pixels of the "
                         "training blocks, filled bar for the held-out blocks. The larger the filled bar, the more an encoding has to do.")))
    for name, d in scenes.items():
        rows = [(HYP_SHORT[key], d["details"][key]["parameters"], adv_pm(d["runs"][key]["train"]), adv_pm(d["runs"][key]["in_region"]),
                 adv_pm(d["runs"][key]["held_out"]), adv_pm(d["runs"][key]["held_out_average"])) for key in d["order"]]
        lines += [f"**{d['scene']}.** {d['setup']['held_out_pixels']:,} held-out pixels in {len(d['classes'])} classes; mean ± standard deviation "
                  f"over {draws} draws, in percent.", ""]
        lines += table(("Model", "Parameters", "Training pixels", "Unseen pixels of the training blocks", "Held-out blocks", "Held-out blocks, mean of the class accuracies"), rows)
        lines += image(f"hyperspectral/{name}_encoding_errors_overlay.jpg", f"{d['scene']}: where the circuit classifier with each encoding is wrong on the held-out blocks, drawn on the false-colour image")
    rows = [[label] + [difference_text(held(d, pair)) for d in scenes.values()] for pair, label in HYP_PAIRS]
    lines += ["**Paired differences on the held-out blocks**, in points of overall accuracy, with the half-width of the 95% interval over "
              f"{draws} draws (bold: the interval excludes zero).", ""]
    lines += table(["Comparison"] + titles, rows)
    gaps = [v for d in scenes.values() for v in d["checks"]["largest_difference_from_advantage_check"].values()]
    lines += [("Check. The clipped circuit and the clipped MLP are the two models of the capacity study, run again; their accuracies on the held-out "
               f"blocks differ from the ones saved there by at most {max(gaps):.2f} points in any draw. " if gaps else "")
              + "Limits. The training settings are fixed and were set for the clipped encoding, so another encoding may be at a disadvantage that a "
              "search over learning rates would remove. One partition of each scene into blocks; held-out blocks of a scene are not another scene. "
              "The circuits are simulated without shots or noise.", ""]
    return lines


def encoding_section():
    data, scenes = load(f"{ENC}.json"), enc_scenes()
    if data is None and not scenes:
        return []
    lines = ["## An encoding that cannot turn back: from Earth observation to climate", "",
             "A variational circuit reads a number as a rotation angle. With a free scale in front of the angle, the circuit is a sum of sines and "
             "cosines of its input and is periodic in it: beyond the range of the training data it repeats what it does inside. The study of the "
             "learned parameterization found that this costs a circuit its skill in a climate it was not trained in, where an MLP with tanh units "
             "levels off. A pilot then tried a bounded encoding on three draws: squash every input to (-1, 1) and limit "
             "every input scale to one radian. Bounding the input of a circuit is not new; the hybrid networks of this benchmark have done it from "
             "the start, as the articles they follow do. What this section adds is the test: the bounded encoding under the protocols of this "
             "benchmark, on a climate model and on Earth-observation data, each with the classical model of the same size on the same inputs.", ""]
    if data is not None:
        lines += enc_climate(data)
    if scenes:
        lines += enc_hyperspectral(scenes)
    lines += ["### Where the benchmark already had a bounded encoding", "",
              "Three groups of models were not changed, because their inputs are bounded already. The hybrid networks on EuroSAT, which are the "
              "convolutional network with a four-qubit layer and quantum transfer learning with eight qubits, pass their features through a tanh and "
              "multiply by half of pi before the rotation, as in the article on transfer learning that they follow. The quantum kernels and quantum "
              "extreme learning read inputs that are clipped at the training range. The projected kernels read all bands with one scale chosen by "
              "validation, which chose small angles. The circuit of the learned parameterization was the one model of the benchmark that read a "
              "standardized input with a free scale, and it is the one model that the bound changes.", ""]
    return lines


PUBLISHED_TASK = {"chain": ("Quantum kernel, coupled qubits", "quantum"), "product": ("Quantum kernel, no coupling", None),
                  "rbf": ("RBF kernel", "rbf"), "rbf_pairs": ("RBF kernel on the inputs and the products of neighbouring inputs", None),
                  "logistic": ("Logistic regression", "logistic"), "knn": ("k nearest neighbours", "knn")}
PUBLISHED_TASK_PAIRS = (("chain_minus_rbf", "Quantum kernel with coupled qubits minus RBF kernel"),
                        ("product_minus_rbf", "Quantum kernel without coupling minus RBF kernel"),
                        ("chain_minus_rbf_pairs", "Quantum kernel with coupled qubits minus its control (RBF kernel on inputs and pair products)"),
                        ("chain_minus_logistic", "Quantum kernel with coupled qubits minus logistic regression"),
                        ("product_minus_logistic", "Quantum kernel without coupling minus logistic regression"),
                        ("product_minus_knn", "Quantum kernel without coupling minus k nearest neighbours"))


def published_task_compared(data):
    """For every model that the source also reports: this benchmark minus the published value, and whether it is within one standard deviation."""
    rows = []
    for task, block in data["tasks"].items():
        for key, (_, theirs) in PUBLISHED_TASK.items():
            if theirs:
                ours, published = block["summary"][key], data["published"][task]["values"][theirs]
                rows.append({"task": task, "model": key, "difference": ours["mean"] - published["mean"],
                             "within": abs(ours["mean"] - published["mean"]) <= max(ours["std"], published["std"])})
    return rows


def published_task():
    """The kernels of this benchmark on the task of a published study of quantum kernels, beside the values the study prints."""
    data = load("hyperspectral/published_task.json")
    if data is None:
        return []
    setup, source = data["setup"], data["source"]
    draws, tasks = len(setup["seeds"]), data["tasks"]
    title = {task: f"{'Two' if len(block['classes']) == 2 else 'Four'} classes" for task, block in tasks.items()}
    sizes = adv_join(f"{len(b['classes']) * b['per_class']['train']}, {len(b['classes']) * b['per_class']['validation']}, and "
                     f"{len(b['classes']) * b['per_class']['test']} pixels for {title[t].lower()}" for t, b in tasks.items())
    lines = ["## The task of a published study of quantum kernels", "",
             f"Follows: {source['title']}, [{source['identifier']}](https://arxiv.org/abs/{source['identifier'].split(':')[1]}) · "
             f"[doi](https://doi.org/{source['doi']}); Section IV-A and Tables II and III of the first version on arXiv.", "",
             "The quantum kernels are computed exactly on a conventional computer, without shots or noise. Nothing here concerns hardware.", "",
             f"The source computes a fidelity quantum kernel with one qubit per spectral band of {data['scene']}, for the {setup['bands']} bands of largest "
             "variance, by a tensor-network simulation, and compares it with an RBF kernel and with other classical models. Its training and test "
             "pixels are spatially separated, and it reports a quantum kernel above the RBF kernel for two classes. The benchmark of this repository "
             "reports far higher accuracies on the same scene, but for another task: all classes, spatial features, and hundreds of training pixels. "
             "The two can be compared only on the same task, so this study runs the kernels of the benchmark on the task of the source.", "",
             f"- **The same as in the source:** the scene; the classes ({adv_join(tasks['four_classes']['classes'])}, the first two for the task with two "
             f"classes); the {setup['bands']} bands of largest variance and one qubit per band; balanced sets of training, validation, and test "
             f"pixels ({sizes}); training and test pixels in separate parts of the scene; the hyperparameters chosen by the accuracy on the validation "
             "pixels; an SVM with one classifier per class against the rest; the accuracy on the test pixels.",
             f"- **Not the same:** the splits (the source uses four folds of an earlier article; here {draws} draws assign the "
             f"{sum(setup['blocks'].values())} blocks of the scene at random to training, validation, and test, {setup['blocks']['train']}, "
             f"{setup['blocks']['validation']}, and {setup['blocks']['test']} blocks); the circuit (the source: H, R_z, R_y, a chain of CNOT gates, "
             "R_z; here: the diagonal feature map of this benchmark, without a coupling and with a coupling of neighbouring qubits); and the search "
             "(the source: Bayesian optimization; here: one grid for every kernel).", ""]
    compared = published_task_compared(data)
    below, within = sum(row["difference"] < 0 for row in compared), sum(row["within"] for row in compared)
    verdicts = {pair: [difference_verdict(tasks[task]["differences"][pair]) for task in tasks] for pair, _ in PUBLISHED_TASK_PAIRS}
    quantum = [verdicts[pair] for pair in ("chain_minus_rbf", "product_minus_rbf")]
    level = all(v == "level" for pair in quantum for v in pair)
    spread = [block["summary"][key]["std"] for block in tasks.values() for key in PUBLISHED_TASK]
    gap = {task: {key: block["summary"][key]["mean"] - data["published"][task]["values"][theirs]["mean"]
                  for key, (_, theirs) in PUBLISHED_TASK.items() if theirs} for task, block in tasks.items()}
    lead = {task: data["published"][task]["values"]["quantum"]["mean"] - data["published"][task]["values"]["rbf"]["mean"] for task in tasks}

    def each(pair):
        return adv_join(f"{difference_text(tasks[t]['differences'][pair])} points for {title[t].lower()}" for t in tasks)

    def against(key, what):
        return adv_join(f"{abs(gap[t][key]):.1f} points {'below' if gap[t][key] < 0 else 'above'} the published {what} for {title[t].lower()}" for t in tasks)

    ahead = sum(row["difference"] > 0 and not row["within"] for row in compared)
    means = {task: [block["summary"][key]["mean"] for key in PUBLISHED_TASK] for task, block in tasks.items()}
    ranges = {task: max(values) - min(values) for task, values in means.items()}
    lines += ["**What it shows.**", "",
              f"- **{'The quantum kernels are level with the RBF kernel on this task' if level else 'The quantum kernels are not level with the RBF kernel in every comparison'}.** "
              f"Over {draws} draws, the kernel with coupled qubits minus the RBF kernel is {each('chain_minus_rbf')}, and the kernel without coupling "
              f"minus the RBF kernel is {each('product_minus_rbf')}. The source reports its quantum kernel "
              + adv_join(f"{lead[t]:.1f} points above its RBF kernel for {title[t].lower()}" for t in tasks) + ", over four splits and without a paired test.",
              f"- **{'The models of this benchmark are not more accurate than the published ones' if not ahead else 'Some models of this benchmark are more accurate than the published ones'}.** "
              f"Of {len(compared)} values that both report, the value of this benchmark is below the published one in {below} and within one "
              f"standard deviation of it in {within}. The quantum kernel with coupled qubits is {against('chain', 'quantum kernel')}, and the RBF "
              f"kernel is {against('rbf', 'one')}.",
              f"- **{'The accuracy depends on the split at least as much as on the model' if max(ranges.values()) <= max(spread) else 'The models differ by more than the splits'}.** "
              f"The standard deviation over the {draws} draws of the blocks is {adv_span(spread)} points, and the mean accuracies of the "
              f"{len(PUBLISHED_TASK)} models differ by at most "
              + adv_join(f"{ranges[t]:.1f} points for {title[t].lower()}" for t in tasks) + ".", ""]
    lines += adv_figure(
        "hyperspectral/published_task.png", f"{data['scene']}: the models of this benchmark on the task of a published study, each beside the published value",
        "One panel per task; one row per model. A model that is good on this task lies to the right.",
        (("Filled dot with a bar.", f"This benchmark: the mean accuracy on the test pixels over {draws} draws of the blocks, and one standard deviation."),
         ("Open dot with a bar.", "The value that the source prints for the same kind of model: the mean over its four splits and one standard "
                                  "deviation. A row without an open dot is a model that the source does not have."),
         ("Reading a row.", "Where the two bars overlap, the two studies agree within their spread. A filled dot to the right of the open dot "
                            "would mean that this benchmark is more accurate than the source on the same task.")))
    for task, block in tasks.items():
        rows = []
        for key, (label, theirs) in PUBLISHED_TASK.items():
            published = data["published"][task]["values"].get(theirs) if theirs else None
            rows.append((label, pm(block["summary"][key]), pm(published) if published else "not in the source",
                         f"{block['summary'][key]['chosen_at_an_edge_of_the_grid']} of {draws}"))
        lines += [f"**{title[task]}** ({adv_join(block['classes'])}): accuracy on the test pixels in percent, mean ± standard deviation; "
                  f"this benchmark over {draws} draws, the source over four splits ({data['published'][task]['table']}).", ""]
        lines += table(("Model", "This benchmark", "Published", "Draws with a chosen value at an edge of the grid"), rows)
    lines += [f"**Paired differences**, in points of accuracy, with the half-width of the 95% interval over {draws} draws (bold: the interval excludes zero).", ""]
    lines += table(["Comparison"] + [title[task] for task in tasks],
                   [[label] + [difference_text(tasks[task]["differences"][pair]) for task in tasks] for pair, label in PUBLISHED_TASK_PAIRS])
    other = next(iter(tasks.values()))["other_searches"]
    for name in other:
        grids, reported = setup["searches"][name], setup["searches"][setup["reported_search"]]
        shift = max(abs(block["other_searches"][name]["summary"][key]["mean"] - block["summary"][key]["mean"]) for block in tasks.values() for key in PUBLISHED_TASK)
        edges = max(block["other_searches"][name]["summary"][key]["chosen_at_an_edge_of_the_grid"] for block in tasks.values() for key in PUBLISHED_TASK)
        still = max(block["summary"][key]["chosen_at_an_edge_of_the_grid"] for block in tasks.values() for key in PUBLISHED_TASK)
        lines += [f"The search. A first search had {len(grids['multipliers'])} bandwidths and {len(grids['C'])} penalties and took the first of the "
                  f"best candidates; it chose a value at an edge of its grid in up to {edges} of {draws} draws, because equal validation scores were "
                  f"resolved to the first corner of the grid. The search reported here has {len(reported['multipliers'])} bandwidths and "
                  f"{len(reported['C'])} penalties and takes the candidate in the centre of the best ones; it still chooses an edge in up to {still} of "
                  f"{draws} draws. With {min(len(b['classes']) * b['per_class']['validation'] for b in tasks.values())} to "
                  f"{max(len(b['classes']) * b['per_class']['validation'] for b in tasks.values())} validation pixels, many candidates have the same "
                  f"validation score, so the choice is not sharp. The mean accuracies of the two searches differ by at most {shift:.1f} points, and "
                  "both are saved.", ""]
    lines += ["Limits. The splits are not those of the source, so a difference between the two columns can come from the splits; the classical "
              "models are the check of that, and they agree with the published ones within the spread. The circuit is not the one of the source. "
              "One scene, two tasks, and small sets: 50 or 100 training pixels. The source reports no paired differences, so its lead of the quantum "
              "kernel cannot be tested from its tables.", ""]
    return lines


def main():
    lines = [
        "# Benchmark results",
        "",
        "Generated by `benchmarks/make_report.py` from the JSON files in `benchmarks/results/`. Do not edit by hand. "
        "The figures are drawn from the same files by `benchmarks/make_figures.py`.",
        "",
        "Quantum circuits are evaluated on a classical computer: no noise or shot sampling unless stated. "
        "Full state-vector simulations use at most 17 qubits; larger structured feature maps use exact product or transfer-matrix formulas, "
        "and the layered chain circuit an exact matrix product state. "
        "Nyström classifier approximations are explicitly identified where used. "
        "All annealing formulations (QUBO problems) are solved by classical simulated annealing, not by a quantum annealer. "
        "The numbers therefore say how well each *formulation* works. They say nothing about hardware, and none of them shows a quantum advantage.",
        "",
        "## What the results show",
        "",
    ]
    lines += [f"- {item}" for item in findings() + advantage_findings() + parameterization_findings() + encoding_findings()] + [""]
    lines += eurosat()
    lines += eo_transfer_followups()
    lines += [
        "## Hyperspectral scenes: testing on parts of the image never seen in training",
        "",
        "Each scene is cut into rectangular blocks. A fixed 30% of the blocks supply every training pixel; the other blocks "
        "are held out. Each method is scored twice: on the held-out blocks, and on pixels of the training blocks that were not "
        "used for training. The second number is what the common random-pixel protocol reports. The first is the test on unseen ground.",
        "",
    ]
    lines += hyperspectral("pavia_u") + hyperspectral("indian_pines")
    lines += ["## Pushing for the best result", "",
              "Three questions: how the models compare with published numbers under the literature's own protocol, "
              "what theory predicts before any test label is seen, and what happens when labels are scarce.", ""]
    lines += best("pavia_u", "Pavia University") + best("indian_pines", "Indian Pines")
    lines += ["## Feature engineering", "",
              "How far engineered features take classical and quantum models: multi-scale context, morphological profiles, supervised reduction "
              "to eight inputs, smoothing of class scores, and alignment of the unseen region's feature statistics to the training region's.", ""]
    lines += standard_split() + feature_study("indian_pines", "Indian Pines") + feature_study("pavia_u", "Pavia University")
    lines += local_context()
    lines += ["## Focused experiments", ""]
    lines += experiments("pavia_u", "Pavia University") + experiments("indian_pines", "Indian Pines") + unmixing()
    lines += boosting_section()
    lines += ["## Climate and weather", "",
              "These methods have no image to be tested on. Each is checked against a classical solution of the same problem; "
              "the forecasting and assimilation tests use trajectory segments that were not used for training or tuning.", ""]
    lines += climate_block("hhl_poisson", "Quantum linear solver (HHL) on a boundary-value problem", hhl)
    lines += climate_block("carleman_burgers", "Carleman linearization of the Burgers equation", carleman)
    lines += climate_block("reservoir_lorenz", "Quantum reservoir forecasting of the Lorenz-63 system", reservoir)
    lines += climate_block("annealing_4dvar_lorenz96", "Data assimilation (4D-Var) as a QUBO on Lorenz-96", assimilation)
    lines += climate_block("tensor_train_flow", "Tensor-train compression of a turbulent flow", flow)
    lines += parameterization()
    lines += climate_closure_followups()
    lines += encoding_section()
    lines += broader_followups()
    lines += scalable_followups()
    lines += literature_followups()
    lines += projected_check()
    lines += deep_projected()
    lines += published_task()
    lines += adaptation_followups()
    lines += physics_features()
    lines += voting_everywhere()
    lines += context_voting_followups()
    lines += advantage_check()
    text = "\n".join(lines)
    (ROOT / "RESULTS.md").write_text(text.rstrip() + "\n", encoding="utf-8")
    print("wrote", ROOT / "RESULTS.md", f"({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
