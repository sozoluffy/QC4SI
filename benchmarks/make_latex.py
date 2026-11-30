"""Build the generated parts of the LaTeX report.

    python benchmarks/make_report.py      # RESULTS.md from the result files
    python benchmarks/make_latex.py       # report/generated/*.tex from RESULTS.md and the result files
    cd report && latexmk -pdf main.tex

``report/main.tex`` has two kinds of text. The sections on the data, the models, the benchmark,
the discussion, and the conclusion are written by hand and hold no result: where they need a
number they use a macro from ``generated/numbers.tex``. The results section is
``generated/results.tex``, a typeset copy of ``RESULTS.md`` with its sections in the order of the
report and a selection of its figures. Every number in the PDF therefore comes from a result
file, as in the Markdown report.

The LaTeX sources of the report and of the paper are not part of the repository, which holds the
two documents as PDFs in ``report/``. This script runs without them: it writes the generated parts
to ``report/generated/`` (not tracked) and checks every claim that the documents make.
"""
from __future__ import annotations

import pathlib
import re

from PIL import Image

import make_report as M
from qc4eo.layout import Results, routed
from markdown_tables import cell, number, parse, sections, tables  # noqa: F401  (also used through this module by the tests)

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT.parent / "report" / "generated"

# The sections of RESULTS.md, each with the title it gets in the report. The order is that of RESULTS.md, because its
# text points to figures "above" and "below".
SECTIONS = (
    ("EuroSAT models tested on a Sentinel-2 scene from outside every training set", "EuroSAT models on a Sentinel-2 scene outside every training set", "eurosat"),
    ("Hyperspectral scenes: testing on parts of the image never seen in training", "Hyperspectral scenes on held-out blocks", "blocks"),
    ("Pushing for the best result", "The literature's protocol, theory diagnostics, and few labels", "best"),
    ("Feature engineering", "Feature engineering", "features"),
    ("Indian Pines: small neighbourhoods with training-only selection", "Small neighbourhoods chosen by block-grouped validation", "local"),
    ("Focused experiments", "Focused experiments", "focused"),
    ("Boosting: conventional algorithms, QBoost, and ensembles of small circuits", "Boosting", "boosting"),
    ("Climate and weather", "Climate and weather", "climate"),
    ("An encoding that cannot turn back: from Earth observation to climate", "An encoding that cannot turn back, from Earth observation to climate", "encoding"),
    ("Further tests: ensembles, more kernel inputs, and learned dynamics", "Ensembles, more kernel inputs, and learned dynamics", "further"),
    ("Full-input quantum kernels and stricter spatial tuning", "Kernels on all inputs and nested spatial tuning", "fullinput"),
    ("General ML and QML follow-ups", "Spatial voting and projected quantum kernels", "projected"),
    ("The task of a published study of quantum kernels", "The task of a published study of quantum kernels", "published"),
    ("Adaptation and shot-aware follow-ups", "Adaptation, finite shots, and physics-guided inputs", "adaptation"),
    ("Edge-aware voting on every dataset", "Edge-aware voting on every dataset", "voting"),
    ("Hyperspectral context, spectral mixtures, and probability voting", "Spectral mixtures and voting on probabilities, on four scenes", "context"),
    ("Capacity, generalization, and the case for a quantum advantage", "Capacity, generalization, and the case for a quantum advantage", "advantage"),
)
# The figures of RESULTS.md that the report shows; the Markdown report shows all of them. A figure that the text of
# RESULTS.md points to ("the maps above") has to be among them. A figure is named as "track/name" here, and
# qc4eo/layout.py adds the folder of its kind.
FIGURES = {routed(path) for path in {
    "eo/berlin_tree_cover.jpg", "eo/berlin_voting_tree.jpg", "hyperspectral/indian_pines_features.png",
    "hyperspectral/indian_pines_lever_errors_overlay.jpg", "hyperspectral/pavia_u_lever_errors_overlay.jpg",
    "hyperspectral/indian_pines_standard_maps.png",
    "eo/eurosat_summary.png", "eo/berlin_maps.jpg", "eo/eurosat_three_summary.png", "eo/berlin_voting.png",
    "hyperspectral/pavia_u_summary.png", "hyperspectral/indian_pines_summary.png", "hyperspectral/pavia_u_errors_overlay.jpg",
    "hyperspectral/pavia_u_theory.png", "hyperspectral/pavia_u_low_data.png", "hyperspectral/indian_pines_standard.png",
    "hyperspectral/pavia_u_features.png", "hyperspectral/pavia_u_levers.png", "hyperspectral/indian_pines_levers.png",
    "hyperspectral/pavia_u_quantum_kernels.png", "hyperspectral/unmixing.png", "hyperspectral/pavia_u_boosting.png",
    "hyperspectral/indian_pines_deep_projected.png", "hyperspectral/physics_features.png", "hyperspectral/physics_constraints.png",
    "hyperspectral/voting_summary.png", "hyperspectral/voting_models.png", "hyperspectral/pavia_u_voting_models_errors_overlay.jpg",
    "hyperspectral/advantage_capacity.png", "hyperspectral/advantage_generalization.png", "hyperspectral/advantage_diagnostics.png",
    "hyperspectral/advantage_quantum.png", "hyperspectral/advantage_verdicts.png",
    "eo/eurosat_advantage_capacity.png", "eo/eurosat_advantage_generalization.png", "eo/eurosat_advantage_diagnostics.png",
    "eo/eurosat_advantage_quantum.png", "eo/eurosat_advantage_verdicts.png",
    "climate/hhl_poisson.png", "climate/carleman_burgers.png", "climate/reservoir_lorenz_forecast.png",
    "climate/annealing_4dvar_lorenz96.png", "climate/tensor_train_flow_error.png",
    # the learned parameterization and the encoding; a figure with a reading guide has to be shown
    "climate/parameterization_lorenz96_summary.png", "climate/parameterization_lorenz96_maps.png", "climate/parameterization_lorenz96_published.png",
    "climate/parameterization_lorenz96_closures.png", "climate/parameterization_lorenz96_paired.png", "climate/parameterization_lorenz96_shots.png",
    "climate/parameterization_lorenz96_capacity.png",
    "climate/encoding_lorenz96_curves.png", "climate/encoding_lorenz96_maps.png", "climate/encoding_lorenz96_paired.png",
    "hyperspectral/encoding_summary.png", "hyperspectral/pavia_u_encoding_errors_overlay.jpg", "hyperspectral/published_task.png",
    # voting on probabilities, transfer to other cities, and spectral context
    "eo/berlin_soft_voting_comparison.jpg", "eo/multispectral_transfer_rostock_coastal_comparison.jpg",
    "hyperspectral/indian_pines_context_voting_comparison_overlay.jpg",
}}
GUIDE = "**How to read the figure.**"  # how make_report.py opens the reading guide of a figure
DROPPED_COLUMNS ={"Follows", "Rounds", "Learning rate chosen in each draw", "Script and note", "Voting setting chosen on"}

SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
UNICODE = {"±": r"\ensuremath{\pm}", "→": r"\ensuremath{\rightarrow}", "–": "--", "×": r"\ensuremath{\times}", "⟨": r"\ensuremath{\langle}",
           "⟩": r"\ensuremath{\rangle}", "√": r"\ensuremath{\surd}", "−": r"\ensuremath{-}", "≥": r"\ensuremath{\geq}", "Σ": r"\ensuremath{\Sigma}",
           "’": "'", " ": "~"}
TOKEN = re.compile(r"`([^`]+)`|\[([^\]]+)\]\(([^)]+)\)|\*\*(.+?)\*\*|(?<![*\w])\*([^*\s][^*]*?)\*(?![*\w])")


def escape(text):
    """Plain text with LaTeX's special characters, the report's few non-ASCII signs, and straight quotes converted."""
    text = re.sub(r"(?<![\w.,])-(?=\d)", "\u2212", text)  # a hyphen before a number is a minus sign
    text = text.replace(" \u00b1 ", "\u00a0\u00b1\u00a0")  # a value and its spread stay on one line
    out, opening = [], True
    for i, char in enumerate(text):
        if char == '"':
            before = text[i - 1] if i else " "
            opening = before in " ([/-" or i == 0
            out.append("``" if opening else "''")
        else:
            out.append(SPECIAL.get(char) or UNICODE.get(char) or char)
    # the two symbols that RESULTS.md spells out in plain text
    text = "".join(out)
    for plain, symbol in ((r"s\_K / N", "$s_K/N$"), (r"s\_K", "$s_K$"), ("g / sqrt(N)", r"$g/\sqrt{N}$"), ("g <= ", r"$g\leq{}$"),
                          ("sqrt(N)", r"$\sqrt{N}$"), (r"X\_k", "$X_k$"), (r"U\_k", "$U_k$"),
                          (r"U = b0 + b1 X + b2 X\textasciicircum{}2 + b3 X\textasciicircum{}3", "$U = b_0 + b_1 X + b_2 X^2 + b_3 X^3$")):
        text = text.replace(plain, symbol)
    text = re.sub(r"\bF = (\d+)\b", r"$F = \1$", text)  # the forcing of the Lorenz-96 studies
    return text


def inline(text):
    """One line of Markdown as LaTeX: code, links, bold, and emphasis."""
    out, position = [], 0
    for match in TOKEN.finditer(text):
        out.append(escape(text[position:match.start()]))
        code, label, target, bold, emphasis = match.groups()
        if code is not None:  # a path or a name: typewriter, allowed to break after a slash, an underscore, or a dot
            out.append(r"\texttt{" + re.sub(r"(/|\\_|\.)", r"\1\\allowbreak{}", escape(code)) + "}")
        elif label is not None:
            if target.startswith("http"):
                out.append(r"\href{" + target.replace("%", r"\%").replace("#", r"\#") + "}{" + inline(label) + "}")
            elif target.startswith("results/"):  # a figure that is linked, not shown: name its file
                path = re.sub(r"(/|\\_)", r"\1\\allowbreak{}", escape(target.removeprefix("results/")))
                out.append(inline(label) + r" (\texttt{" + path + "})")
            else:
                out.append(inline(label))
        elif bold is not None:
            out.append(r"\textbf{" + inline(bold) + "}")
        else:
            out.append(r"\emph{" + inline(emphasis) + "}")
        position = match.end()
    out.append(escape(text[position:]))
    return "".join(out)


def plain(cell):
    return re.sub(r"[`*]|\]\([^)]*\)|\[", "", cell)


def plain_length(cell):
    return len(plain(cell))


# The page of report/main.tex (A4, margins of 2.4 cm) and its type sizes in points, to keep a column as wide as its longest word.
LINE_WIDTH = {False: 460.9, True: 708.5}  # upright, landscape
TYPE_SIZE = {r"\small": 10.0, r"\footnotesize": 9.0, r"\scriptsize": 8.0}
COLUMN_GAP = 3.0  # \tabcolsep in points
# Widths of Latin Modern Roman in em, by kind of character, with a margin for the small sizes, which are cut wider;
# the bold face is about 15% wider again.
LETTER = {**dict.fromkeys("ilj'.,:;!|", 0.30), **dict.fromkeys("tfrI()[]- ", 0.41), **dict.fromkeys("acesoz", 0.50),
          **dict.fromkeys("bdghknpquvxy/", 0.58), "m": 0.88, "w": 0.76, "M": 0.97, "W": 1.08, **dict.fromkeys("±+=%<>−", 0.84)}
BOLD = 1.17


def longest_piece(cell):
    """Width in em of the longest stretch of a cell that a line cannot break: a word, or the part of one up to a hyphen or a slash.

    The minus sign of a number is set in mathematics and stays with its digits, so it is not a place to break; a cell in bold is wider.
    """
    text = re.sub(r"(?<![\w.])-(?=[\d.])", "−", plain(cell)).replace(" ± ", "n±n")  # a value and its spread stay on one line
    pieces = re.findall(r"[^\s\-/]+[\-/]?|[\-/]", text)
    widest = max((sum(LETTER.get(c, 0.53 if c.isdigit() else 0.78 if c.isupper() else 0.58) for c in piece) for piece in pieces), default=0.0)
    return widest * (BOLD if cell.startswith("**") and cell.endswith("**") else 1.0)


def fit(shares, least):
    """The shares of the line width, with every column raised to its least share and the others narrowed in proportion."""
    if sum(least) >= 1.0:  # the longest words do not fit side by side: give each column its part of the line
        least = [0.999 * share / sum(least) for share in least]
    fixed = {}
    while True:
        free = [j for j in range(len(shares)) if j not in fixed]
        room, total = 1.0 - sum(fixed.values()), sum(shares[j] for j in free)
        narrow = [j for j in free if shares[j] / total * room < least[j]]
        if not narrow:
            return [fixed.get(j, shares[j] / total * room if total else 0.0) for j in range(len(shares))]
        fixed.update({j: least[j] for j in narrow})


def table(header, rows):
    """A table that may break across pages, with column widths set from what the columns hold."""
    keep = [j for j, name in enumerate(header) if name not in DROPPED_COLUMNS]
    header, rows = [header[j] for j in keep], [[row[j] if j < len(row) else "" for j in keep] for row in rows]
    n = len(header)
    weights = []
    for j in range(n):
        lengths = sorted(plain_length(row[j]) for row in rows) or [1]
        typical = lengths[int(0.8 * (len(lengths) - 1))]
        weights.append(max(min(typical, 60), 0.5 * min(plain_length(header[j]), 34), 5))
    size = r"\small" if n <= 4 else r"\footnotesize" if n <= 6 else r"\scriptsize"
    em, width = TYPE_SIZE[size], LINE_WIDTH[n >= 9]
    least = [(max(BOLD * longest_piece(header[j]), max((longest_piece(row[j]) for row in rows), default=0.0)) * em
              + 2 * COLUMN_GAP + 2.0) / width for j in range(n)]
    shares = [0.998 * share for share in fit([w / sum(weights) for w in weights], least)]  # rounding must not widen the table
    columns ="".join(r">{\raggedright\arraybackslash\hspace{0pt}}p{\dimexpr %.4f\linewidth-2\tabcolsep\relax}" % share for share in shares)
    lines = [r"\begingroup", size, r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{" + columns + "}", r"\toprule",
             " & ".join(r"\textbf{" + inline(cell) + "}" if cell else "" for cell in header) + r" \\", r"\midrule", r"\endhead"]
    lines += [" & ".join(inline(cell) for cell in row) + r" \\" for row in rows]
    # The closing rule is part of the last row, not a foot: a table that fits its page by less than a foot's height
    # was split after the fact, and its last row went to the next page without the head.
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
    return lines, n >= 9  # nine columns or more are too wide for a page that stands upright


WIDE_FIGURE_HEIGHT = 0.86 * LINE_WIDTH[False]  # room for a figure on a landscape page, above its caption


def figure(alt, path):
    """LaTeX for a figure of the report and whether it needs a landscape page; nothing for a figure the report leaves out."""
    relative = path.removeprefix("results/")
    if relative not in FIGURES:
        return [], False
    with Image.open(ROOT / "results" / relative) as image:
        aspect = image.height / image.width
        drawn = image.width / (float(image.info.get("dpi", (220, 220))[0]) or 220.0)  # the width it was drawn at, in inches
    name, caption = "../benchmarks/results/" + relative, inline(alt) + "."
    # A figure drawn 17 inches wide or more has lettering under 3 points on an upright page. It gets a landscape page
    # when that makes it at least a fifth larger.
    turned = min(LINE_WIDTH[True], WIDE_FIGURE_HEIGHT / aspect)
    if drawn >= 17.0 and turned >= 1.2 * LINE_WIDTH[False]:
        return [r"\wideresultfigure{%s}{%.1fpt}{%s}" % (name, WIDE_FIGURE_HEIGHT, caption)], True
    # A figure a little taller than 0.6 of the page is drawn at that height, so that text or a table can share its page;
    # a much taller one gets the page to itself. \resultfigure (report/main.tex) puts the figure where RESULTS.md has it,
    # because its text says "the figure above". A figure drawn at most 13 inches wide may shrink by up to a quarter
    # when that makes it fit on the page; a denser one is not made smaller.
    natural = aspect * LINE_WIDTH[False]  # height in points at the full width of the page
    sparse = drawn <= 13.0
    height = min(natural, (0.60 if sparse and natural <= 0.72 * LINE_WIDTH[True] else 0.84) * LINE_WIDTH[True])
    return [r"\resultfigure{%s}{%.1fpt}{%.2f}{%s}" % (name, height, 0.75 if sparse else 1.0, caption)], False


def render(blocks):
    """LaTeX for the blocks of one section of RESULTS.md; its ``###`` headings become subsubsections."""
    chunks = []  # (kind, lines, whether it needs a landscape page)
    for block in blocks:
        kind = block[0]
        if kind == "heading":
            command = {3: "subsubsection", 4: "resultparagraph"}[block[1]]
            chunks.append((kind, [r"\FloatBarrier", "\\" + command + "{" + inline(block[2]) + "}", ""], False))
        elif kind == "paragraph":  # a reading guide of a figure and the list under it are kept apart from other text: see below
            chunks.append(("guide" if block[1].startswith(GUIDE) else kind, [inline(block[1]), ""], False))
        elif kind == "list":
            guide = bool(chunks) and chunks[-1][0] == "guide"
            chunks.append(("guide" if guide else kind, [r"\begin{itemize}"] + [r"\item " + inline(item) for item in block[1]] + [r"\end{itemize}", ""], False))
        elif kind == "table":
            lines, wide = table(block[1], block[2])
            chunks.append((kind, lines + [""], wide))
        elif kind == "image":
            lines, wide = figure(block[1], block[2])
            if lines:
                chunks.append((kind, lines + [""], wide))
            else:  # the text around it may describe the figure, so say where it is; figures left out in a row share one note
                path = re.sub(r"(/|\\_)", r"\1\\allowbreak{}", escape(block[2].removeprefix("results/")))
                entry = inline(block[1]) + r" (\texttt{" + path + "})"
                if chunks and chunks[-1][0] == "omitted":
                    chunks[-1][1].append(entry)
                else:
                    chunks.append(("omitted", [entry], False))
    for kind, lines, _ in chunks:
        if kind == "omitted":
            lines[:] = [r"{\small\itshape In the repository, not reproduced here: " + "; ".join(lines) + r".\par}", ""]
    # RESULTS.md has a reading guide under its figure. A figure on a landscape page has a page to itself, so its guide goes
    # in front of it: on the page that faces the figure, where the text would otherwise stop short.
    for i, chunk in enumerate(chunks):
        if chunk[0] == "image" and chunk[2]:
            end = i + 1
            while end < len(chunks) and chunks[end][0] == "guide":
                end += 1
            chunks[i:end] = chunks[i + 1:end] + [chunk]

    def turned(i, inside=False):
        """A wide table or figure, or text that would stand alone on an upright page: the paragraph that introduces
        a wide table, and a paragraph or a note between two wide things."""
        if i >= len(chunks):
            return False
        if chunks[i][2]:
            return True
        follows = chunks[i + 1] if i + 1 < len(chunks) else ("", [], False)
        if chunks[i][0] == "paragraph" and follows[0] == "table" and follows[2]:
            return True
        # between two wide things: up to three headings, paragraphs, or notes in a row
        run = [chunk for chunk in chunks[i:i + 4]]
        text = next((k for k, chunk in enumerate(run) if chunk[2] or chunk[0] not in ("paragraph", "omitted", "heading")), len(run))
        return inside and text < len(run) and run[text][2]

    out, i = [], 0
    while i < len(chunks):
        if turned(i):  # wide tables and figures that follow each other share their landscape pages
            out.append(r"\begin{landscape}")
            inside = False
            while turned(i, inside):
                out += chunks[i][1]
                inside = True
                i += 1
            out += [r"\end{landscape}", ""]
        else:
            out += chunks[i][1]
            i += 1
    return out


def macro(name, value):
    return r"\newcommand{\%s}{%s}" % (name, escape(str(value)))


def numbers():
    """The few results that the hand-written sections quote, each as a macro."""
    out = ["% Generated by benchmarks/make_latex.py from the result files. Do not edit by hand."]
    span = M.adv_span
    scenes = {name: M.load(f"hyperspectral/{name}_advantage.json") for name in M.ADVANTAGE_SCENES}
    scenes = {name: data for name, data in scenes.items() if data}
    euro = M.load("eo/eurosat_advantage.json")
    if scenes:
        first = next(iter(scenes.values()))
        steps = M.adv_sizes(first)
        top = steps[-1]
        gate = M.adv_group(first, "gate")
        sets = {d["scene"]: {"comparisons": d["quality_comparisons"], "models": d["models"]} for d in scenes.values()}
        counts, _ = M.adv_tally(sets, gate)
        share = lambda key: span([M.adv_mean(M.adv_criterion(d, key, top, "normalized_effective_dimension")) for d in scenes.values()], "{:.2f}")
        fisher = [d["fisher"]["models"]["circuit_classifier"]["normalized"][-1] - d["fisher"]["models"]["mlp_reduced"]["normalized"][-1] for d in scenes.values()]
        frontier = [f["observed"]["status"] for d in scenes.values() for f in d["frontiers"]["gate"]]
        needed = sorted({f["multiplicity"]["trials_required_all_success"] for d in scenes.values() for f in d["frontiers"]["gate"]})
        lead = lambda key: span([float(M.adv_lead(d["quality_comparisons"][key], top).split(" ")[0]) for d in scenes.values()], "{:+.1f}")
        out += [macro("AdvVersion", first["checker"]["version"]), macro("AdvDraws", first["protocol"]["training_draws"]),
                macro("AdvDiagnosticDraws", first["protocol"]["diagnostic_draws"]), macro("AdvHyperModels", len(first["models"])),
                macro("AdvHyperSizes", M.adv_join(steps)), macro("AdvHyperTop", top), macro("AdvTolerance", f"{first['protocol']['declared']['accuracy_epsilon']:g}"),
                macro("AdvGateCells", sum(counts.values())), macro("AdvGateNoSlower", counts["matched"]), macro("AdvGateSlower", counts["quality"]),
                macro("AdvGateUndecided", counts["open"]), macro("AdvGateAhead", counts["ahead"]),
                macro("AdvCapZZ", share("quantum_kernel_zz")), macro("AdvCapRBF", share("svm_reduced")), macro("AdvCapProduct", share("quantum_kernel_product")),
                macro("AdvCorrHyper", M.adv_join(f"{d['diagnostic_rank_correlation']['normalized_effective_dimension']['held_out']:+.2f}" for d in scenes.values())),
                macro("AdvFisherGap", span(fisher, "{:+.2f}")), macro("AdvLeadProduct", lead("quantum_kernel_product")),
                macro("AdvLeadZZ", lead("quantum_kernel_zz")), macro("AdvLeadCircuit", lead("circuit_classifier")),
                macro("AdvFrontierPairs", len(frontier)), macro("AdvFrontierClassical", frontier.count("CLASSICAL_MATCHES_OR_BETTERS")),
                macro("AdvFrontierGate", frontier.count("EMPIRICAL_QML_RESOURCE_SAVING")), macro("AdvCertifyDraws", span(needed, "{:d}"))]
    if euro:
        gate = M.adv_group(euro, "gate")
        counts, _ = M.adv_tally({"test": {"comparisons": euro["quality_comparisons"]["test"], "models": euro["models"]}}, gate)
        out += [macro("AdvEuroModels", len(euro["models"])), macro("AdvEuroSizes", M.adv_join(M.adv_sizes(euro))), macro("AdvEuroCells", sum(counts.values())),
                macro("AdvEuroNoSlower", counts["matched"]), macro("AdvEuroSlower", counts["quality"]), macro("AdvEuroUndecided", counts["open"]),
                macro("AdvEuroAhead", counts["ahead"]),
                macro("AdvCorrEuro", f"{euro['diagnostic_rank_correlation']['normalized_effective_dimension']['test']:+.2f}")]
    for name, prefix in (("pavia_u", "Pavia"), ("indian_pines", "Indian")):
        data = M.load(f"hyperspectral/{name}.json")
        if data:
            methods = data["methods"]
            gap = [m["in_region"]["overall_accuracy"]["mean"] - m["held_out"]["overall_accuracy"]["mean"] for m in methods.values()]
            best = max(methods.values(), key=lambda m: m["held_out"]["overall_accuracy"]["mean"])
            out += [macro(prefix + "SvmHeldOut", f"{methods['svm_all_bands']['held_out']['overall_accuracy']['mean']:.1f}"),
                    macro(prefix + "SvmBeside", f"{methods['svm_all_bands']['in_region']['overall_accuracy']['mean']:.1f}"),
                    macro(prefix + "MeanGap", f"{sum(gap) / len(gap):.0f}"), macro(prefix + "BestHeldOut", f"{best['held_out']['overall_accuracy']['mean']:.1f}"),
                    macro(prefix + "HeldOutPixels", f"{data['protocol']['held_out_pixels']:,}"), macro(prefix + "Methods", len(methods))]
    eurosat = M.load("eo/eurosat.json")
    if eurosat:
        methods = eurosat["methods"]
        drop = [m["eurosat_test_accuracy"] - m["berlin"]["balanced_agreement"] for m in methods.values()]
        out += [macro("EuroModels", len(methods)), macro("EuroLogisticTest", f"{methods['logistic']['eurosat_test_accuracy']:.1f}"),
                macro("EuroLogisticBerlin", f"{methods['logistic']['berlin']['balanced_agreement']:.0f}"),
                macro("EuroTransferQuantum", f"{methods['quantum_transfer']['eurosat_test_accuracy']:.1f}"),
                macro("EuroTransferClassical", f"{methods['transfer_control']['eurosat_test_accuracy']:.1f}"),
                macro("EuroBerlinDrop", span(drop, "{:.0f}"))]
    out += closure_numbers()
    figures = [p for p in (ROOT / "results").glob("*/*/*") if p.suffix in (".png", ".jpg")]
    out += [macro("NumFigures", len(figures)), macro("NumTestFiles", len(list((ROOT / "tests").glob("test_*.py"))))]
    return out


def closure_numbers():
    """The numbers of the learned parameterization, of the encoding in both tracks, and of the studies of 26 November.

    Both documents quote them. A sentence that rests on an order or a sign has a ``claim`` here.
    """
    out, span = [], M.adv_span
    add = lambda name, value: out.append(macro(name, value))
    word = lambda n: WORDS.get(n, n)
    data = M.load(f"{M.PAR}.json")
    if data:
        m = data["metrics"]
        s = m["setup"]
        train, far = M.par_tag(s["training_forcing"]), M.par_tag(s["test_forcings"][-1])
        beyond = [f for f in s["test_forcings"] if f > s["training_forcing"]]
        mean = lambda key, forcing, score, name="stencil": M.par_mean(m, name, key, forcing, score)
        here, away = M.par_counterpart(m, [s["training_forcing"]]), M.par_counterpart(m, beyond)
        claim(here["level"] == sum(here.values()), "in the training climate the circuit is level with the MLP of its size in every comparison")
        claim(away["behind"] == sum(away.values()), "above the training forcing the circuit is behind the MLP of its size in every comparison")
        det, sto = m["per_draw"]["deterministic"], m["per_draw"]["stochastic"]["stencil"]
        blown = [M.adv_mean(det[name]["cubic"]["by_forcing"][far]["blown"]) for name in s["inputs"]]
        others = max(M.adv_mean(det[name][key]["by_forcing"][M.par_tag(f)]["blown"]) for name in s["inputs"] for key in m["order"] if key != "cubic"
                     for f in s["test_forcings"])
        claim(others == 0, "no trajectory blows up with a circuit, an MLP, or the linear closure")
        gain = m["gain_from_the_neighbours"]["circuit"]
        claim(M.par_verdict(gain["valid_time"][train], "valid_time") == "level" and gain["r2"][train]["mean"] > 0,
              "the neighbours raise the variance the circuit explains and leave its valid time unchanged")
        counts = {"ahead": 0, "total": 0}
        for per_circuit in m["checker"]["comparisons"].values():
            for per_score in per_circuit.values():
                for per_forcing in per_score.values():
                    for entry in per_forcing.values():
                        counts["total"] += 1
                        counts["ahead"] += M.adv_size_verdict(entry, str(s["training_rows"])) == "ahead"
        claim(counts["ahead"] == 0, "no circuit is ahead of all four classical closures in any cell")
        hundred = M.adv_mean(sto["shots_100"]["valid_time"])
        exact = mean("circuit", train, "valid_time")
        add("ParDraws", word(len(s["training_draws"])))
        add("ParTrain", train), add("ParFar", far), add("ParRows", f"{s['training_rows']:,}")
        add("ParForcings", M.adv_join(M.par_tag(f) for f in s["test_forcings"])), add("ParForcingCount", word(len(s["test_forcings"])))
        add("ParCircuitRsq", f"{mean('circuit', train, 'r2'):.1f}"), add("ParMlpRsq", f"{mean('mlp_equal', train, 'r2'):.1f}")
        add("ParWideRsq", f"{mean('mlp_wide', train, 'r2'):.1f}")
        add("ParCircuitValid", f"{exact:.2f}"), add("ParMlpValid", f"{mean('mlp_equal', train, 'valid_time'):.2f}")
        add("ParCircuitFarRsq", f"{mean('circuit', far, 'r2'):.0f}"), add("ParMlpFarRsq", f"{mean('mlp_equal', far, 'r2'):.0f}")
        add("ParLevelHere", word(here["level"])), add("ParBehindAway", away["behind"])
        add("ParNeighboursGain", f"{gain['r2'][train]['mean']:.0f}")
        add("ParShotsHundred", f"{hundred:.2f}"), add("ParShotsOne", f"{M.adv_mean(sto['shots_1']['valid_time']):.2f}")
        add("ParCells", counts["total"])
        add("ParCubicBlown", span([100 * b for b in blown], "{:.0f}"))
        add("ParNoClosureValid", f"{m['truth'][train]['no_closure']['valid_time']:.2f}")
        add("ParParameters", det["stencil"]["circuit"]["parameters"][0])
    published = M.load(f"{M.PAR}_published.json")
    if published:
        p = published["metrics"]
        fits = p["reproduced"]
        own, pub = p["inside_the_reduced_model"]["instantaneous"]["by_forcing"], p["inside_the_reduced_model"]["published"]["by_forcing"]
        last = M.par_tag(p["setup"]["test_forcings"][-1])
        claim(pub[last]["blown"] < own[last]["blown"], "the published cubic blows up in fewer trajectories than the cubic fitted to the study's target")
        add("PublishedDistance", f"{max(f['over_one_step']['rms_from_the_published_cubic'] for f in fits.values()):.2f}")
        add("PublishedSpread", f"{min(f['over_one_step']['target_std'] for f in fits.values()):.0f}")
        add("PublishedBlown", f"{100 * pub[last]['blown']:.0f}")
    data = M.load(f"{M.ENC}.json")
    if data:
        m = data["metrics"]
        s = m["setup"]
        train, far = M.par_tag(s["training_forcing"]), M.par_tag(s["test_forcings"][-1])
        beyond = [f for f in s["test_forcings"] if f > s["training_forcing"]]
        mean = lambda target, key, forcing, score: M.enc_mean(m, target, key, forcing, score)
        gain = M.tally(M.enc_verdicts(m, "instant", "circuit_bounded_minus_circuit", beyond))[0]
        versus = M.tally(M.enc_verdicts(m, "instant", "circuit_bounded_minus_mlp_equal_bounded", beyond))[0]
        claim(gain["ahead"] == sum(gain.values()), "above the training forcing the bounded circuit is ahead of the circuit in every comparison")
        claim(versus["ahead"] == 0, "the bounded circuit is not ahead of the MLP on squashed inputs in any comparison above the training forcing")
        valid = m["paired_differences"]["instant"]["circuit_bounded_minus_mlp_equal_bounded"]["valid_time"][far]
        claim(M.par_verdict(valid, "valid_time") == "behind", "at the strongest forcing the bounded circuit has the shorter valid time")
        ahead_step = M.enc_cells(m, "step", beyond)
        ahead_instant = M.enc_cells(m, "instant", beyond)
        euler = m["step_target_with_euler_steps"]
        d = euler["paired_differences"]["circuit_bounded_minus_mlp_equal_bounded"]
        claim(ahead_step[0] > 0 and ahead_instant[0] == 0, "the bounded circuit is ahead of every classical closure only on the article's target")
        claim(M.par_verdict(d["valid_time"][far], "valid_time") == "behind" and M.par_verdict(d["hellinger"][far], "hellinger") == "behind",
              "with Euler steps the bounded circuit is behind the MLP on squashed inputs at the strongest forcing")
        others = [key for key in euler["closures"] if key != "circuit"]
        add("EncGainCells", word(sum(gain.values())))
        add("EncCircuitFarH", f"{mean('instant', 'circuit', far, 'hellinger'):.3f}"), add("EncBoundedFarH", f"{mean('instant', 'circuit_bounded', far, 'hellinger'):.3f}")
        add("EncMlpFarH", f"{mean('instant', 'mlp_equal_bounded', far, 'hellinger'):.3f}")
        add("EncCircuitFarRsq", f"{mean('instant', 'circuit', far, 'r2'):.0f}"), add("EncBoundedFarRsq", f"{mean('instant', 'circuit_bounded', far, 'r2'):.0f}")
        add("EncBoundedFarValid", f"{mean('instant', 'circuit_bounded', far, 'valid_time'):.2f}")
        add("EncMlpFarValid", f"{mean('instant', 'mlp_equal_bounded', far, 'valid_time'):.2f}")
        add("EncBoundCost", f"{-m['paired_differences']['instant']['circuit_bounded_minus_circuit']['r2'][train]['mean']:.1f}")
        add("EncVersusLevel", word(versus["level"])), add("EncVersusBehind", word(versus["behind"]))
        add("EncStepAheadCells", word(ahead_step[0])), add("EncStepCells", word(ahead_step[2])), add("EncClassical", word(len(m["classical_closures"])))
        add("EncEulerValid", f"{-d['valid_time'][far]['mean']:.2f}"), add("EncEulerHellinger", f"{d['hellinger'][far]['mean']:.3f}")
        add("EncStepRungeH", span([mean("step", key, train, "hellinger") for key in others], "{:.3f}"))
        add("EncStepEulerH", span([M.adv_mean(euler["per_draw"][key][train]["hellinger"]) for key in others], "{:.3f}"))
        add("EncEulerBlown", f"{100 * M.adv_mean(euler['per_draw']['circuit'][far]['blown']):.0f}")
    scenes = M.enc_scenes()
    if scenes:
        held = [d["paired_differences"]["circuit_squashed_minus_circuit_clipped"]["held_out"] for d in scenes.values()]
        verdicts = M.tally([M.difference_verdict(d) for d in held])[0]
        claim(verdicts["ahead"] == 0, "the bounded encoding is not ahead of the clipped encoding on the held-out blocks of any scene")
        outside = lambda field: [M.adv_mean(d["inputs_outside_the_training_range"][field]) for d in scenes.values()]
        claim(max(f - n for f, n in zip(outside("held_out_any"), outside("in_region_any"))) < 10,
              "the held-out blocks have at most ten points more pixels with an input outside the training range")
        add("HypEncScenes", word(len(scenes))), add("HypEncDraws", word(len(next(iter(scenes.values()))["setup"]["seeds"])))
        add("HypEncLevel", word(verdicts["level"])), add("HypEncBehind", word(verdicts["behind"]))
        add("HypEncLoss", span([-d["mean"] for d in held], "{:.0f}"))
        add("HypEncOutsideFar", span(outside("held_out_any"), "{:.0f}")), add("HypEncOutsideNear", span(outside("in_region_any"), "{:.0f}"))
    voting = {p.stem: M.load(f"hyperspectral/{p.name}") for p in Results(ROOT / "results" / "hyperspectral").glob("*_context_voting.json")}
    if voting:
        value = lambda part, family, vote: [run["models"][run["baseline_family"] if family == "baseline" else family]["scores"][vote]["overall_accuracy"]
                                           for run in part["runs"]]
        parts = [(d["scene"], part) for d in voting.values() for part in d["partitions"].values()]
        verdict = lambda a, b: [M.difference_verdict(M.draw_difference(value(part, *a), value(part, *b))) for _, part in parts]
        hard, soft = verdict(("baseline", "hard"), ("baseline", "raw")), verdict(("baseline", "soft"), ("baseline", "raw"))
        mixture = verdict(("mixture_residual", "raw"), ("context", "raw"))
        indian = [v for (scene, _), v in zip(parts, mixture) if scene == "Indian Pines"]
        claim("behind" not in hard and hard.count("ahead") > soft.count("ahead"), "the vote on classes is ahead in more rows than the vote on probabilities")
        claim(all(v == "level" for (scene, _), v in zip(parts, mixture) if scene != "Indian Pines"),
              "the mixture with its residual is level with the means of 3 by 3 pixels on every scene but Indian Pines")
        add("CtxRows", word(len(parts))), add("CtxScenes", word(len(voting)))
        add("CtxHardAhead", word(hard.count("ahead"))), add("CtxSoftAhead", word(soft.count("ahead")))
        add("CtxIndianAhead", word(indian.count("ahead"))), add("CtxIndianRows", word(len(indian)))
        gains = [M.draw_difference(value(part, "mixture_residual", "raw"), value(part, "context", "raw"))["mean"] for scene, part in parts if scene == "Indian Pines"]
        add("CtxIndianGain", span(gains, "{:.0f}"))
    broken = M.load("hyperspectral/ksc_context_voting_logistic.json")
    if broken:
        b = broken["partitions"]["original"]["summary"]["baseline"]
        add("CtxBrokenFrom", f"{b['raw']['overall_accuracy']['mean']:.0f}"), add("CtxBrokenTo", f"{b['calibrated']['overall_accuracy']['mean']:.0f}")
    transfer = M.load("eo/multispectral_transfer.json")
    if transfer and "dofa" in transfer["models"]:
        top = str(max(transfer["label_budgets"]))
        verdicts = [M.difference_verdict(M.draw_difference(case["learning"][top]["dofa"]["balanced_accuracy"]["values"],
                                                           case["learning"][top]["spectral"]["balanced_accuracy"]["values"])) for case in transfer["cases"]]
        claim(all(v == "level" for v in verdicts), "the foundation model is level with the nine-band statistics in every test case")
        add("TransferCases", word(len(verdicts))), add("TransferLabels", top), add("TransferMinimum", transfer["min_support"])
        two = sum(sum(case["learning"][top]["dofa"]["scored_classes"]) == 2 for case in transfer["cases"])
        add("TransferTwoGroups", word(two)), add("TransferTwoGroupsCap", str(word(two)).capitalize())
    soft = M.load("eo/berlin_soft_voting.json")
    if soft:
        tree = soft["tasks"]["tree"]["runs"]
        change = M.draw_difference([r["scores"]["soft"]["average_accuracy"] for r in tree], [r["scores"]["baseline"]["average_accuracy"] for r in tree])
        claim(M.difference_verdict(change) == "level", "the vote on probabilities leaves the agreement on tree cover unchanged")
    return out


# ----------------------------------------------------------------------------
# The paper: report/paper.tex
# ----------------------------------------------------------------------------
# Figures of benchmarks/results that the paper shows. Each has a title drawn inside the image, which the paper's caption
# replaces, so the paper cuts the title off: the macro holds the share of the image's height that the title takes.
PAPER_FIGURES = {
    "TrimEurosat": "eo/eurosat_summary.png", "TrimBerlin": "eo/berlin_maps.jpg", "TrimPaviaErrors": "hyperspectral/pavia_u_errors_overlay.jpg",
    "TrimStandard": "hyperspectral/indian_pines_standard.png", "TrimDepth": "hyperspectral/indian_pines_deep_projected.png",
    "TrimVoting": "hyperspectral/voting_summary.png", "TrimThree": "eo/eurosat_three_summary.png",
    "TrimBoosting": "hyperspectral/pavia_u_boosting.png", "TrimPhysics": "hyperspectral/physics_features.png",
    "TrimLorenz": "climate/reservoir_lorenz_forecast.png",
    "TrimClosureMaps": "climate/encoding_lorenz96_maps.png", "TrimClosureCurves": "climate/encoding_lorenz96_curves.png",
    "TrimEncodingPixels": "hyperspectral/encoding_summary.png",
}
# The closures of the paper's table, with the names the paper gives them: (name, study that holds the closure on five inputs, its key there).
PAPER_CLOSURES = (
    ("Classical closures", None, None),
    ("Linear regression", "main", "linear"),
    ("Cubic polynomial", "main", "cubic"),
    ("MLP with the parameter count of the circuit", "encoding", "mlp_equal"),
    ("The same MLP on bounded inputs", "encoding", "mlp_equal_bounded"),
    ("MLP with two hidden layers of 32 units", "encoding", "mlp_wide"),
    ("Gate-based closures, simulated", None, None),
    ("Circuit, linear encoding", "encoding", "circuit"),
    ("Circuit, bounded encoding", "encoding", "circuit_bounded"),
    ("Circuit without entanglement, linear encoding", "main", "circuit_product"),
)
# The names the paper gives the models: RESULTS.md uses shorter labels ("8 PCA features") that the paper spells out.
PAPER_NAMES = {
    "SVM (RBF), all bands": "RBF kernel SVM, all bands", "SVM (RBF), 8 PCA features": "RBF kernel SVM, 8 principal components",
    "MLP, 8 PCA features, equal parameters": "MLP with the parameter count of the circuit", "Circuit classifier (QNN)": "Circuit classifier",
    "Tensor-train MLP (rank 4), all bands": "Tensor-train MLP, all bands", "Matrix product state, all bands": "Matrix product state classifier, all bands",
    "Coreset + weighted QUBO SVM": "Weighted QUBO SVM on a coreset", "QUBO band selection (12 bands) + SVM": "QUBO band selection, then an SVM",
    "QBoost on selected bands": "QBoost", "Random Fourier features (52) + logistic read-out": "Random Fourier features, logistic read-out",
    "SVM (RBF), all features": "RBF kernel SVM, all inputs", "Tensor-train MLP (rank 4), all features": "Tensor-train MLP, all inputs",
    "SVM (RBF), 8 inputs by PCA": "RBF kernel SVM, 8 principal components", "Quantum kernel (ZZ), 8 inputs by PCA": "ZZ quantum kernel, 8 principal components",
    "SVM (RBF), 8 inputs by discriminant analysis": "RBF kernel SVM, 8 discriminant components",
    "Quantum kernel (ZZ), 8 inputs by discriminant analysis": "ZZ quantum kernel, 8 discriminant components",
    "Quantum kernel (ZZ), alignment-trained scales": "ZZ quantum kernel, 8 discriminant components, trained scales",
    "Circuit": "Circuit, linear encoding",
}
FAMILY_TITLES = (("Classical", "Classical models"), ("Gate-based", "Gate-based models, simulated"), ("Quantum-inspired", "Quantum-inspired models"),
                 ("Annealing", "Annealing formulations, solved by simulated annealing"))
COUNTERPART = {"Quantum extreme learning": "random Fourier features", "QUBO SVM ensemble": "exact solver", "QBoost on selected bands": "AdaBoost"}


def title_share(path):
    """The share of an image's height taken by the title at its top: down to the middle of the first gap of a tenth of an inch.

    The lines of a title are a few pixels apart; ``plotting.title_above`` leaves 0.14 inch under it.
    """
    import numpy as np

    image = Image.open(path)
    dpi = float(image.info.get("dpi", (220, 220))[0])
    ink = (np.asarray(image.convert("L")) < 128).any(axis=1)
    rows = np.flatnonzero(ink[: len(ink) // 4])
    for above, below in zip(rows[:-1], rows[1:]):
        if below - above > 0.1 * dpi:
            return (above + below) / 2 / len(ink)
    raise SystemExit(f"no title found at the top of {path}")


def paper_name(label):
    return inline(PAPER_NAMES.get(label, label))


def tabular(spec, head, body):
    return [r"\begin{tabular}{" + spec + "}", r"\toprule"] + head + [r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}"]


def names(share):
    """The column of model names in a table of the paper: a share of the line, set ragged so that a long name wraps."""
    return r"@{}>{\raggedright\arraybackslash}p{%.2f\linewidth}" % share


def command(name, lines):
    """A macro that holds a whole table, so that the paper can place it inside its own ``table`` environment."""
    return [r"\newcommand{\%s}{%%" % name] + lines + ["}"]


def paper_blocks_table(found):
    """The 13 pixel classifiers on the held-out blocks and beside their training pixels, two scenes, by family."""
    section = "Hyperspectral scenes: testing on parts of the image never seen in training"
    pavia, indian = tables(found, section, "Pavia University")[0], tables(found, section, "Indian Pines")[0]
    held, beside, control = "Held-out blocks", "Training blocks, unseen pixels", "Classical control, held-out"
    head = [r" & \multicolumn{2}{c}{Pavia University} & \multicolumn{2}{c}{Indian Pines} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
            r"Model & \shortstack{Held-out\\blocks} & \shortstack{Training\\blocks} & \shortstack{Held-out\\blocks} & \shortstack{Training\\blocks} \\"]
    body = []
    for family, title in FAMILY_TITLES:
        body.append((r"\addlinespace " if body else "") + r"\multicolumn{5}{@{}l}{\emph{" + title + r"}} \\")
        for row in pavia[1]:
            if row[1] != family:
                continue
            name = row[0]
            body.append(" & ".join([paper_name(name)] + [inline(cell(t, name, c)) for t in (pavia, indian) for c in (held, beside)]) + r" \\")
            if cell(pavia, name, control):
                body.append(r"\quad counterpart: " + COUNTERPART[name] + " & " + inline(cell(pavia, name, control)) + " & & " + inline(cell(indian, name, control)) + r" & \\")
    return tabular("@{}lcccc@{}", head, body)


def paper_features_table(found):
    """Random split with 10% training pixels: every model on the spectra and on all engineered features, with the published networks."""
    spectra, everything = "Spectra", "+ morphological profiles"
    pavia, indian = tables(found, "Feature engineering", "Pavia University")[0], tables(found, "Feature engineering", "Indian Pines")[0]
    head = [r" & \multicolumn{2}{c}{Pavia University} & \multicolumn{2}{c}{Indian Pines} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
            r"Model & Spectra & \shortstack{Spatial\\features} & Spectra & \shortstack{Spatial\\features} \\"]
    body = [" & ".join([paper_name(row[0])] + [inline(cell(t, row[0], c)) for t in (pavia, indian) for c in (spectra, everything)]) + r" \\" for row in pavia[1]]
    published = {name: M.load(f"hyperspectral/{name}_features.json")["published"] for name in ("pavia_u", "indian_pines")}
    body.append(r"\addlinespace \multicolumn{5}{@{}l}{\emph{Published networks with 10\% training pixels} \cite{roy2020hybridsn}} \\")
    for label in ("2D-CNN", "3D-CNN", "HybridSN"):
        key = f"{label}, 10% training"
        body.append(f"{label} & " + " & ".join(r"\multicolumn{2}{c}{%s}" % published[name][key] for name in published) + r" \\")
    return tabular(names(0.40) + "cccc@{}", head, body)


def paper_capacity_table(found):
    """Effective dimension of every read-out as a share of its parameters, three scenes."""
    table_ = tables(found, "Capacity, generalization, and the case for a quantum advantage", "Hyperspectral scenes, held-out blocks", "Capacity")[0]
    header, rows = table_
    scenes = [column.split(":")[0] for column in header[3:]]
    head = ["Model & Family & $d$ & " + " & ".join(scenes) + r" \\"]
    size = lambda text: "$N$" if text.startswith("kernel machine") else text.split()[0]
    body = [" & ".join([paper_name(row[0]), row[1], size(row[2])] + [inline(value) for value in row[3:]]) + r" \\" for row in rows]
    return tabular(names(0.31) + "lc" + "c" * len(scenes) + "@{}", head, body)


def paper_lead_table(scenes, top):
    """Held-out accuracy of the gate-based models and of their classical comparators on the same eight inputs, with each lead."""
    first = next(iter(scenes.values()))
    accuracy = lambda data, key: inline(M.adv_pm(data["runs"][key][top]["held_out"]))
    head = ["Model & " + " & ".join(data["scene"] for data in scenes.values()) + r" \\"]
    body = [r"\multicolumn{%d}{@{}l}{\emph{Classical comparators}} \\" % (len(scenes) + 1)]
    gate = M.adv_group(first, "gate")
    for key in first["models"][gate[0]]["comparators"]:
        body.append(" & ".join([paper_name(first["models"][key]["label"])] + [accuracy(data, key) for data in scenes.values()]) + r" \\")
    body.append(r"\addlinespace \multicolumn{%d}{@{}l}{\emph{Gate-based models, with the lead over the strongest comparator in brackets}} \\" % (len(scenes) + 1))
    for key in gate:
        lead = lambda data: inline(M.adv_lead(data["quality_comparisons"][key], top))
        body.append(" & ".join([paper_name(first["models"][key]["label"])] + [f"{accuracy(data, key)} ({lead(data)})" for data in scenes.values()]) + r" \\")
    return tabular(names(0.31) + "c" * len(scenes) + "@{}", head, body)


def paper_verdict_table(scenes, euro):
    """How the paired comparisons end, counted over models, datasets, and training sizes."""
    first = next(iter(scenes.values()))
    sets = {d["scene"]: {"comparisons": d["quality_comparisons"], "models": d["models"]} for d in scenes.values()}
    gate, annealing = M.adv_group(first, "gate"), M.adv_group(first, "annealing")
    groups = [("Gate-based models, hyperspectral scenes", sets, gate), ("Annealing formulations, hyperspectral scenes", sets, annealing),
              ("Tensor networks, hyperspectral scenes", sets, [key for key in first["quality_comparisons"] if key not in gate + annealing])]
    if euro:
        for quality, title in zip(euro["quality_comparisons"], ("Gate-based models, EuroSAT test split", "Gate-based models, Berlin scene")):
            groups.append((title, {title: {"comparisons": euro["quality_comparisons"][quality], "models": euro["models"]}}, M.adv_group(euro, "gate")))
    head = [r"Models and data & Comparisons & \shortstack{As good,\\not slower} & \shortstack{As good,\\but slower} & Undecided & Ahead \\"]
    body = []
    for title, chosen, keys in groups:
        counts, _ = M.adv_tally(chosen, keys)
        body.append(f"{title} & {sum(counts.values())} & {counts['matched']} & {counts['quality']} & {counts['open']} & {counts['ahead']}" + r" \\")
    return tabular(names(0.40) + "ccccc@{}", head, body)


def paper_closures():
    """The fifth question of the paper: its numbers, and the table of the closures in and outside the training climate.

    The numbers that the report quotes as well are macros of ``numbers.tex``; the ones here are rounded for a sentence.
    """
    out, lines = [], []
    add = lambda name, value: out.append(macro(name, value))
    main, encoding, published = M.load(f"{M.PAR}.json"), M.load(f"{M.ENC}.json"), M.load(f"{M.PAR}_published.json")
    if main is None or encoding is None:
        return out, lines
    m, e = main["metrics"], encoding["metrics"]
    s = m["setup"]
    train, far = M.par_tag(s["training_forcing"]), M.par_tag(s["test_forcings"][-1])
    held = m["per_draw"]["deterministic"]["stencil"]
    values = lambda study, key, forcing, score: (held[key] if study == "main" else e["per_draw"]["scores"]["instant"][key])["by_forcing"][forcing][score]
    mean = lambda study, key, forcing, score: M.adv_mean(values(study, key, forcing, score))
    both = {f"{mean('encoding', key, train, 'r2'):.0f}" for key in ("circuit", "mlp_equal")}
    claim(len(both) == 1, "in the training climate the circuit and the MLP with its parameter count explain the same share of the variance, to a point")
    wide = mean("encoding", "mlp_wide", train, "r2") - mean("encoding", "circuit", train, "r2")
    claim(wide > 1, "the wider MLP explains more of the variance than the circuit in the training climate")
    paired = e["paired_differences"]["instant"]
    gain = paired["circuit_bounded_minus_circuit"]
    claim(all(M.par_verdict(gain[score][train], score) == "level" for score in ("valid_time", "hellinger")),
          "in the training climate the bound changes neither the valid time nor the climate of the circuit")
    shots = m["per_draw"]["stochastic"]["stencil"]
    gaussian = max(abs(M.adv_mean(shots[f"shots_{n}"]["valid_time"]) - M.adv_mean(shots[f"gaussian_{n}"]["valid_time"])) for n in s["shots"])
    claim(gaussian < 0.02, "Gaussian noise of the same variance gives the valid time of the sampled circuit")
    product = m["paired_differences"]["stencil"]["circuit"]["circuit_product"]["r2"]
    claim(M.par_verdict(product[train], "r2") == "ahead" and M.par_verdict(product[far], "r2") == "behind",
          "the ring of CNOT gates raises the variance explained in the training climate and lowers it at the strongest forcing")
    floor = m["truth"][train]["hellinger_of_two_halves"]
    cubic_blown = M.adv_mean(held["cubic"]["by_forcing"][far]["blown"])
    add("ParBothRsq", both.pop()), add("ParWideLead", f"{wide:.0f}")
    add("ParTrajectories", s["training_trajectories"]), add("ParTestTrajectories", s["test_trajectories"])
    add("ParHorizon", f"{s['forecast_horizon']:g}"), add("ParThreshold", f"{s['valid_time_threshold']:g}")
    add("ParFloor", f"{floor:.2f}"), add("ParNoClosureHellinger", f"{m['truth'][train]['no_closure']['hellinger']:.2f}")
    factor = round(mean("encoding", "circuit", train, "valid_time") / m["truth"][train]["no_closure"]["valid_time"])
    add("ParValidFactor", WORDS.get(factor, factor))
    add("ParCubicBlownFive", f"{100 * cubic_blown:.0f}")
    add("ParEntanglementGain", f"{product[train]['mean']:.0f}"), add("ParEntanglementLoss", f"{-product[far]['mean']:.0f}")
    add("EncGainRsq", f"{gain['r2'][far]['mean']:.0f}")
    add("EncPhaseLimit", f"{e['setup']['phase_limit']:g}")
    scenes = M.enc_scenes()
    if scenes:
        first = next(iter(scenes.values()))
        versus = lambda pair: M.tally([M.difference_verdict(d["paired_differences"][pair]["held_out"]) for d in scenes.values()])[0]
        clipped, bounded = versus("circuit_clipped_minus_mlp_clipped"), versus("circuit_squashed_minus_mlp_squashed")
        claim(clipped["level"] == len(scenes), "with the clipped encoding the circuit classifier is level with its MLP on every scene")
        claim(bounded["ahead"] == 0, "with the bounded encoding the circuit classifier is not ahead of its MLP on any scene")
        add("HypEncBoundedBehindMlp", WORDS.get(bounded["behind"], bounded["behind"]))
        add("HypEncSeeds", WORDS.get(len(first["setup"]["seeds"]), len(first["setup"]["seeds"])))
    if published:
        p = published["metrics"]
        own = p["inside_the_reduced_model"]["instantaneous"]["by_forcing"][far]["blown"]
        add("PublishedRatios", M.adv_join(f"{c:g}" for c in p["setup"]["time_scale_ratios"])), add("PublishedOwnBlown", f"{100 * own:.0f}")
    head = [r" & \multicolumn{3}{c}{$F=%s$, the training climate} & \multicolumn{3}{c}{$F=%s$} \\" % (train, far), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
            "Closure" + 2 * r" & \shortstack{Variance\\explained (\%)} & \shortstack{Valid\\time} & \shortstack{Hellinger\\distance}" + r" \\"]
    body = []
    for name, study, key in PAPER_CLOSURES:
        if study is None:
            body.append((r"\addlinespace " if body else "") + r"\multicolumn{7}{@{}l}{\emph{" + name + r"}} \\")
            continue
        cells = [inline(M.par_pm(values(study, key, forcing, score), digits)) for forcing in (train, far) for score, _, digits in M.PAR_SCORES]
        mark = r"$^{\dagger}$" if M.adv_mean(values(study, key, far, "blown")) > 0 else ""
        claim(not mark or key == "cubic", "only the cubic polynomial has trajectories that blow up")
        body.append(" & ".join([name + mark] + cells) + r" \\")
    lines = tabular(names(0.25) + "cccccc@{}", head, body)
    return out, lines


# The two pairs of maps of the Berlin scene, three classes, that the paper shows side by side: the pair in which a quantum model
# has the largest lead over its classical counterpart, and the model that is first of all models of the task with its counterpart.
AHEAD_PAIRS = (("quanvolution", "random_filter_control"), ("hybrid_cnn_product", "cnn_control"))


def ahead_counts(saved, reference, quantum, classical):
    """Per reference patch, in how many training runs each model of a pair has the correct class.

    A model that was trained once has one map; one that was trained three times has a map per run, and all of them count,
    so that the comparison does not rest on the run that happens to be drawn.
    """
    import numpy as np

    runs = lambda key: np.atleast_2d(saved[f"{key}__runs"] if f"{key}__runs" in saved.files else saved[key].ravel())
    right = lambda key: (runs(key) == reference[None, :]).sum(axis=0)
    return right(quantum), right(classical)


def paper_ahead():
    """The numbers of the paragraph on the two pairs of maps in which a quantum model is above its classical counterpart.

    The paragraph states leads, so every direction it states is a ``claim`` here: the build stops if a result no longer supports it.
    """
    import numpy as np

    out, eo = [], Results(ROOT / "results" / "eo")
    add = lambda name, value: out.append(macro(name, value))
    scores = M.load("eo/eurosat_three_osm.json")
    if scores is None or not (eo / "berlin_three_maps.npz").exists() or not (eo / "berlin_three_osm.npz").exists():
        return out
    methods = scores["methods"]
    saved, reference = np.load(eo / "berlin_three_maps.npz"), np.load(eo / "berlin_three_osm.npz")["reference"].ravel()
    scored = reference >= 0
    (lead, lead_twin), (top, top_twin) = AHEAD_PAIRS
    recall = lambda key: methods[key]["balanced_agreement"]
    gaps = {key: recall(key) - recall(other) for key, other in (("quanvolution", "random_filter_control"), ("hybrid_cnn_product", "cnn_control"),
                                                               ("hybrid_cnn_entangled", "cnn_control"), ("quantum_transfer", "transfer_control"),
                                                               ("quantum_kernel_product", "svm_reduced"), ("quantum_kernel_zz", "svm_reduced"),
                                                               ("bagged_circuit_angles", "bagged_mlp4_angles"), ("adaboost_circuit_angles", "adaboost_mlp4_angles"))}
    claim(max(gaps, key=gaps.get) == lead, "the CNN on quanvolution filters has the largest lead over its classical counterpart among the pairs of maps")
    claim(max(methods, key=recall) == top, "the CNN with a four-qubit layer is the most accurate model of the three-class task on the Berlin scene")
    claim(abs(recall(top) - recall(top_twin)) < max(methods[top]["balanced_agreement_std"], methods[top_twin]["balanced_agreement_std"]),
          "the CNN with a four-qubit layer and the CNN with a classical layer differ by less than their spread over the training runs")
    claim(methods[lead]["training_runs"] == 1 and methods[lead_twin]["training_runs"] == 1, "each network of the first pair was trained once")
    claim(recall(top_twin) > recall(lead), "the CNN with a classical layer is more accurate than the CNN on quanvolution filters")
    counts = {}
    for quantum, classical in AHEAD_PAIRS:
        of_quantum, of_classical = ahead_counts(saved, reference, quantum, classical)
        counts[quantum] = (int((scored & (of_quantum > of_classical)).sum()), int((scored & (of_classical > of_quantum)).sum()))
        claim(counts[quantum][0] > counts[quantum][1], f"{methods[quantum]['label']} has the correct class on more patches than its counterpart")
    ten = [c for c in counterpart_comparisons() if c["key"] == lead and c["counterpart_key"] == lead_twin]
    test, berlin = (next((c for c in ten if word in c["dataset"]), None) for word in ("EuroSAT", "Berlin"))
    claim(test is not None and test["verdict"] == "ahead", "over ten training draws the CNN on quanvolution filters is ahead of random classical filters on the EuroSAT test split")
    claim(berlin is not None and berlin["verdict"] == "level", "over ten training draws the two are level on the ten classes of the Berlin scene")
    add("AheadPatches", f"{int(scored.sum()):,}")
    add("AheadQuantumRecall", f"{recall(lead):.0f}"), add("AheadClassicalRecall", f"{recall(lead_twin):.0f}")
    add("AheadQuantumRight", counts[lead][0]), add("AheadClassicalRight", counts[lead][1])
    add("AheadTenDraws", f"{test['mean']:.0f}")
    add("AheadTopRight", counts[top][0]), add("AheadTwinRight", counts[top][1])
    add("AheadRuns", WORDS.get(methods[top]["training_runs"], methods[top]["training_runs"]))
    return out


def paper_numbers(found, scenes, euro):
    """The numbers that the text of the paper quotes: one value or one rounded range per finding."""
    out, span, mean = [], M.adv_span, M.adv_mean
    add = lambda name, value: out.append(macro(name, value))
    # --- unseen data ---------------------------------------------------------------------------------------------------
    eurosat = M.load("eo/eurosat.json")["methods"]
    test = lambda key: eurosat[key]["eurosat_test_accuracy"]
    berlin = lambda key: eurosat[key]["berlin"]["balanced_agreement"]
    add("EuroBackboneDrop", span([test(k) - berlin(k) for k in ("logistic", "tt_mlp", "transfer_control", "quantum_transfer")], "{:.0f}"))
    blocks = {name: M.load(f"hyperspectral/{name}.json")["methods"] for name in ("pavia_u", "indian_pines")}
    held = lambda name, key: blocks[name][key]["held_out"]["overall_accuracy"]["mean"]
    for name, prefix in (("pavia_u", "Pavia"), ("indian_pines", "Indian")):
        add(prefix + "HeldOutRange", span([held(name, key) for key in blocks[name]], "{:.0f}"))
    three = tables(found, "EuroSAT models tested on a Sentinel-2 scene from outside every training set", "Industrial, residential, or rest")[0]
    recalls = [number(row[three[0].index("Berlin, mean of the three")]) for row in three[1]]
    add("ThreeModels", len(recalls))
    add("ThreeBerlinRange", span(recalls, "{:.0f}"))
    # --- the same inputs -----------------------------------------------------------------------------------------------
    control = lambda name, key: blocks[name][key]["classical_control"]["held_out"]["overall_accuracy"]["mean"] if isinstance(
        blocks[name][key].get("classical_control"), dict) else number(cell(tables(found, "Hyperspectral scenes: testing on parts of the image never seen in training",
                                                                              "Pavia University" if name == "pavia_u" else "Indian Pines")[0],
                                                                       blocks[name][key]["label"], "Classical control, held-out"))
    add("KernelGapProduct", f"{max(abs(held(n, 'quantum_kernel_product') - held(n, 'svm_reduced')) for n in blocks):.1f}")
    add("ZZBehindRbf", span([held(n, "svm_reduced") - held(n, "quantum_kernel_zz") for n in blocks], "{:.0f}"))
    add("CircuitMinusMlp", span([held(n, "circuit_classifier") - held(n, "mlp_reduced") for n in blocks], "{:+.1f}"))
    add("QelmBehind", span([control(n, "quantum_extreme_learning") - held(n, "quantum_extreme_learning") for n in blocks], "{:.0f}"))
    add("AnnealMaxGap", f"{max(abs(held(n, key) - control(n, key)) for n in blocks for key in ('qubo_svm_ensemble', 'qboost')):.1f}")
    add("CnnEntangledBehind", f"{test('hybrid_cnn_product') - test('hybrid_cnn_entangled'):.0f}")
    add("CnnSpread", span([eurosat[k]["eurosat_test_accuracy_std"] for k in ("hybrid_cnn_entangled", "hybrid_cnn_product", "cnn_control")], "{:.0f}"))
    add("TransferGap", f"{test('transfer_control') - test('quantum_transfer'):.1f}")
    add("ReadoutGap", f"{eurosat['readout_circuit']['classical_control']['eurosat_test_accuracy'] - test('readout_circuit'):.1f}")
    add("QuanvolutionGap", f"{abs(test('quanvolution') - test('random_filter_control')):.1f}")
    full = tables(found, "Full-input quantum kernels and stricter spatial tuning", "Indian Pines: removing the eight-input bottleneck")[0]
    add("FullInputStandard", span([number(row[1]) for row in full[1]], "{:.1f}"))
    deep = tables(found, "General ML and QML follow-ups", "A deeper circuit, without a closed form")[0]
    blocks_column = deep[0][2]
    layers = [number(row[2]) for row in deep[1] if row[0].startswith("Projected kernel")]
    rbf = number(cell(deep, "RBF kernel on the same inputs (control)", blocks_column))
    add("ProjectedOneGap", f"{abs(layers[0] - rbf):.1f}")
    add("ProjectedDeepBelow", span([rbf - value for value in layers[1:]], "{:.1f}"))
    add("ProjectedShotsLoss", f"{layers[0] - number(cell(deep, 'Projected kernel, 1 layer (closed form)', 'The same with 10,000 shots')):.0f}")
    check = tables(found, "General ML and QML follow-ups", "What the projected kernel is at the chosen settings")[0]
    exact = [row for row in check[1] if row[0] == "Held-out blocks" and row[2] == "Without shot noise"]
    add("ProjectedRbfGap", f"{max(number(row[5]) for row in exact):.0f}")
    add("ProjectedSignal", span([number(row[7]) for row in exact], "{:.0f}"))
    standard = M.load("hyperspectral/indian_pines_standard.json")
    same = standard["same_eight_inputs"]
    add("SameEightLead", f"{same['Quantum kernel (ZZ)'] - max(value for key, value in same.items() if not key.startswith('Quantum')):.1f}")
    add("SameEightModels", {5: "five"}.get(len(same) - 1, len(same) - 1))
    # --- features against models -----------------------------------------------------------------------------------------
    features = {name: M.load(f"hyperspectral/{name}_features.json") for name in ("pavia_u", "indian_pines")}
    ladder = lambda name, protocol, key: features[name]["ladder"][protocol][key]["mean"]
    models = [key.split("/")[1] for key in features["pavia_u"]["ladder"]["random_10"] if key.startswith("morphology/")]
    add("FeatureGain", span([ladder(n, "random_10", f"morphology/{m}") - ladder(n, "random_10", f"spectra/{m}") for n in features for m in models], "{:.0f}"))
    spread = lambda n: max(ladder(n, "random_10", f"morphology/{m}") for m in models) - min(ladder(n, "random_10", f"morphology/{m}") for m in models)
    add("ModelSpread", span([spread(n) for n in features], "{:.0f}"))
    change = lambda name: ladder(name, "blocks", "morphology/svm") - ladder(name, "blocks", "spectra/svm")
    add("BlocksPaviaGain", f"{change('pavia_u'):.0f}")
    add("BlocksIndianLoss", f"{-change('indian_pines'):.0f}")
    result = lambda key: standard["results"][key]["overall_accuracy"]
    headline = lambda key: standard["headline"][key]["overall_accuracy"]
    add("StandardSvmGain", f"{headline('classical') - result('spectra/svm'):.0f}")
    add("StandardZZGain", f"{headline('quantum_kernel') - result('spectra/zz_pca'):.0f}")
    add("StandardZZBelowSvm", f"{result('spectra/svm') - result('spectra/zz_pca'):.0f}")
    add("StandardZZAlignedGap", f"{abs(result('spectra/zz_aligned') - result('spectra/svm')):.1f}")
    add("StandardTraining", f"{standard['protocol']['training_pixels']:,}")
    local = tables(found, "Indian Pines: small neighbourhoods with training-only selection")[0]
    add("LocalGain", f"{number(cell(local, 'blocks', 'Paired change (points)')):.0f}")
    # --- capacity, generalization, and the geometric difference -----------------------------------------------------------
    first = next(iter(scenes.values()))
    top = M.adv_sizes(first)[-1]
    lead = lambda data, key: float(M.adv_lead(data["quality_comparisons"][key], top).split(" ")[0])
    behind = [-lead(d, key) for d in scenes.values() for key in ("quantum_kernel_zz", "quantum_extreme_learning", "circuit_classifier")]
    add("EntangledBehind", span(behind, "{:.0f}"))
    add("AdvCorrRange", span([d["diagnostic_rank_correlation"]["normalized_effective_dimension"]["held_out"] for d in scenes.values()], "{:+.2f}"))
    fewer = [f["observed"]["status"] for d in scenes.values() for f in d["frontiers"]["gate"]].count("EMPIRICAL_QML_RESOURCE_SAVING")
    add("FrontierGateWord", fewer or "none")
    geometry = lambda data, key: [row for draw in data["geometry"][top] for row in draw if row["reference"] == "svm_reduced" and row["candidate"] == key]
    share = lambda data, key: mean([row["g_reference_vs_candidate"] / row["sqrt_rows"] for row in geometry(data, key)])
    add("GeoProduct", span([share(d, "quantum_kernel_product") for d in scenes.values()], "{:.2f}"))
    add("GeoZZ", span([share(d, "quantum_kernel_zz") for d in scenes.values()], "{:.1f}"))
    rows = [row for d in scenes.values() for row in geometry(d, "quantum_kernel_product")]
    add("GeoCases", len(rows))
    add("GeoComparable", sum(row["status"] == "CLASSICAL_GUARANTEED_COMPARABLE" for row in rows))
    add("GeoThreshold", f"{first['protocol']['declared']['g_threshold_share_of_sqrt_rows']:g}")
    add("GeoTrainingBound", f"{first['protocol']['declared']['max_training_error']:g}")
    kernels = ("svm_reduced", "quantum_kernel_product", "quantum_kernel_zz")
    bounds = [[M.adv_bound(d, key, top) for key in kernels] for d in scenes.values()]
    add("BoundSpread", f"{max(max(b) - min(b) for b in bounds):.2f}")
    add("DiagHyperPower", f"{mean([d['diagnostic_rank_correlation']['cumulative_power_top_10']['held_out'] for d in scenes.values()]):+.2f}")
    if euro:
        add("DiagEuroPower", f"{euro['diagnostic_rank_correlation']['cumulative_power_top_10']['test']:+.2f}")
    theory = M.load("hyperspectral/pavia_u_best.json")["theory"]
    for name, entry in (("Engineered", theory["engineered_labels"]["quantum"]), ("Real", theory["real_labels_same_600_pixels"])):
        add(name + "Quantum", f"{entry['quantum_kernel_accuracy']['mean']:.0f}")
        add(name + "Classical", f"{entry['classical_kernel_accuracy']['mean']:.0f}")
    spread = M.load("hyperspectral/pavia_u_experiments.json")["kernels"]["kernel_value_std"]
    values = spread["ZZ feature map, unscaled features"]
    add("ConcentrationFirst", f"{values[0]:.2f}")
    add("ConcentrationLast", f"{values[-1]:.4f}")
    add("ConcentrationQubits", f"{spread['qubits'][0]} to {spread['qubits'][-1]}")
    pixels = len(first["protocol"]["classes"]) * int(top)
    add("KernelPixels", pixels)
    add("KernelEntries", f"{pixels * (pixels - 1) // 2:,}")
    fisher = sorted({d["fisher"]["models"]["circuit_classifier"]["parameters"] for d in scenes.values()})
    add("FisherParameters", M.adv_join(str(p) for p in fisher))
    # --- weather and climate ------------------------------------------------------------------------------------------------
    climate = lambda part, index=0: tables(found, "Climate and weather", part)[index]
    hhl = climate("Quantum linear solver (HHL) on a boundary-value problem")
    add("HhlClock", " and ".join(row for row in next(line for line in hhl[1] if line[0].startswith("Clock qubits needed"))[1:]))
    carleman = climate("Carleman linearization of the Burgers equation")
    add("CarlemanR", M.adv_join(f"{float(f'{number(row[1]):.2g}'):g}" for row in carleman[1]))  # two significant digits, without an exponent
    reservoir = climate("Quantum reservoir forecasting of the Lorenz-63 system")
    time = lambda label: f"{number(next(row for row in reservoir[1] if row[0].startswith(label))[1]):.1f}"
    add("ReservoirQuantum", time("Quantum reservoir, exact"))
    add("ReservoirEsn", time("Echo state network"))
    add("ReservoirShots", time("Quantum reservoir, 10,000 shots"))
    quadratic = tables(found, "Further tests: ensembles, more kernel inputs, and learned dynamics", "Lorenz: a stronger classical dynamics control")[0]
    add("QuadraticHorizon", f"{number(next(row for row in quadratic[1] if row[0].startswith('Learned quadratic'))[1]):.1f}")
    assimilation = climate("Data assimilation (4D-Var) as a QUBO on Lorenz-96")
    add("DaLbfgs", cell(assimilation, "4D-Var, L-BFGS (classical)", "Analysis RMSE"))
    add("DaQubo", cell(assimilation, "4D-Var as a QUBO, signed encoding", "Analysis RMSE"))
    add("DaBits", cell(assimilation, "4D-Var as a QUBO, signed encoding", "Binary variables"))
    flow = climate("Tensor-train compression of a turbulent flow")
    last = flow[1][-1]
    add("TtBond", last[0])
    add("TtCompression", f"{number(last[1]):.1f}")
    add("TtError", f"{number(last[2]):.1f}")
    return out


# ----------------------------------------------------------------------------
# The paper: every model against its classical counterpart
# ----------------------------------------------------------------------------
def paired_verdict(mean, half):
    """Ahead or behind when the 95% interval of a paired difference excludes zero, level when it includes zero."""
    return "ahead" if mean - half > 0 else "behind" if mean + half < 0 else "level"


def counterpart_comparisons():
    """Each quantum, annealing, or tensor-network model of the study with ten training draws against the classical model it is paired with.

    The pairing is the study's own. The first comparator of a model is the classical model that differs from it in one
    thing: an RBF kernel on the same inputs for a quantum kernel, a network of equal size for a circuit, an exact solver
    for a QUBO. QBoost has its AdaBoost control saved beside it and not as a comparator, so its paired difference is
    computed here, with the t quantile that the package used for the other rows of the same file.
    """
    out = []

    def add(data, dataset, key, counterpart_key, counterpart, own, other, mean, half, quality):
        models, top = data["models"], M.adv_sizes(data)[-1]
        classical = {k: M.adv_mean(data["runs"][k][top][quality]) for k, m in models.items() if m["family"] == "classical"}
        best = max(classical, key=classical.get)
        out.append({"dataset": dataset, "key": key, "label": models[key]["label"], "family": models[key]["family"], "counterpart": counterpart,
                    "counterpart_key": counterpart_key, "own": own, "other": other, "mean": mean, "half": half, "verdict": paired_verdict(mean, half),
                    "best_classical": models[best]["label"], "best_classical_score": classical[best]})

    def from_entry(data, dataset, comparisons, quality):
        top = M.adv_sizes(data)[-1]
        quantile = None
        for key, entry in comparisons.items():
            row = next(r for r in next(iter(entry["per_model"].values())) if str(r["size"]) == top)
            if row["sample_sd"] > 0:
                quantile = row["ci95_half_width"] * row["count"] ** 0.5 / row["sample_sd"]
            if key == "qboost":  # compared below, with its own control
                continue
            other = entry["comparator_keys"][0]
            add(data, dataset, key, other, data["models"][other]["label"], row["reference_quality_mean"], row["comparator_quality_mean"],
                row["mean"], row["ci95_half_width"], quality)
        control = data.get("embedded_control_held_out", {}).get("qboost")
        if control and quantile and "qboost" in comparisons:
            own, other = data["runs"]["qboost"][top][quality], control[top]
            difference = [a - b for a, b in zip(own, other)]
            mean = M.adv_mean(difference)
            deviation = (sum((d - mean) ** 2 for d in difference) / (len(difference) - 1)) ** 0.5
            add(data, dataset, "qboost", "adaboost", "AdaBoost on the same weak classifiers", M.adv_mean(own), M.adv_mean(other), mean,
                quantile * deviation / len(difference) ** 0.5, quality)

    for name in M.ADVANTAGE_SCENES:
        data = M.load(f"hyperspectral/{name}_advantage.json")
        if data:
            from_entry(data, data["scene"], data["quality_comparisons"], "held_out")
    euro = M.load("eo/eurosat_advantage.json")
    if euro:
        for quality, dataset in (("test", "EuroSAT test split"), ("berlin_balanced", "Berlin scene")):
            from_entry(euro, dataset, euro["quality_comparisons"][quality], quality)
    return out


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
VOTING = "Edge-aware voting on every dataset"
BOOSTING = "Boosting: conventional algorithms, QBoost, and ensembles of small circuits"
ADAPTATION = "Adaptation and shot-aware follow-ups"
PHYSICS = "Physics-guided inputs: mixtures, and spectral shape apart from brightness"
SOFTER = "The constraints, isolated, and a softer use of the mixture"
BLOCKS = "Hyperspectral scenes: testing on parts of the image never seen in training"
EUROSAT = "EuroSAT models tested on a Sentinel-2 scene from outside every training set"
ADVANTAGE = "Capacity, generalization, and the case for a quantum advantage"


def claim(holds, sentence):
    """A sentence of the paper that is written by hand and rests on an order or a sign in the results: stop if it no longer holds."""
    if not holds:
        raise SystemExit(f"report/paper.tex says something that the results no longer show: {sentence}")


def paper_numbers_more(found, scenes, euro):
    """The numbers of the paper's opening and of the studies added to its results on 26 November."""
    out, span = [], M.adv_span
    add = lambda name, value: out.append(macro(name, value))
    word = lambda n: WORDS.get(n, n)
    # --- the opening: every model against its counterpart -------------------------------------------------------------
    pairs = counterpart_comparisons()
    count = lambda chosen, verdict: sum(c["verdict"] == verdict for c in chosen)
    of = lambda key: [c for c in pairs if c["key"] == key]
    for prefix, chosen in (("Score", pairs), ("ScoreGate", [c for c in pairs if c["family"] == "gate"]),
                           ("ScoreAnneal", [c for c in pairs if c["family"] == "annealing"])):
        add(prefix + "Comparisons", len(chosen))
        add(prefix + "Level", count(chosen, "level"))
        add(prefix + "Behind", count(chosen, "behind"))
        add(prefix + "Ahead", count(chosen, "ahead") or "none")
    product, zz = of("quantum_kernel_product"), of("quantum_kernel_zz")
    claim(all(c["verdict"] == "level" for c in product), "the quantum kernel without entanglement is level with the RBF kernel on every dataset")
    claim(all(c["verdict"] == "behind" for c in zz), "the entangling kernel is behind the RBF kernel on every dataset")
    add("KernelWithin", f"{max(abs(c['mean']) for c in product):.1f}")
    add("KernelDatasets", word(len(product)))
    add("ZZBehindRange", span([-c["mean"] for c in zz]))
    cells = every = 0
    for data in list(scenes.values()) + ([euro] if euro else []):
        for comparisons in ([data["quality_comparisons"]] if "scene" in data else list(data["quality_comparisons"].values())):
            counts, _ = M.adv_tally({"all": {"comparisons": comparisons, "models": data["models"]}}, list(comparisons))
            cells, every = cells + sum(counts.values()), every + counts["ahead"]
    claim(every == 0, "no model is ahead of all its classical comparators at any training size")
    add("ScoreCells", cells)
    ahead = [c for c in pairs if c["verdict"] == "ahead"]
    claim(all(c["best_classical_score"] > c["own"] for c in ahead), "where a model is ahead of its counterpart, another classical model is ahead of it")
    # --- quantum models at the top of a comparison ----------------------------------------------------------------------
    pavia = tables(found, BLOCKS, "Pavia University")[0]
    held, quantum, rbf = "Held-out blocks", "Quantum kernel SVM, no entanglement", "SVM (RBF), 8 PCA features"
    column = pavia[0].index(held)
    claim(all(number(row[column]) <= number(cell(pavia, quantum, held)) for row in pavia[1]),
          "the quantum kernel without entanglement is the most accurate model on the held-out blocks of Pavia University")
    add("TopPaviaQuantum", f"{number(cell(pavia, quantum, held)):.1f}")
    add("TopPaviaClassical", f"{number(cell(pavia, rbf, held)):.1f}")
    eo = tables(found, EUROSAT)[0]
    full = next(row for row in eo[1] if row[0].startswith("Quantum kernel, product state, all"))
    test, berlin = eo[0].index("EuroSAT test accuracy"), eo[0].index("Berlin, mean over land-cover groups")
    control = full[eo[0].index("Classical control: EuroSAT / Berlin")].split(" / ")
    claim(all(number(row[test]) <= number(full[test]) for row in eo[1]), "the quantum kernel on all backbone features has the highest accuracy on the EuroSAT test split")
    claim(abs(number(full[test]) - number(control[0])) < 0.05 and abs(number(full[berlin]) - number(control[1])) < 0.05,
          "the quantum kernel on all backbone features and the RBF kernel on the same inputs score the same")
    claim(all(number(row[berlin]) <= number(full[berlin]) for row in eo[1]), "no model agrees more with the reference on the Berlin scene")
    add("TopEuroTest", f"{number(full[test]):.1f}")
    add("TopEuroBerlin", f"{number(full[berlin]):.0f}")
    three = tables(found, EUROSAT, "Industrial, residential, or rest")[0]
    mean_three = "Berlin, mean of the three"
    hybrid, layer = "CNN with a 4-qubit layer, no entanglement", "CNN with a classical 4-unit layer"
    claim(all(number(row[three[0].index(mean_three)]) <= number(cell(three, hybrid, mean_three)) for row in three[1]),
          "the CNN with a four-qubit layer without entanglement has the highest mean recall on the Berlin scene")
    others = [number(row[three[0].index(mean_three)]) for row in three[1] if row[0] not in (hybrid, layer)]
    claim(max(others) < number(cell(three, layer, mean_three)), "the same CNN with a classical layer has the second highest mean recall on the Berlin scene")
    add("TopThreeQuantum", f"{number(cell(three, hybrid, mean_three)):.1f}")
    add("TopThreeClassical", f"{number(cell(three, layer, mean_three)):.1f}")
    wide = tables(found, "Full-input quantum kernels and stricter spatial tuning", "Indian Pines: removing the eight-input bottleneck")[0]
    standard = M.load("hyperspectral/indian_pines_standard.json")
    published = standard["published"]["SpectralFormer, 7 x 7 patches"]
    add("AboveSpectralFormer", f"{number(cell(wide, 'Exact product-state kernel', 'Standard sets OA (%)')) - published:.0f}")
    capacity = tables(found, ADVANTAGE, "Hyperspectral scenes, held-out blocks", "Capacity")[0]
    share = lambda model: [number(v) for v in next(row for row in capacity[1] if row[0] == model)[3:]]
    add("CapacityRatio", span([a / b for a, b in zip(share("Quantum kernel SVM, ZZ feature map"), share(rbf))], "{:.0f}"))
    # --- what helps on unseen ground: the vote among neighbouring pixels ---------------------------------------------------
    vote = tables(found, VOTING)[0]
    blocks = [row for row in vote[1] if row[1].startswith("Held-out blocks") and "saved maps" not in row[1]]
    claim(all(number(row[5]) > 0 for row in blocks), "the vote raises the SVM on every partition into held-out blocks")
    add("VoteBlocksGain", span([number(row[5]) for row in blocks], "{:.0f}"))
    add("VotePartitions", word(len(blocks)))
    models = tables(found, VOTING, "Every hyperspectral model, with the setting chosen for the SVM")[0]
    add("VoteModelsGain", span([number(row[5]) for row in models[1] if "held-out" in row[0]], "{:.0f}"))
    berlin_vote = tables(found, VOTING, "The Berlin scene: every EuroSAT model, before and after")[0]
    tree = number(cell(berlin_vote, "Tree cover", "Mean gain (points)"))
    claim(tree < 0, "the vote lowers the agreement on tree cover")
    add("VoteTreeLoss", f"{-tree:.0f}")
    changes = [abs(number(row[-1])) for name in ("Indian Pines: confidence-controlled self-training", "Pavia: conservative class-shift correction")
               for row in tables(found, ADAPTATION, name)[0][1] if row[0] == "blocks"]
    add("AdaptChange", f"{max(changes):.1f}")
    # --- ensembles of small circuits -------------------------------------------------------------------------------------
    bag_over, below_svm, over_mlp = [], [], []
    for scene in ("Pavia University", "Indian Pines"):
        boost = tables(found, BOOSTING, scene)[0]
        value = lambda name: number(cell(boost, name, held))
        bag, ada = value("Bagging, 4-qubit circuits, 8 PCA features"), value("AdaBoost, 4-qubit circuits, 8 PCA features")
        mlp = max(value("Bagging, MLPs of equal parameter count, 8 PCA features"), value("Bagging, MLPs of equal read-out width, 8 PCA features"))
        bag_over.append(bag - ada)
        below_svm.append(value("Reference: SVM (RBF), 8 PCA features") - max(bag, ada))
        over_mlp.append(bag - mlp)
    claim(min(bag_over) > 0 and min(below_svm) > 0, "bagging the circuits is ahead of boosting them, and an SVM on the same inputs is ahead of both")
    add("BagOverBoost", span(bag_over, "{:.0f}"))
    add("EnsembleBelowSvm", span(below_svm, "{:.0f}"))
    add("BagCircuitOverMlp", span(over_mlp))
    # --- few labels, and the number of qubits -------------------------------------------------------------------------------
    fewest = []
    for scene in ("Pavia University", "Indian Pines"):
        curve = tables(found, "Pushing for the best result", scene)[3]
        first = {row[0]: number(row[1]) for row in curve[1]}
        claim(min(first, key=first.get) == "Circuit classifier", "with the fewest labels the circuit classifier is the least accurate model")
        fewest.append(first["Circuit classifier"])
    add("FewLabels", word(int(number(curve[0][1]))))
    add("FewCircuit", span(fewest, "{:.0f}"))
    qubits = tables(found, "Focused experiments", "Pavia University")[2]
    by_qubits = {row[0]: [number(v) for v in row[1:]] for row in qubits[1]}
    counts_ = [int(number(v)) for v in qubits[0][1:]]
    entangling = by_qubits["ZZ feature map (entangling)"]
    peak = counts_[entangling.index(max(entangling))]
    claim(peak < counts_[-1] and entangling[-1] < max(entangling), "the entangling kernel loses accuracy as qubits are added beyond its best number")
    apart = [abs(a - b) for n, a, b in zip(counts_, by_qubits["Product feature map"], by_qubits["Classical RBF kernel"]) if n >= 6]
    claim(max(apart) < 1.0, "from six qubits on, the kernel without entanglement and the RBF kernel differ by less than one point")
    add("ZZPeakQubits", word(peak))
    add("ZZPeakLoss", f"{max(entangling) - entangling[-1]:.0f}")
    add("QubitsMost", counts_[-1])
    # --- annealing formulations and tensor networks, in detail ------------------------------------------------------------
    bands = tables(found, "Focused experiments", "Pavia University")[0]
    twelve = bands[0].index("12")
    kept = {row[0]: number(row[twelve]) for row in bands[1]}
    claim(min(kept["QUBO (simulated annealing)"], kept["Greedy mRMR"]) > kept["Top-k relevance"] and kept["Random bands"] >= kept["QUBO (simulated annealing)"],
          "the QUBO and the greedy selection are above the most relevant bands, and random bands are as accurate")
    add("BandGap", f"{abs(kept['QUBO (simulated annealing)'] - kept['Greedy mRMR']):.1f}")
    add("BandRelevantBelow", f"{kept['QUBO (simulated annealing)'] - kept['Top-k relevance']:.0f}")
    unmix = tables(found, "Focused experiments", "Spectral unmixing as a QUBO")[0]
    add("UnmixQubo", cell(unmix, "QUBO, simulated annealing", "Abundance RMSE"))
    claim(cell(unmix, "QUBO, simulated annealing", "Abundance RMSE") == cell(unmix, "QUBO, exact optimum (exhaustive search)", "Abundance RMSE"),
          "simulated annealing and exhaustive search give the same abundance error")
    add("UnmixClassical", cell(unmix, "Fully constrained least squares (classical)", "Abundance RMSE"))
    layer_table = tables(found, "Focused experiments", "Pavia University")[4]
    size = lambda row: number(row[1])
    smallest = lambda start: min((row for row in layer_table[1] if row[0].startswith(start)), key=size)
    largest = max((row for row in layer_table[1] if row[0].startswith("Dense")), key=size)
    claim(number(smallest("Tensor train")[2]) >= number(largest[2]), "the smallest tensor-train layer is as accurate as the largest dense layer")
    add("TtLayerParameters", smallest("Tensor train")[1])
    add("TtLayerAccuracy", smallest("Tensor train")[2])
    add("DenseSmallParameters", smallest("Dense")[1])
    add("DenseSmallAccuracy", smallest("Dense")[2])
    add("DenseFullParameters", largest[1])
    add("DenseFullAccuracy", largest[2])
    # --- features on unseen ground, and inputs that follow how a spectrum is formed -----------------------------------------
    nested = tables(found, "Full-input quantum kernels and stricter spatial tuning", "Pavia: fully nested spatial tuning did not beat the earlier best")[0]
    best = number(cell(nested, "blocks", "Nested selection OA (%)"))
    add("NestedPavia", f"{best:.1f}")
    add("NestedGain", f"{best - number(cell(pavia, 'SVM (RBF), all bands', held)):.0f}")
    physics = [tables(found, ADAPTATION, PHYSICS)[k] for k in range(3)]
    mixture = [number(cell(t, "Mixture coefficients on extreme pixels", "SVM: gain over spectra")) for t in physics]
    claim(max(mixture) < 0, "mixture coefficients in place of the spectra lower the SVM on every scene")
    add("MixtureLoss", span([-v for v in mixture], "{:.0f}"))
    against = [number(row[t[0].index("Quantum kernel minus SVM, same inputs")]) for t in physics for row in t[1] if not row[0].startswith("Chosen")]
    add("PhysicsQuantumRange", span(against, "{:+.1f}"))
    add("PhysicsQuantumMean", f"{abs(M.adv_mean(against)):.1f}")
    softer = [tables(found, ADAPTATION, PHYSICS, SOFTER)[k] for k in (3, 4, 5)]  # Indian Pines, Pavia University, Salinas
    gain = lambda t: [float(re.search(r"\(([-+][\d.]+)", row[3]).group(1)) for row in t[1]]
    claim(min(gain(softer[0])) > 0 and max(gain(softer[1])) < 0, "coefficients with their residual help on Indian Pines and harm on Pavia University")
    add("ResidualIndian", span(gain(softer[0]), "{:.0f}"))
    add("ResidualPavia", span([-v for v in gain(softer[1])], "{:.0f}"))
    return out


# ----------------------------------------------------------------------------
# The paper: an appendix with every table of results
# ----------------------------------------------------------------------------
RENAMED = (("SVM (RBF)", "RBF kernel SVM"), ("8 PCA features", "8 principal components"), ("8 inputs by PCA", "8 principal components"),
           (" (QNN)", ""), ("Reference: ", ""), ("Original ", ""), ("Reproduced logistic baseline", "Logistic regression"), ("Greedy mRMR", "Greedy selection, same criterion"), ("Top-k relevance", "Most relevant bands"),
           ("32 PCA inputs", "32 principal components"), ("PCA inputs", "principal components"),
           # the closures and the encodings of the fifth question, and the studies of the vote on probabilities
           (" (the benchmark's)", ""), ("squashed inputs", "bounded inputs"), ("Squashed minus", "Bounded minus"), ("bounded angles", "bounded encoding"),
           ("Bounded angles", "Bounded encoding"), ("clipped angles", "clipped encoding"), ("linear angles", "linear encoding"),
           ("Linear angles", "Linear encoding"), ("MLP of the circuit's size", "MLP with the parameter count of the circuit"),
           ("the MLP of its size", "the MLP with its parameter count"), ("MLP of equal size", "MLP with the parameter count of the circuit"),
           ("(the circuit's parameter count)", "(the parameter count of the circuit)"), ("Bounded circuit", "Circuit with the bounded encoding"),
           ("the wide MLP", "the MLP with two hidden layers"), ("partition 101", "second partition"), ("partition 102", "third partition"),
           ("partition 103", "fourth partition"), ("Calibrated soft vote", "Vote on calibrated probabilities"), ("Hard vote", "Vote on classes"),
           ("Calibrated, no vote", "Calibrated, without a vote"), ("ResNet18 + logistic regression", "Logistic regression on the backbone features"),
           ("ResNet18 + AdaBoost decision stumps", "AdaBoost with decision stumps on the backbone features"))
PROTOCOLS = {"blocks": "Held-out blocks", "random_10": "Random split, 10%", "standard": "Standard sets"}
CLIMATE = "Climate and weather"
CLOSURE = "A learned parameterization inside a running model: the two-scale Lorenz-96 system"
ENCODING = "An encoding that cannot turn back: from Earth observation to climate"
ENC_CLIMATE = "In a climate model: the parameterization of the two-scale Lorenz-96 system"
ENC_PIXELS = "On unseen ground: the circuit classifier on held-out blocks"
CONTEXT = "Hyperspectral context, spectral mixtures, and probability voting"
CLOSURE_COLUMNS = {"Training rows: variance of U explained (%)": "Variance explained, training samples (%)",
                   "Test trajectories: variance of U explained (%)": "Variance explained, test trajectories (%)",
                   "Valid time of a forecast (time units)": "Valid time", "Hellinger distance of the climate": "Hellinger distance"}
# A table of paired differences has a column per score and forcing, F = 20 before F = 28. The paper shows the two forcings as two tables:
# the columns of each, by position in a table whose first column holds the names, with their headings.
HERE = {1: "Variance explained (points)", 3: "Valid time", 5: "Hellinger distance"}
AWAY = {2: "Variance explained (points)", 4: "Valid time", 6: "Hellinger distance"}
ENC_PIXEL_COLUMNS = {"Unseen pixels of the training blocks": "Training blocks, unseen pixels", "Held-out blocks, mean of the class accuracies": "Held-out blocks, mean class accuracy"}
# (caption, section, part, fourth-level part, index, columns kept (None: all), {column: its heading in the paper})
APPENDIX = (
    ("EuroSAT and the Berlin scene", (
        ("the accuracy on the EuroSAT test split and the agreement with the WorldCover reference on the Berlin scene for the ten land-cover classes, "
         "in percent. The last column gives the classical counterpart of a model on the test split and on the Berlin scene",
         EUROSAT, None, None, 0, None, {"Method": "Model", "Classical control: EuroSAT / Berlin": "Counterpart: EuroSAT / Berlin"}),
        ("the recall of the three classes on the Berlin scene and the mean recall on the EuroSAT test split for the task with the classes "
         "industrial, residential, and rest, in percent",
         EUROSAT, "Industrial, residential, or rest", None, 0,
         ("Method", "Family", "EuroSAT balanced accuracy", "Berlin recall, Industrial", "Berlin recall, Residential", "Berlin recall, Rest", "Berlin, mean of the three"),
         {"Method": "Model", "EuroSAT balanced accuracy": "EuroSAT, mean recall", "Berlin recall, Industrial": "Berlin: industrial",
          "Berlin recall, Residential": "Berlin: residential", "Berlin recall, Rest": "Berlin: rest", "Berlin, mean of the three": "Berlin: mean"}),
        ("the accuracy for tree cover against any other class on the EuroSAT test split and the agreement with the reference on the Berlin scene, "
         "in percent, for ensembles trained on the same 1,000 patches", EUROSAT, None, None, 1, None, {}),
    )),
    ("Hyperspectral scenes: ensembles, few labels, and focused experiments", (
        ("the overall accuracy (\\%) of boosted and bagged ensembles on Pavia University", BOOSTING, "Pavia University", None, 0, None, {}),
        ("the overall accuracy (\\%) of boosted and bagged ensembles on Indian Pines", BOOSTING, "Indian Pines", None, 0, None, {}),
        ("the overall accuracy (\\%) on the held-out blocks of Pavia University against the number of training pixels per class",
         "Pushing for the best result", "Pavia University", None, 3, None, {"Training pixels per class": "Model"}),
        ("the overall accuracy (\\%) on the held-out blocks of Indian Pines against the number of training pixels per class",
         "Pushing for the best result", "Indian Pines", None, 3, None, {"Training pixels per class": "Model"}),
        ("the kernel-target alignment and the geometric difference from the RBF kernel for kernels on eight inputs of Pavia University, with their accuracy (\\%)",
         "Pushing for the best result", "Pavia University", None, 2, None, {"Features": "Inputs"}),
        ("the same quantities for Indian Pines", "Pushing for the best result", "Indian Pines", None, 2, None, {"Features": "Inputs"}),
        ("the overall accuracy (\\%) on the held-out blocks of Pavia University of an SVM on selected bands, against the number of bands kept",
         "Focused experiments", "Pavia University", None, 0, None, {"Bands kept": "Selection"}),
        ("the same for Indian Pines", "Focused experiments", "Indian Pines", None, 0, None, {"Bands kept": "Selection"}),
        ("the overall accuracy (\\%) on the held-out blocks of Pavia University of the QUBO SVM on a coreset and on a uniform subset, against the pixels kept per class",
         "Focused experiments", "Pavia University", None, 1, None, {"Pixels kept per class": "Training set"}),
        ("the same for Indian Pines", "Focused experiments", "Indian Pines", None, 1, None, {"Pixels kept per class": "Training set"}),
        ("the overall accuracy (\\%) on the held-out blocks of Pavia University of kernel SVMs against the number of qubits, i.e., of principal components",
         "Focused experiments", "Pavia University", None, 2, None, {"Qubits": "Kernel"}),
        ("the same for Indian Pines", "Focused experiments", "Indian Pines", None, 2, None, {"Qubits": "Kernel"}),
        ("the standard deviation of the kernel values between pixels of Pavia University against the number of qubits",
         "Focused experiments", "Pavia University", None, 3, None, {"Qubits": "Feature map"}),
        ("the overall accuracy (\\%) on the held-out blocks of Pavia University of an MLP whose first layer is a tensor train or a dense layer",
         "Focused experiments", "Pavia University", None, 4, None, {}),
        ("the same for Indian Pines", "Focused experiments", "Indian Pines", None, 4, None, {}),
        ("the error of the abundances in spectral unmixing", "Focused experiments", "Spectral unmixing as a QUBO", None, 0, None, {}),
    )),
    ("Hyperspectral scenes: input features", (
        ("the overall accuracy (\\%) on Pavia University under the random split with 10\\% training pixels, as spatial features are added to the spectra",
         "Feature engineering", "Pavia University", None, 0, None, {}),
        ("the same on the held-out blocks of Pavia University", "Feature engineering", "Pavia University", None, 2, None, {}),
        ("the overall accuracy (\\%) on the held-out blocks of Pavia University with all features, with the class scores smoothed, and with the feature "
         "statistics of the held-out region aligned to those of the training region", "Feature engineering", "Pavia University", None, 3, None, {}),
        ("the overall accuracy (\\%) on Indian Pines under the random split with 10\\% training pixels, as spatial features are added to the spectra",
         "Feature engineering", "Indian Pines", None, 0, None, {}),
        ("the same on the held-out blocks of Indian Pines", "Feature engineering", "Indian Pines", None, 2, None, {}),
        ("the overall accuracy (\\%) on the held-out blocks of Indian Pines with all features, with the class scores smoothed, and with the feature "
         "statistics of the held-out region aligned to those of the training region", "Feature engineering", "Indian Pines", None, 3, None, {}),
        ("the overall accuracy (\\%) on the standard test set of Indian Pines, as spatial features are added to the spectra; in brackets, with the class "
         "scores smoothed over $7\\times7$ pixels", "Feature engineering", "Indian Pines on the standard training and test sets, against a published transformer", None, 0, None, {}),
        ("the overall accuracy on the standard test set of Indian Pines of models on the same eight principal components of all features",
         "Feature engineering", "Indian Pines on the standard training and test sets, against a published transformer", None, 1, None, {}),
        ("the overall accuracy (\\%) on Indian Pines of fidelity kernels with one qubit per input and of the RBF kernel on the same inputs",
         "Full-input quantum kernels and stricter spatial tuning", "Indian Pines: removing the eight-input bottleneck", None, 0, None,
         {"Standard sets OA (%)": "Standard sets", "Held-out blocks OA (%)": "Held-out blocks", "Random 10% OA (%)": "Random split, 10%"}),
        ("the overall accuracy (\\%) on Indian Pines of the projected quantum kernel with one to four layers, with exact expectation values and with 10,000 shots",
         "General ML and QML follow-ups", "A deeper circuit, without a closed form", None, 0,
         (0, 2, 3, 5),  # by position: the table has two columns with the same heading
         {"Held-out blocks, overall accuracy (%), 3 draws": "Held-out blocks", "The same with 10,000 shots": "Held-out blocks, 10,000 shots",
          "Standard sets, overall accuracy (%)": "Standard sets"}),
        ("the overall accuracy (\\%) of an SVM, of the same SVM with a vote among neighbouring pixels, and of the projected quantum kernel on input "
         "representations of Indian Pines that follow how a spectrum is formed", ADAPTATION, PHYSICS, None, 0,
         ("Input representation", "SVM", "SVM + voting", "Projected quantum kernel"), {"SVM + voting": "SVM with the vote"}),
        ("the same for Pavia University", ADAPTATION, PHYSICS, None, 1, ("Input representation", "SVM", "SVM + voting", "Projected quantum kernel"),
         {"SVM + voting": "SVM with the vote"}),
        ("the same for Salinas", ADAPTATION, PHYSICS, None, 2, ("Input representation", "SVM", "SVM + voting", "Projected quantum kernel"),
         {"SVM + voting": "SVM with the vote"}),
    )),
    ("A vote among neighbouring pixels", (
        ("the accuracy or agreement (\\%) without and with the vote on every dataset and protocol. The last six rows give the mean over the predicted maps of several models",
         VOTING, None, None, 0, None, {"Without voting (%)": "Without the vote", "With voting (%)": "With the vote", "Paired gain (points)": "Gain (points)"}),
        ("the overall accuracy (\\%) on the held-out blocks of every model before and after the vote, for one training draw",
         VOTING, "Every hyperspectral model, with the setting chosen for the SVM", None, 2, None, {}),
    )),
    ("Capacity, generalization, and the comparisons", (
        ("the mean of the class accuracies (\\%) on the training pixels, on the unseen pixels of the training blocks, and on the held-out blocks, at 100 "
         "training pixels per class", ADVANTAGE, "Hyperspectral scenes, held-out blocks", "Generalization, measured", 0, None,
         {"Indian Pines: training pixels / unseen pixels in the training blocks / held-out blocks": "Indian Pines",
          "Pavia University: training pixels / unseen pixels in the training blocks / held-out blocks": "Pavia University",
          "Salinas: training pixels / unseen pixels in the training blocks / held-out blocks": "Salinas"}),
        ("the accuracy (\\%) on the training images and on the EuroSAT test split, and the agreement (\\%) on the Berlin scene, at 200 training images per "
         "class; the last column gives the test accuracy at 20 images per class", ADVANTAGE, "EuroSAT and the Berlin scene", "Generalization, measured", 0, None, {}),
        ("the smallest number of training pixels with which the best classical model, the best gate-based model, and the best annealing formulation reach "
         "an accuracy on the held-out blocks in at least 75\\% of the training draws; a dash means that no training size reached it",
         ADVANTAGE, "Hyperspectral scenes, held-out blocks", "The case for a quantum advantage", 2, None,
         {"Indian Pines: classical / gate / annealing": "Indian Pines", "Pavia University: classical / gate / annealing": "Pavia University",
          "Salinas: classical / gate / annealing": "Salinas"}),
    )),
    ("A circuit as a component of a climate model", (
        ("the closures of the two-scale Lorenz-96 system on five inputs in the training climate: the share of the variance of the subgrid term that a "
         "closure explains on its training samples and on the test trajectories, the valid time of a forecast in model time units, and the Hellinger "
         "distance of the climate from that of the full system", CLIMATE, CLOSURE, "In the training climate (F = 20)", 1, None, CLOSURE_COLUMNS),
        ("the same for closures that read $X_k$ alone", CLIMATE, CLOSURE, "In the training climate (F = 20)", 0, None, CLOSURE_COLUMNS),
        ("the change of each score in the training climate when a closure reads the two neighbours of $X_k$ on each side in addition to $X_k$, paired "
         "over the training draws, with the half-width of the 95\\% interval; bold marks an interval that excludes zero", CLIMATE, CLOSURE,
         "In the training climate (F = 20)", 2, (0, 1, 3, 5), HERE),
        ("the same at the strongest forcing", CLIMATE, CLOSURE, "In the training climate (F = 20)", 2, (0, 2, 4, 6), AWAY),
        ("the share of the variance of the subgrid term that each closure explains on the test trajectories (\\%), by the forcing of the test climate; "
         "every closure is trained at $F=20$, except the reference of the last row", CLIMATE, CLOSURE, "Outside the training climate", 0, None, {}),
        ("the valid time of a forecast in model time units, by the forcing of the test climate; a note in brackets gives the share of the trajectories "
         "that blow up", CLIMATE, CLOSURE, "Outside the training climate", 1, None, {}),
        ("the Hellinger distance of the climate of the reduced model from that of the full system, by the forcing of the test climate", CLIMATE, CLOSURE,
         "Outside the training climate", 2, None, {}),
        ("the circuit minus each other closure on the same inputs in the training climate, paired over the training draws, with the half-width of "
         "the 95\\% interval; bold marks an interval that excludes zero", CLIMATE, CLOSURE, "The circuit against the classical closures on the same inputs", 0,
         (0, 1, 2, 4, 6), {1: "The circuit minus", **{j + 1: name for j, name in HERE.items()}}),
        ("the same at the strongest forcing", CLIMATE, CLOSURE, "The circuit against the classical closures on the same inputs", 0, (0, 1, 3, 5, 7),
         {1: "The circuit minus", **{j + 1: name for j, name in AWAY.items()}}),
        ("the reduced model with the circuit on five inputs called with a finite number of shots per time step, with Gaussian noise of the same "
         "variance, and with noise fitted to what a closure leaves unexplained, in the training climate", CLIMATE, CLOSURE,
         "Shots: the circuit called with a finite number of measurements per time step (F = 20)", 1, None,
         {"Noise per call (std, units of U)": "Noise per call (standard deviation)", "Error of the ensemble mean at lead 1 (std of X)": "Error of the ensemble mean at lead time 1"}),
        ("the capacity of each closure and the quantities computed from its training samples: the effective dimension of the read-out as a share of "
         "its features, the kernel-target alignment, the model complexity with its training-error term, and the geometric difference", CLIMATE, CLOSURE,
         "Capacity, and the checker's diagnostics on training rows", 0, None,
         {"Model complexity s_K / rows": "Model complexity $s_K/N$", "Its training-error term / rows": "Its training-error term",
          "Geometric difference from an RBF kernel on the inputs to the closure, g / sqrt(rows)":
              "Geometric difference from the RBF kernel on the inputs, as a share of the square root of the sample count"}),
        ("the coefficients of the cubic closure $U=b_0+b_1X+b_2X^2+b_3X^3$ as published and as fitted to our system, with the standard deviation and the "
         "autocorrelation after one forecast step of what the cubic leaves unexplained", CLIMATE, CLOSURE, "The model against the published closure", 0, None,
         {0: "Ratio $c$", 6: "Standard deviation of the residual", 7: "Autocorrelation of the residual"}),
        ("the valid time of a forecast and the Hellinger distance of the climate of the reduced model with each of these cubic closures, by the forcing "
         "of the test climate", CLIMATE, CLOSURE, "The model against the published closure", 1, None, {}),
        ("the valid time of a forecast in model time units of a small MLP on the present state, the change when the MLP also reads four earlier states, "
         "and the change when it is trained on short forecasts of the reduced model, for two ratios $c$ of the time scales and two forcings; three "
         "training draws, with the half-width of the 95\\% interval", CLIMATE, "Closures with memory, and training through the model", None, 0, None, {}),
    )),
    ("The encoding of the inputs of a circuit", (
        ("the share of the variance of the subgrid term (\\%) that the closures of the encoding comparison explain, by the forcing of the test "
         "climate; closures on five inputs, fitted to the subgrid term at one instant", ENCODING, ENC_CLIMATE,
         "Closures fitted to the subgrid term at one instant", 0, None, {}),
        ("the valid time of a forecast in model time units for the same closures", ENCODING, ENC_CLIMATE, "Closures fitted to the subgrid term at one instant", 1, None, {}),
        ("the Hellinger distance of the climate for the same closures", ENCODING, ENC_CLIMATE, "Closures fitted to the subgrid term at one instant", 2, None, {}),
        ("the share of the variance of the subgrid term at one instant (\\%) that the closures explain when they are fitted to the tendency over one "
         "forecast step", ENCODING, ENC_CLIMATE, "Closures fitted to the tendency over one forecast step", 0, None, {}),
        ("the valid time of a forecast in model time units for the same closures, with the Runge-Kutta time step", ENCODING, ENC_CLIMATE,
         "Closures fitted to the tendency over one forecast step", 1, None, {}),
        ("the Hellinger distance of the climate for the same closures, with the Runge-Kutta time step", ENCODING, ENC_CLIMATE,
         "Closures fitted to the tendency over one forecast step", 2, None, {}),
        ("the paired differences between the closures in the training climate, with the half-width of the 95\\% interval over ten training draws; "
         "bold marks an interval that excludes zero", ENCODING, ENC_CLIMATE, "Paired comparisons", 0, (0, 1, 2, 4, 6),
         {1: "Fitted to", **{j + 1: name for j, name in HERE.items()}}),
        ("the same at the strongest forcing", ENCODING, ENC_CLIMATE, "Paired comparisons", 0, (0, 1, 3, 5, 7),
         {1: "Fitted to", **{j + 1: name for j, name in AWAY.items()}}),
        ("the valid time of a forecast and the Hellinger distance of the climate for closures fitted to the tendency over one forecast step, with "
         "Euler time steps and with Runge-Kutta time steps of the reduced model", ENCODING, ENC_CLIMATE,
         "The article's target with the time step it is exact for", 0, None, {0: "Closure"}),
        ("the paired differences in the valid time of a forecast between these closures with Euler time steps, by forcing, with the half-width of "
         "the 95\\% interval; bold marks an interval that excludes zero", ENCODING, ENC_CLIMATE, "The article's target with the time step it is exact for", 1,
         (0, 1, 2, 3), {0: "Comparison", 1: "F = 20", 2: "F = 24", 3: "F = 28"}),
        ("the same for the Hellinger distance of the climate", ENCODING, ENC_CLIMATE, "The article's target with the time step it is exact for", 1,
         (0, 4, 5, 6), {0: "Comparison", 4: "F = 20", 5: "F = 24", 6: "F = 28"}),
        ("the overall accuracy (\\%) of the circuit classifier and of the MLP with its parameter count with three encodings of the eight inputs, on "
         "Indian Pines: mean and standard deviation over ten training draws", ENCODING, ENC_PIXELS, None, 0, None, ENC_PIXEL_COLUMNS),
        ("the same for Pavia University", ENCODING, ENC_PIXELS, None, 1, None, ENC_PIXEL_COLUMNS),
        ("the same for Salinas", ENCODING, ENC_PIXELS, None, 2, None, ENC_PIXEL_COLUMNS),
        ("the paired differences in the overall accuracy on the held-out blocks, in points, with the half-width of the 95\\% interval over ten training "
         "draws; bold marks an interval that excludes zero", ENCODING, ENC_PIXELS, None, 3, None, {}),
    )),
    ("Weather and climate", (
        ("the quantum linear solver on the one-dimensional Poisson problem", "Climate and weather", "Quantum linear solver (HHL) on a boundary-value problem", None, 0, None,
         {"": "Quantity"}),
        ("the largest relative error of the Carleman linearization of the Burgers equation, by truncation order", "Climate and weather",
         "Carleman linearization of the Burgers equation", None, 0, None, {}),
        ("the forecasts of the Lorenz-63 system", "Climate and weather", "Quantum reservoir forecasting of the Lorenz-63 system", None, 0, None,
         {"Valid prediction time, Lyapunov times: median (range) over 5 seeds": "Valid time (Lyapunov times): median and range"}),
        ("the data assimilation on the Lorenz-96 system", "Climate and weather", "Data assimilation (4D-Var) as a QUBO on Lorenz-96", None, 0, None, {}),
        ("the relative error of the tensor-train reconstruction of a turbulent field and of three reference fields", "Climate and weather",
         "Tensor-train compression of a turbulent flow", None, 0, None, {}),
    )),
)


FULL = "Full-input quantum kernels and stricter spatial tuning"
FURTHER = "Further tests: ensembles, more kernel inputs, and learned dynamics"
GENERAL = "General ML and QML follow-ups"
BEST = "Pushing for the best result"
LOCAL = "Indian Pines: small neighbourhoods with training-only selection"
HYPER, EURO = "Hyperspectral scenes, held-out blocks", "EuroSAT and the Berlin scene"
THREE_PROTOCOLS = {1: "Standard sets", 2: "Held-out blocks", 3: "Random split, 10%"}
SHOTS = {1: "Chosen without shots", 2: "Chosen under shots", 3: "RBF kernel", 4: "RBF kernel with products of adjacent inputs"}
# The tables that complete the appendix, by its headings. A column is renamed by its name or by its position.
APPENDIX_MORE = {
    "EuroSAT and the Berlin scene": (
        ("the accuracy (\\%) on the EuroSAT test split and the agreement (\\%) on the Berlin scene of two kernels on all 512 backbone features and of a "
         "logistic regression on the same features", FULL, "EuroSAT and Berlin: a full-backbone product-state kernel", None, 0, None,
         {1: "EuroSAT test split", 2: "Berlin scene"}),
        ("the agreement (\\%) with the WorldCover reference, as the mean recall of the land-cover groups with enough reference patches, of four "
         "classical models that read a Sentinel-2 patch, in cities and at dates that supply no training patch, with 30 labelled patches per class: "
         "mean and standard deviation over three training draws. The last column is a paired difference with the half-width of its 95\\% interval",
         EUROSAT, "Transfer to other cities and dates with nine Sentinel-2 bands", None, 0, None,
         {0: "City and date of the image", 1: "Groups scored", 2: "Statistics of the visible bands", 3: "ResNet18 on the true-colour image",
          4: "Statistics of nine bands", 5: "Foundation model, frozen", 6: "Foundation model minus statistics of nine bands"}),
    ),
    "Hyperspectral scenes: ensembles, few labels, and focused experiments": (
        ("the overall accuracy (\\%) on Pavia University of the RBF kernel on eight discriminant components with aligned feature statistics, as one model "
         "and as an ensemble of five bootstrap fits", FURTHER, "Pavia: a bootstrap ensemble did not improve the original model", None, 0, None,
         {1: "One model", 2: "Ensemble of five", 3: "Change (points)"}),
        ("the overall accuracy (\\%) on Pavia University of the same model with its reduction fitted once and with every step tuned inside the validation folds",
         FULL, "Pavia: fully nested spatial tuning did not beat the earlier best", None, 0, None, {1: "Fitted once", 2: "Every step inside the folds"}),
        ("the overall accuracy (\\%) on Indian Pines of a ZZ kernel on 8 principal components, of the mean of four ZZ kernels on 32 principal components, "
         "and of RBF kernels on the same 32 components", FURTHER, "Indian Pines: 32 inputs through four separate eight-qubit kernels", None, 0, None, THREE_PROTOCOLS),
    ),
    "Hyperspectral scenes: input features": (
        ("the overall accuracy (\\%) on Pavia University under the random split with 10\\% training pixels, on the spectra, on spectra of unit length, and "
         "with the means of windows of 5 and 9 pixels added", BEST, "Pavia University", None, 0, None, {}),
        ("the same on the held-out blocks of Pavia University", BEST, "Pavia University", None, 1, None, {}),
        ("the same under the random split on Indian Pines", BEST, "Indian Pines", None, 0, None, {}),
        ("the same on the held-out blocks of Indian Pines", BEST, "Indian Pines", None, 1, None, {}),
        ("the overall accuracy (\\%) on Pavia University under the random split with all features, without and with the class scores smoothed over "
         "$7\\times7$ pixels", "Feature engineering", "Pavia University", None, 1, None, {}),
        ("the same for Indian Pines", "Feature engineering", "Indian Pines", None, 1, None, {}),
        ("the overall accuracy (\\%) on Indian Pines of an SVM on the spectra and of an SVM on inputs that cross-validation chose among the spectra, the "
         "means of windows of 3 and 5 pixels, and band differences", LOCAL, None, None, 0, None,
         {1: "SVM on the spectra", 2: "SVM on the chosen inputs", 3: "Change (points)"}),
        ("the overall accuracy (\\%) on Indian Pines of the one-layer projected quantum kernel, with and without nearest-neighbour phases, and of two RBF "
         "kernels on the same inputs", GENERAL, "Projected quantum kernels and shot sensitivity", None, 0, None,
         {1: "Held-out blocks", 2: "Random split, 10%", 3: "Standard sets"}),
        ("the mean of the class accuracies (\\%) of the same models", GENERAL, "Projected quantum kernels and shot sensitivity", None, 1, None,
         {1: "Held-out blocks", 2: "Random split, 10%", 3: "Standard sets"}),
        ("the overall accuracy (\\%) of the one-layer projected quantum kernel against the number of shots per expectation value", GENERAL,
         "Projected quantum kernels and shot sensitivity", None, 2, None, {0: "Shots", 1: "Held-out blocks", 2: "Random split, 10%", 3: "Standard sets"}),
        ("for the one-layer projected quantum kernel at the settings that cross-validation chose, the distance of its kernel matrix from the nearest RBF "
         "kernel and the size of an expectation value in units of the shot noise", GENERAL, "What the projected kernel is at the chosen settings", None, 0, None, {}),
        ("for the projected quantum kernel with one to four layers on the held-out blocks of Indian Pines, the overall accuracy at every encoding scale, "
         "with exact expectation values and with 10,000 shots, the distance from the nearest RBF kernel, and the difference of an expectation value "
         "between pixels", GENERAL, "A deeper circuit, without a closed form", None, 1, None, {}),
        ("the overall accuracy (\\%) on Indian Pines of the projected quantum kernel with 10,000 shots, with its setting chosen without shots and under "
         "shots, and of two RBF kernels on the same inputs", ADAPTATION, "Indian Pines: selecting the projected kernel under simulated shots", None, 0, None, SHOTS),
        ("the mean of the class accuracies (\\%) of the same models", ADAPTATION, "Indian Pines: selecting the projected kernel under simulated shots", None, 1,
         None, SHOTS),
        ("the error of the mixture model in reproducing a spectrum, and how well this error flags the mistakes of the SVM", ADAPTATION, PHYSICS, None, 3, None, {}),
        ("the overall accuracy (\\%) on the held-out blocks of Indian Pines of an SVM on coefficients fitted on the same components without a constraint, "
         "with non-negative coefficients, and with non-negative coefficients that sum to one", ADAPTATION, PHYSICS, SOFTER, 0, None, {}),
        ("the same for Pavia University", ADAPTATION, PHYSICS, SOFTER, 1, None, {}),
        ("the same for Salinas", ADAPTATION, PHYSICS, SOFTER, 2, None, {}),
        ("the overall accuracy (\\%) on the held-out blocks of Indian Pines of an SVM on the constrained coefficients, on the part of the spectrum that "
         "the mixture does not explain, and on both, with two controls; in brackets, the change from the SVM on the spectra", ADAPTATION, PHYSICS, SOFTER, 3, None, {}),
        ("the same for Pavia University", ADAPTATION, PHYSICS, SOFTER, 4, None, {}),
        ("the same for Salinas", ADAPTATION, PHYSICS, SOFTER, 5, None, {}),
    ),
    "A vote among neighbouring pixels": (
        ("the mean gain of the vote in points by model family; in brackets, the number of models", VOTING,
         "Every hyperspectral model, with the setting chosen for the SVM", None, 1, None, {}),
        ("the agreement (\\%) on the Berlin scene before and after the vote, averaged over the models of each task", VOTING,
         "The Berlin scene: every EuroSAT model, before and after", None, 0, (0, 2, 3, 4, 5, 6, 7), {}),
        ("the mean gain of the vote on the Berlin scene in points for nine settings of the vote; in brackets, the models that gain", VOTING,
         "The Berlin scene: every EuroSAT model, before and after", None, 1, None, {}),
        ("the accuracy (\\%) on Salinas of an SVM, of the SVM with the vote, and of the SVM with the vote and self-training on the unlabelled pixels",
         ADAPTATION, "Salinas: spatial voting and self-training on a new scene", None, 0, None, {3: "With the vote", 4: "With self-training", 5: "Gain of the vote"}),
        ("the same comparison of the vote and of self-training on Indian Pines", ADAPTATION, "Indian Pines: confidence-controlled self-training", None, 0, None,
         {2: "SVM with the vote", 3: "With self-training", 4: "Change"}),
        ("the overall accuracy (\\%) on Pavia University of an SVM, of the calibrated SVM, and of the SVM with a correction for a shift of the class "
         "proportions", ADAPTATION, "Pavia: conservative class-shift correction", None, 0, None,
         {1: "SVM", 2: "Calibrated SVM", 3: "With the correction", 4: "Change (points)"}),
        ("the overall accuracy (\\%) of an SVM on the held-out blocks of four scenes without a vote, the change with a vote on the predicted classes "
         "and with a vote on calibrated class probabilities, and the change when the constrained mixture with its residual replaces the means over "
         "$3\\times3$ pixels as the input: three training draws, with the half-width of the 95\\% interval; bold marks an interval that excludes zero",
         CONTEXT, None, None, 0, None,
         {2: "Input chosen by validation, no vote", 3: "Vote on classes minus no vote", 4: "Vote on probabilities minus no vote",
          5: "Means over 3 × 3 pixels, no vote", 6: "Mixture with residual minus means over 3 × 3 pixels"}),
        ("the agreement (\\%) with the reference on the Berlin scene for the task with three classes, without a vote, with a vote on the predicted "
         "classes, and with a vote on calibrated class probabilities", EUROSAT, "Voting on calibrated probabilities on the Berlin scene", None, 0, (0, 1, 2),
         {2: "Mean recall of the classes"}),
        ("the same for tree cover: mean and standard deviation over three training draws", EUROSAT, "Voting on calibrated probabilities on the Berlin scene",
         None, 1, (0, 1, 2, 4, 5), {2: "Mean recall of the classes"}),
    ),
    "Capacity, generalization, and the comparisons": (
        ("the effective dimension of the read-out of each model on EuroSAT as a share of its number of parameters, at 200 training images per class",
         ADVANTAGE, EURO, "Capacity", 0, None, {}),
        ("the rank correlation over the models between quantities computed from the training pixels alone and the accuracy on unseen pixels", ADVANTAGE, HYPER,
         "Generalization, predicted from the training pixels alone", 0, None, {0: "Quantity"}),
        ("the same for EuroSAT", ADVANTAGE, EURO, "Generalization, predicted from the training images alone", 0, None, {0: "Quantity"}),
        ("the geometric difference from the RBF kernel on the same eight inputs to each gate-based model on the hyperspectral scenes, at 100 training "
         "pixels per class", ADVANTAGE, HYPER, "The case for a quantum advantage", 0, None, {0: "Scene and model"}),
        ("the same for EuroSAT, at 200 training images per class", ADVANTAGE, EURO, "The case for a quantum advantage", 0, None, {0: "Model"}),
        ("the difference in overall accuracy on the held-out blocks between each model and its strongest classical comparator, in points, at 100 training "
         "pixels per class, with the half-width of the 95\\% interval", ADVANTAGE, HYPER, "The case for a quantum advantage", 1, (0, 1, 4, 6, 8),
         {4: "Indian Pines", 6: "Pavia University", 8: "Salinas"}),
        ("the same for EuroSAT, at 200 training images per class", ADVANTAGE, EURO, "The case for a quantum advantage", 1, (0, 1, 4, 6),
         {4: "EuroSAT test split", 6: "Berlin scene"}),
        ("the smallest number of training images with which the best classical model and the best gate-based model reach an accuracy on the EuroSAT test "
         "split in at least 75\\% of the training draws", ADVANTAGE, EURO, "The case for a quantum advantage", 2, None, {1: "Classical / gate-based"}),
    ),
    "Weather and climate": (
        ("the valid time of the forecasts of the Lorenz-63 system in Lyapunov times, with a quadratic vector field fitted to the same data", FURTHER,
         "Lorenz: a stronger classical dynamics control", None, 0, None, {1: "Valid time (Lyapunov times)"}),
    ),
}


def appendix_name(label):
    """A row label of RESULTS.md with the wording of the paper."""
    if label in PAPER_NAMES:
        return PAPER_NAMES[label]
    if label in PROTOCOLS:
        return PROTOCOLS[label]
    for old, new in RENAMED:
        label = label.replace(old, new)
    return label


def captioned(lines, caption, label):
    """A table of ``table`` with a caption above it: on its first page only, with the head repeated on the others."""
    top, end = lines.index(r"\toprule"), lines.index(r"\endhead")
    head = lines[top:end]
    return lines[:top] + [r"\caption{" + caption + r"}\label{" + label + r"}\\"] + head + [r"\endfirsthead"] + head + lines[end:]


def paper_counterpart_rows(pairs, chosen):
    """The comparisons of some datasets as the rows of a table: a row per model, a column per dataset."""
    datasets = list(dict.fromkeys(c["dataset"] for c in chosen))
    rows = []
    for key in dict.fromkeys(c["key"] for c in chosen):
        own = {c["dataset"]: c for c in chosen if c["key"] == key}
        first = next(iter(own.values()))
        rows.append([appendix_name(first["label"]), appendix_name(first["counterpart"])]
                    + [f"{own[d]['mean']:+.1f} ± {own[d]['half']:.1f} ({own[d]['verdict']})" if d in own else "" for d in datasets])
    return ["Model", "Classical counterpart"] + datasets, rows


def paper_appendix(found):
    """``generated/paper_appendix.tex``: every table of results, with the wording of the paper."""
    out = ["% Generated by benchmarks/make_latex.py from benchmarks/RESULTS.md and the result files. Do not edit by hand."]
    number_ = 0

    def emit(caption, header, rows):
        nonlocal number_
        number_ += 1
        lines, wide = table(header, rows)
        if wide:
            raise SystemExit(f"a table of the paper's appendix has too many columns for an upright page: {header}")
        out.extend(captioned(lines, "The table lists " + caption + ".", f"tab:app{number_}") + [""])

    pairs = counterpart_comparisons()
    if pairs:
        out += [r"\subsection{Every model against its classical counterpart}", ""]
        note = ("the accuracy of each model minus that of its classical counterpart, in points, at the largest training size: mean over ten training draws "
                "and half-width of the 95\\% interval. A model is level with its counterpart if the interval includes zero")
        hyper = [c for c in pairs if "EuroSAT" not in c["dataset"] and "Berlin" not in c["dataset"]]
        emit(note + ". Overall accuracy on the held-out blocks of the hyperspectral scenes", *paper_counterpart_rows(pairs, hyper))
        emit("the same for the EuroSAT test split and for the agreement with the reference on the Berlin scene",
             *paper_counterpart_rows(pairs, [c for c in pairs if c not in hyper]))
    for heading, entries in APPENDIX:
        entries = entries + APPENDIX_MORE.get(heading, ())
        # Each part starts a page. A table may break before its first row at no cost and its heading may not follow it, so a heading
        # was left alone at the foot of a page; a penalty in front of the heading is taken inside the table's own output routine, which
        # then prints a table head above the heading.
        out += [r"\clearpage", r"\subsection{" + heading + "}", ""]
        for caption, section, part, sub, index, keep, renamed in entries:
            header, rows = tables(found, section, part, sub)[index]
            columns = [j for j, name in enumerate(header) if (keep is None or name in keep or j in keep) and name not in DROPPED_COLUMNS]
            if keep is not None and len(columns) != len(keep):
                raise SystemExit(f"the paper's appendix asks for columns that the table under {section!r} / {part!r} does not have: {keep}")
            named = set(columns[:2] if header[columns[0]] == "Inputs" else columns[:1])  # the columns that hold the names of models
            emit(caption, [renamed.get(j, renamed.get(header[j], header[j])) for j in columns],
                 [[appendix_name(row[j]) if j in named else (row[j].replace("the saved maps of", "the predicted maps of") if j < len(row) else "")
                   for j in columns] for row in rows])
    return out


def paper(found):
    """``generated/paper.tex``: the numbers, the tables, and the figure trims of ``report/paper.tex``."""
    scenes = {name: M.load(f"hyperspectral/{name}_advantage.json") for name in M.ADVANTAGE_SCENES}
    scenes = {name: data for name, data in scenes.items() if data}
    euro = M.load("eo/eurosat_advantage.json")
    top = M.adv_sizes(next(iter(scenes.values())))[-1]
    out = ["% Generated by benchmarks/make_latex.py from benchmarks/RESULTS.md and the result files. Do not edit by hand."]
    out += paper_numbers(found, scenes, euro) + paper_numbers_more(found, scenes, euro)
    closure_macros, closure_table = paper_closures()
    out += closure_macros + paper_ahead()
    for name, path in PAPER_FIGURES.items():
        out.append(macro(name, f"{title_share(ROOT / 'results' / routed(path)):.4f}"))
    for name, lines in (("TableBlocks", paper_blocks_table(found)), ("TableFeatures", paper_features_table(found)), ("TableCapacity", paper_capacity_table(found)),
                        ("TableLead", paper_lead_table(scenes, top)), ("TableVerdicts", paper_verdict_table(scenes, euro)),
                        ("TableClosures", closure_table)):
        out += command(name, lines)
    return out


def main():
    blocks = parse((ROOT / "RESULTS.md").read_text(encoding="utf-8").splitlines())
    found = sections(blocks)
    unused = set(found) - {title for title, _, _ in SECTIONS} - {"What the results show", "Benchmark results"}  # the last is the file's own title
    if unused:
        raise SystemExit(f"RESULTS.md has sections that the report does not place: {sorted(unused)}")
    results = ["% Generated by benchmarks/make_latex.py from benchmarks/RESULTS.md. Do not edit by hand."]
    for title, heading, label in SECTIONS:
        if title not in found:
            continue
        results += [r"\FloatBarrier", r"\subsection{" + inline(heading) + r"}\label{res:" + label + "}", ""] + render(found[title])
    findings = ["% Generated by benchmarks/make_latex.py from benchmarks/RESULTS.md. Do not edit by hand."] + render(found.get("What the results show", []))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in (("results.tex", results), ("findings.tex", findings), ("numbers.tex", numbers()), ("paper.tex", paper(found)),
                        ("paper_appendix.tex", paper_appendix(found))):
        (OUT / name).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        print("wrote", OUT / name, f"({len(lines)} lines)")
    shown = {block[2].removeprefix("results/") for block in blocks if block[0] == "image"}
    missing = sorted(FIGURES - shown)
    if missing:
        raise SystemExit(f"figures chosen for the report are not in RESULTS.md: {missing}")


if __name__ == "__main__":
    main()
