"""One figure style for every benchmark, with one colour convention: that of seaborn heat maps and
matplotlib defaults.

* ``RdBu`` for bands, reconstructions, and correlations: red is low, blue is high.
  It is used here for every continuous quantity and every accuracy table.
* seaborn's ``rocket`` for label images, with the unlabelled background at its
  dark end. It is used here for every class map.
* ``viridis``, the matplotlib default, for raw arrays.

Lines, bars, and markers take their colours from the two ends of ``RdBu`` so
that charts and maps read as one set: blues for quantum and quantum-inspired
methods, red for annealing formulations, grey for classical baselines. Series
are also told apart by marker shape, never by colour alone.
"""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#1a1a1a"
TEXT_SECONDARY = "#4d4d4d"
GRID = "#e4e4e4"
NEUTRAL = "#8c8c8c"

RDBU = matplotlib.colormaps["RdBu"]
VIRIDIS = matplotlib.colormaps["viridis"]
# seaborn's "rocket", sampled at 17 points, so that seaborn is not needed at run time.
ROCKET = LinearSegmentedColormap.from_list("rocket", [
    "#03051a", "#180f29", "#30173a", "#481c48", "#611f53", "#7b1f59", "#971c5b", "#b21758", "#cb1b4f",
    "#df2f44", "#ec4c3e", "#f26b49", "#f58860", "#f6a37a", "#f6bc99", "#f8d4bc", "#faebdd"])
SEQUENTIAL = RDBU  # the notebook uses RdBu for one-sided quantities too
DIVERGING = RDBU

# Series colours, in this fixed order; paired with MARKERS so identity never rests on colour alone.
SERIES = ["#2166ac", "#b2182b", "#4393c3", "#d6604d", "#4d4d4d", "#053061", "#67001f", "#92c5de"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]

FAMILY = {
    "classical": "#7a7a7a",
    "gate": "#2166ac",
    "inspired": "#4393c3",
    "annealing": "#b2182b",
    "published": "#bdbdbd",
}
FAMILY_LABEL = {
    "classical": "Classical model",
    "gate": "Quantum kernel or circuit (simulated)",
    "inspired": "Quantum-inspired (tensor network)",
    "annealing": "Annealing formulation (simulated annealing)",
    "published": "Published result",
}

# The ten EuroSAT classes. One ramp cannot keep ten classes apart, so these maps leave the ``rocket``
# convention. Hue follows the land-cover group (water blue, vegetation green,
# crops yellow to orange, built-up red, purple, and grey) and lightness separates the classes of a
# group. Every pair differs by at least 15 in OKLab (x 100) and by at least 10 under simulated
# protanopia and deuteranopia, so no two classes can be mistaken for each other.
LAND_COVER = {
    "SeaLake": "#172e86", "River": "#8bc4dd", "Forest": "#143e11", "HerbaceousVegetation": "#56a366", "Pasture": "#a6cf4a",
    "AnnualCrop": "#ffe985", "PermanentCrop": "#df6b08", "Highway": "#706f70", "Residential": "#c41e33", "Industrial": "#8c30b5",
}
NOT_SCORED = "#ececec"  # a patch or pixel without a reference, on a land-cover map
OTHER_COVER = "#cfd8dc"  # "everything else" when only some classes are of interest

PANEL_TITLE = 8.8  # font size of the title above an image panel
WRONG = "#b2182b"
CORRECT = "#92c5de"
BACKGROUND = "#03051a"  # unlabelled pixels in a label image, as in the notebook


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
        "axes.labelsize": 10, "axes.labelcolor": TEXT_SECONDARY, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
        "text.color": TEXT, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 1.9, "lines.solid_capstyle": "round", "lines.markersize": 6.5,
        "legend.frameon": True, "legend.facecolor": SURFACE, "legend.edgecolor": "none", "legend.framealpha": 0.85,
        "legend.fontsize": 8.5, "image.interpolation": "nearest", "image.cmap": "viridis",
        "figure.titlesize": 12, "figure.titleweight": "bold",
    })


def class_cmap(n: int) -> ListedColormap:
    """Colours for a label image with ``n`` classes: index 0 is the unlabelled background.

    Classes follow the ``rocket`` ramp in label order, exactly as ``sns.heatmap`` shows the
    ground truth in the notebook. A ramp cannot keep many classes apart, so every class map
    here is paired with an error map and a labelled accuracy table.
    """
    return ListedColormap([BACKGROUND] + [ROCKET(v) for v in np.linspace(0.2, 1.0, n)])


def class_colours(n: int):
    return [ROCKET(v) for v in np.linspace(0.2, 1.0, n)]


def ink(colour) -> str:
    """Black or white text, whichever reads better on the given fill."""
    r, g, b = to_rgb(colour)
    return "#ffffff" if 0.299 * r + 0.587 * g + 0.114 * b < 0.52 else TEXT


def image_axes(ax, title: str = "") -> None:
    """Strip an axes down for showing an image or a map."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)


def colourbar(fig, mappable, ax, label: str = "", **kwargs):
    """A slim colour bar without an outline, as seaborn draws it."""
    bar = fig.colorbar(mappable, ax=ax, **{"fraction": 0.046, "pad": 0.03, **kwargs})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8.5)
    if label:
        bar.set_label(label, color=TEXT_SECONDARY)
    return bar


def heat_table(ax, grid, rows, columns, low=40.0, high=100.0, fmt="{:.1f}", cmap=None, fontsize=9.5, spread=None):
    """An annotated table in the notebook's heat-map style. Empty cells (NaN) are left blank."""
    cmap = cmap or RDBU
    grid = np.asarray(grid, dtype=float)
    image = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=low, vmax=high, aspect="auto")
    for (i, j), value in np.ndenumerate(grid):
        if np.isnan(value):
            continue
        text = fmt.format(value)
        if spread is not None and not np.isnan(spread[i][j]) and spread[i][j] >= 0.05:
            text += f"\n± {spread[i][j]:.1f}"
        ax.text(j, i, text, ha="center", va="center", fontsize=fontsize if "\n" not in text else fontsize - 1.5,
                color=ink(cmap((value - low) / (high - low))), linespacing=1.05)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="both", labelcolor=TEXT, length=0)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=SURFACE, linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def family_handles(families):
    from matplotlib.patches import Patch

    return [Patch(color=FAMILY[f], label=FAMILY_LABEL[f]) for f in FAMILY if f in set(families)]


def error_cmap() -> ListedColormap:
    """For maps of 0 = not scored, 1 = correct, 2 = wrong."""
    return ListedColormap([SURFACE, CORRECT, WRONG])


def error_handles(right="Correct class", wrong="Wrong class"):
    from matplotlib.patches import Patch

    return [Patch(facecolor=CORRECT, label=right), Patch(facecolor=WRONG, label=wrong)]


def dodge(x, k, n, logx=False, step=0.011):
    """The positions ``x`` of series ``k`` of ``n``, moved sideways a little so error bars do not hide each other."""
    x = np.asarray(x, dtype=float)
    offset = (k - (n - 1) / 2) * step
    if logx:
        return x * (x.max() / x.min()) ** offset
    return x + offset * (x.max() - x.min())


def lines(ax, x, series, xlabel, ylabel, title, reference=None, logx=False, legend="best"):
    """Lines of (label, mean, std or None) with distinct markers and an optional horizontal reference.

    When spreads are given, each series is moved sideways by about 1% of the axis so that the
    error bars of series sharing a position can all be read.
    """
    spread = any(std is not None for _, _, std in series)
    for k, (label, mean, std) in enumerate(series):
        ax.errorbar(dodge(x, k, len(series), logx) if spread else x, mean, yerr=std, color=SERIES[k], marker=MARKERS[k],
                    markeredgecolor=SURFACE, markeredgewidth=1.1, capsize=2.5, elinewidth=1, label=label, zorder=3)
    if reference is not None:
        ax.axhline(reference[1], color=NEUTRAL, linewidth=1.4, linestyle=(0, (5, 3)), label=reference[0], zorder=2)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc=legend)


def dumbbell(ax, rows, xlabel, low=None, high=100.5, fmt="{:.1f}"):
    """One row per model: (label, family, filled value, its spread or None, open value or None).

    The filled dot is the headline quantity and carries the printed number; the open dot, when
    given, is a second quantity for the same model, joined to the first by a bar.
    """
    for y, (label, family, value, spread, other) in enumerate(rows):
        colour = FAMILY[family]
        if other is not None:
            ax.plot([value, other], [y, y], color=GRID, linewidth=2.6, zorder=1, solid_capstyle="butt")
            ax.scatter(other, y, s=46, facecolor=SURFACE, edgecolor=colour, linewidth=1.7, zorder=3)
        if spread:
            ax.errorbar(value, y, xerr=spread, fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2.5, zorder=2)
        ax.scatter(value, y, s=56, color=colour, edgecolor=SURFACE, linewidth=1.4, zorder=4)
        left = min(value, other) if other is not None else value
        ax.annotate(fmt.format(value), (min(left, value - (spread or 0)), y), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9, zorder=5, bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0})
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    smallest = min(min(r[2] - (r[3] or 0), r[4] if r[4] is not None else r[2]) for r in rows)
    ax.set_xlim(low if low is not None else max(0, smallest - 9), high)
    ax.set_ylim(-0.7, len(rows) - 0.3)


def panel_grid(panels, columns, width, aspect=1.0, title_lines=3):
    """A grid of equal image panels without the gaps a fixed aspect ratio usually leaves.

    Returns the figure, the flat array of axes (all switched off until used), and a function
    that wraps a panel title to the panel's width.
    """
    import textwrap

    columns = min(columns, panels)
    rows = int(np.ceil(panels / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * width, rows * (width * aspect + 0.2 * title_lines + 0.1)),
                             squeeze=False, layout="compressed")
    fig.get_layout_engine().set(w_pad=0.07, h_pad=0.09, wspace=0.0, hspace=0.0)
    for ax in axes.ravel():
        ax.axis("off")
    chars = int(width * 72 * 0.9 / (0.7 * PANEL_TITLE))  # bold letters are about 0.7 em wide on average

    def wrap(text):
        return "\n".join(textwrap.fill(line, chars, break_long_words=False) for line in text.split("\n"))

    fig.panel_wrap = wrap  # used by ``panel`` so that every title fits its panel
    return fig, axes.ravel(), wrap


def panel(ax, image, title="", **kwargs):
    """Show an image in a panel of ``panel_grid``."""
    ax.axis("on")
    shown = ax.imshow(image, **kwargs)
    image_axes(ax, getattr(ax.figure, "panel_wrap", str)(title))
    ax.title.set_fontsize(PANEL_TITLE)
    return shown


def overlay(ax, values, colours, alpha=0.6, **kwargs):
    """Lay translucent colours over what the axes already shows, usually a photograph of the scene.

    ``values`` holds an index into ``colours`` for every cell. An entry of ``None`` leaves the cell
    clear, and an entry ``(colour, opacity)`` sets its own opacity instead of ``alpha``.
    """
    values = np.asarray(values)
    layer = np.zeros(values.shape + (4,))
    for index, colour in enumerate(colours):
        if colour is None:
            continue
        own = isinstance(colour, tuple) and len(colour) == 2 and isinstance(colour[1], (int, float)) and not isinstance(colour[0], (int, float))
        colour, opacity = colour if own else (colour, alpha)
        layer[values == index] = (*to_rgb(colour), opacity)
    limits = ax.get_xlim(), ax.get_ylim()
    shown = ax.imshow(layer, interpolation="nearest", **kwargs)
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    return shown


def left_align_rows(ax, gap=8):
    """Left-align the row labels of a horizontal chart in a column of their own."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = ax.get_yticklabels()
    width = max(label.get_window_extent(renderer).width for label in labels) * 72.0 / fig.dpi
    for label in labels:
        label.set_horizontalalignment("left")
    ax.tick_params(axis="y", pad=width + gap)


def _extent(fig):
    """Bounding boxes, in pixels, of everything drawn by the visible axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return [ax.get_tightbbox(renderer) for ax in fig.axes if ax.axison]


def title_above(fig, text, gap=0.14):
    """A figure title flush with the left edge of the content and ``gap`` inches above it."""
    boxes = _extent(fig)
    top = max(b.y1 for b in boxes) / fig.bbox.height + gap / fig.get_figheight()
    left = min(b.x0 for b in boxes) / fig.bbox.width
    return fig.text(left, top, text, ha="left", va="bottom", fontsize=12, fontweight="bold")


def legend_below(fig, handles, gap=0.14, **kwargs):
    """A figure legend centred ``gap`` inches under the lowest axes, tick labels included."""
    boxes = _extent(fig)
    y = min(b.y0 for b in boxes) / fig.bbox.height - gap / fig.get_figheight()
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), **kwargs)


def finish(fig, path, title=None, legend=None, layout=True, **legend_kwargs):
    """Lay the figure out, set its title above and its legend below the content, and save it.

    The saved image is cropped to what was drawn, so the title and legend need no reserved space.
    """
    if layout and fig.get_layout_engine() is None:
        fig.tight_layout(**(layout if isinstance(layout, dict) else {}))
    if title:
        title_above(fig, title)
    if legend:
        legend_below(fig, legend, **legend_kwargs)
    return save(fig, path)


def save(fig, path) -> pathlib.Path:
    """Save and close. A ``.jpg`` path is for figures that contain a photograph, where a PNG runs to tens of megabytes."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        fig.savefig(path, dpi=170, pil_kwargs={"quality": 88, "subsampling": 0, "optimize": True})
    else:
        fig.savefig(path)
    plt.close(fig)
    return path
