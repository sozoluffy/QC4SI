"""Where a result file lies.

The results of a track are in ``benchmarks/results/<track>/``, in four folders by kind:

    json/      the numbers that a study wrote: scores, settings, and paired differences
    arrays/    saved predictions, maps, and forecasts (``.npz``); the figures are drawn from them
    plots/     charts of numbers: lines, dots, and bars
    visuals/   maps, fields, and images: a prediction beside its reference, with the errors

A script names a file and not its folder: ``RESULTS / "pavia_u.json"`` is that file in ``json/``.
``Results`` does this with the rule of ``kind``, so the layout is defined here and nowhere else.
"""
from __future__ import annotations

import pathlib

FOLDERS = ("json", "arrays", "plots", "visuals")
# A PNG is a visual when its name says that it shows maps, fields, or images, and a plot otherwise. A JPEG is always one:
# the figures save a JPEG only when they hold a photograph.
VISUAL_ENDINGS = ("_maps", "_maps_step", "_errors", "_comparison", "_fields")
VISUAL_NAMES = frozenset({"unmixing", "parameterization_lorenz96_forecast"})


def kind(name):
    """The folder of a result file by its name; "" for a file that stays beside the folders (a log, a note)."""
    path = pathlib.PurePosixPath(str(name).replace("\\", "/"))
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix == ".npz":
        return "arrays"
    if suffix in (".jpg", ".jpeg"):
        return "visuals"
    if suffix == ".png":
        return "visuals" if path.stem in VISUAL_NAMES or path.stem.endswith(VISUAL_ENDINGS) else "plots"
    return ""


def routed(relative):
    """``track/name`` as ``track/kind/name``: the path of a result file below ``benchmarks/results/``.

    A path that already names the folder of its kind is returned as it is.
    """
    relative = str(relative).replace("\\", "/")
    track, _, name = relative.rpartition("/")
    folder = kind(name)
    if not folder or track.rpartition("/")[2] == folder:
        return relative
    return "/".join(part for part in (track, folder, name) if part)


class Results:
    """The results folder of one track. ``folder / "name.ext"`` is the path of that file in the folder of its kind.

    With ``tracks=True`` it is the folder of all tracks: ``folder / "eo/name.ext"`` steps into the track first, and
    a file named without a track stays in the folder itself.
    """

    def __init__(self, root, tracks=False):
        self.root = pathlib.Path(root)
        self.tracks = tracks

    def __truediv__(self, name):
        name = str(name).replace("\\", "/")
        head, _, rest = name.partition("/")
        if rest:
            return Results(self.root / head) / rest
        if not pathlib.PurePosixPath(name).suffix:  # a folder below this one, e.g. a track
            return Results(self.root / name)
        folder = "" if self.tracks else kind(name)
        return self.root / folder / name if folder else self.root / name

    def glob(self, pattern):
        """The files of every kind whose name matches the pattern, sorted."""
        return sorted(self.root.glob("*/" + pattern))

    def mkdir(self, **kwargs):
        self.root.mkdir(**kwargs)
        if not self.tracks:
            for folder in FOLDERS:
                (self.root / folder).mkdir(exist_ok=True)

    def exists(self):
        return self.root.exists()

    def __fspath__(self):
        return str(self.root)

    def __str__(self):
        return str(self.root)

    def __repr__(self):
        return f"Results({str(self.root)!r})"
