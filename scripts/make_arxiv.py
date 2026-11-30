"""Build the arXiv submission of the paper: one self-contained folder, an archive, and the text for the form.

    python scripts/make_arxiv.py          # after make_report.py, make_latex.py, paper_figures.py, and latexmk -pdf paper.tex

The LaTeX source of the paper is not part of the repository, which holds the paper as
``report/QC4SI_paper.pdf``. This script is kept as the record of how the submission is built; it
runs only where the source is present and stops with a message otherwise.

``report/paper.tex`` takes its numbers and tables from ``report/generated/``, its figures from
``benchmarks/results/`` and ``report/figures/``, and its references from two ``.bib`` files. arXiv
compiles from the root of an upload and follows no path that leaves it. This script writes
``report/arxiv/``:

    paper.tex       one file: the generated parts inlined, every number macro replaced by its
                    value, the bibliography inlined from ``report/paper.bbl``, the figures named
                    without a folder, and no comment lines
    *.png, *.jpg    the figures the paper shows, and no others, beside ``paper.tex``. There is no
                    folder of figures: an upload to arXiv lost the folders below the first one, and
                    a set of files without folders can also be uploaded one by one.
    metadata.txt    what goes into the submission form: title, author, an abstract of at most
                    1,920 ASCII characters, and the comments line
    qc4si_arxiv.tar.gz   ``paper.tex`` and the figures, all at the root of the archive

It then compiles the folder alone, in a temporary directory, and compares the text of that PDF with
the text of ``report/paper.pdf``: the two have to be equal, so that writing the macros out cannot
change a word or a number. ``paper.tex`` with its numbers written out is also the form of the paper
that a reader without the generated files, a person or a language model, can read as it is.

Nothing here is typed by hand: the short abstract for the form is ``report/arxiv_abstract.tex``,
which quotes the same macros as the paper, and this script writes its numbers in.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
RESULTS = ROOT / "benchmarks" / "results"
OUT = REPORT / "arxiv"
ARCHIVE = "qc4si_arxiv.tar.gz"
MACRO_FILES = ("numbers", "paper")  # report/generated/<name>.tex: the files that hold only \newcommand lines
ABSTRACT_LIMIT = 1920  # characters, the limit of the abstract field of arXiv's form
PIXEL_LIMIT = 34e6  # arXiv warns about an image with more pixels than this
ALLOWED = re.compile(r"[A-Za-z0-9_+\-.,=]+")  # the characters arXiv allows in a file name
IMAGES = (".png", ".jpg", ".jpeg")  # the kinds of figure the paper has; pdfLaTeX reads them as they are
REPOSITORY = "https://github.com/sozoluffy/QC4SI"
HEADER = (f"% Source of the arXiv submission, written by scripts/make_arxiv.py of {REPOSITORY}\n"
          "% from report/paper.tex. Every number is written out; the repository holds the result files they come from.\n")

# A use of a macro: the control word, and what TeX consumes after it (an empty group, or blanks up to the end of the line).
# A doubled backslash is a line break, not the start of a control word.
USE = re.compile(r"(\\\\)|\\([A-Za-z]+)(\{\}|[ \t]+|[ \t]*\n(?![ \t]*\n)[ \t]*)?")


def macros(folder=REPORT / "generated"):
    """The body of every ``\\newcommand`` of the generated macro files: numbers on one line, and whole tables."""
    found = {}
    for name in MACRO_FILES:
        lines = (folder / f"{name}.tex").read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            block = re.fullmatch(r"\\newcommand\{\\([A-Za-z]+)\}\{%", lines[i])
            single = re.fullmatch(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", lines[i])
            if block:
                end = lines.index("}", i)
                found[block.group(1)] = "\n".join(lines[i + 1:end]) + "\n"
                i = end
            elif single:
                found[single.group(1)] = single.group(2)
            i += 1
    return found


def expand(text, known):
    """The text with every use of a known macro replaced by its body, as TeX prints it.

    After a control word TeX drops an empty group written to end it, and otherwise the blanks up to the next
    word, so those go with the macro. A macro whose body uses another macro is expanded again.
    """
    def put(match):
        if match.group(1) or match.group(2) not in known:
            return match.group(0)
        return known[match.group(2)]

    for _ in range(5):
        expanded = USE.sub(put, text)
        if expanded == text:
            return text
        text = expanded
    raise SystemExit("a macro of the generated files expands to itself")


def plain(text):
    """A paragraph of LaTeX without mathematics as the plain text a form takes."""
    text = re.sub(r"(?m)^%.*\n", "", text)
    text = text.replace("~", " ").replace("\\%", "%").replace("\\&", "&").replace("``", '"').replace("''", '"').replace("---", " - ").replace("--", "-")
    return re.sub(r"\s+", " ", text).strip()


def authors_of(paper):
    """The authors as (name, affiliation or None). The name stands before the first line break of an author and the
    affiliation after it; the footnote that ``\\thanks`` puts beside a name and the font size of a line are dropped."""
    block = re.search(r"\\author\{((?:[^{}]|\{[^{}]*\})*)\}", paper)
    if not block:
        raise SystemExit("the paper has no \\author")
    found = []
    for author in block.group(1).split("\\and"):
        name, *below = re.split(r"\\\\(?:\[[^\]]*\])?", re.sub(r"\\thanks\{[^{}]*\}", "", author))
        lines = [plain(re.sub(r"\\(?:normalsize|small|large|itshape)\b|[{}]", "", line)) for line in below]
        found.append((plain(name), ", ".join(line for line in lines if line) or None))
    return found


def title_and_authors(paper):
    """The title on one line and the names of the authors, without footnotes and affiliations."""
    title = re.search(r"\\title\{(.*?)\}\s*\\author", paper, re.S)
    if not title:
        raise SystemExit("the paper has no \\title followed by \\author")
    return plain(title.group(1).replace("\\\\", " ")), [name for name, _ in authors_of(paper)]


def flat_name(relative):
    """The name of a figure in the submission, where every file lies beside ``paper.tex``: its folders joined to its name."""
    return relative.replace("/", "_")


def source():
    """``paper.tex`` as one file that needs nothing but the figures beside it, and those figures as {name in the submission: where it comes from}."""
    if not (REPORT / "paper.tex").exists():
        raise SystemExit("report/paper.tex is not here: the LaTeX source of the paper is not part of the repository, "
                         "and this step can only run where the source is present. The paper is report/QC4SI_paper.pdf.")
    text = (REPORT / "paper.tex").read_text(encoding="utf-8")
    known = macros()
    for name in MACRO_FILES:
        text = text.replace(f"\\input{{generated/{name}}}\n", "")
    appendix = (REPORT / "generated" / "paper_appendix.tex").read_text(encoding="utf-8")
    text = text.replace("\\input{generated/paper_appendix}", appendix.rstrip("\n"))
    text = expand(text, known)
    left = sorted(name for name in known if re.search(r"(?<!\\)\\%s(?![A-Za-z])" % name, text))
    if left:
        raise SystemExit(f"macros that were not written out: {left}")
    bbl = REPORT / "paper.bbl"
    if not bbl.exists():
        raise SystemExit("report/paper.bbl is missing: run latexmk -pdf paper.tex in report/ first")
    references = bbl.read_text(encoding="utf-8").rstrip("\n")
    text, count = re.subn(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", lambda match: references, text)
    if count != 1:
        raise SystemExit("report/paper.tex has no single \\bibliographystyle and \\bibliography pair to replace")
    text = text.replace("../benchmarks/results/", "figures/")
    text = "\n".join(line for line in text.split("\n") if not line.lstrip().startswith("%"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    if "\\input{" in text or "../" in text:
        raise SystemExit("the single file still reads something outside its folder")
    shown = re.findall(r"\\(?:wide)?resultimage\{[^{}]*\}\{[^{}]*\}\{([^{}#]+)\}", text)  # these are given without the folder
    shown += [path.removeprefix("figures/") for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{(figures/[^{}#]+)\}", text)]
    figures = {flat_name(relative): relative for relative in sorted(set(shown))}
    if len(figures) != len(set(shown)):
        raise SystemExit("two figures of the paper get the same name once their folders are joined to it")
    text = re.sub(r"(\\(?:wide)?resultimage\{[^{}]*\}\{[^{}]*\}\{)([^{}#]+)\}", lambda match: match.group(1) + flat_name(match.group(2)) + "}", text)
    text = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{)figures/([^{}#]+)\}", lambda match: match.group(1) + flat_name(match.group(2)) + "}", text)
    text = text.replace("{figures/#3}", "{#3}")  # the two macros that show a figure of the results
    if "figures/" in text:
        raise SystemExit("the single file still names a folder of figures")
    return HEADER + text.lstrip("\n"), figures


def figure_source(relative):
    """Where a figure of the submission comes from: the paper's own folder of figures, or the results of the benchmark."""
    own = REPORT / "figures" / relative
    return own if own.exists() else RESULTS / relative


def write_folder():
    """Write ``paper.tex`` and its figures side by side. Returns the names of the figures and their size in bytes."""
    text, figures = source()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "figures").exists():  # the layout of earlier builds
        shutil.rmtree(OUT / "figures")
    for old in OUT.iterdir():  # figures of an earlier build that the paper may no longer show
        if old.is_file() and old.suffix.lower() in IMAGES:
            old.unlink()
    (OUT / "paper.tex").write_text(text, encoding="utf-8", newline="\n")
    from PIL import Image

    size = 0
    for name, relative in figures.items():
        origin = figure_source(relative)
        if not origin.exists():
            raise SystemExit(f"a figure of the paper is missing: {relative}")
        if not ALLOWED.fullmatch(name) or pathlib.PurePosixPath(name).suffix.lower() not in IMAGES:
            raise SystemExit(f"arXiv does not take this file as a figure of a pdfLaTeX submission: {name}")
        with Image.open(origin) as image:
            if image.width * image.height > PIXEL_LIMIT:
                raise SystemExit(f"{relative} has more than {PIXEL_LIMIT / 1e6:.0f} megapixels")
            kind = {"PNG": (".png",), "JPEG": (".jpg", ".jpeg")}.get(image.format, ())
        if pathlib.PurePosixPath(name).suffix.lower() not in kind:
            raise SystemExit(f"the content of {relative} is {image.format}, which its name does not say")
        shutil.copyfile(origin, OUT / name)
        size += (OUT / name).stat().st_size
    return sorted(figures), size


def pdf_text(path):
    """The words of a PDF, or nothing when ``pdftotext`` is not installed."""
    if shutil.which("pdftotext") is None:
        return None
    done = subprocess.run(["pdftotext", str(path), "-"], capture_output=True)
    return " ".join(done.stdout.decode("utf-8", errors="replace").split())


def compile_alone(names):
    """Compile ``paper.tex`` and the figures ``names`` in an empty directory, as arXiv will, and compare the text with ``report/paper.pdf``."""
    with tempfile.TemporaryDirectory() as temporary:
        work = pathlib.Path(temporary) / "submission"
        work.mkdir()
        for name in ["paper.tex", *names]:
            shutil.copyfile(OUT / name, work / name)
        for _ in range(6):  # the long tables of the appendix settle their column widths over several runs
            done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], cwd=work, capture_output=True)
            log = (work / "paper.log").read_text(encoding="utf-8", errors="replace")
            if done.returncode:
                at = log.find("\n!")
                raise SystemExit("the submission does not compile alone:\n" + log[at:at + 1200])
            if "Rerun" not in log:
                break
        pages = int(re.search(r"Output written on paper\.pdf \((\d+) pages", log).group(1))
        problems = [row for row in log.splitlines() if "undefined" in row and "Warning" in row or row.startswith("Overfull")]
        alone, reference = pdf_text(work / "paper.pdf"), pdf_text(REPORT / "paper.pdf") if (REPORT / "paper.pdf").exists() else None
    if problems:
        raise SystemExit("the submission compiles with warnings:\n" + "\n".join(problems[:10]))
    if alone is None or reference is None:
        same = None
    else:
        same = alone == reference
        if not same:
            at = next((i for i, (a, b) in enumerate(zip(alone, reference)) if a != b), min(len(alone), len(reference)))
            raise SystemExit("the text of the submission differs from report/paper.pdf (compile report/paper.tex again, or look here):\n"
                             f"  submission: ...{alone[max(0, at - 80):at + 80]}...\n  report:     ...{reference[max(0, at - 80):at + 80]}...")
    return pages, same


def counts():
    """Figures and tables of the paper, from the lists that LaTeX wrote while compiling ``report/paper.tex``."""
    aux = (REPORT / "paper.aux").read_text(encoding="utf-8", errors="replace") if (REPORT / "paper.aux").exists() else ""
    return aux.count("\\@writefile{lof}{\\contentsline {figure}"), aux.count("\\@writefile{lot}{\\contentsline {table}")


def metadata(pages):
    """The text for arXiv's form. The abstract is the short one of ``report/arxiv_abstract.tex`` with its numbers written in."""
    paper = (REPORT / "paper.tex").read_text(encoding="utf-8")
    title, _ = title_and_authors(paper)
    author = ", ".join(f"{name} ({place})" if place else name for name, place in authors_of(paper))  # arXiv takes an affiliation in parentheses
    abstract = plain(expand((REPORT / "arxiv_abstract.tex").read_text(encoding="utf-8"), macros()))
    if "\\" in abstract or "$" in abstract:
        raise SystemExit("the abstract for the form still holds LaTeX: " + abstract[max(0, abstract.find("\\") - 40):abstract.find("\\") + 40])
    if len(abstract) > ABSTRACT_LIMIT:
        raise SystemExit(f"the abstract for the form has {len(abstract)} characters; arXiv takes {ABSTRACT_LIMIT}")
    if not abstract.isascii() or not title.isascii() or not author.isascii():
        raise SystemExit("arXiv's form takes ASCII only; the title, the author, or the abstract holds another character")
    figures, tables = counts()
    comments = f"{pages} pages, {figures} figures, {tables} tables. Code, result files, and a technical report: {REPOSITORY}"
    lines = ["Text for the arXiv submission form, written by scripts/make_arxiv.py. Do not edit: change report/arxiv_abstract.tex and run it again.",
             "", "Title:", title, "", "Authors:", author, "", f"Abstract ({len(abstract)} of at most {ABSTRACT_LIMIT} characters):", abstract, "",
             "Comments:", comments, "",
             "Left to the author in the form: the primary category and cross-lists, the licence, and the report number or DOI if there is one.",
             "The abstract in the PDF is longer than the form allows; this is the same abstract shortened, with no value changed.", ""]
    (OUT / "metadata.txt").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return len(abstract), comments


def archive(names):
    """``paper.tex`` and the figures at the root of one archive: no folder, the plain GNU tar format, and ordinary file modes."""
    path = OUT / ARCHIVE

    def ordinary(member):
        member.mode, member.uid, member.gid, member.uname, member.gname, member.mtime = 0o644, 0, 0, "", "", int(member.mtime)
        return member

    with tarfile.open(path, "w:gz", format=tarfile.GNU_FORMAT) as tar:
        for name in ["paper.tex", *names]:
            tar.add(OUT / name, arcname=name, filter=ordinary)
    return path


def main():
    shown, size = write_folder()
    pages, same = compile_alone(shown)
    length, comments = metadata(pages)
    path = archive(shown)
    print(f"wrote {OUT / 'paper.tex'} ({(OUT / 'paper.tex').stat().st_size / 1e3:.0f} kB) and {len(shown)} figures ({size / 1e6:.1f} MB)")
    print(f"compiled alone: {pages} pages; text equal to report/paper.pdf: " + ("yes" if same else "not compared, pdftotext is not installed"))
    print(f"abstract for the form: {length} characters; comments: {comments}")
    print(f"archive to upload: {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
