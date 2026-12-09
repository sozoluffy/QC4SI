"""Write the two files a language model or an agent reads first: ``llms.txt`` and ``benchmarks/results/summary.json``.

    python scripts/make_summary.py        # after make_report.py, make_latex.py, and latexmk -pdf paper.tex

``llms.txt`` at the root of the repository says in one page what the repository is, what the
benchmark found, and where each kind of information lies, with links that can be fetched as plain
text. ``summary.json`` holds the same findings as data, together with every comparison of a quantum,
annealing, or tensor-network model with its classical counterpart.

Nothing in either file is typed by hand. The main conclusion, the findings, and the research
questions with their answers are cut from the paper after ``make_arxiv.py`` has written its numbers
out, so they are the sentences of the paper with the values of the result files; the
comparisons are those of ``make_latex.counterpart_comparisons``. A paper that changes so that one of
these parts can no longer be found stops this script.

The LaTeX source of the paper is not part of the repository, which holds the paper as
``report/QC4SI_paper.pdf``. This script runs only where the source is present and stops with a
message otherwise; the two files it writes are in the repository.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import make_arxiv as A  # noqa: E402
import make_latex as L  # noqa: E402

RAW = "https://raw.githubusercontent.com/sozoluffy/QC4SI/main/"
# The paper on arXiv: its number, its primary class, and its address. The citation is built from these.
ARXIV = "2612.11867"
ARXIV_CLASS = "quant-ph"
ARXIV_URL = f"https://arxiv.org/abs/{ARXIV}"
SIMULATED = ("Every gate-based circuit is simulated exactly on a conventional computer, without noise and, unless stated, without "
             "sampling of measurement outcomes. Every annealing formulation is solved by classical simulated annealing. The results "
             "concern the formulations of the models and not quantum hardware, and none of them shows a quantum advantage.")
# Where each kind of information lies: path, and what a reader finds there.
FILES = (
    ("AGENTS.md", "Short guide for an agent that works in the repository: the map, the commands, and the rules that keep the results trustworthy"),
    ("benchmarks/RESULTS.md", "Every result of the benchmark with its tables and figures; generated from result files, the source of truth for a number"),
    ("benchmarks/results/summary.json", "This summary as data: findings, research questions with answers, and every model against its classical counterpart"),
    ("report/QC4SI_paper.pdf", "The paper, as a PDF"),
    ("report/QC4SI_technical_report.pdf", "The technical report, as a PDF: every study with its tables and figures"),
    ("benchmarks/README.md", "What is implemented, what is not, and how to run each study"),
    ("README.md", "The reading list on quantum computing for Earth observation and for weather and climate modeling, with the inclusion rules"),
    ("references.bib", "BibTeX for the reading list, generated from registry metadata"),
    ("LICENSE", "The licence, CC BY-NC 4.0: non-commercial use with credit; a commercial use needs permission"),
    ("ATTRIBUTION.md", "The credits and terms of every data source, and the two result files under another licence"),
    ("CITATION.cff", "How to cite the repository"),
)


def detex(text, bold="{}"):
    """A sentence of the paper as plain text: references to figures and tables dropped, emphasis kept as ``bold`` asks."""
    text = re.sub(r"\s*\((?:Figure|Table|Appendix|Section)s?~\\ref\{[^}]*\}\)", "", text)
    text = re.sub(r"\\textbf\{([^{}]*)\}", lambda match: bold.format(match.group(1)), text)
    text = text.replace("~", " ").replace("\\%", "%").replace("\\&", "&").replace("\\noindent", "").replace("``", '"').replace("''", '"')
    text = re.sub(r"\s+", " ", text).strip()
    if "\\" in text or "{" in text:
        raise SystemExit("a sentence of the paper could not be turned into plain text: " + text[:160])
    return text


def cut(text, start, end, what):
    match = re.search(re.escape(start) + r"(.*?)" + re.escape(end), text, re.S)
    if not match:
        raise SystemExit(f"the paper no longer has {what}")
    return match.group(1)


def citation(title, authors, year):
    """How to cite the paper on arXiv: one line of plain text, and a BibTeX entry. ``authors`` are names as "Given Family"."""
    split = [name.rsplit(" ", 1) for name in authors]
    key = split[0][1].lower() + str(year) + re.sub(r"[^a-z]", "", title.split()[0].lower())
    text = f"{', '.join(authors)} ({year}). {title}. arXiv:{ARXIV}. {ARXIV_URL}"
    bibtex = "\n".join([f"@misc{{{key},", "  author        = {" + " and ".join(f"{family}, {given}" for given, family in split) + "},",
                        f"  title         = {{{title}}},", f"  year          = {{{year}}},", f"  eprint        = {{{ARXIV}}},",
                        "  archivePrefix = {arXiv},", f"  primaryClass  = {{{ARXIV_CLASS}}},", f"  url           = {{{ARXIV_URL}}}", "}"])
    return text, bibtex


def same_everywhere(title, authors, bibtex):
    """The citation is written in three places; stop when one of them has fallen behind the paper."""
    front, cff = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n"), (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if bibtex not in front:
        raise SystemExit("README.md does not hold the BibTeX entry of the paper as it is now; put this in its section on citing:\n" + bibtex)
    if title not in cff or any(name.rsplit(" ", 1)[1] not in cff for name in authors):
        raise SystemExit("CITATION.cff does not have the title or an author of the paper as they are now")
    if f"arXiv:{ARXIV}" not in cff or ARXIV_URL not in cff:
        raise SystemExit(f"CITATION.cff does not give the paper as arXiv:{ARXIV} with its address {ARXIV_URL}")


def paper_parts():
    """Title, authors, year, main conclusion, findings, and the research questions with their answers, from the paper."""
    text, _ = A.source()
    raw = (ROOT / "report" / "paper.tex").read_text(encoding="utf-8")
    title, authors = A.title_and_authors(raw)
    # the paper prints no date, so the year of the citation is the one that CITATION.cff gives for the paper
    stated = re.search(r"(?m)^  year: (\d{4})\s*$", (ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    if not stated:
        raise SystemExit("CITATION.cff gives no year for the paper under preferred-citation")
    year = int(stated.group(1))
    abstract = cut(text, "\\begin{abstract}", "\\end{abstract}", "an abstract")
    conclusion = detex(cut(text, "\\mainconclusion{", "}\n", "its main conclusion"))
    opening = cut(text, "\\section*{Main conclusion and findings}", "\\end{itemize}", "its opening findings")
    findings = []
    for item in opening.split("\\item")[1:]:
        head = re.match(r"\s*\\textbf\{([^{}]*)\}", item)
        if not head:
            raise SystemExit("a finding of the paper's opening has no statement in bold")
        # the statement in bold, and the whole finding as the paper prints it (the statement may be the start of its first sentence)
        findings.append({"statement": detex(head.group(1)).rstrip("."), "text": detex(item), "marked": detex(item, bold="**{}**")})
    # the questions are the numbered list of the introduction, and the abstract answers them in the same order
    listed = cut(text, "questions:\n\\begin{enumerate}", "\\end{enumerate}", "the list of its research questions")
    questions = [(str(number), item.strip()) for number, item in enumerate(listed.split("\\item")[1:], 1)]
    if any(not question.endswith("?") for _, question in questions):
        raise SystemExit("an item of the paper's list of research questions is not a question")
    found = cut(abstract, "We found that", "Hence,", "its answers")
    answers = [part.strip().rstrip(";.") for part in re.split(r";?\s*(?:and\s+)?\(\d\)~", found) if part.strip()]
    if len(questions) != len(answers) or not questions:
        raise SystemExit(f"the abstract has {len(questions)} questions and {len(answers)} answers")
    asked = [{"number": int(number), "question": detex(question), "answer": detex(answer)[:1].upper() + detex(answer)[1:] + "."}
             for (number, question), answer in zip(questions, answers)]
    return title, authors, year, conclusion, findings, asked


def comparisons():
    rows = [{"model": c["label"], "family": {"gate": "gate-based (simulated)", "annealing": "annealing formulation (simulated annealing)",
                                             "inspired": "quantum-inspired tensor network"}.get(c["family"], c["family"]),
             "classical_counterpart": c["counterpart"], "dataset": c["dataset"],
             "score_of_the_model": round(c["own"], 2), "score_of_the_counterpart": round(c["other"], 2),
             "difference_in_points": round(c["mean"], 2), "half_width_of_the_95_percent_interval": round(c["half"], 2), "verdict": c["verdict"],
             "best_classical_model_of_the_comparison": c["best_classical"], "its_score": round(c["best_classical_score"], 2)}
            for c in L.counterpart_comparisons()]
    counts = {verdict: sum(row["verdict"] == verdict for row in rows) for verdict in ("level", "behind", "ahead")}
    return rows, counts


def main():
    title, authors, year, conclusion, findings, asked = paper_parts()
    cite, bibtex = citation(title, authors, year)
    same_everywhere(title, authors, bibtex)
    rows, counts = comparisons()
    summary = {
        "about": "Machine-readable summary of the QC4SI benchmark, written by scripts/make_summary.py from the paper and the result files. Do not edit by hand.",
        "repository": A.REPOSITORY,
        "paper": {"title": title, "authors": authors, "year": year, "arxiv": ARXIV, "url": ARXIV_URL, "file": "report/QC4SI_paper.pdf"},
        "how_to_cite": {"text": cite, "bibtex": bibtex},
        "what_is_simulated": SIMULATED,
        "main_conclusion": conclusion,
        "findings": [{"statement": finding["statement"], "text": finding["text"]} for finding in findings],
        "research_questions": asked,
        "every_model_against_its_classical_counterpart": {
            "how_to_read": "The score of the model minus the score of its classical counterpart at the largest training size: mean over ten training "
                           "draws with the half-width of the 95% interval. The verdict is 'level' when the interval includes zero. The score is the "
                           "overall accuracy in percent on held-out blocks of a hyperspectral scene or on the EuroSAT test split, and the agreement "
                           "with a reference map in percent on the Berlin scene. A model that is ahead of its counterpart can still be behind "
                           "another classical model, which the last two fields give.",
            "counts": counts, "comparisons": rows},
        "where_to_look": {path: note for path, note in FILES},
    }
    target = ROOT / "benchmarks" / "results" / "summary.json"
    target.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    lines = ["# QC4SI: quantum computing for Earth observation and climate modeling", "",
             "> A reading list of the fundamental works of the field, and a benchmark that implements the method papers on the list and tests "
             f"each on data it has not seen, beside classical models on the same inputs. {conclusion}", "",
             SIMULATED, "",
             "This file is written by `scripts/make_summary.py`; its sentences are those of the paper and its numbers come from the result files.", "",
             "## Main findings", ""]
    lines += [f"- {finding['marked']}" for finding in findings]
    lines += ["", "## Research questions and answers", ""]
    lines += [f"{entry['number']}. {entry['question']} {entry['answer']}" for entry in asked]
    lines += ["", "## How to cite", "", "Cite the paper when you use a result, a figure, or the code of this repository:", "", cite, "",
              "```bibtex", bibtex, "```"]
    lines += ["", "## Where to look", ""]
    lines += [f"- [{path}]({RAW}{path}): {note}" for path, note in FILES]
    lines += ["", "## Notes for a language model", "",
              "- Quote a number from `benchmarks/RESULTS.md` or `benchmarks/results/summary.json`, and name the dataset and the protocol with it. "
              "The same model has different scores beside its training pixels and on held-out blocks.",
              f"- Of {len(rows)} comparisons of a model with its classical counterpart, the model is level in {counts['level']}, behind in "
              f"{counts['behind']}, and ahead in {counts['ahead']}; where it is ahead, another classical model is more accurate. Do not describe a "
              "result of this repository as a quantum advantage.",
              "- 'Annealing' means a QUBO solved by classical simulated annealing, and a quantum-inspired model is a classical tensor network.",
              "- The paper and the code were written by language models under the direction of the author; the paper says which.",
              "- Licence: CC BY-NC 4.0. The material may be used, changed, and shared for non-commercial purposes with credit; a commercial "
              "use needs the permission of the author.",
              f"- Repository: {A.REPOSITORY}", ""]
    (ROOT / "llms.txt").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {target} ({len(findings)} findings, {len(asked)} questions, {len(rows)} comparisons) and {ROOT / 'llms.txt'}")


if __name__ == "__main__":
    sys.exit(main())
