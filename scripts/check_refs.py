#!/usr/bin/env python3
"""Verify every arXiv ID and DOI cited in a Markdown list, and optionally
regenerate the BibTeX file from the registries' own metadata.

Each list entry is expected to look like

    - **Title of the paper** — Authors. *Venue*, Year.
      [arXiv:2101.00001](https://arxiv.org/abs/2101.00001) · [doi](https://doi.org/10.1000/xyz) — note.

For every entry the script asks arXiv / Crossref / DataCite for the record
behind each identifier and compares the registered title and authors with the
bold title and first author in the list. An identifier that does not resolve,
or that resolves to a different paper, is reported. When a preprint and its
published version carry different titles, put the other title in double quotes
in the annotation and it is accepted too.

    python scripts/check_refs.py README.md
    python scripts/check_refs.py README.md --bib references.bib

Standard library only. No API keys.
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = "qc4eo-refcheck/1.0 (reference list link checker)"
ARXIV_RE = re.compile(
    r"arxiv\.org/abs/((?:\d{4}\.\d{4,5})|(?:[a-z\-]+(?:\.[A-Z]{2})?/\d{7}))", re.I
)
DOI_RE = re.compile(r"doi\.org/(10\.\d{4,9}/[^\s\]<>]+?)\)(?=[\s.,;·—-]|$)", re.I)
ENTRY_RE = re.compile(r"^\s*[-*] \*\*(.+?)\*\*")
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def fetch(url: str, accept: str = "application/json", tries: int = 3) -> bytes | None:
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            time.sleep(2 + 3 * attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 + 3 * attempt)
    return None


def norm(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def squash(text: str) -> str:
    return norm(text).replace(" ", "")


def same_title(listed: list[str], registered: str) -> bool:
    b = norm(registered)
    for title in listed:
        a = norm(title)
        if not a or not b:
            continue
        if a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.85:
            return True
    return False


def parse_entries(path: str) -> list[dict]:
    entries, current = [], None
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            match = ENTRY_RE.match(line)
            if match:
                title = re.sub(r"\[(.+?)\]\([^)]*\)", r"\1", match.group(1))
                current = {"title": title, "line": lineno, "text": line}
                entries.append(current)
            elif current is not None and line.startswith((" ", "\t")) and line.strip():
                current["text"] += line
            else:
                current = None
    for entry in entries:
        # A preprint and its published version sometimes carry different titles.
        # Any double-quoted title in the entry is accepted as an alternative.
        entry["titles"] = [entry["title"]] + re.findall(r'["“]([^"”]{15,})["”]', entry["text"])
        byline = re.search(r"\*\* — (.+)", entry["text"].split("\n")[0])
        first = re.split(r",|\.\s+\*|\.\s+(?=arXiv|PhD|TechRxiv|[A-Z]\w+ University Press|Springer)",
                         byline.group(1))[0] if byline else ""
        entry["family"] = squash(first.split()[-1]) if first.split() else ""
        entry["arxiv"] = list(dict.fromkeys(ARXIV_RE.findall(entry["text"])))
        entry["doi"] = list(
            dict.fromkeys(urllib.parse.unquote(d) for d in DOI_RE.findall(entry["text"]))
        )
    return [e for e in entries if e["arxiv"] or e["doi"]]


def arxiv_records(ids: list[str]) -> dict[str, dict]:
    records = {}
    for start in range(0, len(ids), 40):
        chunk = ids[start : start + 40]
        url = "https://export.arxiv.org/api/query?max_results=%d&id_list=%s" % (
            len(chunk),
            ",".join(chunk),
        )
        raw = fetch(url, accept="application/atom+xml")
        if raw:
            for item in ET.fromstring(raw).findall("a:entry", ATOM):
                ident = item.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1]
                ident = re.sub(r"v\d+$", "", ident)
                title = " ".join(item.findtext("a:title", "", ATOM).split())
                if not title or title == "Error":
                    continue
                cat = item.find("x:primary_category", ATOM)
                records[ident.lower()] = {
                    "title": title,
                    "authors": [
                        a.findtext("a:name", "", ATOM) for a in item.findall("a:author", ATOM)
                    ],
                    "year": item.findtext("a:published", "", ATOM)[:4],
                    "class": cat.get("term") if cat is not None else "",
                }
        time.sleep(3)  # arXiv asks for at most one request every three seconds
    return records


def doi_record(doi: str) -> dict | None:
    quoted = urllib.parse.quote(doi, safe="/")
    raw = fetch("https://api.crossref.org/works/" + quoted)
    if raw:
        msg = json.loads(raw)["message"]
        issued = None
        for field in ("published-print", "published", "issued"):  # prefer the volume year
            issued = issued or (msg.get(field, {}).get("date-parts") or [[None]])[0][0]
        return {
            "title": " ".join((msg.get("title") or [""])[0].split()),
            "authors": [
                (a.get("family", a.get("name", "")), a.get("given", ""))
                for a in msg.get("author", [])
            ],
            "year": str(issued or ""),
            "type": msg.get("type", ""),
            "container": (msg.get("container-title") or [""])[0],
            "volume": msg.get("volume", ""),
            "number": msg.get("issue", ""),
            "pages": msg.get("page", msg.get("article-number", "")),
            "publisher": msg.get("publisher", ""),
        }
    raw = fetch("https://api.datacite.org/dois/" + quoted)
    if raw:
        attrs = json.loads(raw)["data"]["attributes"]
        return {
            "title": " ".join((attrs.get("titles") or [{}])[0].get("title", "").split()),
            "authors": [
                (c.get("familyName") or c.get("name", ""), c.get("givenName", ""))
                for c in attrs.get("creators", [])
            ],
            "year": str(attrs.get("publicationYear") or ""),
            "type": "misc",
            "container": attrs["publisher"].get("name", "") if isinstance(attrs.get("publisher"), dict)
            else attrs.get("publisher") or "",
            "volume": "",
            "number": "",
            "pages": "",
            "publisher": "",
        }
    return None


def tex(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return re.sub(r"([&%#_])", r"\\\1", text)


def bib_key(family: str, year: str, title: str, used: set[str]) -> str:
    stop = {"a", "an", "the", "on", "of", "in", "for", "and", "to", "with", "is", "does"}
    words = [w for w in norm(title).split() if w not in stop]
    base = "%s%s%s" % (norm(family).replace(" ", "") or "anon", year, words[0] if words else "")
    key, suffix = base, ord("b")
    while key in used:
        key, suffix = base + chr(suffix), suffix + 1
    used.add(key)
    return key


def bib_from_doi(doi: str, rec: dict, arxiv_id: str | None, used: set[str]) -> str:
    kind = {
        "journal-article": "article",
        "proceedings-article": "inproceedings",
        "book": "book",
        "monograph": "book",
        "book-chapter": "incollection",
    }.get(rec["type"], "misc")
    family = rec["authors"][0][0] if rec["authors"] else ""
    if rec["authors"] and not rec["authors"][0][1]:  # a collaboration, not a person
        family = family.split()[0]
    # People are "Family, Given"; a collaboration name is braced so BibTeX keeps it whole.
    names = [", ".join(a) if a[1] else "{%s}" % a[0] for a in rec["authors"]]
    if len(names) > 10:
        names = names[:10] + ["others"]
    container = {"article": "journal", "book": "", "misc": "howpublished"}.get(kind, "booktitle")
    fields = [
        ("author", " and ".join(names)),
        ("title", "{%s}" % tex(rec["title"])),
        (container, tex(rec["container"])),
        ("volume", rec["volume"]),
        ("number", rec["number"]),
        ("pages", rec["pages"].replace("-", "--") if rec["pages"] else ""),
        ("publisher", tex(rec["publisher"]) if kind in ("book", "incollection") else ""),
        ("year", rec["year"]),
        ("doi", doi),
        ("eprint", arxiv_id or ""),
        ("archivePrefix", "arXiv" if arxiv_id else ""),
    ]
    body = ",\n".join("  %s = {%s}" % (k, v) for k, v in fields if k and v)
    return "@%s{%s,\n%s\n}\n" % (kind, bib_key(family, rec["year"], rec["title"], used), body)


def bib_from_arxiv(ident: str, rec: dict, used: set[str]) -> str:
    family = rec["authors"][0].split()[-1] if rec["authors"] else ""
    names = rec["authors"][:10] + ["others"] if len(rec["authors"]) > 10 else rec["authors"]
    fields = [
        ("author", " and ".join(names)),
        ("title", "{%s}" % tex(rec["title"])),
        ("year", rec["year"]),
        ("eprint", ident),
        ("archivePrefix", "arXiv"),
        ("primaryClass", rec["class"]),
    ]
    body = ",\n".join("  %s = {%s}" % (k, v) for k, v in fields if v)
    return "@misc{%s,\n%s\n}\n" % (bib_key(family, rec["year"], rec["title"], used), body)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("markdown", nargs="+", help="Markdown file(s) to check")
    parser.add_argument("--bib", help="write a BibTeX file built from registry metadata")
    args = parser.parse_args()

    entries = [e for path in args.markdown for e in parse_entries(path)]
    all_arxiv = list(dict.fromkeys(i.lower() for e in entries for i in e["arxiv"]))
    print("%d entries, %d arXiv IDs, %d DOIs" % (
        len(entries), len(all_arxiv), len({d for e in entries for d in e["doi"]})), file=sys.stderr)
    arxiv = arxiv_records(all_arxiv)

    problems, bib, used, seen = [], [], set(), set()
    for entry in entries:
        where = "line %d: %s" % (entry["line"], entry["title"])
        doi_rec, registered_authors = None, ""
        for ident in entry["arxiv"]:
            rec = arxiv.get(ident.lower())
            if rec is None:
                problems.append("%s\n    arXiv:%s did not resolve" % (where, ident))
            elif not same_title(entry["titles"], rec["title"]):
                problems.append("%s\n    arXiv:%s is \"%s\"" % (where, ident, rec["title"]))
            else:
                registered_authors += squash(" ".join(rec["authors"]))
        for doi in entry["doi"]:
            rec = doi_record(doi)
            time.sleep(0.2)
            if rec is None:
                problems.append("%s\n    doi:%s did not resolve" % (where, doi))
            elif not same_title(entry["titles"], rec["title"]):
                problems.append("%s\n    doi:%s is \"%s\"" % (where, doi, rec["title"]))
            else:
                doi_rec = doi_rec or (doi, rec)
                registered_authors += squash(" ".join(" ".join(a) for a in rec["authors"]))
        if entry["family"] and registered_authors and entry["family"] not in registered_authors:
            problems.append("%s\n    first author \"%s\" is not among the registered authors"
                            % (where, entry["family"]))
        if args.bib:
            ident = entry["arxiv"][0] if entry["arxiv"] else None
            tag = (doi_rec[0] if doi_rec else ident or "").lower()
            if not tag or tag in seen:
                continue
            seen.add(tag)
            if doi_rec:
                bib.append(bib_from_doi(doi_rec[0], doi_rec[1], ident, used))
            elif ident and ident.lower() in arxiv:
                bib.append(bib_from_arxiv(ident, arxiv[ident.lower()], used))

    if args.bib:
        with open(args.bib, "w", encoding="utf-8") as handle:
            handle.write("% Generated by scripts/check_refs.py from arXiv / Crossref / DataCite metadata.\n")
            handle.write("% Do not edit by hand: fix the entry in the Markdown list and regenerate.\n\n")
            handle.write("\n".join(bib))
        print("wrote %d BibTeX entries to %s" % (len(bib), args.bib), file=sys.stderr)

    if problems:
        print("\n%d problem(s):\n" % len(problems))
        print("\n".join(problems))
        return 1
    print("all identifiers resolve and match their titles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
