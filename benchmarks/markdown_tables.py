"""Read the Markdown that ``make_report.py`` writes: its blocks, its sections, and the cells of its tables.

Two programs need this. ``make_latex.py`` typesets ``RESULTS.md`` block by block, and both it and
``make_report.py`` quote single cells of the report's own tables: the paper's macros, and the
conclusions at the top of the report. A number that is quoted this way is a number that a table
of the report shows, with the same rounding, and a table that has gone missing stops the build.
"""
from __future__ import annotations

import re


def parse(lines):
    """The blocks of a Markdown file that uses only headings, paragraphs, bullets, images, and pipe tables."""
    blocks, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            blocks.append(("heading", level, line[level:].strip()))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([cell.strip() for cell in lines[i].strip()[1:-1].split("|")])
                i += 1
            blocks.append(("table", rows[0], rows[2:]))
        elif line.startswith("!["):
            alt, path = re.match(r"!\[(.*)\]\((.*?)\)\s*$", line).groups()
            blocks.append(("image", alt, path))
            i += 1
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:])
                i += 1
            blocks.append(("list", items))
        else:
            blocks.append(("paragraph", line))
            i += 1
    return blocks


def sections(blocks):
    """The blocks under each ``##`` heading."""
    found, title = {}, None
    for block in blocks:
        if block[0] == "heading" and block[1] <= 2:
            title = block[2]
            found[title] = []
        elif title is not None:
            found[title].append(block)
    return found


def tables(found, section, part=None, sub=None):
    """The pipe tables under one ``##`` heading, optionally under one ``###`` part and one ``####`` part of that."""
    chosen, third, fourth = [], None, None
    for block in found[section]:
        if block[0] == "heading":
            third, fourth = (block[2], None) if block[1] == 3 else (third, block[2])
        elif block[0] == "table" and part in (None, third) and sub in (None, fourth):
            chosen.append((block[1], block[2]))
    if not chosen:
        raise SystemExit(f"the report has no table under {section!r} / {part!r} / {sub!r}")
    return chosen


def cell(table, row, column):
    """The cell of the row whose first cell is ``row``, in the column headed ``column``."""
    header, rows = table
    for line in rows:
        if line[0] == row:
            return line[header.index(column)]
    raise SystemExit(f"no row {row!r} in the table with columns {header}")


def number(text):
    """The first number of a table cell: '68.5 ± 2.0' is 68.5, '45.3×' is 45.3, '>= 14.50' is 14.5."""
    return float(re.search(r"[-+]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?", text).group().replace(",", ""))
