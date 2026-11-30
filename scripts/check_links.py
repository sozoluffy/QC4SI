#!/usr/bin/env python3
"""Check the links between the Markdown files of this repository.

    python3 scripts/check_links.py

Every relative link and image in every tracked Markdown file must point to a file
that exists, and every ``#anchor`` must match a heading of the file it points
into (anchors are formed the way GitHub forms them). Links to other sites are
not opened; ``scripts/check_refs.py`` checks the identifiers of the reading list.
Exits with status 1 if anything is broken.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^(```|~~~)")


def markdown_files():
    """Markdown files that git tracks or would add (ignored files are skipped, and so is a tracked file that was deleted)."""
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.split("\n")
    return sorted(ROOT / name for name in listed if name and (ROOT / name).exists())


def prose(text):
    """The lines of a Markdown file outside fenced code blocks."""
    inside = False
    for line in text.splitlines():
        if FENCE.match(line.strip()):
            inside = not inside
            continue
        if not inside:
            yield line


def anchors(path):
    """The anchors GitHub gives the headings of a file; repeated headings get -1, -2, ..."""
    seen, out = {}, set()
    for line in prose(path.read_text(encoding="utf-8")):
        match = re.match(r"^#{1,6}\s+(.*?)\s*#*$", line)
        if not match:
            continue
        title = re.sub(r"`([^`]*)`", r"\1", match.group(1))
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)  # a link in a heading contributes its text
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        out.add(slug if count == 0 else f"{slug}-{count}")
    return out


def main():
    problems, checked = [], 0
    known = {}
    for path in markdown_files():
        for number, line in enumerate(prose(path.read_text(encoding="utf-8")), start=1):
            for target in LINK.findall(re.sub(r"`[^`]*`", "", line)):
                if re.match(r"^[a-z][a-z0-9+.-]*:", target):  # http:, https:, mailto:, ...
                    continue
                checked += 1
                file_part, _, anchor = target.partition("#")
                destination = path if not file_part else (path.parent / file_part).resolve()
                where = f"{path.relative_to(ROOT)}: {target}"
                if not destination.exists():
                    problems.append(f"{where}  (no such file)")
                elif anchor and destination.suffix == ".md":
                    if destination not in known:
                        known[destination] = anchors(destination)
                    if anchor.lower() not in known[destination]:
                        problems.append(f"{where}  (no such heading)")
    for problem in problems:
        print("BROKEN", problem)
    print(f"{checked} relative links checked in {len(markdown_files())} files, {len(problems)} broken")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
