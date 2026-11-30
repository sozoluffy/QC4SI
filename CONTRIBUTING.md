# Contributing

This list is deliberately short. It is meant to be the set of works a researcher
entering quantum computing for Earth observation or climate modeling should
actually read, not a census of everything published.

## What gets in

A work is listed if it meets at least one of these:

1. **Origin.** It introduced the algorithm, model, encoding, or formulation that
   later work builds on (HHL, quantum kernels, Carleman linearization, QUBO
   feature selection, …).
2. **First demonstration.** It was the first to apply an approach to real Earth
   observation or weather/climate data, or the first to run it on quantum
   hardware at a meaningful scale.
3. **Limit.** It proved, or showed convincingly, what does *not* work: barren
   plateaus, dequantization, input/output bottlenecks, chaos and nonlinearity
   bounds, fair classical baselines.
4. **Map.** It is a review, perspective, roadmap, or agency study that the
   community uses to orient itself.
5. **Infrastructure.** It is a dataset, benchmark, or software package that
   most of the listed work depends on.

## What stays out

- A new ansatz, encoding, or hybrid architecture evaluated on a small subset of
  a standard dataset, with a marginal accuracy change and no new idea.
- Simulator-only results that restate an existing method on a different scene.
- Papers whose main claim is "quantum advantage" without a tuned classical
  baseline at equal parameter count and equal preprocessing.
- Anything without a stable identifier (arXiv ID, DOI, or an institutional
  report URL).

When two papers make the same point, the earlier or the more rigorous one is
kept and the other is dropped.

## Entry format

```markdown
- **Title in sentence case** — First Author, Second Author, et al. *Venue*, Year.
  [arXiv:2101.00001](https://arxiv.org/abs/2101.00001) · [doi](https://doi.org/10.1000/xyz) — One sentence saying what the work established.
```

- List up to four authors, then "et al."
- Give the arXiv link when one exists, plus the DOI of the published version.
- The annotation states what the work *established*. No adjectives such as
  "novel" or "promising".
- A DOI containing parentheses must be percent-encoded (`%28`, `%29`).
- If the preprint and the published version have different titles, list the
  published title and give the preprint title in double quotes in the
  annotation.

## Before opening a pull request

Run the reference checker. It resolves every arXiv ID and DOI and compares the
registered title and first author with the entry in the list:

```bash
python3 scripts/check_refs.py README.md --bib references.bib
```

It must finish with `all identifiers resolve and match their titles`. The
`--bib` flag regenerates `references.bib` from registry metadata, so the BibTeX
file is never edited by hand.

In the pull request description, say which of the five criteria the work meets
and, if it displaces an existing entry, which one.
