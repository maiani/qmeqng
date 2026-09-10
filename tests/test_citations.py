"""Guard the ``[explainer:label]`` citations against a rotted derivation note.

The derivations live in ``qmeq-explainer``, a LaTeX note kept in a sibling
checkout rather than in this repository. Code cites it by LaTeX label instead
of equation or section number precisely because labels survive edits that
renumber everything after them (see ``docs/references.md``); that guarantee
is only real if something checks that every cited label still exists. This
module is that check -- it does not touch the note's mathematical content,
only whether the citation graph between this codebase and the note is intact.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
DOCS_DIR = ROOT / "docs"
# The inherited QmeQ material is a separate project's documentation, copied
# verbatim; it does not use this project's citation convention and is not
# part of this codebase's citation graph.
DOCS_EXCLUDE = DOCS_DIR / "from-qmeq"

# A sibling checkout next to this repository, not a packaged dependency: the
# note is authored and versioned on its own, so its absence (e.g. a checkout
# that only has qmeq-ng) must skip this module rather than fail it.
EXPLAINER_ROOT = ROOT.parent / "qmeq-explainer"
EXPLAINER_SECTIONS = EXPLAINER_ROOT / "sections"
EXPLAINER_MAIN = EXPLAINER_ROOT / "main.tex"
EXPLAINER_PRESENT = EXPLAINER_SECTIONS.is_dir() and EXPLAINER_MAIN.is_file()

# Labels are LaTeX \label{...} keys, which this project's convention limits to
# a "part:kind" or "kind:name" shape, e.g. "eq:Wfinal", "sec:rtdrules".
CITATION_RE = re.compile(r"\[explainer:([A-Za-z0-9:_-]+)\]")
LABEL_RE = re.compile(r"\\label\{([A-Za-z0-9:_-]+)\}")

MIN_CITATION_COUNT = 20


def _citing_files() -> list[Path]:
    """Every file this project's citation convention applies to.

    ``docs/from-qmeq`` is excluded because it is copied QmeQ material with
    its own (different) citation convention, not code or docs written here.
    """
    py_files = sorted(SRC_DIR.rglob("*.py"))
    md_files = [
        path
        for path in sorted(DOCS_DIR.rglob("*.md"))
        if DOCS_EXCLUDE not in path.parents
    ]
    return py_files + md_files


def _find_citations(paths: list[Path]) -> list[tuple[str, Path, int]]:
    """Every ``[explainer:label]`` citation as ``(label, file, line)``.

    Line numbers are collected, not just labels, because a list of bare
    undefined labels is not actionable -- the whole point of this test is to
    point straight at the stale citation.
    """
    citations = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in CITATION_RE.finditer(line):
                citations.append((match.group(1), path, lineno))
    return citations


def _defined_labels() -> set[str]:
    """Every ``\\label{...}`` the note defines, across all section files.

    ``main.tex`` only defines the four ``part:*`` labels, but is scanned too
    so a future label moved there is not silently missed.
    """
    tex_files = sorted(EXPLAINER_SECTIONS.glob("*.tex")) + [EXPLAINER_MAIN]
    labels: set[str] = set()
    for path in tex_files:
        text = path.read_text(encoding="utf-8")
        labels.update(LABEL_RE.findall(text))
    return labels


@pytest.mark.skipif(
    not EXPLAINER_PRESENT,
    reason=(
        "qmeq-explainer is a sibling checkout, not a dependency; "
        "clone it next to this repository to run this check"
    ),
)
def test_explainer_citations_are_defined() -> None:
    citations = _find_citations(_citing_files())

    # A regex that stops matching (e.g. after an unrelated refactor of the
    # citation syntax) would make every assertion below vacuously true;
    # this bound is what turns that into a loud failure instead.
    assert len(citations) >= MIN_CITATION_COUNT, (
        f"found only {len(citations)} [explainer:label] citations under "
        f"src/ and docs/ (excluding docs/from-qmeq); expected at least "
        f"{MIN_CITATION_COUNT}. The extraction regex may be broken."
    )

    defined = _defined_labels()
    undefined = [
        (label, path, lineno)
        for label, path, lineno in citations
        if label not in defined
    ]
    if undefined:
        lines = "\n".join(
            f"  {path.relative_to(ROOT)}:{lineno}: [explainer:{label}]"
            for label, path, lineno in undefined
        )
        raise AssertionError(
            f"{len(undefined)} citation(s) reference labels not defined in "
            f"qmeq-explainer (searched {EXPLAINER_SECTIONS} and "
            f"{EXPLAINER_MAIN}):\n{lines}\n"
            "Either the label was renamed/removed in the note and the "
            "citation must be updated, or it is a typo."
        )
