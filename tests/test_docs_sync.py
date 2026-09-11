"""The documentation is checked against the code, not proofread against it.

Three claims, in increasing order of strength.

1. Every public name is mentioned somewhere in the docs.
2. Every ``ng.<name>`` the docs mention actually exists.
3. **Every Python example in the docs runs.**

The third is the one that matters, and it is the reason this file exists: the
API page went through a redesign describing methods that had been renamed and
result accessors that had been replaced, and every word of it read plausibly.
Prose cannot be kept in sync by intention. The blocks of one page share a
namespace and run in order, so a page reads as one script.

``docs/from-qmeq/`` is excluded throughout: it is another project's
documentation, kept for reference, and it documents another project's API.
"""
from __future__ import annotations

import importlib.util
import re
import textwrap
from pathlib import Path

import pytest

import qmeqng

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXCLUDED = DOCS / "from-qmeq"

# A fenced block whose language tag is exactly "python". Blocks tagged
# otherwise, or untagged, are prose samples (a citation comment, a shell line)
# and are not executed.
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)

# "ng.Something" or "qmeqng.Something" -- only the first dotted component, since
# that is the only one this package's namespace is responsible for.
QUALIFIED = re.compile(r"\b(?:ng|qmeqng)\.([A-Za-z_][A-Za-z0-9_]*)")

# Public names that are legitimately not worth prose. Each is reachable and
# tested; naming them here is a decision, not an omission.
UNDOCUMENTED_BY_DESIGN = {
    # Raised, not called. Their messages are the documentation.
    "BasisTooLargeError",
    "MethodError",
    "SystemError",
    # Internals a user may need when writing a kernel, documented by docstring
    # in the module that defines them rather than on the API page.
    "Kernel",
    "PairBasis",
    "Operator",
    "spin_orbital_names",
    "__version__",
}


def _is_submodule(name: str) -> bool:
    """``qmeqng.compat`` is real but is not re-exported, and should not be.

    Importing it is the whole point: the migration helper is opt-in, so it does
    not appear in ``__all__`` and ``hasattr`` says nothing until someone has
    imported it.
    """
    return importlib.util.find_spec(f"qmeqng.{name}") is not None


def pages() -> list[Path]:
    return sorted(
        path for path in DOCS.rglob("*.md")
        if EXCLUDED not in path.parents and path.parent != EXCLUDED
    )


def blocks(page: Path) -> list[str]:
    return PYTHON_BLOCK.findall(page.read_text())


def test_there_are_pages_and_they_have_examples():
    """A guard on the guards: a broken regex would pass everything below."""
    found = pages()
    assert len(found) >= 3, [path.name for path in found]
    assert sum(len(blocks(page)) for page in found) >= 5


@pytest.mark.parametrize(
    "page", pages(), ids=lambda path: path.relative_to(DOCS).as_posix()
)
def test_every_documented_example_runs(page):
    """Execute the page's Python blocks in order, in one namespace.

    Failures are reported with the block's own source, because a traceback into
    an ``exec`` string is otherwise unreadable.
    """
    namespace: dict[str, object] = {}
    for number, source in enumerate(blocks(page), start=1):
        try:
            exec(compile(source, f"{page.name}#{number}", "exec"), namespace)
        except Exception as error:  # noqa: BLE001 -- re-raised with context
            raise AssertionError(
                f"{page.relative_to(ROOT)} block {number} failed: "
                f"{type(error).__name__}: {error}\n\n{source}"
            ) from error


@pytest.mark.parametrize(
    "page", pages(), ids=lambda path: path.relative_to(DOCS).as_posix()
)
def test_every_qualified_name_in_the_docs_exists(page):
    """``ng.Foo`` in prose or in code must resolve on the package."""
    missing = sorted({
        name for name in QUALIFIED.findall(page.read_text())
        if not hasattr(qmeqng, name) and not _is_submodule(name)
    })
    assert not missing, (
        f"{page.relative_to(ROOT)} names {missing}, which the package does not "
        "export"
    )


# A reStructuredText literal block: a line ending in "::", then an indented
# run. The package docstring uses these, and it is the most-read documentation
# in the repository, so it is checked the same way the Markdown pages are.
LITERAL_BLOCK = re.compile(r"::\n\n((?:(?: {4}.*)?\n)+)")


def test_the_package_docstring_examples_run():
    """``help(qmeqng)`` is documentation too, and it can rot the same way.

    It did: its headline example built a four-site spinful chain, which is
    eight modes and 12870 same-charge pairs -- past the basis wall, so the
    first thing a reader would have copied could not run at all.
    """
    blocks = [
        textwrap.dedent(block)
        for block in LITERAL_BLOCK.findall(qmeqng.__doc__ or "")
    ]
    assert len(blocks) >= 2, "the two-layer examples are gone from __init__"
    namespace: dict[str, object] = {}
    for number, source in enumerate(blocks, start=1):
        try:
            exec(compile(source, f"qmeqng.__doc__#{number}", "exec"), namespace)
        except Exception as error:  # noqa: BLE001 -- re-raised with context
            raise AssertionError(
                f"qmeqng.__doc__ block {number} failed: "
                f"{type(error).__name__}: {error}\n\n{source}"
            ) from error


def test_every_public_name_is_documented():
    """Everything in ``__all__`` is mentioned by some page.

    A weak check -- a table row satisfies it -- and that is the intent: it
    catches a name added to the API and never written down, which is how the
    high-level layer went undocumented while the low-level one was described in
    detail.
    """
    text = "\n".join(page.read_text() for page in pages())
    missing = sorted(
        name for name in qmeqng.__all__
        if name not in UNDOCUMENTED_BY_DESIGN
        and not re.search(rf"\b{re.escape(name)}\b", text)
    )
    assert not missing, f"public but undocumented: {missing}"


def test_the_exemption_list_does_not_outlive_its_names():
    """An exemption for a name that no longer exists hides the next one."""
    stale = sorted(
        name for name in UNDOCUMENTED_BY_DESIGN
        if name not in qmeqng.__all__
    )
    assert not stale, f"exempted but no longer public: {stale}"


def test_both_layers_are_described_on_the_api_page():
    """The two layers are the thing users most need told apart.

    Ground truth is which module a name comes from, not a heading: the
    high-level layer is ``hubbard`` and ``leads``, the low-level layer is
    ``fockspace``, ``kernel`` and ``system``. Every name of both must appear on
    the API page, so a new model helper cannot be added without the page that
    distinguishes the layers gaining it too.
    """
    text = (DOCS / "api.md").read_text()
    layers = {
        "high level": ("qmeqng.hubbard", "qmeqng.leads"),
        "low level": ("qmeqng.fockspace", "qmeqng.kernel", "qmeqng.system"),
    }
    for layer, modules in layers.items():
        names = [
            name for name in qmeqng.__all__
            if name not in UNDOCUMENTED_BY_DESIGN
            and getattr(getattr(qmeqng, name, None), "__module__", "") in modules
        ]
        assert names, f"no {layer} names found; the module split moved"
        missing = [
            name for name in names
            if not re.search(rf"\b{re.escape(name)}\b", text)
        ]
        assert not missing, f"{layer} names missing from docs/api.md: {missing}"


def test_every_method_has_a_validity_section():
    """Each method is named on the methods page, with a domain or a failure.

    The page exists to say where each approximation stops being right; a method
    listed with only its formula is the omission this catches.
    """
    text = (DOCS / "methods.md").read_text()
    for method in ("RTD1", "RTD2", "Redfield", "Davies", "ULE"):
        assert re.search(rf"^#+ .*`{method}`", text, re.MULTILINE), method
    for word in ("Valid", "Fails", "domain"):
        assert word in text, word
