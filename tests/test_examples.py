"""Every tutorial notebook runs, and says so when it does not.

The tutorials are the package's user-facing documentation, so a change that
breaks one is a change that breaks the documentation. Each is executed top to
bottom in a fresh kernel, and each carries ``assert`` statements on the claims
its text makes, so a notebook whose numbers drift away from its prose fails
here rather than misleading a reader.

Executing needs the ``notebooks`` extra (``pip install -e ".[notebooks]"``) and
a ``python3`` Jupyter kernel; without them those tests skip. The structural
checks below read the notebooks as JSON and run everywhere.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

# Sweeps a two-dimensional stability diagram with one solve per point.
SLOW = {"03_bias_and_gate_sweeps.ipynb"}

# A backstop against a hang, not a performance budget.
TIMEOUT = 1800


def _notebooks() -> list[str]:
    return sorted(path.name for path in EXAMPLES.glob("*.ipynb"))


def _cells(name: str) -> list[dict]:
    return json.loads((EXAMPLES / name).read_text())["cells"]


def test_the_tutorials_are_numbered_without_gaps():
    """A missing number means a tutorial was deleted rather than retired."""
    numbers = [int(name[:2]) for name in _notebooks()]
    assert numbers == list(range(1, len(numbers) + 1)), _notebooks()


@pytest.mark.parametrize("name", _notebooks())
def test_the_tutorial_is_committed_without_outputs(name):
    """Outputs are generated, not reviewed: they bloat every diff and go stale."""
    for cell in _cells(name):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None, name


def _parameters() -> list:
    return [
        pytest.param(name, marks=[pytest.mark.slow] if name in SLOW else [])
        for name in _notebooks()
    ]


@pytest.mark.parametrize("name", _parameters())
def test_the_tutorial_runs(name, tmp_path):
    pytest.importorskip("matplotlib")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    from jupyter_client.kernelspec import KernelSpecManager

    if "python3" not in KernelSpecManager().find_kernel_specs():
        pytest.skip("no 'python3' Jupyter kernel available")

    notebook = nbformat.read(EXAMPLES / name, as_version=4)
    # A temporary working directory, so that anything a tutorial writes lands
    # there rather than in the repository.
    nbclient.NotebookClient(
        notebook, timeout=TIMEOUT, kernel_name="python3",
        resources={"metadata": {"path": str(tmp_path)}},
    ).execute()
