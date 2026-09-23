"""Every tutorial notebook runs, and says so when it does not.

The tutorials are the package's user-facing documentation, so a change that
breaks one is a change that breaks the documentation. Each is executed top to
bottom in a fresh kernel, and each carries ``assert`` statements on the claims
its text makes, so a notebook whose numbers drift away from its prose fails
here rather than misleading a reader.

They are committed with their outputs, so that they read as documents on a
code host, and ``scripts/execute_notebooks.py`` produces those outputs. It
records a hash of the code cells, which the structural checks below compare:
a code cell edited without re-running the notebook fails here.

Executing needs the ``notebooks`` extra (``pip install -e ".[notebooks]"``) and
a ``python3`` Jupyter kernel; without them those tests skip. The structural
checks read the notebooks as JSON and run everywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

# Sweeps a two-dimensional stability diagram with one solve per point.
SLOW = {"03_bias_and_gate_sweeps.ipynb"}

# Written against the finished superconducting API, before any method solves a
# superconducting lead. They must stop at a MethodError, the refusal, and nothing
# else; the day they run to the end, the test fails until the name comes out.
NOT_YET_IMPLEMENTED = {
    "11_andreev_reflection.ipynb",
    "12_josephson_junction.ipynb",
}

# A backstop against a hang, not a performance budget.
TIMEOUT = 1800


def _notebooks() -> list[str]:
    return sorted(path.name for path in EXAMPLES.glob("*.ipynb"))


def _notebook(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text())


def _cells(name: str) -> list[dict]:
    return _notebook(name)["cells"]


def test_the_tutorials_are_numbered_without_gaps():
    """A missing number means a tutorial was deleted rather than retired."""
    numbers = [int(name[:2]) for name in _notebooks()]
    assert numbers == list(range(1, len(numbers) + 1)), _notebooks()


@pytest.mark.parametrize("name", _notebooks())
def test_the_committed_outputs_come_from_the_committed_code(name):
    """Executed top to bottom in one kernel, from exactly the code it shows.

    The execution counts must run 1, 2, 3, ... over the code cells, and the
    recorded hash of the code cells must match them; re-run
    ``scripts/execute_notebooks.py`` after editing one.
    """
    code = [cell for cell in _cells(name) if cell["cell_type"] == "code"]
    assert [cell["execution_count"] for cell in code] == list(range(1, len(code) + 1)), (
        f"{name} was not executed top to bottom; run scripts/execute_notebooks.py"
    )
    sources = ["".join(cell["source"]) for cell in code]
    digest = hashlib.sha256("\n\0\n".join(sources).encode()).hexdigest()
    recorded = _notebook(name)["metadata"].get("qmeqng", {}).get("code_sha256")
    assert recorded == digest, (
        f"{name} has code its outputs were not produced from; "
        "run scripts/execute_notebooks.py"
    )


def _parameters() -> list:
    return [
        pytest.param(name, marks=[pytest.mark.slow] if name in SLOW else [])
        for name in _notebooks()
    ]


@pytest.mark.parametrize("name", _parameters())
def test_the_tutorial_runs(name, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    from jupyter_client.kernelspec import KernelSpecManager

    if "python3" not in KernelSpecManager().find_kernel_specs():
        pytest.skip("no 'python3' Jupyter kernel available")

    # The kernel starts in a temporary directory, where a relative PYTHONPATH
    # would point nowhere.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        str(Path(entry).resolve())
        for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry
    ))
    notebook = nbformat.read(EXAMPLES / name, as_version=4)
    # A temporary working directory, so that anything a tutorial writes lands
    # there rather than in the repository.
    client = nbclient.NotebookClient(
        notebook, timeout=TIMEOUT, kernel_name="python3",
        resources={"metadata": {"path": str(tmp_path)}},
    )
    if name not in NOT_YET_IMPLEMENTED:
        client.execute()
        return
    try:
        client.execute()
    except nbclient.exceptions.CellExecutionError as error:
        if error.ename != "MethodError":
            raise
        pytest.xfail(f"needs a method that does not exist yet: {error.evalue}")
    pytest.fail(f"{name} now runs to the end; take it out of NOT_YET_IMPLEMENTED")
