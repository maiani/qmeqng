"""Execute the tutorial notebooks in place, so they are committed with their outputs.

    python scripts/execute_notebooks.py                 # every notebook
    python scripts/execute_notebooks.py 04 10           # those whose names start so

Each notebook runs top to bottom in a fresh kernel, from ``examples/``, against
this checkout's ``src/`` whether or not the package is installed. The hash of
its code cells is written into its metadata, and ``tests/test_examples.py``
compares it, so a code cell edited without re-running the notebook fails the
suite instead of sitting next to plots it no longer produces.

A notebook written ahead of the method it needs stops at a ``MethodError``. It is
then executed to the end with errors allowed, and each refusal is kept as its
one-line message rather than a traceback. Any other error aborts, and nothing is
written.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TIMEOUT = 1800


def code_hash(notebook) -> str:
    """What the outputs were produced from: every code cell, in order."""
    sources = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    return hashlib.sha256("\n\0\n".join(sources).encode()).hexdigest()


def _execute(notebook, allow_errors: bool) -> None:
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    NotebookClient(
        notebook,
        timeout=TIMEOUT,
        kernel_name="python3",
        allow_errors=allow_errors,
        resources={"metadata": {"path": str(EXAMPLES)}},
    ).execute()


def execute(path: Path) -> str:
    notebook = nbformat.read(path, as_version=4)
    note = ""
    try:
        _execute(notebook, allow_errors=False)
    except CellExecutionError as error:
        if error.ename != "MethodError":
            raise
        _execute(notebook, allow_errors=True)
        refusals = 0
        for cell in notebook.cells:
            for output in cell.get("outputs", []):
                if output.get("output_type") != "error":
                    continue
                if output["ename"] != "MethodError":
                    raise RuntimeError(
                        f"{path.name}: {output['ename']}: {output['evalue']}"
                    ) from error
                output["traceback"] = [f"{output['ename']}: {output['evalue']}"]
                refusals += 1
        note = f", stops at {refusals} refusal{'s' if refusals != 1 else ''}"
    notebook.metadata.setdefault("qmeqng", {})["code_sha256"] = code_hash(notebook)
    nbformat.write(notebook, path)
    return note


def main(prefixes: list[str]) -> None:
    source = str(ROOT / "src")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [source, *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]
    )
    paths = sorted(EXAMPLES.glob("*.ipynb"))
    if prefixes:
        paths = [path for path in paths if path.name.startswith(tuple(prefixes))]
    for path in paths:
        started = time.perf_counter()
        note = execute(path)
        print(f"{path.name}: {time.perf_counter() - started:.0f} s{note}")


if __name__ == "__main__":
    main(sys.argv[1:])
