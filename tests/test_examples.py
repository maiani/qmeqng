"""Every tutorial runs, and says so when it does not.

The tutorials are the package's user-facing documentation, so a change that
breaks one is a change that breaks the documentation. They print rather than
plot, which is what makes running them a test worth having: a script that
raises fails here, and one whose numbers move shows up in its own diff.

``NOT_YET_IMPLEMENTED`` marks a tutorial written against an API that does not
exist yet as ``xfail(strict=True)``. Strict means the day the feature lands,
this file fails until the name comes out of the set -- which is the reminder,
rather than a note someone has to find. It is currently empty:
``05_energy_and_heat_transport.py`` was its one entry and now runs.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NOT_YET_IMPLEMENTED: set[str] = set()
# Sweeps a 29 x 21 grid with a finite difference at each point.
SLOW = {"03_bias_and_gate_sweeps.py"}


def _scripts() -> list[str]:
    return sorted(path.name for path in EXAMPLES.glob("*.py"))


def _parameters() -> list:
    parameters = []
    for name in _scripts():
        marks = []
        if name in NOT_YET_IMPLEMENTED:
            marks.append(pytest.mark.xfail(
                strict=True,
                reason="energy and heat currents are not implemented yet; "
                       "this tutorial specifies them",
            ))
        if name in SLOW:
            marks.append(pytest.mark.slow)
        parameters.append(pytest.param(name, marks=marks))
    return parameters


def test_the_tutorials_are_numbered_without_gaps():
    """A missing number means a tutorial was deleted rather than retired."""
    numbers = [int(name[:2]) for name in _scripts()]
    assert numbers == list(range(1, len(numbers) + 1)), _scripts()


@pytest.mark.parametrize("name", _parameters())
def test_the_tutorial_runs(name):
    completed = subprocess.run(
        [sys.executable, str(EXAMPLES / name)],
        capture_output=True, text=True, timeout=1800,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    assert completed.stdout.strip(), "a tutorial that prints nothing is not one"


def test_no_tutorial_imports_qmeq():
    """Cross-validation against QmeQ is author-side and lives in validation/.

    A tutorial that ends by running another library is teaching the migration
    rather than the package, and it makes QmeQ a soft dependency of the
    documentation. AGENTS.md puts those comparisons under validation/.
    """
    for name in _scripts():
        text = (EXAMPLES / name).read_text()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import qmeq", "from qmeq")):
                assert stripped.startswith(("import qmeqng", "from qmeqng")), (
                    f"{name}: {stripped}"
                )
