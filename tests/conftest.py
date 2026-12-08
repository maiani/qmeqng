"""Put the package and the repository root on the path for the test run.

Copied tests used to bootstrap themselves with per-file ``sys.path`` surgery
pointing into the benchmark tree they came from; that is replaced by this one
hook.  The repository root is needed only by the tests that reach into
``validation/`` for the QmeQ cross-check helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def pytest_addoption(parser) -> None:
    """``--runslow`` opts into the tests that cost minutes rather than seconds.

    Second-order points are seconds each, so the fixture sweep over all 86
    reference rows is minutes. Skipping it by default keeps the suite usable
    while leaving the coverage in place rather than deleting it.
    """
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="run tests marked slow",
    )


def pytest_collection_modifyitems(config, items) -> None:
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
