"""Put the package and the repository root on the path for the test run.

These tests exercise the frozen reference under ``validation/reference/``,
which is not installed as part of ``qmeqng``. They need ``src`` on the path
for the parts of the package they still compare against, and the repository
root on the path to import ``validation.reference`` and
``validation.qmeq_crosscheck`` themselves. Mirrors ``tests/conftest.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
