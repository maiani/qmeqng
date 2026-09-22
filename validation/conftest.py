"""Put the package and the repository root on the path for ``pytest validation/``.

``tests/conftest.py`` does the same for the suite under ``tests/``. The checks
here used to need neither -- ``negf/`` imports only NumPy and SciPy, and
``qmeq_crosscheck/`` reaches for QmeQ -- but ``bruteforce/test_discrete.py``
compares this package's own kernel against an independent one, so it has to
import it. Installing the package with ``pip install -e .`` makes this hook
redundant rather than wrong.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
