"""Put the package, the repository root and the test fixtures on the path.

For ``pytest validation/``; ``tests/conftest.py`` does the same for the suite
under ``tests/``. ``negf/`` grades the package's ``"NEGF"`` method and two of its
files build their models from ``tests/systems.py``; ``bruteforce/`` compares the
package's own kernels against an independent construction; ``qmeq_crosscheck/``
reaches for QmeQ. Installing the package with ``pip install -e .`` makes the
first entry redundant rather than wrong.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT, ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
