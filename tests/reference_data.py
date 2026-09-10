"""Load external numerical-reference bundles used by the test suite.

Standalone by design: this module must not import from ``validation/``
(author-side QmeQ cross-check tooling, not a runtime or fixture dependency).

Bundles are stored as one plain, indented JSON document per bundle
(``tests/data/<bundle_id>/reference.json``) rather than a binary array
archive. A reference fixture is read by people when a test fails, so it is
kept in a format they can open and diff line by line; a binary format would
only earn its keep if the data volume made JSON impractical, and the bundles
here (tens to low hundreds of rows) are nowhere near that.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

REFERENCE_ROOT = Path(__file__).with_name("data")
BUNDLE_SCHEMA = 1


@dataclass(frozen=True)
class ReferenceBundle:
    """Validated content of one ``reference.json`` fixture."""

    bundle_id: str
    data: dict

    @property
    def manifest(self) -> dict:
        """The full parsed document (there is no separate manifest file)."""
        return self.data

    @property
    def provenance(self) -> dict:
        """The document's free-form provenance block."""
        return self.data["provenance"]

    @property
    def observable_names(self) -> list[str]:
        return self.data["observable_names"]

    @property
    def devices(self) -> dict:
        return self.data["devices"]

    @property
    def rows(self) -> list[dict]:
        return self.data["rows"]


def load_bundle(bundle_id: str) -> ReferenceBundle:
    """Load and validate one ``tests/data/<bundle_id>/reference.json``.

    Validation is deliberately strict and specific: a fixture that fails
    silently (a dropped observable, a row naming an undeclared device, a
    non-finite value) would defeat the point of pinning historical values,
    so every mismatch raises ``ValueError`` naming exactly what disagreed.
    """
    bundle_path = REFERENCE_ROOT / bundle_id
    document_path = bundle_path / "reference.json"
    data = json.loads(document_path.read_text(encoding="utf-8"))

    if data.get("schema_version") != BUNDLE_SCHEMA:
        raise ValueError(
            f"Unsupported reference bundle schema in {document_path}: "
            f"expected {BUNDLE_SCHEMA}, got {data.get('schema_version')!r}"
        )
    if data.get("bundle_id") != bundle_id:
        raise ValueError(
            f"Reference bundle id mismatch in {document_path}: "
            f"directory is {bundle_id!r}, document says "
            f"{data.get('bundle_id')!r}"
        )

    declared_observables = set(data["observable_names"])
    devices = data["devices"]
    for row in data["rows"]:
        row_observables = set(row["observables"])
        if row_observables != declared_observables:
            raise ValueError(
                f"Row {row.get('query_id')}/{row.get('point')}/"
                f"{row.get('kernel')} in {document_path} has observables "
                f"{sorted(row_observables)}, expected "
                f"{sorted(declared_observables)}"
            )
        if row["device"] not in devices:
            raise ValueError(
                f"Row {row.get('query_id')}/{row.get('point')}/"
                f"{row.get('kernel')} in {document_path} names device "
                f"{row['device']!r}, which is not in 'devices'"
            )
        for name, value in row["observables"].items():
            if not math.isfinite(value):
                raise ValueError(
                    f"Observable {name} in row "
                    f"{row.get('query_id')}/{row.get('point')}/"
                    f"{row.get('kernel')} of {document_path} is not "
                    f"finite: {value!r}"
                )

    return ReferenceBundle(bundle_id, data)


def rows_for(bundle: ReferenceBundle, kernel: str) -> list[bool]:
    """Boolean mask selecting the rows belonging to one kernel."""
    return [row["kernel"] == kernel for row in bundle.rows]


def rows_of(bundle: ReferenceBundle, kernel: str) -> list[dict]:
    """The rows belonging to one kernel.

    ``rows_for`` returns a mask, which is what a columnar consumer wants; a
    consumer that has to rebuild each row's system wants the rows themselves.
    """
    return [row for row in bundle.rows if row["kernel"] == kernel]


def values(bundle: ReferenceBundle, kernel: str, observable: str) -> list[float]:
    """One observable's values for one kernel, in row order."""
    if observable not in bundle.observable_names:
        raise ValueError(
            f"Unknown observable {observable!r}; "
            f"available: {bundle.observable_names}"
        )
    return [
        row["observables"][observable]
        for row in bundle.rows
        if row["kernel"] == kernel
    ]
