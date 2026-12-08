#!/usr/bin/env python3
"""Import the dqd-transport benchmark's own reference values as a fixture.

The source data lives in a sibling repository, terminal-bench-science, at
``tasks/physical-sciences/physics/dqd-transport/tests/``:

- ``visible_input.json`` -- the input specification (devices and queries)
  that the benchmark's reference implementation was run against.
- ``reference.json`` -- the 86 rows of observables that reference
  implementation computed for those queries.

This script reshapes those two files into a single self-describing
``tests/data/dqd_reference/reference.json`` fixture: one plain JSON document
rather than a manifest/npz pair, so the values a failing test disagrees with
can be read and diffed directly. It does not run any solver and does not
judge correctness: the values it copies are characterisation values produced
by the benchmark's own reference implementation. They record what that
implementation computed and are not independent evidence of physical
correctness. Routine tests must never call this script; it exists only so
the bundle is reproducible from its stated source commit.

Usage (an explicit output directory is required so the pinned fixture is
never overwritten by accident)::

    python scripts/import_benchmark_reference.py tests/data/dqd_reference
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

SOURCE_REPO_ROOT = Path("/home/skdys/workspace/terminal-bench-science")
SOURCE_TASK = "tasks/physical-sciences/physics/dqd-transport"
SOURCE_TESTS_DIR = SOURCE_REPO_ROOT / SOURCE_TASK / "tests"
VISIBLE_INPUT_PATH = SOURCE_TESTS_DIR / "visible_input.json"
REFERENCE_PATH = SOURCE_TESTS_DIR / "reference.json"

BUNDLE_SCHEMA = 1

# Fixed, alphabetically sorted column order for the twelve observables. Fixed
# here (rather than sorted at import time from whatever keys a row happens to
# have) so the order cannot silently depend on dict iteration order.
OBSERVABLE_NAMES = (
    "I_L",
    "I_L_spin",
    "I_R",
    "I_R_spin",
    "N",
    "N_D",
    "S_L",
    "S_LR",
    "S_LR_spin",
    "S_L_spin",
    "S_R",
    "S_R_spin",
)

# Per-device fields to copy verbatim from visible_input.json.
DEVICE_FIELDS = (
    "epsilon1",
    "epsilon2",
    "tc_magnitude",
    "U",
    "U12",
    "B1",
    "B2",
    "gL_magnitudes",
    "gR_magnitudes",
    "flux_L",
    "flux_R",
    "temperature",
)


def _source_commit() -> tuple[str, bool]:
    """Return (commit hash, is_dirty) for the source repository checkout."""
    commit = subprocess.run(
        ["git", "-C", str(SOURCE_REPO_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(SOURCE_REPO_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, bool(status.strip())


def _load_sources() -> tuple[dict, dict]:
    visible_input = json.loads(VISIBLE_INPUT_PATH.read_text(encoding="utf-8"))
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    return visible_input, reference


def _build_rows(reference: dict) -> list[dict]:
    rows = []
    for row in reference["rows"]:
        rows.append(
            {
                "kernel": row["kernel"],
                "device": row["device"],
                "query_id": row["query_id"],
                "point": row["point"],
                "gate": row["gate"],
                "bias": row["bias"],
                "thermal_bias": row["thermal_bias"],
                "coupling_scale": row["coupling_scale"],
                "observables": {name: row[name] for name in OBSERVABLE_NAMES},
            }
        )
    return rows


def _build_devices(visible_input: dict, rows: list[dict]) -> dict:
    # Restricted to the devices that actually appear in the rows (not the
    # full device catalogue in visible_input.json, some of which a given
    # reference.json may not exercise).
    device_names = sorted({row["device"] for row in rows})
    source_devices = visible_input["devices"]
    return {
        name: {field: source_devices[name][field] for field in DEVICE_FIELDS}
        for name in device_names
    }


def _build_document(bundle_id: str, visible_input: dict, reference: dict) -> dict:
    commit, dirty = _source_commit()
    rows = _build_rows(reference)
    provenance = {
        "source_repo": "terminal-bench-science",
        "source_task": SOURCE_TASK,
        "source_commit": commit,
        "source_worktree_dirty": dirty,
        "classification": "pinned historical source",
        "n_rows": len(rows),
        "rows_per_kernel": reference["provenance"]["rows_per_kernel"],
        "description": (
            "These are characterisation values produced by the benchmark's "
            "own reference implementation; they record what that "
            "implementation computed and are not independent evidence of "
            "physical correctness."
        ),
    }
    return {
        "schema_version": BUNDLE_SCHEMA,
        "bundle_id": bundle_id,
        "provenance": provenance,
        "observable_names": list(OBSERVABLE_NAMES),
        "devices": _build_devices(visible_input, rows),
        "rows": rows,
    }


def _verify_round_trip(
    document: dict,
    destination: Path,
    visible_input: dict,
    reference: dict,
) -> None:
    """Reload the written file and check it reproduces the source exactly.

    JSON's float formatting round-trips exactly in Python (``json.dump``
    uses the shortest ``repr`` that reads back to the same double), so this
    is a genuine byte-for-byte check against the source values, not a
    tolerance-based comparison.
    """
    reloaded = json.loads(destination.read_text(encoding="utf-8"))
    if reloaded != document:
        raise ValueError(f"{destination} did not round-trip byte-for-byte")

    by_query_point_kernel = {
        (row["query_id"], row["point"], row["kernel"]): row for row in reference["rows"]
    }
    for row in reloaded["rows"]:
        key = (row["query_id"], row["point"], row["kernel"])
        source_row = by_query_point_kernel[key]
        for name in OBSERVABLE_NAMES:
            if row["observables"][name] != source_row[name]:
                raise ValueError(
                    f"observable {name} for {key} does not match the "
                    "source reference.json exactly"
                )

    for name, fields in reloaded["devices"].items():
        source_device = visible_input["devices"][name]
        for field in DEVICE_FIELDS:
            if fields[field] != source_device[field]:
                raise ValueError(
                    f"device field {name}/{field} does not match the "
                    "source visible_input.json exactly"
                )


def main(output_dir: Path) -> None:
    bundle_id = output_dir.name
    visible_input, reference = _load_sources()
    document = _build_document(bundle_id, visible_input, reference)

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "reference.json"
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    _verify_round_trip(document, destination, visible_input, reference)

    print(f"wrote {len(document['rows'])} rows to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Explicit destination directory for reference.json (never a "
        "default, so the pinned fixture cannot be overwritten by "
        "accident).",
    )
    args = parser.parse_args()
    main(args.output_dir)
