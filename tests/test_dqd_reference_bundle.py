"""Sanity checks on the imported dqd-transport benchmark reference bundle.

This only checks that the bundle was imported faithfully (row counts, finite
values, per-device coverage, and that the loader's validation actually
rejects a tampered fixture). It must not compare these values against any
solver output -- that comparison, and any correctness judgement, belongs to
a separate task.
"""

from __future__ import annotations

import json
import math
import shutil

import pytest

from reference_data import REFERENCE_ROOT, ReferenceBundle, load_bundle, rows_for

BUNDLE_ID = "dqd_reference"


@pytest.fixture(scope="module")
def bundle() -> ReferenceBundle:
    return load_bundle(BUNDLE_ID)


def test_row_counts(bundle: ReferenceBundle) -> None:
    rows = bundle.rows
    assert len(rows) == 86
    kernels = [row["kernel"] for row in rows]
    assert kernels.count("Lindblad") == 35
    assert kernels.count("RTD1") == 35
    assert kernels.count("RTD2") == 16


def test_rows_for_masks_partition_the_bundle(bundle: ReferenceBundle) -> None:
    masks = [rows_for(bundle, name) for name in ("Lindblad", "RTD1", "RTD2")]
    assert sum(sum(mask) for mask in masks) == 86
    for triple in zip(*masks):
        assert sum(triple) == 1  # every row belongs to exactly one kernel


def test_all_observables_are_finite(bundle: ReferenceBundle) -> None:
    for row in bundle.rows:
        for name in bundle.observable_names:
            value = row["observables"][name]
            assert math.isfinite(value), (
                f"non-finite {name} in row "
                f"{row['query_id']}/{row['point']}/{row['kernel']}"
            )


def test_per_device_parameters_cover_every_device_in_rows(
    bundle: ReferenceBundle,
) -> None:
    devices_in_rows = {row["device"] for row in bundle.rows}
    assert devices_in_rows == set(bundle.devices)

    per_device_fields = (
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
    for name, fields in bundle.devices.items():
        for field in per_device_fields:
            assert field in fields, f"device {name} is missing {field}"


def test_provenance_is_recorded(bundle: ReferenceBundle) -> None:
    provenance = bundle.provenance
    assert provenance["source_repo"] == "terminal-bench-science"
    assert provenance["classification"] == "pinned historical source"
    assert provenance["n_rows"] == 86
    assert provenance["rows_per_kernel"] == {
        "Lindblad": 35,
        "RTD1": 35,
        "RTD2": 16,
    }


def test_loader_rejects_a_tampered_bundle(tmp_path) -> None:
    source_dir = REFERENCE_ROOT / BUNDLE_ID
    dest_dir = tmp_path / BUNDLE_ID
    shutil.copytree(source_dir, dest_dir)

    document_path = dest_dir / "reference.json"
    document = json.loads(document_path.read_text(encoding="utf-8"))
    # Drop one declared observable from one row.
    del document["rows"][0]["observables"]["I_L"]
    document_path.write_text(json.dumps(document), encoding="utf-8")

    import reference_data as reference_data_module

    original_root = reference_data_module.REFERENCE_ROOT
    reference_data_module.REFERENCE_ROOT = tmp_path
    try:
        with pytest.raises(ValueError, match="observables"):
            load_bundle(BUNDLE_ID)
    finally:
        reference_data_module.REFERENCE_ROOT = original_root
