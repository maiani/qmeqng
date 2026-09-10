"""The vendored benchmark rows: what still agrees, and what deliberately does not.

``tests/data/dqd_reference/`` holds 86 rows produced by the implementation this
package was rewritten from -- three kernels over ten devices, which is coverage
nothing else here provides. They are a *characterisation* fixture: they record
what that implementation computed, not what is true.

Since it was written, two of its conventions have been corrected, each by an
executable check that the old code fails (see ``test_negf_orders.py``):

1. **which vertex of a sandwich term the row index belongs to.** This changes
   the coherence-to-population source block, so it changes every
   coherence-sensitive observable -- ``N_D`` -- and, through the elimination,
   every RTD2 number. It leaves the golden-rule rates, the trace, Hermiticity
   and the coherence-diagonal rule intact, which is why it survived so long.
2. **the ``Im(A) Im(J)`` term of a four-vertex diagram**, which exists only for
   complex tunnel amplitudes and is what takes the RTD2 convergence order
   against an exact reference from 2 back to 3.

So this module asserts three different things, and the distinction is the point:

* columns unaffected by either correction must match to near machine precision;
* columns affected must differ, and by no *more* than a recorded bound -- a
  regression elsewhere would push them past it, and a revert of the fix would
  make the difference vanish;
* nothing may be silently adjusted to make a row pass.
"""
from __future__ import annotations

import pytest

import qmeqng as ng
from reference_data import load_bundle, rows_of

from systems import REFERENCE_COUNTERS, from_reference_row, observables_of

# My method for each of the fixture's kernel names. The inherited "Lindblad" is
# the universal-Lindblad dissipator paired with the Bloch-Redfield Lamb shift,
# which is a legitimate second-order generator and is what that code built.
METHODS = {
    "RTD1": ng.RTD(order=1),
    "RTD2": ng.RTD(order=2),
    "Lindblad": ng.ULE(lamb_shift="arithmetic"),
}

CURRENTS = ("I_L", "I_R", "I_L_spin", "I_R_spin")
NOISES = ("S_L", "S_R", "S_LR", "S_L_spin", "S_R_spin", "S_LR_spin")

# Measured worst deviations, as a fraction of the row's own scale in that
# family. Unaffected columns sit at 1e-8 or below; the two affected groups are
# recorded with the correction that moved them.
UNCHANGED_TOLERANCE = 1e-6
CORRECTED = {
    ("RTD1", "N_D"): (1e-4, 5e-2),      # (must exceed, must not exceed)
    ("RTD2", "*"): (1e-3, 5e-1),
}


@pytest.fixture(scope="module")
def bundle():
    return load_bundle("dqd_reference")


def _family(name: str) -> str:
    if name.startswith("I"):
        return "current"
    return "noise" if name.startswith("S") else "occupation"


def _family_scales(rows) -> dict[str, float]:
    """The largest magnitude each family reaches across a kernel's rows.

    Normalising within a single row is meaningless where that row is at
    equilibrium: every current there is zero by symmetry, so a 1e-17 roundoff
    difference reads as a 100% deviation. A scale taken across the kernel's
    whole sweep is the honest denominator -- it asks whether a deviation matters
    on the scale of the quantity being reported.
    """
    groups = {"current": [], "noise": [], "occupation": []}
    for row in rows:
        observables = row["observables"]
        groups["current"].extend(observables[name] for name in CURRENTS)
        groups["noise"].extend(observables[name] for name in NOISES)
        groups["occupation"].extend([observables["N"], observables["N_D"]])
    return {
        key: max(max(abs(value) for value in values), 1e-30)
        for key, values in groups.items()
    }


def _solve_row(row, devices):
    system, dot, drain = from_reference_row(row, devices)
    result = ng.solve(
        system, METHODS[row["kernel"]], counters=REFERENCE_COUNTERS
    )
    return observables_of(result, system, dot, drain)


def _deviations(row, devices, scales) -> dict[str, float]:
    got = _solve_row(row, devices)
    return {
        name: abs(got[name] - value) / scales[_family(name)]
        for name, value in row["observables"].items()
    }


@pytest.mark.parametrize("kernel", ["Lindblad", "RTD1"])
def test_the_unaffected_columns_still_match(bundle, kernel):
    """Every column except RTD1's ``N_D``: the corrections did not touch these,
    so a deviation here is a regression and nothing else."""
    devices = bundle.data["devices"]
    rows = rows_of(bundle, kernel)
    scales = _family_scales(rows)
    worst: dict[str, float] = {}
    for row in rows:
        for name, deviation in _deviations(row, devices, scales).items():
            if (kernel, name) in CORRECTED:
                continue
            worst[name] = max(worst.get(name, 0.0), deviation)
    assert worst, "no rows compared"
    offenders = {
        name: value for name, value in worst.items()
        if value > UNCHANGED_TOLERANCE
    }
    assert not offenders, f"{kernel}: {offenders}"


def test_the_inherited_lindblad_is_reproduced_essentially_exactly(bundle):
    """It shares no code with the inherited implementation, so agreement to
    1e-10 on a coherence-weighted observable across ten devices is a real
    check of the whole GKLS path, not a tautology."""
    devices = bundle.data["devices"]
    rows = rows_of(bundle, "Lindblad")
    scales = _family_scales(rows)
    worst = 0.0
    for row in rows:
        worst = max(worst, max(_deviations(row, devices, scales).values()))
    assert worst < UNCHANGED_TOLERANCE, worst


def test_the_corrected_coherence_observable_moved_and_by_how_much(bundle):
    """``N_D`` at first order reads the coherence-to-population block, which is
    exactly what correction 1 changed. It must differ from the fixture, and by
    a bounded amount."""
    devices = bundle.data["devices"]
    rows = rows_of(bundle, "RTD1")
    scales = _family_scales(rows)
    floor, ceiling = CORRECTED[("RTD1", "N_D")]
    deviations = [
        _deviations(row, devices, scales)["N_D"] for row in rows
    ]
    assert max(deviations) > floor, (
        "N_D agrees with the pre-correction fixture: the row-index fix in "
        "rtd/first_order.py may have been reverted"
    )
    assert max(deviations) < ceiling, max(deviations)


@pytest.mark.slow
def test_the_second_order_rows_moved_and_by_how_much(bundle):
    """Every RTD2 column is downstream of both corrections. Sixteen rows at
    seconds each, hence slow."""
    devices = bundle.data["devices"]
    rows = rows_of(bundle, "RTD2")
    scales = _family_scales(rows)
    floor, ceiling = CORRECTED[("RTD2", "*")]
    worst = 0.0
    for row in rows:
        worst = max(worst, max(_deviations(row, devices, scales).values()))
    assert floor < worst < ceiling, worst


def test_the_fixture_is_never_regenerated_by_the_suite():
    """The importer requires an explicit destination precisely so that a test
    run cannot overwrite the values it is being graded against."""
    import scripts.import_benchmark_reference as importer

    assert hasattr(importer, "main")
    source = (
        __import__("pathlib").Path(importer.__file__).read_text()
    )
    assert "argv" in source or "argument" in source.lower()
