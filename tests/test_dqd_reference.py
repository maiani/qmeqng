"""The vendored benchmark rows, which this package now reproduces.

``tests/data/dqd_reference/`` holds 86 rows produced by the implementation this
package was rewritten from -- three kernels over ten devices, which is coverage
nothing else here provides.

For most of this package's life the RTD2 rows did **not** match, and that was
recorded here as deliberate: two conventions were said to have been corrected
since the fixture was made, both at second order, so the rows were expected to
move. That reading was wrong, and the way it was wrong is worth keeping.

The inference ran: a convention was settled against an exact non-interacting
reference, this package disagreed with the fixture, therefore the fixture used
the other convention. The last step does not follow, and it was never checked.
When it finally was -- by grading the fixture's own lineage and QmeQ against
each other at an interacting operating point -- they agreed to 1e-9, and this
package was the outlier. The defect was in ``Sigma_dn``, the coherence-source
block, and it is invisible at zero interaction because it enters observables
only through ``Re{-i Sigma_dn G Sigma_nd}``, where at ``U = 0`` it lands in the
null direction of the stationary problem [explainer:sec:orderleak]. An exact
non-interacting reference cannot see it; only an interacting cross-check can.

So the RTD columns match, and this module asserts that:

* first-order RTD1 columns to near machine precision;
* second-order currents and occupations likewise;
* second-order *noise* to a few parts per million, which is the ``Gamma^3``
  ambiguity between two independent second-cumulant formulas at this fixture's
  coupling, bounded from both sides;
* nothing may be silently adjusted to make a row pass.

The Lindblad column is the exception, and this time the fixture is the one that
is wrong. Its rows carry the universal Lindblad shift with each lead spectrum
attached to the wrong intermediate charge sector: an intermediate one electron
below is reached by emitting into an empty lead state and carries ``1 - f``,
one above by absorbing an occupied electron and carries ``f``, and the
inherited implementation had them the other way round. Each observable column has at least one changed row in this historical
packet; that does not imply every cell changes or exceeds the grading tolerance.

That is the inference the paragraph above says does not follow, so it was not
made that way. The correction is Nathan-Rudner's Eq. (D7) with the Eq. (D8)
indices of their 2021 erratum; it is pinned by direct spectral integration in
``tests/test_lindblad.py`` rather than by agreement with anything; and it was
derived independently in QmeQ, where both backends carry it. Agreement with the
inherited implementation was never evidence either way: it, this package and
the benchmark oracle share one lineage, and their agreement did not detect the shared error. The defect concerns
Lindblad shifts; the RTD rows are unaffected.

The rows stay in the fixture and are asserted to *disagree*, so a regression to
the old spectra fails here.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from reference_data import load_bundle, rows_of

from systems import REFERENCE_COUNTERS, from_reference_row, observables_of

# My method for each of the fixture's kernel names. "Lindblad" is the universal
# Lindblad equation carrying its *own* Lamb shift, which is what the benchmark
# specification asks for. It paired that dissipator with the Bloch-Redfield
# shift until the specification was made self-consistent: both are legitimate
# second-order generators, they agree on every diagonal element and differ off
# it, so the choice is part of the definition rather than an approximation
# either way.
METHODS = {
    # The benchmark's first-order kernel drops every coherence; since 0.1.3
    # that closure has to be asked for (docs/derivations.md §4.12).
    "RTD1": ng.RTD(order=1, coherences="eliminate"),
    "RTD2": ng.RTD(order=2),
    "Lindblad": ng.ULE(lamb_shift="ule"),
}

CURRENTS = ("I_L", "I_R", "I_L_spin", "I_R_spin")
NOISES = ("S_L", "S_R", "S_LR", "S_L_spin", "S_R_spin", "S_LR_spin")

# Measured worst deviations, as a fraction of the row's own scale in that
# family. Unaffected columns sit at 1e-8 or below; the two affected groups are
# recorded with the correction that moved them.
UNCHANGED_TOLERANCE = 1e-6

# Second-order occupations agree to ~1e-11, and the currents to ~3e-9. That is
# the fixture's own accuracy, not a defect here. The benchmark evaluated Im J
# by the pole expansion at a contour reach of 5000 T. Its regularisation
# constant [explainer:eq:polecutoff] leaves 3.1e-9 of the current scale in the
# published currents, and the closed form [explainer:eq:imagpart] carries none.
# Run at that reach, the same pole expansion reproduces the bundle to 1.1e-11.
# As the reach grows it moves onto the closed form: 2.3e-11 away from it at
# 5e4 T, 8.8e-12 at 5e5 T. The noise columns sit at ~6e-6, and that is where
# they stay: the gap is this fixture's ``Gamma^3``
# between two independently implemented second cumulants, converging at
# relative order 1.99-2.01, and not a defect either side. It moved from ~5e-6
# when the kernel's Laplace derivative stopped taking its coherent columns from
# the operator expression while the kernel itself took them from the cut -- a
# Gamma^2.08 change over a 16x coupling sweep, inside that same ambiguity
# rather than a correction to it.
SECOND_ORDER_TOLERANCE = 1e-9
SECOND_ORDER_CURRENT_TOLERANCE = 1e-8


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


@pytest.mark.parametrize("kernel", ["RTD1"])
def test_every_first_order_column_still_matches(bundle, kernel):
    """Both corrections are second order, so a deviation in a first-order
    column is a regression and nothing else."""
    devices = bundle.data["devices"]
    rows = rows_of(bundle, kernel)
    scales = _family_scales(rows)
    worst: dict[str, float] = {}
    for row in rows:
        for name, deviation in _deviations(row, devices, scales).items():
            worst[name] = max(worst.get(name, 0.0), deviation)
    assert worst, "no rows compared"
    offenders = {
        name: value for name, value in worst.items()
        if value > UNCHANGED_TOLERANCE
    }
    assert not offenders, f"{kernel}: {offenders}"


def test_the_inherited_lindblad_rows_are_superseded(bundle):
    """The fixture's Lindblad column carries the wrong spectrum per sector.

    Asserted as a disagreement rather than deleted, so a regression to the old
    spectra fails here. The bracket is loose on purpose: what is claimed is
    that every column moved, and that it moved by a Lamb-shift correction
    rather than a wholesale change of scale. This historical discriminator is
    not a correctness gate: direct spectral-integral tests fix the new weight.
    """
    devices = bundle.data["devices"]
    rows = rows_of(bundle, "Lindblad")
    scales = _family_scales(rows)
    worst: dict[str, float] = {}
    for row in rows:
        for name, deviation in _deviations(row, devices, scales).items():
            worst[name] = max(worst.get(name, 0.0), deviation)
    assert worst, "no rows compared"
    unmoved = {n: v for n, v in worst.items() if v <= 10 * UNCHANGED_TOLERANCE}
    assert not unmoved, f"still reproduces the superseded rows: {unmoved}"
    assert max(worst.values()) < 1e-2, worst


def test_the_first_order_coherence_is_zero_in_both_implementations(bundle):
    """``N_D`` is coherence weighted, so it is the column most likely to move.
    It does not, because the order-1 truncation sets ``rho_n`` to zero and
    both implementations honour that. Reconstructing it there instead -- which
    this package briefly did -- shifts ``N_D`` by ~1e-2 and divides by a level
    splitting that is zero for a spinful dot at zero field."""
    devices = bundle.data["devices"]
    rows = rows_of(bundle, "RTD1")
    scales = _family_scales(rows)
    worst = max(_deviations(row, devices, scales)["N_D"] for row in rows)
    assert worst < UNCHANGED_TOLERANCE, worst
    for row in rows_of(bundle, "RTD1")[:1]:
        system, dot, drain = from_reference_row(row, devices)
        result = ng.solve(system, METHODS["RTD1"], counters=REFERENCE_COUNTERS)
        off_diagonal = result.density - np.diag(np.diag(result.density))
        assert np.abs(off_diagonal).max() == 0.0


@pytest.mark.slow
def test_the_second_order_currents_and_occupations_match(bundle):
    """The columns that only need the kernel, not the second cumulant.

    These were out by 3.6% while ``Sigma_dn`` carried the wrong relative sign
    between its two principal values, and every structural check in the suite
    passed throughout. The currents are held to the fixture's own ``Im J``
    cutoff and the occupations to 1e-9; see the comment on the tolerances.
    Sixteen rows at seconds each, hence slow.
    """
    devices = bundle.data["devices"]
    rows = rows_of(bundle, "RTD2")
    scales = _family_scales(rows)
    worst: dict[str, float] = {}
    for row in rows:
        for name, deviation in _deviations(row, devices, scales).items():
            if name.startswith("S_"):
                continue
            worst[name] = max(worst.get(name, 0.0), deviation)
    offenders = {
        name: value for name, value in worst.items()
        if value > (
            SECOND_ORDER_CURRENT_TOLERANCE if name.startswith("I")
            else SECOND_ORDER_TOLERANCE
        )
    }
    assert not offenders, offenders


@pytest.mark.slow
def test_the_second_order_noise_is_close_but_not_exact(bundle):
    """The noise columns agree to 6e-6, not to the occupations' 1e-11.

    That is not a defect: the fixture's noise comes from a different
    implementation of the second cumulant, and two second-order noise
    formulas are entitled to differ at ``Gamma^3``, which at this fixture's
    ``Gamma / T = 0.4`` is a few parts per million. Against QmeQ's own
    ``pyRTDnoise`` the difference carries exponent 2.02 in the coupling, which
    is that statement measured rather than assumed.

    Bounded from *both* sides, so that an implementation which started
    agreeing exactly would also fail here -- it would mean the two had stopped
    being independent.
    """
    devices = bundle.data["devices"]
    rows = rows_of(bundle, "RTD2")
    scales = _family_scales(rows)
    worst = 0.0
    for row in rows:
        for name, deviation in _deviations(row, devices, scales).items():
            if name.startswith("S_"):
                worst = max(worst, deviation)
    assert SECOND_ORDER_TOLERANCE < worst < 1.0e-4, worst


def test_the_fixture_is_never_regenerated_by_the_suite():
    """The importer requires an explicit destination precisely so that a test
    run cannot overwrite the values it is being graded against."""
    import scripts.import_benchmark_reference as importer

    assert hasattr(importer, "main")
    source = (
        __import__("pathlib").Path(importer.__file__).read_text()
    )
    assert "argv" in source or "argument" in source.lower()
