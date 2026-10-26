"""The coupling sweep gives the same answers as solving point by point.

:func:`~qmeqng.sweep.solve_coupling_sweep` reuses one order-2 kernel across
every point that shares a layout, on the grounds that a kernel of one order in
the coupling is homogeneous in it. That is an identity, so the only thing worth
testing is whether the code implements it: every assertion here compares the
sweep against :func:`~qmeqng.methods.solve` called once per point, which is the
route the rest of the suite already grades against exact solutions and closed
forms.

## Why the tolerance is not zero

Rescaling a block is one multiplication, and where the ratio is a power of two
it is exact -- most points below agree bit for bit. What is not exact is the
*other* side of the comparison: building the same kernel from amplitudes that
differ by a factor rounds its integrals differently, at the ``1e-16`` the
evaluation is good to, and the stationary solve multiplies that by its
condition number. On the 16-state dot with a flux that number is about ``1e7``,
so the currents can differ in the eleventh digit with neither route being wrong.
``TOLERANCE`` is set two orders above the worst observed difference and many
orders below anything physical; a failure here is a defect in the reuse, not a
conditioning surprise.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import systems

import qmeqng as ng
from qmeqng.methods import RTD, _rtd_layout
from qmeqng.sweep import solve_coupling_sweep

# Two orders above the worst difference measured across the fixtures here
# (6e-11, on the double dot), and far below any physical scale.
TOLERANCE = 1.0e-8

# Spans the range an order fit uses, and is deliberately not monotone in the
# non-monotone test below.
SCALES = (0.08, 0.04, 0.02, 0.01, 0.005)


def phased_double_dot() -> ng.System:
    """16 states, 4 channels, a flux: the package's reference-sized point."""
    return systems.double_dot(scale=1.0)[0]


@pytest.fixture(
    scope="module",
    params=[
        "three_leads",
        "interacting",
        # 16 states and 4 channels: one order-2 build is about ten seconds, so
        # every test below costs a minute on it. It is the size the saving is
        # actually for, which is why it is here and behind the marker rather
        # than dropped.
        pytest.param("double_dot", marks=pytest.mark.slow),
    ],
)
def reference(request) -> ng.System:
    if request.param == "three_leads":
        return systems.three_leads().at(1.0)
    if request.param == "interacting":
        return systems.interacting_dot(scale=1.0)
    return phased_double_dot()


def compare(swept, direct, what: str) -> None:
    """Assert two result lists agree, reporting the worst point by name."""
    for index, (one, other) in enumerate(zip(swept, direct, strict=True)):
        for name in ("current_array", "noise_array"):
            mine, theirs = getattr(one, name), getattr(other, name)
            if mine is None or theirs is None:
                assert mine is theirs, f"{what}: point {index} disagrees on {name}"
                continue
            scale = max(float(np.abs(theirs).max()), 1e-300)
            worst = float(np.abs(mine - theirs).max())
            assert worst < TOLERANCE * scale, (
                f"{what}: point {index} disagrees on {name} by {worst:.3e} "
                f"(relative {worst / scale:.3e}) against solving it directly"
            )


@pytest.mark.parametrize("method", ["RTD1", "RTD2"])
def test_a_sweep_reproduces_solving_each_point(reference, method):
    """The whole claim, for both diagrammatic orders."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swept = solve_coupling_sweep(reference, SCALES, method)
        direct = [
            ng.solve(reference.with_coupling_scale(scale), method)
            for scale in SCALES
        ]
    compare(swept, direct, f"{method} sweep")


def test_the_results_come_back_in_the_order_asked_for(reference):
    """Including repeats and a non-monotone order, which a grouped loop can lose.

    The cache is keyed on the layout, so points that share one are solved out
    of any natural order; the list still has to follow the request.
    """
    order = (0.02, 0.08, 0.02, 0.005, 0.04, 0.005)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swept = solve_coupling_sweep(reference, order, "RTD2")
        direct = [
            ng.solve(reference.with_coupling_scale(scale), "RTD2")
            for scale in order
        ]
    compare(swept, direct, "out-of-order sweep")


def test_a_sweep_that_crosses_a_retention_boundary_rebuilds(reference):
    """A layout change invalidates the cached kernel, and the sweep notices.

    ``"auto"`` retains a coherence whose splitting is small against its
    broadening, and the broadening is proportional to the coupling, so a wide
    enough sweep moves the retained set. Reusing a kernel across that boundary
    would apply blocks built on one basis to another, so the fixture here is
    chosen to cross it rather than to avoid it.
    """
    model = systems.degenerate_pair(0.01)
    base = model.at(1.0)
    scales = (0.2, 0.05, 0.02, 0.005, 1.0e-3, 1.0e-4)
    method = RTD(order=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        signatures = {
            _rtd_layout(base.with_coupling_scale(scale), method).signature
            for scale in scales
        }
        assert len(signatures) > 1, (
            "this fixture is supposed to cross a retention boundary; it no "
            "longer does, so the test is not testing what it says"
        )
        swept = solve_coupling_sweep(base, scales, method)
        direct = [
            ng.solve(base.with_coupling_scale(scale), method) for scale in scales
        ]
    compare(swept, direct, "boundary-crossing sweep")
    assert [one.retained_coherences for one in swept] == [
        other.retained_coherences for other in direct
    ]


def test_a_sweep_that_cotunneling_refines_matches_solving_directly():
    """Points whose retained set only cotunneling enlarges are rebuilt.

    At the particle--hole point of the valley doublet every first-order scale
    is below the splitting, so all points share one first-order layout and one
    cached kernel; cotunneling grows as the square of the scale and retains the
    pair at the strong-coupling end only. The sweep must refine those points
    exactly as a direct solve does.
    """
    base = systems.valley_doublet(level=-0.5, splitting=1e-4)
    scales = (0.01, 1.0, 0.1, 0.5)
    method = RTD(order=2)
    signatures = {
        _rtd_layout(base.with_coupling_scale(scale), method).signature
        for scale in scales
    }
    assert len(signatures) == 1, "the first-order layout is meant to be shared"
    swept = solve_coupling_sweep(base, scales, method)
    direct = [ng.solve(base.with_coupling_scale(scale), method) for scale in scales]
    retained = [one.retained_coherences for one in direct]
    assert 0 in retained and any(retained), (
        "this fixture is supposed to refine some points and not others; it no "
        "longer does, so the test is not testing what it says"
    )
    compare(swept, direct, "cotunneling-refined sweep")
    assert [one.retained_coherences for one in swept] == retained


def test_the_sweep_is_faster_than_rebuilding(reference):
    """The point of the module: one order-2 build, not one per point.

    Asserted by counting builds rather than by timing, because a wall clock on
    a shared machine is not a test. ``second_order_kernel`` is the expensive
    call and the only one worth counting.
    """
    import qmeqng.methods as methods_module

    calls = {"n": 0}
    original = methods_module.second_order_kernel

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    methods_module.second_order_kernel = counted
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solve_coupling_sweep(reference, SCALES, "RTD2")
            swept = calls["n"]
            calls["n"] = 0
            for scale in SCALES:
                ng.solve(reference.with_coupling_scale(scale), "RTD2")
            direct = calls["n"]
    finally:
        methods_module.second_order_kernel = original

    assert direct == len(SCALES), (
        f"solving point by point should build once per point, got {direct}"
    )
    assert swept == 1, (
        f"the sweep should build once for a fixture with one layout, got {swept}"
    )


@pytest.mark.parametrize("method", ["ULE", "Davies", "Redfield"])
def test_the_markovian_closures_are_swept_point_by_point(reference, method):
    """They have no expensive build to amortise, so they are delegated.

    Exactly, in their case: the same call in the same order, so the results are
    bit-identical rather than merely close.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swept = solve_coupling_sweep(reference, SCALES, method)
        direct = [
            ng.solve(reference.with_coupling_scale(scale), method)
            for scale in SCALES
        ]
    for one, other in zip(swept, direct, strict=True):
        np.testing.assert_array_equal(one.current_array, other.current_array)
        np.testing.assert_array_equal(one.noise_array, other.noise_array)


def test_a_scale_of_one_is_the_system_itself(reference):
    """The reference point of the whole construction."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swept = solve_coupling_sweep(reference, [1.0], "RTD1")
        direct = ng.solve(reference, "RTD1")
    np.testing.assert_allclose(
        swept[0].current_array, direct.current_array, rtol=1e-13, atol=1e-300
    )


def test_a_negative_coupling_scale_is_refused(reference):
    """``sqrt`` of it is not real, and a level width is not negative."""
    with pytest.raises(ng.SystemError, match="non-negative"):
        solve_coupling_sweep(reference, [0.02, -0.01], "RTD1")
