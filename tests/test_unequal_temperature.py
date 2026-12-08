"""The two-temperature master integral, against brute-force quadrature.

A closed form is worth exactly what it has been checked against, and for this
one the only honest check is the integral it replaces. So every piece -- the
one-line integral, ``L``, ``P``, ``Q`` and the assembled ``M`` -- is compared
against numerical integration at complex cut constants, unequal temperatures
and unequal chemical potentials.

**The comparison is a law, not a tolerance.** The closed forms are the
*infinite*-band limit and a quadrature has to stop somewhere; the integrands
fall as ``1/w^2``, so a numerical integral truncated at ``D`` differs from the
closed form by ``O(1/D)`` no matter how accurate the quadrature is. Asserting a
fixed tolerance would therefore be asserting a property of the truncation.
Each test instead evaluates at two bandwidths and requires the residual to
*halve* when the band doubles, which is a statement about the closed form and
converges to it.

``P`` is the exception and is checked against a plain tolerance: it converges
absolutely, so its quadrature has no tail to speak of. It is also the piece
with no equal-temperature counterpart, which makes the distinction convenient
as well as principled.

The equal-temperature case is included throughout: it is ``p = q = 1``, the
shortest member of the same family, so agreement there says the general
machinery degenerates correctly rather than being a separate branch.
"""

from __future__ import annotations

import math

import pytest
from scipy.integrate import quad
from scipy.special import psi

from qmeqng.rtd import unequal_temperature as ut

TWO_PI = 2.0 * math.pi

# Complex cut constants of a retarded kernel: Im a1, Im a3 < 0 and a2 just above
# the axis [explainer:sec:masterint].
A1, A2, A3 = 0.7 - 0.20j, 1.3 + 0.10j, -0.4 - 0.30j
MU1, MU2 = 0.35, -0.35


def complex_quad(integrand, low, high, points=()):
    """Integrate a complex function, splitting at the awkward places."""
    breaks = sorted({low, high, *(p for p in points if low < p < high)})
    total = 0.0 + 0.0j
    for start, stop in zip(breaks[:-1], breaks[1:]):
        total += (
            quad(
                lambda x: integrand(x).real,
                start,
                stop,
                limit=400,
                epsabs=1e-13,
                epsrel=1e-12,
            )[0]
            + 1j
            * quad(
                lambda x: integrand(x).imag,
                start,
                stop,
                limit=400,
                epsabs=1e-13,
                epsrel=1e-12,
            )[0]
        )
    return total


RATIOS = [
    pytest.param(0.30, 0.30, id="equal"),
    pytest.param(0.30, 0.15, id="2:1"),
    pytest.param(0.15, 0.30, id="1:2"),
    pytest.param(0.30, 0.20, id="3:2"),
    pytest.param(0.28, 0.20, id="7:5"),
]


def assert_halves_with_the_band(residual_at, name):
    """The residual must fall as ``1/D``: doubling the band halves it.

    Checked over three doublings so that a residual which has bottomed out on
    quadrature noise, rather than on the truncation, fails.
    """
    bands = (2.0e3, 4.0e3, 8.0e3, 1.6e4)
    residuals = [abs(residual_at(band)) for band in bands]
    for coarse, fine in zip(residuals, residuals[1:]):
        ratio = coarse / fine
        assert 1.7 < ratio < 2.3, f"{name}: ratios from {residuals}"


def test_the_one_line_integral_converges_to_the_closed_form():
    """``I_T(w)`` at complex ``w``, on both sides of the axis.

    The branch sign follows ``Im w``, and getting it backwards is invisible on
    one side -- hence both.
    """
    temperature, mu = 0.37, 0.21
    for w in (0.8 + 0.35j, -1.1 + 0.9j, 0.4 - 0.6j, -0.3 - 1.4j, 0.1 + 2.2j):

        def residual(bandwidth, w=w):
            numeric = complex_quad(
                lambda x: ut.fermi(x + 0j, mu, temperature) / (x - w),
                -bandwidth,
                bandwidth,
                (
                    w.real - 1,
                    w.real + 1,
                    mu - 40 * temperature,
                    mu + 40 * temperature,
                    -1.0,
                    1.0,
                ),
            )
            closed = ut.single_line(w, mu, temperature) - math.log(
                bandwidth / (TWO_PI * temperature)
            )
            return numeric - closed

        assert_halves_with_the_band(residual, f"I at {w}")


def test_the_one_line_derivative_matches_a_finite_difference():
    temperature, mu = 0.37, 0.21
    step = 1e-5
    for w in (0.8 + 0.35j, 0.4 - 0.6j):
        difference = (
            ut.single_line(w + step, mu, temperature)
            - ut.single_line(w - step, mu, temperature)
        ) / (2 * step)
        assert ut.single_line_derivative(w, mu, temperature) == pytest.approx(
            difference, rel=1e-7
        )


@pytest.mark.parametrize("t1, t2", RATIOS)
def test_the_resolvent_pair_converges_to_the_closed_form(t1, t2):
    """``L`` is cutoff free: the two bandwidth logarithms cancel in it.

    Which is the point -- ``L`` is the coefficient of the whole bandwidth
    dependence of ``M``, so if it carried a logarithm of its own the
    cancellation argument would fail.
    """
    closed = ut.resolvent_pair(A1, A3, MU1, t1)

    def residual(bandwidth):
        return (
            complex_quad(
                lambda w: ut.fermi(w + 0j, MU1, t1) / ((w - A1) * (w - A3)),
                -bandwidth,
                bandwidth,
                (MU1 - 60 * t1, MU1 + 60 * t1, A1.real, A3.real),
            )
            - closed
        )

    assert_halves_with_the_band(residual, "L")


@pytest.mark.parametrize("t1, t2", RATIOS)
def test_the_two_fermi_integral_matches_quadrature(t1, t2):
    """``P``: the piece the two imaginary periods obstruct.

    This is the one that has no equal-temperature counterpart -- at ``T1 = T2``
    it is what the Bose identity collapses into -- so agreement at unequal
    temperatures is the whole point of the section.
    """
    numeric = complex_quad(
        lambda w: (
            ut.fermi(w + 0j, MU1, t1)
            * ut.fermi(A2 - w, MU2, t2)
            / ((w - A1) * (w - A3))
        ),
        -200.0,
        200.0,
        (MU1 - 60 * t1, MU1 + 60 * t1, (A2 - MU2).real, A1.real, A3.real),
    )
    closed = ut.two_fermi(A1, A2, A3, MU1, t1, MU2, t2)
    assert abs(numeric - closed) < 1e-10, f"{numeric} vs {closed}"


@pytest.mark.parametrize("t1, t2", RATIOS)
def test_the_residue_sum_converges_to_the_closed_form(t1, t2):
    """``Q``'s integrand falls as ``ln|w| / w^2``, so the residual carries a
    logarithm too; over three doublings that is still within the window."""
    closed = ut.residue_sum(A1, A2, A3, MU1, t1, MU2, t2)

    def residual(bandwidth):
        return (
            complex_quad(
                lambda w: (
                    ut.fermi(w + 0j, MU1, t1)
                    * psi(0.5 + 1j * (A2 - w - MU2) / (TWO_PI * t2))
                    / ((w - A1) * (w - A3))
                ),
                -bandwidth,
                bandwidth,
                (MU1 - 60 * t1, MU1 + 60 * t1, A1.real, A3.real),
            )
            - closed
        )

    assert_halves_with_the_band(residual, "Q")


@pytest.mark.slow
@pytest.mark.parametrize(
    "t1, t2", [pytest.param(0.30, 0.30, id="equal"), pytest.param(0.30, 0.15, id="2:1")]
)
def test_the_assembled_master_integral_converges_to_the_closed_form(t1, t2):
    """The whole of [explainer:eq:master], by brute force.

    The only check that the three pieces are assembled with the right signs,
    and the only one that exercises the bandwidth term rather than cancelling
    it. Two nested adaptive integrations at three bandwidths, hence slow --
    and restricted to two ratios for the same reason.

    The note's own verification of [explainer:eq:MQPL] is this measurement
    (its table at ``D = 400, 1600, 6400``), and it reaches the same conclusion:
    every residual falls as ``1/D``, so the discrepancy is the truncation of
    the numerical integral and not of the closed form.
    """

    def residual(bandwidth):
        def inner(first):
            return complex_quad(
                lambda second: ut.fermi(second + 0j, MU2, t2) / (first + second - A2),
                -bandwidth,
                bandwidth,
                (MU2 - 60 * t2, MU2 + 60 * t2, (A2 - first).real),
            )

        numeric = complex_quad(
            lambda first: (
                ut.fermi(first + 0j, MU1, t1)
                * inner(first)
                / ((first - A1) * (first - A3))
            ),
            -bandwidth,
            bandwidth,
            (MU1 - 60 * t1, MU1 + 60 * t1, A1.real, A3.real),
        )
        return numeric - ut.master_at_bandwidth(A1, A2, A3, MU1, t1, MU2, t2, bandwidth)

    residuals = [abs(residual(band)) for band in (400.0, 1600.0, 6400.0)]
    # Four times the band, four times smaller.
    for coarse, fine in zip(residuals, residuals[1:]):
        assert 3.2 < coarse / fine < 5.0, residuals


def test_the_tolerance_is_a_convergence_parameter():
    """Tightening the tolerance must not move an already-rational ratio."""
    t1, t2 = 0.28, 0.20
    values = [
        ut.two_fermi(A1, A2, A3, MU1, t1, MU2, t2, tolerance=tolerance)
        for tolerance in (1e-3, 1e-6, 1e-9)
    ]
    for value in values[1:]:
        assert abs(value - values[0]) < 1e-12 * abs(values[0])


def test_an_irrational_ratio_converges_as_the_tolerance_tightens():
    """The snap is an approximation of the *model*, and it has to converge.

    A ratio no rational hits exactly is the case the tolerance exists for, so
    the answer must settle as it is tightened -- otherwise the parameter is
    decoration.
    """
    t1, t2 = 0.30, 0.20 * math.sqrt(2.0)
    loose = ut.two_fermi(A1, A2, A3, MU1, t1, MU2, t2, tolerance=1e-3)
    tight = ut.two_fermi(A1, A2, A3, MU1, t1, MU2, t2, tolerance=1e-5)
    tighter = ut.two_fermi(A1, A2, A3, MU1, t1, MU2, t2, tolerance=1e-7)
    assert abs(tighter - tight) < 0.3 * abs(tight - loose)


def test_the_temperature_actually_solved_is_reported():
    """The caller is told what was solved, not merely what was asked."""
    p, q, effective = ut.commensurate(0.30, 0.15)
    assert (p, q) == (2, 1)
    assert effective == pytest.approx(0.15, rel=1e-15)

    p, q, effective = ut.commensurate(0.30, 0.20 * math.sqrt(2.0))
    assert 0.30 / effective == pytest.approx(p / q, rel=1e-15)
    assert effective == pytest.approx(0.20 * math.sqrt(2.0), rel=1e-6)


def test_a_ratio_too_costly_to_snap_raises_with_the_trade():
    with pytest.raises(ut.CommensurateError, match="loosen the tolerance"):
        ut.commensurate(1.0, math.pi, tolerance=1e-14, cost_limit=200)


# -- many terminals ---------------------------------------------------------
#
# A device has one temperature per reservoir, and the second-order kernel pairs
# them two at a time. Snapping each pair on its own would give one lead
# different effective temperatures in different diagrams, so the snap has to be
# a property of the device.


def test_every_reservoir_lands_on_one_grid():
    multiples, quantum = ut.commensurate_temperatures([0.28, 0.20, 0.35, 0.20])
    assert multiples.tolist() == [28, 20, 35, 20]
    assert quantum == pytest.approx(0.01, rel=1e-12)


def test_equal_temperatures_cost_nothing():
    multiples, quantum = ut.commensurate_temperatures([0.3, 0.3, 0.3, 0.3])
    assert multiples.tolist() == [1, 1, 1, 1]
    assert quantum == pytest.approx(0.3, rel=1e-15)


def test_the_grid_is_the_coarsest_that_meets_the_tolerance():
    """The cost of a line pair is ``n_i + n_j``, so a needlessly fine grid is
    a needlessly slow kernel."""
    coarse, _ = ut.commensurate_temperatures([0.3, 0.2001], tolerance=1e-2)
    fine, _ = ut.commensurate_temperatures([0.3, 0.2001], tolerance=1e-9)
    assert coarse.max() < fine.max()


def test_the_device_snap_makes_every_pair_ratio_rational():
    """Which is the point: with N reservoirs there are N^2 ordered pairs and
    all of them have to be commensurate at once, in one consistent model."""
    requested = [0.31, 0.19, 0.27]
    multiples, quantum = ut.commensurate_temperatures(requested, tolerance=1e-6)
    effective = multiples * quantum
    for first in effective:
        for second in effective:
            p, q, snapped = ut.commensurate(float(first), float(second))
            # Already exactly commensurate, so the pairwise snap moves nothing.
            assert snapped == pytest.approx(float(second), rel=1e-12)


def test_a_device_that_cannot_be_gridded_raises_with_the_trade():
    with pytest.raises(ut.CommensurateError, match="loosen the tolerance"):
        ut.commensurate_temperatures([1.0, math.pi], tolerance=1e-15, cost_limit=50)


def test_bad_temperatures_are_refused():
    for bad in ([], [0.3, 0.0], [0.3, -0.1], [0.3, math.nan]):
        with pytest.raises(ValueError):
            ut.commensurate_temperatures(bad)


def test_the_residue_count_is_a_convergence_parameter():
    coarse = ut.residue_sum(A1, A2, A3, MU1, 0.30, MU2, 0.15, terms=200)
    fine = ut.residue_sum(A1, A2, A3, MU1, 0.30, MU2, 0.15, terms=2000)
    # The tail integral is itself adaptive, so the two differ by its own
    # accuracy rather than by anything to do with where the sum was cut.
    assert abs(coarse - fine) < 1e-7 * abs(fine)


def test_coincident_cut_constants_take_the_removable_branch():
    """``a1 = a3`` is the representation's only singularity, and it is
    removable [explainer:sec:dTderiv] -- the five coincidences of the
    equal-temperature forms have no counterpart here."""
    t1, t2 = 0.30, 0.15
    limit = ut.resolvent_pair(A1, A1, MU1, t1)
    for step in (1e-3, 1e-4, 1e-5):
        near = ut.resolvent_pair(A1, A1 + step, MU1, t1)
        assert abs(near - limit) < 50.0 * step * abs(limit)

    pinched = ut.two_fermi(A1, A2, A1, MU1, t1, MU2, t2)
    approached = ut.two_fermi(A1, A2, A1 + 1e-6, MU1, t1, MU2, t2)
    assert abs(pinched - approached) < 1e-4 * abs(pinched)


def test_equal_temperatures_are_the_shortest_member_of_the_family():
    """``T1 = T2`` is ``p = q = 1``, not a separate branch."""
    assert ut.commensurate(0.3, 0.3)[:2] == (1, 1)
    assert ut.commensurate(0.3, 0.15)[:2] == (2, 1)
    assert ut.commensurate(0.28, 0.20)[:2] == (7, 5)
