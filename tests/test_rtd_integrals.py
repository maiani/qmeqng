"""The four-vertex closed forms: parities, symmetries, and every limit branch.

The degenerate limits mix ``phi``, ``phi'``, ``phi''``, ``f`` and ``f'`` against
a cancelling ``b(g) ~ 1/g``, and cannot be checked by inspection. The only
reliable check is numerical continuity: evaluate the generic form at
``|x - y| = 1e-3, 1e-4, ...`` and confirm it approaches the limit branch
[explainer:sec:degenerate]. Doing that for all five limits is what this module
is for -- and it is what showed the note's [explainer:eq:Ddeg3] to carry the
wrong sign on its ``f(x) phi'(x)`` term.
"""

from __future__ import annotations

import numpy as np
import pytest

from qmeqng.rtd import integrals

REACH = integrals.SERIES_REACH


def _scalar(value) -> float:
    """The integrals broadcast, so a one-point evaluation still comes back
    shaped; this is the cost of a vectorised layer and not worth hiding."""
    return float(np.ravel(value)[0])


@pytest.mark.parametrize("family", [integrals.direct, integrals.exchange])
@pytest.mark.parametrize("branch", [+1.0, -1.0])
def test_symmetric_in_the_two_outer_arguments(family, branch):
    """Both families are symmetric under ``x <-> y``: the two outer cuts are
    interchangeable once the middle one is fixed."""
    rng = np.random.default_rng(11)
    x, g, y = (rng.normal(0.0, 3.0, 200) for _ in range(3))
    assert np.allclose(
        family(branch, x, g, y), family(branch, y, g, x), rtol=1e-9, atol=1e-12
    )


def test_exchange_is_odd_in_the_branch_index():
    """A branch-even piece in the crossed family is a sign error, because it is
    the odd part that cancels the dropped bandwidth logarithm between branch
    partners [explainer:app:secondorder]."""
    rng = np.random.default_rng(12)
    x, g, y = (rng.normal(0.0, 3.0, 400) for _ in range(3))
    plus = integrals.exchange(+1.0, x, g, y)
    minus = integrals.exchange(-1.0, x, g, y)
    assert np.allclose(plus, -minus, rtol=0, atol=1e-14)


def test_direct_is_odd_apart_from_one_named_term():
    """``D`` is odd in the branch except for the lone ``dphi / 2(x - y)``."""
    rng = np.random.default_rng(13)
    x, g, y = (rng.normal(0.0, 3.0, 400) for _ in range(3))
    from qmeqng import specfunc

    even = 0.5 * (integrals.direct(+1.0, x, g, y) + integrals.direct(-1.0, x, g, y))
    lone = (specfunc.phi(x) - specfunc.phi(y)) / (x - y)
    assert np.allclose(even, 0.5 * lone, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("family", "limit", "approach"),
    [
        # (which family, what is degenerate, how to walk into it)
        (integrals.direct, "x = y", lambda d: (0.8 + d, 1.3, 0.8)),
        (integrals.direct, "g = 0", lambda d: (0.8, d, -0.4)),
        (integrals.exchange, "g = x + y", lambda d: (0.7, 1.1 + d, 0.4)),
        (integrals.exchange, "g = 0", lambda d: (0.7, d, -0.4)),
    ],
)
def test_single_limits_are_reached_continuously(family, limit, approach):
    at_limit = _scalar(family(1.0, *approach(0.0)))
    errors = [
        abs(_scalar(family(1.0, *approach(delta))) - at_limit) / abs(at_limit)
        for delta in (1e-3, 1e-4, 1e-5)
    ]
    assert errors[0] < 1e-2, f"{limit}: not even close"
    # First order in the offset, so each decade of delta buys a decade.
    assert errors[1] < 0.2 * errors[0], limit
    assert errors[2] < 0.2 * errors[1], limit


@pytest.mark.parametrize(
    ("family", "approach"),
    [
        (integrals.direct, lambda d: (0.8 + d, d, 0.8)),
        (integrals.exchange, lambda d: (0.7, d, -0.7 + d)),
    ],
)
def test_double_limits_are_reached_continuously(family, approach):
    """Approaching a double limit along a diagonal converges to the limit value,
    first order in the offset."""
    at_limit = _scalar(family(1.0, *approach(0.0)))
    first = abs(_scalar(family(1.0, *approach(1e-3))) - at_limit) / abs(at_limit)
    second = abs(_scalar(family(1.0, *approach(1e-4))) - at_limit) / abs(at_limit)
    assert first < 1e-2
    assert second < 0.25 * first


def test_every_branch_is_finite_including_exactly_on_the_limits():
    """`np.where` evaluates all branches, so an unguarded division would leave a
    nan that survives the selection."""
    rng = np.random.default_rng(14)
    n = 600
    x, g, y = (rng.normal(0.0, 3.0, n) for _ in range(3))
    x[:100] = y[:100]
    g[100:200] = 0.0
    x[200:250] = y[200:250]
    g[200:250] = 0.0
    g[250:350] = x[250:350] + y[250:350]
    g[350:400] = 0.0
    y[350:400] = -x[350:400]
    branch = rng.choice([-1.0, 1.0], n)
    for family in (integrals.direct, integrals.exchange):
        value = family(branch, x, g, y)
        assert np.all(np.isfinite(value)), family.__name__


@pytest.mark.parametrize(
    ("value_only", "with_shift"),
    [
        (integrals.direct, integrals.direct_with_shift),
        (integrals.exchange, integrals.exchange_with_shift),
    ],
)
def test_shift_derivative_matches_a_central_difference(value_only, with_shift):
    """The tangent is the derivative under a *uniform* shift of all three cut
    arguments, which is what the Laplace variable does to them."""
    x, g, y = np.array([0.83]), np.array([1.47]), np.array([-0.62])
    branch = np.array([1.0])
    value, shift = with_shift(branch, x, g, y)
    assert np.allclose(value, value_only(branch, x, g, y))
    previous = np.inf
    for step in (1e-2, 1e-3, 1e-4):
        difference = (
            value_only(branch, x + step, g + step, y + step)
            - value_only(branch, x - step, g - step, y - step)
        ) / (2.0 * step)
        error = _scalar(np.abs(difference - shift) / np.abs(shift))
        assert error < previous
        previous = error
    assert previous < 1e-8, "second-order convergence to an exact derivative"


def test_the_series_reach_is_a_convergence_parameter_not_a_convention():
    """Away from every singular set the answer must not depend on the reach."""
    x, g, y = np.array([0.8]), np.array([1.3]), np.array([-0.5])
    saved = integrals.SERIES_REACH
    try:
        values = []
        for reach in (1e-2, 1e-3, 1e-4):
            integrals.SERIES_REACH = reach
            values.append(
                [
                    _scalar(family(1.0, x, g, y))
                    for family in (integrals.direct, integrals.exchange)
                ]
            )
        assert np.allclose(values, values[0], rtol=0, atol=0)
    finally:
        integrals.SERIES_REACH = saved


# Where each family meets a removable singularity, walked into along a
# direction that leaves every other argument generic, and the doubly singular
# corners along a diagonal.
NEAR_SINGULAR = [
    ("D x = y", integrals.direct, lambda d: (0.8 + d, 1.3, 0.8)),
    ("D g = 0", integrals.direct, lambda d: (0.8, d, -0.4)),
    ("D both", integrals.direct, lambda d: (0.8 + d, 0.7 * d, 0.8)),
    ("X g = x + y", integrals.exchange, lambda d: (0.7, 1.1 + d, 0.4)),
    ("X g = 0", integrals.exchange, lambda d: (0.7, d, -0.4)),
    ("X both", integrals.exchange, lambda d: (0.7, d, -0.7 + 0.6 * d)),
]


@pytest.mark.parametrize(("label", "family", "approach"), NEAR_SINGULAR)
def test_the_closed_forms_are_accurate_near_the_singular_sets(label, family, approach):
    """Not only on the singular sets: within 1e-9 to 1e-4 of them as well.

    A quotient whose numerator vanishes there loses every digit before a floor
    near machine precision is reached: at a distance of 1e-9 from both singular
    sets of ``X`` it errs by 1e4. Every divided difference is therefore summed as
    its midpoint series below ``SERIES_REACH`` [explainer:eq:dualsafe], and the
    reference here is the generic form at fifty digits.
    """
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 50

    def phi(z):
        return -mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * z / (2 * mp.pi)))

    def fermi(z):
        return 1 / (mp.exp(z) + 1)

    def bose(z):
        return 1 / (mp.exp(z) - 1)

    def reference(x, g, y):
        x, g, y = mp.mpf(x), mp.mpf(g), mp.mpf(y)
        if family is integrals.direct:
            return (
                (fermi(x) + bose(g)) * phi(g - x)
                - (fermi(y) + bose(g)) * phi(g - y)
                - (bose(g) + mp.mpf(1) / 2) * (phi(x) - phi(y))
                + (phi(x) - phi(y)) / 2
            ) / (x - y)
        return (
            (fermi(x) + bose(g)) * (phi(g - x) - phi(y))
            + (fermi(y) + bose(g)) * (phi(g - y) - phi(x))
        ) / (g - x - y)

    for distance in (1e-9, 1e-7, 1e-5, 1e-4):
        arguments = approach(distance)
        want = float(reference(*arguments))
        got = _scalar(family(1.0, *[np.array([a]) for a in arguments]))
        assert abs(got - want) <= 1e-12 * max(abs(want), 1e-3), (
            label,
            distance,
            got,
            want,
        )


@pytest.mark.parametrize(("label", "family", "approach"), NEAR_SINGULAR)
def test_the_series_and_the_direct_quotient_meet_at_the_reach(label, family, approach):
    """Either side of ``SERIES_REACH`` the two evaluations agree to roundoff.

    The two points straddle the reach by a relative 1e-12, so that the change
    of the function between them is below the tolerance.
    """
    below = _scalar(
        family(1.0, *[np.array([a]) for a in approach(REACH * (1 - 1e-12))])
    )
    above = _scalar(
        family(1.0, *[np.array([a]) for a in approach(REACH * (1 + 1e-12))])
    )
    assert abs(below - above) <= 1e-12 * max(abs(below), 1e-3), (label, below, above)


@pytest.mark.parametrize(("label", "family", "approach"), NEAR_SINGULAR)
def test_the_derivative_on_each_singular_set_is_that_of_the_function(
    label, family, approach
):
    """A dual differentiates the expression that runs, and the uniform shift moves
    ``g`` off ``g = 0`` and ``g - x - y`` off zero. On each singular set the tangent
    must match a central difference that steps off it."""
    with_shift = (
        integrals.direct_with_shift
        if family is integrals.direct
        else integrals.exchange_with_shift
    )
    x, g, y = (np.array([a]) for a in approach(0.0))
    for branch in (1.0, -1.0):
        _, tangent = with_shift(np.array([branch]), x, g, y)
        step = 1e-4
        upper = _scalar(family(branch, x + step, g + step, y + step))
        lower = _scalar(family(branch, x - step, g - step, y - step))
        difference = (upper - lower) / (2 * step)
        scale = max(abs(difference), abs(_scalar(family(branch, x, g, y))))
        assert abs(_scalar(tangent) - difference) <= 1e-7 * scale, (label, branch)
