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

FLOOR = integrals.DEGENERACY_FLOOR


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
    """Approaching a double limit along a diagonal loses digits in the generic
    form itself, so this converges only until the cancellation bites -- which is
    exactly why the floor exists."""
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


def test_the_floor_is_a_convergence_parameter_not_a_convention():
    """Away from a limit the answer must not depend on where the floor sits."""
    x, g, y = np.array([0.8]), np.array([1.3]), np.array([-0.5])
    saved = integrals.DEGENERACY_FLOOR
    try:
        values = []
        for floor in (1e-6, 1e-10, 1e-14):
            integrals.DEGENERACY_FLOOR = floor
            values.append(np.ravel(integrals.direct(1.0, x, g, y))[0])
        assert np.allclose(values, values[0], rtol=0, atol=0)
    finally:
        integrals.DEGENERACY_FLOOR = saved
