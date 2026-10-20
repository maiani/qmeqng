"""The two four-vertex integral families, over whole columns of a diagram table.

A four-vertex diagram is a double energy integral [explainer:eq:doubleint]. Doing
the line that crosses one cut, factoring the remaining Fermi pair with the Bose
identity [explainer:eq:bosetrick], and doing what is left reduces it to one of
two closed forms [explainer:sec:reduction]:

    D(s; x, g, y)      nested lines, the ``direct`` family
    X(s; x, g, y)      crossed lines, the ``exchange`` family

with ``x`` and ``y`` the two outer cut arguments, ``g`` the middle one, all
dimensionless, and ``s`` the middle branch index ``p_2``. The closed forms are
[explainer:eq:directclosed] and [explainer:eq:exchangeclosed].

Both are equal-temperature forms, and exactly one step needs that: the Bose
identity requires the two occupations to share an exponential scale
[explainer:sec:dTbreaks]. When the leads differ,
:func:`~qmeqng.rtd.second_order.second_order_kernel` routes to
:mod:`qmeqng.rtd.unequal_integrals` instead, which replaces this module and
:mod:`qmeqng.rtd.pole_integrals` together.

## Degenerate limits are masks, not branches

Each closed form has apparent poles -- ``x = y`` and ``g = 0`` for ``D``,
``g = x + y`` and ``g = 0`` for ``X`` -- and they are hit at *every* degeneracy,
every resonance and at zero bias, not in exotic corners. All are removable. The
limits are evaluated as separate expressions and selected with a mask rather
than reached through an ``if/elif`` cascade: the cascade cannot vectorise, and
naming the condition is what makes the branch readable.

Every limit is checked by *numerical continuity* in
``tests/test_rtd_integrals.py`` -- the generic form at ``|x - y| = 1e-3, 1e-4,
...`` must approach the limit branch -- because these expressions mix ``phi``,
``phi'``, ``phi''``, ``f`` and ``f'`` against a cancelling ``b(g) ~ 1/g`` and
cannot be checked by inspection.

## One copy of the algebra, two uses

Every expression below is written once and evaluated either on plain arrays or
on :mod:`qmeqng.dual` numbers. Seeding the three cut arguments with a unit
tangent gives the derivative of the diagram with respect to a **uniform shift of
all three cut energies**, which is what the Laplace variable does to it
(``zeta = i z`` shifts each cut energy by ``-zeta``, so ``dJ/dzeta = -dJ/dE``),
and hence the stored ``dK/dzeta`` the noise formula needs -- exactly, with no
step size.

That holds only because every limit is an expansion about a symmetric point,
correct to second order in every direction [explainer:eq:dualsafe]. A dual
differentiates the expression that runs, not the function it stands for, and
the uniform shift moves ``g`` off ``g = 0`` and ``g - x - y`` off zero: a limit
valid only on the singular set would carry a wrong tangent there.

## A free structural check

``X`` is odd in ``s``. ``D`` is odd in ``s`` apart from the lone
``(1/2) dphi / (x - y)`` term. That asymmetry is what makes the dropped
bandwidth logarithm cancel between branch partners, so an exchange integral with
any branch-even part has a sign error [explainer:app:secondorder].
"""
from __future__ import annotations

import numpy as np

from .. import dual as ad

# Below this, in units of temperature, every divided difference -- of phi, its
# derivatives or the Fermi function, in ``x - y``, ``g`` or ``g - x - y`` -- is
# summed as its Taylor series about the midpoint through the fourth order
# [explainer:eq:dualsafe]. The series then errs by about reach^6/322560, and the
# direct quotient by eps/reach times the cancellation in its numerator. Measured
# against fifty-digit references either side of the reach, this choice balances
# them: 1e-14 on the series side and 2e-13 on the direct side, where 1e-2 gives
# 1.5e-12 on the direct side and 5e-2 gives 1.2e-12 on the series side. A floor
# near machine precision leaves the direct quotient in charge where it has lost
# every digit: at a distance of 1e-9 from both singular sets of ``X`` it errs by
# 1e4.
SERIES_REACH = 2.0e-2

HALF = 0.5


def _safe(denominator, mask: np.ndarray):
    """``denominator`` with the masked entries replaced by one.

    The masked entries are the ones a limit branch will overwrite; replacing
    them keeps the generic expression from producing infinities whose ``nan``
    would survive the selection.
    """
    return ad.where(mask, np.ones_like(ad.primal(denominator)), denominator)


def _gap_times_bose(g, small):
    """``G(g) = g b(g)``, smooth through ``g = 0``: ``1 - g/2 + g^2/12 - g^4/720`` there."""
    square = g * g
    series = 1.0 - HALF * g + square / 12.0 - square * square / 720.0
    return ad.where(small, series, g * ad.bose(_safe(g, small)))


def divided_difference(function, derivative, u, step, small):
    """``[h(u + step) - h(u)] / step``, accurate at any step.

    Where ``small`` holds it is the midpoint series
    ``h^(1)(m) + step^2/24 h^(3)(m) + step^4/1920 h^(5)(m)``, ``m = u + step/2``
    [explainer:eq:dualsafe]; elsewhere the direct quotient. ``function(v)`` is
    ``h(v)`` and ``derivative(v, n)`` is ``h^(n)(v)``, on arrays or duals.
    """
    middle = u + HALF * step
    square = step * step
    series = (
        derivative(middle, 1)
        + square / 24.0 * derivative(middle, 3)
        + square * square / 1920.0 * derivative(middle, 5)
    )
    direct = (function(u + step) - function(u)) / _safe(step, small)
    return ad.where(small, series, direct)


def _divided(order, u, step, small):
    """``[phi^(n)(u + step) - phi^(n)(u)] / step``."""
    return divided_difference(
        lambda v: ad.phi_derivative(v, order),
        lambda v, k: ad.phi_derivative(v, order + k),
        u, step, small,
    )


def _divided_fermi(u, step, small):
    """``[f(u + step) - f(u)] / step``, with :func:`qmeqng.dual.fermi_derivative`."""
    return divided_difference(
        ad.fermi,
        lambda v, k: ad.fermi_derivative(ad.fermi(v), k),
        u, step, small,
    )


def _direct(branch, x, g, y):
    """``D(s; x, g, y)`` on arrays or duals [explainer:eq:directclosed].

    ``D`` is a divided difference in its outer arguments,

        D = [F(x) - F(y)] / (x - y),
        F(u) = s [f(u) phi(g - u) - phi(u)/2 + G(g) K(u)] + phi(u)/2,

    with ``G(g) = g b(g)`` and ``K(u) = [phi(g - u) - phi(u)] / g``. It is
    evaluated term by term, so that no quotient cancels. With ``[h]`` the
    divided difference of ``h`` between ``y`` and ``x``,

        [f phi(g - .)] = [f] phi(g - x) + f(y) [phi(g - .)],
        [K] = ([phi(g - .)] - [phi]) / g,  or near g = 0
        [K] = [phi^(1)(g/2 - .)] + g^2/24 [phi^(3)(g/2 - .)]
              + g^4/1920 [phi^(5)(g/2 - .)],

    each a single-function divided difference with its own midpoint series
    [explainer:eq:dualsafe]. ``x = y`` and ``g = 0`` are therefore limits of
    those series rather than branches of ``D``: the value is accurate near the
    singular sets and not only on them, and a dual tangent through it is the
    tangent of ``D``. On the singular sets the values are those of
    [explainer:eq:Ddeg1]--[explainer:eq:Ddeg3].
    """
    spread = x - y
    small_spread = np.abs(ad.primal(spread)) < SERIES_REACH
    small_gap = np.abs(ad.primal(g)) < SERIES_REACH

    def descending(order, start):
        """``[phi^(n)(start - (x - y)) - phi^(n)(start)] / (x - y)``."""
        return -_divided(order, start, -spread, small_spread)

    phi_outer = _divided(0, y, spread, small_spread)          # [phi]
    phi_inner = descending(0, g - y)                           # [phi(g - .)]
    fermi_outer = _divided_fermi(y, spread, small_spread)      # [f]
    shifted = HALF * g - y
    gap_square = g * g
    kernel = ad.where(                                         # [K]
        small_gap,
        descending(1, shifted)
        + gap_square / 24.0 * descending(3, shifted)
        + gap_square * gap_square / 1920.0 * descending(5, shifted),
        (phi_inner - phi_outer) / _safe(g, small_gap),
    )
    product = fermi_outer * ad.phi(g - x) + ad.fermi(y) * phi_inner
    return (
        branch * (
            product - HALF * phi_outer + _gap_times_bose(g, small_gap) * kernel
        )
        + HALF * phi_outer
    )


def _exchange(branch, x, g, y):
    """``X(s; x, g, y)`` on arrays or duals [explainer:eq:exchangeclosed].

    With ``p = g - x - y`` and ``Delta_u = [phi(u + p) - phi(u)] / p``,

        X = s [f(x) Delta_y + f(y) Delta_x + b(g) (Delta_x + Delta_y)],

    because ``g - x = y + p`` and ``g - y = x + p``. Near ``g = 0`` the last term
    is ``G(g) Q`` with ``Q = [K(x) + K(y)] / p`` and ``K`` as in :func:`_direct`;
    near ``g = 0`` and ``p = 0`` together it is the two-variable series

        Q = phi^(2)(c) + (p^2 + g^2)/24 phi^(4)(c)
            + [(p^4 + g^4)/1920 + p^2 g^2/576] phi^(6)(c),   c = g/2 - x - p/2.

    Every expansion is about a symmetric point, so the value is accurate near
    the singular sets and a dual tangent through it is right
    [explainer:eq:dualsafe]. On the singular sets the values are those of
    [explainer:eq:Xdeg1]--[explainer:eq:Xdeg2] and the triple limit.
    """
    pinch = g - x - y
    small_pinch = np.abs(ad.primal(pinch)) < SERIES_REACH
    small_gap = np.abs(ad.primal(g)) < SERIES_REACH
    spread_x = _divided(0, x, pinch, small_pinch)
    spread_y = _divided(0, y, pinch, small_pinch)

    centre = HALF * g - x - HALF * pinch
    pinch_square, gap_square = pinch * pinch, g * g
    both = (
        ad.phi_derivative(centre, 2)
        + (pinch_square + gap_square) / 24.0 * ad.phi_derivative(centre, 4)
        + (
            (pinch_square * pinch_square + gap_square * gap_square) / 1920.0
            + pinch_square * gap_square / 576.0
        ) * ad.phi_derivative(centre, 6)
    )
    gap_only = (
        _divided(0, -x, g, small_gap) + _divided(0, -y, g, small_gap)
    ) / _safe(pinch, small_pinch)
    near_resonance = _gap_times_bose(g, small_gap) * ad.where(
        small_pinch, both, gap_only
    )
    mixed = ad.where(
        small_gap,
        near_resonance,
        ad.bose(_safe(g, small_gap)) * (spread_x + spread_y),
    )
    return branch * (ad.fermi(x) * spread_y + ad.fermi(y) * spread_x + mixed)


def _prepare(branch, x, g, y):
    return np.broadcast_arrays(
        np.asarray(branch, dtype=float),
        np.asarray(x, dtype=float),
        np.asarray(g, dtype=float),
        np.asarray(y, dtype=float),
    )


def direct(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """The nested family, value only.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    return _direct(branch, x, g, y)


def exchange(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """The crossed family, value only.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    return _exchange(branch, x, g, y)


def direct_with_shift(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(D, dD/d delta)`` where ``delta`` shifts all three cut arguments.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    tuple of numpy.ndarray
        ``(D, dD/d delta)``, each real and ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    result = _direct(
        branch, ad.Dual.seed(x), ad.Dual.seed(g), ad.Dual.seed(y)
    )
    return result.value, result.tangent


def exchange_with_shift(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(X, dX/d delta)`` where ``delta`` shifts all three cut arguments.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    tuple of numpy.ndarray
        ``(X, dX/d delta)``, each real and ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    result = _exchange(
        branch, ad.Dual.seed(x), ad.Dual.seed(g), ad.Dual.seed(y)
    )
    return result.value, result.tangent
