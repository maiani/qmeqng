"""The four-vertex integrals when the two lines sit at different temperatures.

``integrals.py`` evaluates the second-order diagrams in closed form, and does it
by way of the Bose identity [explainer:eq:bosetrick], which needs both
occupations to share an exponential scale. At a thermal bias they do not, and
that one step is the whole obstruction: everything else in the second-order
machinery -- the enumeration, the cut energies, the insertion, the bandwidth
cancellation -- is untouched by ``dT`` [explainer:sec:dTsafe].

This module is the replacement. Every second-order diagram is a specialisation
of one object [explainer:eq:master],

    M(D) = int int dw1 dw2  f1(w1) f2(w2)
           / [ (w1 - a1) (w1 + w2 - a2) (w1 - a3) ]

with each ``f_j`` at its own ``(mu_j, T_j)`` and ``a_1, a_2, a_3`` the complex
cut constants, whose imaginary parts carry the Laplace variable and the branch
signs. Hole lines send ``f -> 1 - f``; the crossed topology moves ``w2`` into the
third denominator. Neither changes anything here.

## The reduction

Doing the inner integral first and substituting the one-line result
[explainer:eq:Icomplex] splits ``M`` into exactly three pieces
[explainer:eq:MQPL]:

    M(D) = Q + 2 pi i P - [ i pi / 2 + ln(D / 2 pi T2) ] L

* ``L`` is a difference of one-line integrals over the same pair of poles
  [explainer:eq:Ldef]. Each carries ``-ln(D / 2 pi T1)`` and the two cancel, so
  ``L`` is cutoff free.
* ``P`` is the two-Fermi master integral [explainer:eq:Pclosed], a finite sum of
  ``p + q`` digamma pairs.
* ``Q`` is an absolutely convergent residue sum [explainer:eq:Qsum] whose terms
  fall as ``ln n / n^2``.

**The entire bandwidth dependence is the single term** ``-ln(D / 2 pi T2) L``,
whose coefficient is a lower-order structure -- one line, two resolvents -- that
the branch partner reproduces identically. So it cancels in the pair at any
``dT``, exactly as the identity collapse does at first order
[explainer:eq:identitycollapse], and :func:`master` returns the cutoff-free part
together with ``L`` so an assembly can *check* the cancellation rather than
assume it.

## The one price: commensurate temperatures

``f_1`` has imaginary period ``2 pi i T1`` and ``f_2`` has ``2 pi i T2``, so
their product is periodic only when ``T1 / T2`` is rational, and a closed form
built from finitely many digammas exists exactly then
[explainer:eq:commensurate]. For an irrational ratio the residue sum becomes a
Lerch-type series instead.

So the ratio is snapped to ``p / q`` with a bounded denominator, and **the
denominator bound is a convergence parameter, not a convention**: raising it
must not move an observable, and ``tests/test_unequal_temperature.py`` asserts
that it does not. The cost is ``p + q`` digamma pairs, so a ratio of ``7/5``
costs twelve and an unlucky irrational costs as many as the bound allows.
``T1 = T2`` is ``p = q = 1``, the shortest member of the family -- which is the
precise sense in which the equal-temperature closed forms are special rather
than general.

## Scope

Scalar in the cut constants, where the rest of the second-order assembly is
written to evaluate whole columns (``AGENTS.md``, on where the time goes). That
is a deliberate first cut: this is the correctness layer, and the equal
temperature path is untouched and still takes the fast route.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy.integrate import quad
from scipy.special import psi

from ..specfunc import polygamma_complex

TWO_PI = 2.0 * math.pi

# Largest denominator allowed when snapping ``T1 / T2`` to a rational. Sixty-four
# resolves every ratio a user is likely to type and bounds the cost at a few
# hundred digamma pairs in the worst case.
DENOMINATOR_LIMIT = 64

# Terms summed explicitly in ``Q`` before the Euler--Maclaurin tail takes over.
# The terms fall as ``ln n / n^2``, so this is generous; it is a convergence
# parameter and a test raises it.
RESIDUE_TERMS = 600

# ``|a1 - a3|`` below this takes the removable-singularity branch
# [explainer:sec:dTderiv]. The representation is singular only there -- the five
# coincidences of the equal-temperature forms have no counterpart, because the
# products of Fermi and principal-value functions that produced them are absent.
COINCIDENCE_FLOOR = 1.0e-8


def fermi(w: complex, mu: float, temperature: float) -> complex:
    """``1 / (exp((w - mu) / T) + 1)`` at complex argument.

    ``specfunc.fermi`` is the real, vectorised, overflow-safe version; this one
    has to accept a complex ``w`` because the cut constants are complex, so it
    guards the real part instead.
    """
    z = (w - mu) / temperature
    if z.real > 500.0:
        return 0.0 + 0.0j
    if z.real < -500.0:
        return 1.0 + 0.0j
    return 1.0 / (np.exp(z) + 1.0)


def single_line(w: complex, mu: float, temperature: float) -> complex:
    """``I_T(w)`` without its bandwidth logarithm [explainer:eq:Icomplex].

    The full integral carries an additive ``-ln(D / 2 pi T)``; it is dropped
    here and accounted for once, in :func:`master`, because that is where the
    cancellation is visible.

    The branch sign follows ``Im w``, which is what makes this a retarded
    object: the cut constants of a retarded kernel have ``Im a_1, Im a_3 < 0``.
    """
    sign = 1.0 if w.imag > 0.0 else -1.0
    return (
        psi(0.5 + sign * 1j * (w - mu) / (TWO_PI * temperature))
        + sign * (2j * math.pi * fermi(w, mu, temperature) - 1j * math.pi / 2)
    )


def single_line_derivative(w: complex, mu: float, temperature: float) -> complex:
    """``d I_T / d w`` [explainer:eq:dI]; the bandwidth logarithm drops out."""
    sign = 1.0 if w.imag > 0.0 else -1.0
    occupation = fermi(w, mu, temperature)
    return (
        1j * sign / (TWO_PI * temperature)
        * polygamma_complex(
            0.5 + sign * 1j * (w - mu) / (TWO_PI * temperature), 1
        )
        - 2j * math.pi * sign * occupation * (1.0 - occupation) / temperature
    )


def commensurate(
    first: float, second: float, *, denominator_limit: int = DENOMINATOR_LIMIT
) -> tuple[int, int]:
    """``(p, q)`` coprime with ``T1 / T2 ~ p / q`` [explainer:eq:commensurate].

    Returns the numerator and denominator of the snapped ratio, so that the
    common period is ``P_0 = 2 pi i q T1 = 2 pi i p T2``.
    """
    if first <= 0.0 or second <= 0.0:
        raise ValueError("temperatures must be positive")
    ratio = Fraction(first / second).limit_denominator(denominator_limit)
    return ratio.numerator, ratio.denominator


def _ladder_weight(w: complex, a1: complex, a3: complex, period: complex):
    """``S(w)`` of [explainer:eq:Sdef], with its removable singularity."""
    if abs(a1 - a3) < COINCIDENCE_FLOOR:
        # [explainer:eq:Sdeg]: the pole at a1 = a3 is removable and the limit is
        # a trigamma, exactly as the equal-temperature degenerate branches are.
        return polygamma_complex((w - a1) / period, 1) / period**2
    return (
        psi((w - a3) / period) - psi((w - a1) / period)
    ) / (period * (a1 - a3))


def two_fermi(
    a1: complex, a2: complex, a3: complex,
    mu1: float, t1: float, mu2: float, t2: float,
    *, denominator_limit: int = DENOMINATOR_LIMIT,
) -> complex:
    """``P`` of [explainer:eq:Pclosed]: the piece the two periods obstruct.

    Closing upward, the poles form two ladders that repeat with the common
    period, so the residues differ between periods only through the rational
    factor and the sum over periods is a digamma difference.
    """
    p, q = commensurate(t1, t2, denominator_limit=denominator_limit)
    period = 2j * math.pi * q * t1
    total = 0.0 + 0.0j
    for k in range(q):
        site = mu1 + 1j * math.pi * t1 * (2 * k + 1)
        total -= t1 * fermi(a2 - site, mu2, t2) * _ladder_weight(
            site, a1, a3, period
        )
    for j in range(p):
        site = a2 - mu2 + 1j * math.pi * t2 * (2 * j + 1)
        total += t2 * fermi(site, mu1, t1) * _ladder_weight(
            site, a1, a3, period
        )
    return 2j * math.pi * total


def _residue_term(
    n: float, a1: complex, a3: complex,
    mu1: float, t1: float, gamma: complex, ratio: float,
) -> complex:
    site = mu1 + 1j * math.pi * t1 * (2.0 * n + 1.0)
    return (
        -2j * math.pi * t1
        * psi(0.5 + 1j * gamma / (TWO_PI * t1 / ratio) + ratio * (n + 0.5))
        / ((site - a1) * (site - a3))
    )


def residue_sum(
    a1: complex, a2: complex, a3: complex,
    mu1: float, t1: float, mu2: float, t2: float,
    *, terms: int = RESIDUE_TERMS,
) -> complex:
    """``Q`` of [explainer:eq:Qsum], summed with an integral tail.

    The digamma argument *increases* with ``n``, so no pole is approached and
    the terms fall as ``ln n / n^2``: absolutely convergent, with no cutoff and
    no principal value. The tail is taken as an integral from the midpoint,
    which is the Euler--Maclaurin leading term and is what makes a few hundred
    explicit terms enough.
    """
    ratio = t1 / t2
    gamma = a2 - mu2 - mu1
    head = sum(
        _residue_term(n, a1, a3, mu1, t1, gamma, ratio) for n in range(terms)
    )
    edge = terms - 0.5

    def tail(part):
        return quad(
            lambda t: part(_residue_term(edge + t, a1, a3, mu1, t1, gamma, ratio)),
            0.0, np.inf, limit=200,
        )[0]

    return head + tail(lambda value: value.real) + 1j * tail(
        lambda value: value.imag
    )


def resolvent_pair(
    a1: complex, a3: complex, mu1: float, t1: float
) -> complex:
    """``L`` of [explainer:eq:Ldef]: one line against two resolvents.

    Cutoff free, because each one-line integral carries the same bandwidth
    logarithm and the difference cancels it. This is the coefficient of the
    whole bandwidth dependence of ``M``, and it is a *lower-order* structure --
    which is why the branch partner reproduces it and the logarithm cancels at
    any thermal bias [explainer:sec:dTsafe].
    """
    if abs(a1 - a3) < COINCIDENCE_FLOOR:
        return single_line_derivative(a1, mu1, t1)
    return (
        single_line(a1, mu1, t1) - single_line(a3, mu1, t1)
    ) / (a1 - a3)


def master(
    a1: complex, a2: complex, a3: complex,
    mu1: float, t1: float, mu2: float, t2: float,
    *, denominator_limit: int = DENOMINATOR_LIMIT, terms: int = RESIDUE_TERMS,
) -> tuple[complex, complex]:
    """``(cutoff-free part of M, L)`` [explainer:eq:MQPL].

    Returns the two separately rather than a single number, because the
    bandwidth term ``-ln(D / 2 pi T2) L`` is not negligible -- it is *cancelled*,
    between branch partners, and an assembly that adds these up should be able
    to assert that the ``L`` values cancel rather than trusting that they do.
    """
    left = resolvent_pair(a1, a3, mu1, t1)
    value = (
        residue_sum(a1, a2, a3, mu1, t1, mu2, t2, terms=terms)
        + 2j * math.pi * two_fermi(
            a1, a2, a3, mu1, t1, mu2, t2,
            denominator_limit=denominator_limit,
        )
        - 1j * math.pi / 2 * left
    )
    return value, left


def master_at_bandwidth(
    a1: complex, a2: complex, a3: complex,
    mu1: float, t1: float, mu2: float, t2: float, bandwidth: float,
    **options,
) -> complex:
    """``M(D)`` including the bandwidth term, for checking against quadrature.

    Not for use in a kernel: the whole point of [explainer:sec:dTsafe] is that
    the logarithm cancels, so a kernel should never need a ``D``. This exists so
    that the closed form can be compared against a finite-band numerical
    integral, which is the only way to check it.
    """
    value, left = master(a1, a2, a3, mu1, t1, mu2, t2, **options)
    return value - math.log(bandwidth / (TWO_PI * t2)) * left
