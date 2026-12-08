"""The four-vertex integrals when the two lines sit at different temperatures.

``integrals.py`` evaluates the second-order diagrams in closed form, and does it
by way of the Bose identity [explainer:eq:bosetrick], which needs both
occupations to share an exponential scale. At a thermal bias they do not, and
that one step is the whole obstruction: everything else in the second-order
machinery -- the enumeration, the cut energies, the insertion, the bandwidth
cancellation -- is untouched by ``dT`` [explainer:sec:dTsafe].

This module evaluates the replacement one scalar at a time, for checking. Every
second-order diagram is a specialisation of one object [explainer:eq:master],

    M(D) = int int dw1 dw2  f1(w1) f2(w2)
           / [ (w1 - a1) (w1 + w2 - a2) (w1 - a3) ]

with each ``f_j`` at its own ``(mu_j, T_j)`` and ``a_1, a_2, a_3`` the complex
cut constants, whose imaginary parts carry the Laplace variable and the
infinitesimals; the branch index reflects the cut energies rather than moving
an infinitesimal [explainer:sec:branchplace]. Hole lines send ``f -> 1 - f``; the crossed topology moves ``w2`` into the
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

## The one price: commensurate temperatures -- which a kernel does not pay

Read the next two sections with this in front of them: **none of it applies to a
transport calculation.** A kernel needs only the other branch, ``M^-``, and the
piece that forces a rational ratio is exactly the branch difference, so ``M^-``
is free of it [explainer:eq:Mminusclosed]. :mod:`qmeqng.rtd.unequal_integrals`
is that path and never calls anything below. What follows is the price of ``M``
itself, which is wanted only for checking the reduction against quadrature.

``f_1`` has imaginary period ``2 pi i T1`` and ``f_2`` has ``2 pi i T2``, so
their product is periodic only when ``T1 / T2`` is rational, and a closed form
built from finitely many digammas exists exactly then
[explainer:eq:commensurate]. For an irrational ratio the residue sum becomes a
Lerch-type series instead.

Something therefore has to give, and **what gives is the temperature, not the
answer**. :func:`commensurate_temperatures` moves each reservoir to the nearest
value on a common grid, within a relative tolerance the caller sets; everything
downstream is then *exact* for the moved temperatures rather than approximate
for the requested ones. That distinction is worth insisting on: an approximate
answer for the model you asked for has an error you cannot bound without doing
the calculation again, while an exact answer for a model a relative ``1e-6``
away has an error you can reason about, because the kernel is a smooth function
of temperature. The caller is told what was actually solved.

**The snap is a property of the device, not of a diagram.** A four-terminal
device has up to sixteen ordered line pairs, and snapping each pair on its own
would give one lead different effective temperatures in different diagrams --
which is not a perturbed model, it is no model at all. So the whole set is put
on one grid ``T_i = n_i tau`` once, and every pair ratio ``n_i / n_j`` is then
rational by construction. The cost of a pair is ``n_i / g + n_j / g`` ladder
sites with ``g`` their common factor, which is why keeping the multiples small
matters and why the grid is chosen to be the coarsest that meets the tolerance.

``T_1 = ... = T_N`` is ``n_i = 1``, the shortest member of the family -- the
precise sense in which the equal-temperature closed forms are special rather
than general.

## Scope

Scalar in the cut constants, where the rest of the second-order assembly is
written to evaluate whole columns (``AGENTS.md``, on where the time goes). That
is deliberate, and it is what this module is *for*: it is the correctness layer,
written to be read against the note one equation at a time.

The kernel path is :mod:`qmeqng.rtd.unequal_integrals` -- the same mathematics
vectorised over rows, differentiated with :mod:`qmeqng.dual`, and restricted to
``M^-``, which is why it needs no snap. The two are checked against each other
in ``tests/test_rtd_unequal.py``, with this module's longer sums and adaptive
tail as the reference.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy.integrate import quad
from scipy.special import psi

from ..specfunc import TWO_PI, polygamma_complex


# Default accuracy of the rational snap, as a relative error on the temperature
# ratio. The cost is ``p + q`` digamma pairs and continued-fraction convergents
# give an error of order ``1 / q^2``, so tightening this by a hundred costs ten
# times the work. 1e-6 resolves any ratio a user types exactly, at no cost at
# all, and buys six digits on one they did not.
RATIO_TOLERANCE = 1.0e-6

# Refuse beyond this many ladder sites rather than quietly taking minutes. The
# message names the cost and the tolerance, because the choice between them is
# the caller's.
COST_LIMIT = 4000

# Terms summed explicitly in ``Q`` before the Euler--Maclaurin tail takes over.
# The terms fall as ``ln n / n^2``, so this is generous; it is a convergence
# parameter, and ``tests/test_unequal_temperature.py`` varies it tenfold.
RESIDUE_TERMS = 600

# ``|a1 - a3|`` below this, in absolute energy units, takes the endpoint limit
# of the removable singularity [explainer:sec:dTderiv]. The endpoint form is
# exact only at coincidence and the quotient loses digits approaching it, so
# either side of this floor both err by about its size: ample for a checking
# layer, which is why the kernel path uses midpoint series instead. The representation is singular only there -- the five
# coincidences of the equal-temperature forms have no counterpart, because the
# products of Fermi and principal-value functions that produced them are absent.
COINCIDENCE_FLOOR = 1.0e-8


class CommensurateError(ValueError):
    """Raised when a temperature ratio cannot be snapped within the cost."""


def fermi(w: complex, mu: float, temperature: float) -> complex:
    """``1 / (exp((w - mu) / T) + 1)`` at complex argument.

    ``specfunc.fermi`` is the real, vectorised, overflow-safe version; this one
    has to accept a complex ``w`` because the cut constants are complex, so it
    guards the real part instead.

    Parameters
    ----------
    w
        Complex argument.
    mu, temperature
        The channel's chemical potential and temperature.

    Returns
    -------
    complex
        Scalar.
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

    Parameters
    ----------
    w
        Complex argument.
    mu, temperature
        The channel's chemical potential and temperature.

    Returns
    -------
    complex
        Scalar.
    """
    sign = 1.0 if w.imag > 0.0 else -1.0
    return psi(0.5 + sign * 1j * (w - mu) / (TWO_PI * temperature)) + sign * (
        2j * math.pi * fermi(w, mu, temperature) - 1j * math.pi / 2
    )


def single_line_derivative(w: complex, mu: float, temperature: float) -> complex:
    """``d I_T / d w`` [explainer:eq:dI]; the bandwidth logarithm drops out.

    Parameters
    ----------
    w
        Complex argument.
    mu, temperature
        The channel's chemical potential and temperature.

    Returns
    -------
    complex
        Scalar.
    """
    sign = 1.0 if w.imag > 0.0 else -1.0
    occupation = fermi(w, mu, temperature)
    return complex(
        1j
        * sign
        / (TWO_PI * temperature)
        * polygamma_complex(0.5 + sign * 1j * (w - mu) / (TWO_PI * temperature), 1)
        - 2j * math.pi * sign * occupation * (1.0 - occupation) / temperature
    )


def commensurate_temperatures(
    temperatures: np.ndarray,
    *,
    tolerance: float = RATIO_TOLERANCE,
    cost_limit: int = COST_LIMIT,
) -> tuple[np.ndarray, float]:
    """Put every reservoir on one grid: ``(multiples, quantum)`` with
    ``T_i ~ n_i * tau``.

    This is the device-level snap, and it is the one that has to happen. With
    ``N`` reservoirs there are up to ``N^2`` ordered line pairs; snapping each
    pair on its own would give a single lead one effective temperature in one
    diagram and a different one in the next, which is not a perturbed model but
    an inconsistent one. Snapping the set once makes every ratio
    ``n_i / n_j`` rational simultaneously.

    The grid is the coarsest that meets ``tolerance``, because the cost of a
    line pair is ``n_i + n_j`` ladder sites after cancelling their common
    factor. Equal temperatures give every ``n_i = 1`` and cost nothing.

    Parameters
    ----------
    temperatures
        One per channel, all positive.
    tolerance
        Relative, per reservoir: ``|n_i tau - T_i| <= tolerance * T_i``.
    cost_limit
        Largest multiple allowed. Exceeding it raises rather than quietly
        taking minutes, and the message names the trade.

    Returns
    -------
    multiples, quantum
        Integers and the grid spacing; the temperatures actually solved are
        ``multiples * quantum``.
    """
    values = np.asarray(temperatures, dtype=float)
    if values.size == 0:
        raise ValueError("no temperatures")
    if np.any(values <= 0.0) or not np.all(np.isfinite(values)):
        raise ValueError(f"temperatures must be positive and finite: {values}")
    if tolerance <= 0.0:
        raise ValueError("the tolerance must be positive")

    base = float(values.min())
    steps = 1
    while True:
        quantum = base / steps
        multiples = np.maximum(1, np.rint(values / quantum)).astype(int)
        effective = multiples * quantum
        if np.max(np.abs(effective - values) / values) <= tolerance:
            divisor = int(np.gcd.reduce(multiples))
            return multiples // divisor, quantum * divisor
        steps += 1
        if steps > cost_limit:
            worst = float(np.max(np.abs(effective - values) / values))
            raise CommensurateError(
                f"temperatures {values.tolist()} need a grid finer than "
                f"1/{cost_limit} of the smallest to reach a relative tolerance "
                f"of {tolerance:.1e} (best so far {worst:.1e}). Either loosen "
                "the tolerance or raise cost_limit and accept the cost: a line "
                "pair costs n_i + n_j ladder sites."
            )


def commensurate(
    first: float,
    second: float,
    *,
    tolerance: float = RATIO_TOLERANCE,
    cost_limit: int = COST_LIMIT,
) -> tuple[int, int, float]:
    """``(p, q, T2')`` with ``T1 / T2' = p / q`` exactly and ``T2' ~ T2``.

    A closed form of finitely many digammas exists only for a rational ratio
    [explainer:eq:commensurate], so something has to give. What gives here is
    the *second temperature*, not the answer: ``T2`` is moved to the nearest
    value ``T2' = q T1 / p`` that makes the ratio rational within ``tolerance``,
    and everything downstream is then **exact for ``T2'``** rather than
    approximate for ``T2``.

    That is worth insisting on. An approximate answer for the model you asked
    for has an error you cannot bound without doing the calculation again; an
    exact answer for a model a relative ``1e-6`` away has an error you can
    reason about from the physics, because ``M`` is a smooth function of the
    temperature. Callers are told ``T2'`` so they can see what was solved.

    ``tolerance`` is a relative error on the ratio. The cost is ``p + q`` ladder
    sites and continued-fraction convergents -- which is what
    ``Fraction.limit_denominator`` returns, and they are optimal -- give an
    error of order ``1 / q^2``, so the cost grows as the inverse square root of
    the tolerance. A ratio the user typed as a simple fraction snaps exactly and
    costs nothing.

    Parameters
    ----------
    first, second
        The two temperatures, in any order.
    tolerance
        How far ``second`` may be nudged to make the ratio rational.
    cost_limit
        Largest denominator the common period may carry.

    Returns
    -------
    tuple
        ``(p, q, adjusted_second)`` with ``first / adjusted_second == p / q``.

    Raises
    ------
    CommensurateError
        If no rational ratio inside ``tolerance`` costs less than
        ``cost_limit``.
    """
    if first <= 0.0 or second <= 0.0:
        raise ValueError("temperatures must be positive")
    if tolerance <= 0.0:
        raise ValueError("the ratio tolerance must be positive")
    ratio = first / second
    limit = 1
    while True:
        candidate = Fraction(ratio).limit_denominator(limit)
        p, q = candidate.numerator, candidate.denominator
        if abs(float(candidate) - ratio) <= tolerance * ratio:
            if p + q > cost_limit:
                raise CommensurateError(
                    f"T1/T2 = {ratio!r} needs {p}/{q}, i.e. {p + q} ladder "
                    f"sites, to reach a relative tolerance of {tolerance:.1e}; "
                    f"the limit is {cost_limit}. Either loosen the tolerance "
                    "or raise cost_limit and accept the cost -- the work grows "
                    "as one over the square root of the tolerance."
                )
            return p, q, first * q / p
        if p + q > cost_limit:
            raise CommensurateError(
                f"T1/T2 = {ratio!r} reached {p}/{q}, i.e. {p + q} ladder "
                f"sites, without meeting a relative tolerance of "
                f"{tolerance:.1e}; the limit is {cost_limit}. Either loosen "
                "the tolerance or raise cost_limit and accept the cost -- the "
                "work grows as one over the square root of the tolerance."
            )
        limit *= 2


def _ladder_weight(w: complex, a1: complex, a3: complex, period: complex):
    """``S(w)`` of [explainer:eq:Sdef], with its removable singularity."""
    if abs(a1 - a3) < COINCIDENCE_FLOOR:
        # [explainer:eq:Sdeg]: the pole at a1 = a3 is removable and the limit is
        # a trigamma.
        return polygamma_complex((w - a1) / period, 1) / period**2
    return (psi((w - a3) / period) - psi((w - a1) / period)) / (period * (a1 - a3))


def two_fermi(
    a1: complex,
    a2: complex,
    a3: complex,
    mu1: float,
    t1: float,
    mu2: float,
    t2: float,
    *,
    tolerance: float = RATIO_TOLERANCE,
    cost_limit: int = COST_LIMIT,
) -> complex:
    """``P`` of [explainer:eq:Pclosed]: the piece the two periods obstruct.

    Closing upward, the poles form two ladders that repeat with the common
    period, so the residues differ between periods only through the rational
    factor and the sum over periods is a digamma difference. Evaluated at the
    snapped ``T2`` of :func:`commensurate`, so the common period is exact.

    Parameters
    ----------
    a1, a2, a3
        The three cut constants.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels.
    tolerance, cost_limit
        Passed to :func:`commensurate`.

    Returns
    -------
    complex
        ``P``, the piece the two periods obstruct.
    """
    p, q, t2 = commensurate(t1, t2, tolerance=tolerance, cost_limit=cost_limit)
    period = 2j * math.pi * q * t1
    total = 0.0 + 0.0j
    for k in range(q):
        site = mu1 + 1j * math.pi * t1 * (2 * k + 1)
        total -= t1 * fermi(a2 - site, mu2, t2) * _ladder_weight(site, a1, a3, period)
    for j in range(p):
        site = a2 - mu2 + 1j * math.pi * t2 * (2 * j + 1)
        total += t2 * fermi(site, mu1, t1) * _ladder_weight(site, a1, a3, period)
    return 2j * math.pi * total


def _residue_term(
    n: float,
    a1: complex,
    a3: complex,
    mu1: float,
    t1: float,
    gamma: complex,
    ratio: float,
) -> complex:
    site = mu1 + 1j * math.pi * t1 * (2.0 * n + 1.0)
    return (
        -2j
        * math.pi
        * t1
        * psi(0.5 + 1j * gamma / (TWO_PI * t1 / ratio) + ratio * (n + 0.5))
        / ((site - a1) * (site - a3))
    )


def residue_sum(
    a1: complex,
    a2: complex,
    a3: complex,
    mu1: float,
    t1: float,
    mu2: float,
    t2: float,
    *,
    terms: int = RESIDUE_TERMS,
) -> complex:
    """``Q`` of [explainer:eq:Qsum], summed with an integral tail.

    The digamma argument *increases* with ``n``, so no pole is approached and
    the terms fall as ``ln n / n^2``: absolutely convergent, with no cutoff and
    no principal value. The tail is taken as an integral from the midpoint,
    which is the Euler--Maclaurin leading term and is what makes a few hundred
    explicit terms enough.

    Parameters
    ----------
    a1, a2, a3
        The three cut constants.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels.
    terms
        How many residue terms before the integral tail takes over.

    Returns
    -------
    complex
        ``Q``, summed with that tail.
    """
    ratio = t1 / t2
    gamma = a2 - mu2 - mu1
    head = sum(_residue_term(n, a1, a3, mu1, t1, gamma, ratio) for n in range(terms))
    edge = terms - 0.5

    def tail(part):
        return quad(
            lambda t: part(_residue_term(edge + t, a1, a3, mu1, t1, gamma, ratio)),
            0.0,
            np.inf,
            limit=200,
        )[0]

    return head + tail(lambda value: value.real) + 1j * tail(lambda value: value.imag)


def resolvent_pair(a1: complex, a3: complex, mu1: float, t1: float) -> complex:
    """``L`` of [explainer:eq:Ldef]: one line against two resolvents.

    Cutoff free, because each one-line integral carries the same bandwidth
    logarithm and the difference cancels it. This is the coefficient of the
    whole bandwidth dependence of ``M``, and it is a *lower-order* structure --
    which is why the branch partner reproduces it and the logarithm cancels at
    any thermal bias [explainer:sec:dTsafe].

    Parameters
    ----------
    a1, a3
        The two cut constants the line runs against.
    mu1, t1
        That line's chemical potential and temperature.

    Returns
    -------
    complex
        ``L``, cutoff free.
    """
    if abs(a1 - a3) < COINCIDENCE_FLOOR:
        return single_line_derivative(a1, mu1, t1)
    return (single_line(a1, mu1, t1) - single_line(a3, mu1, t1)) / (a1 - a3)


def master(
    a1: complex,
    a2: complex,
    a3: complex,
    mu1: float,
    t1: float,
    mu2: float,
    t2: float,
    *,
    tolerance: float = RATIO_TOLERANCE,
    cost_limit: int = COST_LIMIT,
    terms: int = RESIDUE_TERMS,
) -> tuple[complex, complex]:
    """``(cutoff-free part of M, L)`` [explainer:eq:MQPL].

    Returns the two separately rather than a single number, because the
    bandwidth term ``-ln(D / 2 pi T2) L`` is not negligible -- it is *cancelled*,
    between branch partners, and an assembly that adds these up should be able
    to assert that the ``L`` values cancel rather than trusting that they do.

    Parameters
    ----------
    a1, a2, a3
        The three cut constants.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels.
    tolerance, cost_limit
        Passed to :func:`commensurate`.
    terms
        Passed to :func:`residue_sum`.

    Returns
    -------
    tuple of complex
        ``(cutoff-free part of M, L)``, kept apart because the bandwidth term
        rides on ``L`` alone.
    """
    # Every piece is evaluated at the snapped temperature, so the result is the
    # exact master integral for (T1, T2') rather than an approximation for
    # (T1, T2). Mixing the two would be the worst of both.
    _, _, t2 = commensurate(t1, t2, tolerance=tolerance, cost_limit=cost_limit)
    left = resolvent_pair(a1, a3, mu1, t1)
    value = (
        residue_sum(a1, a2, a3, mu1, t1, mu2, t2, terms=terms)
        + 2j
        * math.pi
        * two_fermi(
            a1,
            a2,
            a3,
            mu1,
            t1,
            mu2,
            t2,
            tolerance=tolerance,
            cost_limit=cost_limit,
        )
        - 1j * math.pi / 2 * left
    )
    return value, left


def master_at_bandwidth(
    a1: complex,
    a2: complex,
    a3: complex,
    mu1: float,
    t1: float,
    mu2: float,
    t2: float,
    bandwidth: float,
    **options,
) -> complex:
    """``M(D)`` including the bandwidth term, for checking against quadrature.

    Not for use in a kernel: the whole point of [explainer:sec:dTsafe] is that
    the logarithm cancels, so a kernel should never need a ``D``. This exists so
    that the closed form can be compared against a finite-band numerical
    integral, which is the only way to check it.

    Parameters
    ----------
    a1, a2, a3
        The three cut constants.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels.
    bandwidth
        The finite cutoff to include.

    Returns
    -------
    complex
        ``M(D)``, for checking against quadrature rather than for a kernel.
    """
    value, left = master(a1, a2, a3, mu1, t1, mu2, t2, **options)
    return value - math.log(bandwidth / (TWO_PI * t2)) * left
