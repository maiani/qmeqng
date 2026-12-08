"""The four-vertex integrals at a thermal bias, over whole columns.

:mod:`qmeqng.rtd.integrals` and :mod:`qmeqng.rtd.pole_integrals` evaluate a
second-order diagram at one shared temperature. Both rest on the Bose identity
[explainer:eq:bosetrick], which needs the two occupations to share an
exponential scale, so both are void when the leads differ
[explainer:sec:dTbreaks]. This module is what replaces them.

:mod:`qmeqng.rtd.unequal_temperature` holds the same mathematics written
scalar, for checking; this one is the kernel path -- vectorised over rows,
evaluated on :mod:`qmeqng.dual` numbers so the Laplace derivative costs one
evaluation rather than three, and free of the rational temperature snap.

## The map

Every four-vertex diagram is a specialisation of one double integral
[explainer:eq:master], and the rule connecting the two
[explainer:eq:specialisation, explainer:eq:imagpart] is

    a_k = s E_k - i0   (all three),   mu_j -> s eta_j mu_j
    J'  = (pi/T) D(s; x, g, y) =  s Im M^-(a_1, a_2, a_3)
    J'' =                        -   Re M^-(a_1, a_2, a_3)

with ``E_1, E_2, E_3`` the three raw cut energies in vertex order, ``eta_j
mu_j`` each line's chemical potential carrying its own electron--hole sign, and
``s`` the middle branch index. The second line is the cutoff-free closed form
for ``J''``, which :mod:`qmeqng.rtd.integrals` has no counterpart for; it holds
at equal temperatures too, so every kernel that wants ``J''`` takes it from
here. :mod:`qmeqng.rtd.pole_integrals` evaluates ``J''`` independently, and
``tests/test_rtd_unequal.py`` grades this module against it and asserts that
this module reproduces the whole equal-temperature kernel.

**All three cut constants sit below the real axis** [explainer:sec:branchplace].
For ``a_1`` and ``a_3`` that is the retarded assignment; for ``a_2`` it is the
content of ``M^-``, whose two spellings -- the other branch of the middle line's
half-line integral, and ``M - 2 pi i P`` -- are the same statement
[explainer:eq:Mminus].

## Why there is no temperature snap here

Writing the master integral out [explainer:eq:MQPL] gives three pieces, and only
one of them, ``P``, needs the temperature ratio to be rational: it is the
two-ladder residue sum whose common period exists only then
[explainer:eq:commensurate]. That piece is *precisely* the branch difference
[explainer:eq:branchjump], so on the branch a diagram actually calls for it is
absent altogether [explainer:eq:Mminusclosed]:

    M^- = Q - [i pi / 2 + ln(D / 2 pi T_2)] L

``Q`` is a single ladder -- the poles of line 1 alone -- and depends on
``T_1 / T_2`` only through a smooth ratio inside a digamma. So an arbitrary,
irrational thermal bias costs nothing, and
:func:`~qmeqng.rtd.unequal_temperature.commensurate_temperatures` is needed only
for ``M`` itself, which no kernel evaluates.

## The bandwidth

``L`` is the entire coefficient of ``ln D`` and it is a lower-order structure,
so it cancels between branch partners at any thermal bias
[explainer:sec:dTsafe]. It is dropped here and returned by
:func:`master_minus` so a test can check the cancellation rather than assume it.
The crossed family carries no logarithm at all: the one in ``I_{T_2}(a_3)``
cancels the one in ``M`` [explainer:eq:crossedreduction].

## The one removable singularity

``a_1 = a_3`` for the nested family, ``a_1 = a_2 - a_3`` for the crossed one --
the same coincidence seen through [explainer:eq:crossedreduction]. Nothing else
is singular: the products of Fermi and principal-value functions that give the
equal-temperature forms their five limits [explainer:sec:degenerate] are absent,
so this representation has fewer special cases than the one it replaces.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import dual as ad
from . import integrals
from ..specfunc import TWO_PI

# Terms of ``Q`` summed explicitly before the tail integral takes over. The
# terms fall as ``ln n / n^2``; the tail is the integral from the midpoint plus
# the first Euler--Maclaurin edge term [explainer:eq:Qtail], so the truncation
# error falls as ``N^-5``. Measured against a converged reference over generic
# arguments, 32 terms reach 1e-9, 128 reach 2e-12 and 256 reach 8e-14 in a
# diagram.
#
# The error is nearly the same constant in every diagram. A kernel cancels it
# between branch partners; a counted moment does not, because the partners carry
# different weights, and heat noise, a small difference of large moments,
# magnifies it. So this number is sized by the counted moments, not by the
# kernel: without the edge term, 256 terms left a 1e-6 error in the heat noise
# of a fluxed double dot.
#
# At one shared temperature :func:`_ladder_digamma` makes the head's
# transcendental work independent of this number -- only its reciprocals scale
# with it. Under a real thermal bias the recurrence does not apply and the cost
# is linear in it.
RESIDUE_TERMS = 256

# Gauss--Legendre nodes for that tail, after ``n = edge * exp(t)`` turns it into
# an integral of ``(a + t) exp(-t)`` over ``[0, TAIL_REACH]``. Both are
# convergence parameters and both are asserted.
TAIL_NODES = 96
TAIL_REACH = 34.0

# Rows evaluated at once. The working set is ``(rows x terms)`` complex, twice
# over when differentiating, so this bounds memory at a few hundred megabytes.
CHUNK = 512

# Cut constants closer than this, relative to the temperature, take the midpoint
# series of ``L`` through the fourth order, as the closed forms' divided
# differences do below ``integrals.SERIES_REACH`` and for the same reason: the
# direct quotient loses eps/|a1 - a3| to cancellation, the series only
# |a1 - a3|^6/322560, and the two balance near this reach [explainer:eq:dualsafe].
COINCIDENCE_FLOOR = 2.0e-2

_EXP_LIMIT = 500.0


@lru_cache(maxsize=8)
def _tail_rule(nodes: int, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss--Legendre nodes and weights on ``[0, reach]``."""
    points, weights = np.polynomial.legendre.leggauss(nodes)
    half = 0.5 * reach
    return half * (points + 1.0), half * weights


def _fermi_value(argument: np.ndarray) -> np.ndarray:
    """``1 / (exp(z) + 1)`` at complex ``z``, guarded on the real part.

    ``specfunc.fermi`` is the real, overflow-free version; the cut constants
    here are complex, so the guard is on ``Re z`` instead.
    """
    argument = np.asarray(argument)
    result = np.zeros(argument.shape, dtype=complex)
    real = np.real(argument)
    finite = real < _EXP_LIMIT
    with np.errstate(over="ignore", invalid="ignore"):
        result[finite] = 1.0 / (np.exp(argument[finite]) + 1.0)
    result[real < -_EXP_LIMIT] = 1.0
    return result


def _fermi(argument):
    """``f(z)`` on arrays or duals, with ``f' = -f(1-f)``."""
    if not isinstance(argument, ad.Dual):
        return _fermi_value(argument)
    value = _fermi_value(argument.value)
    return argument.chain(value, -value * (1.0 - value))


def _lower_line(w, mu, temperature):
    """``I_T(w)`` on the lower branch, bandwidth logarithm stripped.

    Equation~[explainer:eq:Icomplex] at ``s = sgn Im w = -1``. Every cut
    constant this module builds sits below the axis, so no branch is selected
    at run time -- which is the point of [explainer:sec:branchplace]: the
    middle branch index acts by reflecting the cut energies, never by moving an
    infinitesimal.
    """
    scaled = (w - mu) * (1.0 / temperature)
    return (
        ad.digamma(0.5 - 1j * scaled / TWO_PI)
        - 2j * math.pi * _fermi(scaled)
        + 1j * math.pi / 2
    )


def _lower_line_order(w, mu, temperature, order):
    """``d^n I_T / d w^n``, ``n >= 1``, on the lower branch.

    ``(-i / 2 pi T)^n psi^(n)(1/2 - i s / 2 pi) - 2 pi i f^(n)(s) / T^n`` with
    ``s = (w - mu) / T`` and ``f^(n)`` from :func:`qmeqng.dual.fermi_derivative`,
    which holds at complex argument as well.
    """
    scaled = (w - mu) * (1.0 / temperature)
    return (-1j / (TWO_PI * temperature)) ** order * ad.polygamma(
        0.5 - 1j * scaled / TWO_PI, order
    ) - 2j * math.pi * ad.fermi_derivative(_fermi(scaled), order) / temperature**order


def _resolvent_pair(a1, a3, mu, temperature):
    """``L`` of [explainer:eq:Ldef]: one line against two resolvents.

    Cutoff free, because the two one-line integrals carry the same bandwidth
    logarithm. Its removable singularity at ``a1 = a3`` is the only one in this
    representation [explainer:eq:dTdegen].
    """
    spread = a1 - a3
    coincident = np.abs(ad.primal(spread)) < COINCIDENCE_FLOOR * temperature
    # The midpoint series is accurate in every direction, so its tangent is right
    # for any seed [explainer:eq:dTdegenderiv]. The crossed family seeds a1 alone,
    # because a2 - a3 does not move under the Laplace shift; a limit written as
    # I^(1)(a1) would carry twice the derivative.
    return integrals.divided_difference(
        lambda w: _lower_line(w, mu, temperature),
        lambda w, order: _lower_line_order(w, mu, temperature, order),
        a3,
        spread,
        coincident,
    )


def _residue_terms(order, a1, a3, mu1, t1, gamma, ratio, inverse_t2, digamma=None):
    """One ladder site's contribution to ``Q`` [explainer:eq:Qsum].

    ``order`` carries a trailing axis over sites; everything else is per row and
    is broadcast against it. The digamma argument *increases* with the site
    index, so no pole is approached and the terms fall as ``ln n / n^2``.

    ``digamma`` supplies those digammas when the caller has a cheaper way to
    get them than evaluating one per site; see :func:`_ladder_digamma`.
    """
    site = mu1 + 1j * math.pi * t1 * (2.0 * order + 1.0)
    if digamma is None:
        argument = 0.5 + 1j * gamma * inverse_t2 / TWO_PI + ratio * (order + 0.5)
        digamma = ad.digamma(argument)
    return -2j * math.pi * t1 * digamma / ((site - a1) * (site - a3))


def _ladder_digamma(gamma, ratio, inverse_t2, terms):
    """``psi`` at every head site, from one evaluation, or ``None``.

    The head sites are equally spaced by ``ratio = T_1 / T_2``. When the two
    lines of a diagram share a temperature that spacing is exactly one, and the
    recurrence ``psi(z + 1) = psi(z) + 1/z`` gives the whole ladder from a
    single digamma plus a cumulative sum of reciprocals: one transcendental
    evaluation per row instead of one per site.

    That is the common case rather than a corner, because
    ``second_order.py::_evaluate`` routes a *flux* and *counting* through this
    module at one shared temperature too. Under a real thermal bias the step is
    an arbitrary real number, there is no recurrence, and this returns ``None``
    so the caller evaluates the digamma at every site.

    Exact enough to be free: measured against ``psi`` at every site the walk
    agrees to 3e-15 over 256 steps, two orders inside the truncation floor of
    the sum it feeds [explainer:eq:Qsum].
    """
    if not np.all(ratio == 1.0):
        return None
    start = 1.0 + 1j * gamma * inverse_t2 / TWO_PI  # the site at order 0
    offsets = np.arange(terms, dtype=float)[None, :]
    reciprocal = 1.0 / (start + offsets)
    # psi(start + n) = psi(start) + sum_{k<n} 1/(start + k): a cumulative sum
    # shifted by one, so site 0 gets nothing added.
    walk = ad.cumulative_sum(reciprocal, axis=-1) - reciprocal
    return ad.digamma(start) + walk


def _residue_sum(a1, a2, a3, mu1, t1, mu2, t2, *, terms, nodes, reach):
    """``Q`` of [explainer:eq:Qsum], summed with an exact-in-practice tail.

    The head is ``terms`` explicit sites; the tail is taken from the midpoint
    ``terms - 1/2``, which is the leading Euler--Maclaurin term. Substituting
    ``n = edge exp(t)`` turns it into an integral of ``(a + t) exp(-t)``, which
    Gauss--Legendre resolves to machine precision over a fixed reach.

    Nothing here needs ``T_1 / T_2`` to be rational: the ratio enters one
    digamma argument as a plain real number. The piece that *did*
    [explainer:eq:Pclosed] is the branch difference and is absent from ``M^-``.
    """
    ratio = (t1 / t2)[:, None]
    inverse_t2 = (1.0 / t2)[:, None]
    gamma = (a2 - mu2 - mu1)[:, None]
    pole1, pole3 = a1[:, None], a3[:, None]
    site_mu, site_t = mu1[:, None], t1[:, None]

    def contribution(order, digamma=None):
        return _residue_terms(
            order,
            pole1,
            pole3,
            site_mu,
            site_t,
            gamma,
            ratio,
            inverse_t2,
            digamma=digamma,
        )

    head = contribution(
        np.arange(terms, dtype=float)[None, :],
        digamma=_ladder_digamma(gamma, ratio, inverse_t2, terms),
    ).sum(axis=1)

    edge = terms - 0.5
    points, weights = _tail_rule(nodes, reach)
    order = edge * np.exp(points)[None, :]
    jacobian = weights[None, :] * order
    tail = (contribution(order) * jacobian).sum(axis=1)
    # Midpoint Euler--Maclaurin: sum_{n >= N} f(n) = int_{N-1/2}^inf f
    # + f'(N - 1/2)/24 + O(f'''), with f' at the edge from the two sites
    # straddling it [explainer:eq:Qtail].
    straddle = (
        contribution(np.full((1, 1), float(terms)))
        - contribution(np.full((1, 1), float(terms - 1)))
    ).sum(axis=1)
    return head + tail + straddle / 24.0


def _nested(a1, a2, a3, mu1, t1, mu2, t2, **options):
    """``(M^-, L)`` for the nested family [explainer:eq:Mminusclosed]."""
    left = _resolvent_pair(a1, a3, mu1, t1)
    return (
        _residue_sum(a1, a2, a3, mu1, t1, mu2, t2, **options) - 1j * math.pi / 2 * left
    ), left


def _crossed(a1, a2, a3, mu1, t1, mu2, t2, **options):
    """``(M^-_X, 0)`` for the crossed family [explainer:eq:crossedreduction].

    The reduction is the nested integral at ``a_3 -> a_2 - a_3``, corrected by a
    product of two objects that are already there. It commutes with the branch
    selection, because the discontinuity it removes is the same one on both
    sides, so ``M^-`` may be substituted for ``M`` throughout.

    The second element is ``0`` rather than an ``L``: the logarithm inside
    ``I_{T_2}(a_3)`` cancels the one inside ``M``, so the crossed family is
    cutoff free outright.
    """
    shifted = a2 - a3
    value, left = _nested(a1, a2, shifted, mu1, t1, mu2, t2, **options)
    corrected = -value + _lower_line(a3, mu2, t2) * left
    return corrected, ad.primal(corrected) * 0.0


def master_minus(
    exchange: bool,
    a1: np.ndarray | ad.Dual,
    a2: np.ndarray | ad.Dual,
    a3: np.ndarray | ad.Dual,
    mu1: float | np.ndarray,
    t1: float | np.ndarray,
    mu2: float | np.ndarray,
    t2: float | np.ndarray,
    *,
    terms: int = RESIDUE_TERMS,
    nodes: int = TAIL_NODES,
    reach: float = TAIL_REACH,
) -> tuple[np.ndarray | ad.Dual, np.ndarray | ad.Dual]:
    """``(M^-, L)`` for either topology, at the cut constants as given.

    Exposed so that ``tests/test_rtd_unequal.py`` can check the pieces against
    :mod:`qmeqng.rtd.unequal_temperature` and against quadrature, and check that
    ``L`` cancels between branch partners rather than assuming it. A kernel
    calls :func:`diagram_integrals`.

    Parameters
    ----------
    exchange
        ``True`` for the crossed topology, ``False`` for the nested one.
    a1, a2, a3
        ``(n_rows,)`` each; the three cut constants, complex, or duals.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels, scalar
        or ``(n_rows,)``.
    terms
        Residue terms before the integral tail takes over.
    nodes, reach
        Quadrature nodes and reach for that tail.

    Returns
    -------
    tuple
        ``(M^-, L)``, each complex and ``(n_rows,)``, and dual when the cut
        constants are. ``L`` is zero for the crossed topology.
    """
    family = _crossed if exchange else _nested
    return family(
        a1,
        a2,
        a3,
        mu1,
        t1,
        mu2,
        t2,
        terms=terms,
        nodes=nodes,
        reach=reach,
    )


def _columns(
    exchange,
    shift,
    branch,
    energy1,
    energy2,
    energy3,
    mu1,
    t1,
    mu2,
    t2,
    options,
) -> tuple[np.ndarray, ...]:
    """``J'`` and ``J''`` of every row, each followed by its ``d/dE`` if ``shift``.

    Evaluated in chunks of :data:`CHUNK` rows. The Laplace variable shifts all
    three cut energies equally, and the branch index reflects them, so the
    tangent direction on every cut constant is ``s``. Seeding that once gives
    ``d/dE`` of both halves exactly, with no step size and no second copy of
    the algebra.
    """
    branch, energy1, energy2, energy3, mu1, t1, mu2, t2 = np.broadcast_arrays(
        *(
            np.asarray(value, dtype=float)
            for value in (branch, energy1, energy2, energy3, mu1, t1, mu2, t2)
        )
    )
    halves = 2 if shift else 1
    real = [np.empty(branch.shape) for _ in range(halves)]
    imaginary = [np.empty(branch.shape) for _ in range(halves)]
    for start in range(0, branch.size, CHUNK):
        window = slice(start, start + CHUNK)
        sign = branch[window]
        a1, a2, a3 = (
            ad.Dual(constant, sign.astype(complex)) if shift else constant
            for constant in (
                (sign * energy[window]).astype(complex)
                for energy in (energy1, energy2, energy3)
            )
        )
        value, _ = master_minus(
            exchange,
            a1,
            a2,
            a3,
            sign * mu1[window],
            t1[window],
            sign * mu2[window],
            t2[window],
            **options,
        )
        parts = (value.value, value.tangent) if isinstance(value, ad.Dual) else (value,)
        for target, part in zip(real, parts):
            target[window] = sign * np.imag(part)
        for target, part in zip(imaginary, parts):
            target[window] = -np.real(part)
    return (*real, *imaginary)


def diagram_integrals(
    exchange: bool,
    branch: np.ndarray,
    energy1: np.ndarray,
    energy2: np.ndarray,
    energy3: np.ndarray,
    mu1: float | np.ndarray,
    t1: float | np.ndarray,
    mu2: float | np.ndarray,
    t2: float | np.ndarray,
    *,
    terms: int = RESIDUE_TERMS,
    nodes: int = TAIL_NODES,
    reach: float = TAIL_REACH,
) -> tuple[np.ndarray, np.ndarray]:
    """``(J', J'')`` for a column of diagrams at arbitrary lead temperatures.

    ``J'`` is what the equal-temperature closed forms compute as ``(pi/T) D``,
    and ``J''`` what :func:`qmeqng.rtd.pole_integrals.imaginary_part` computes
    by pole expansion -- but cutoff free, so the two differ by the multiple of
    ``L`` the expansion carries and a kernel cancels [explainer:eq:polecutoff].

    ``mu1`` and ``mu2`` are the two lines' chemical potentials already carrying
    their electron--hole signs, and ``t1``, ``t2`` their temperatures, matching
    the argument convention of the equal-temperature path.

    Parameters
    ----------
    exchange
        ``True`` for the crossed topology, ``False`` for the nested one.
    branch
        ``(n_rows,)``; the middle branch index.
    energy1, energy2, energy3
        ``(n_rows,)`` each; the three cut energies.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels, scalar
        or ``(n_rows,)``.
    terms
        Residue terms before the integral tail takes over.
    nodes, reach
        Quadrature nodes and reach for that tail.

    Returns
    -------
    tuple of numpy.ndarray
        ``(J', J'')``, each real and ``(n_rows,)``.
    """
    real, imaginary = _columns(
        exchange,
        False,
        branch,
        energy1,
        energy2,
        energy3,
        mu1,
        t1,
        mu2,
        t2,
        dict(terms=terms, nodes=nodes, reach=reach),
    )
    return real, imaginary


def diagram_integrals_with_shift(
    exchange: bool,
    branch: np.ndarray,
    energy1: np.ndarray,
    energy2: np.ndarray,
    energy3: np.ndarray,
    mu1: float | np.ndarray,
    t1: float | np.ndarray,
    mu2: float | np.ndarray,
    t2: float | np.ndarray,
    *,
    terms: int = RESIDUE_TERMS,
    nodes: int = TAIL_NODES,
    reach: float = TAIL_REACH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(J', dJ'/dE, J'', dJ''/dE)`` under a uniform shift of the cut energies.

    Parameters
    ----------
    exchange, branch, energy1, energy2, energy3, mu1, t1, mu2, t2, terms, nodes, reach
        As :func:`diagram_integrals`.

    Returns
    -------
    tuple of numpy.ndarray
        ``(J', dJ'/dE, J'', dJ''/dE)``, each real and ``(n_rows,)``.
    """
    real, real_shift, imaginary, imaginary_shift = _columns(
        exchange,
        True,
        branch,
        energy1,
        energy2,
        energy3,
        mu1,
        t1,
        mu2,
        t2,
        dict(terms=terms, nodes=nodes, reach=reach),
    )
    return real, real_shift, imaginary, imaginary_shift
