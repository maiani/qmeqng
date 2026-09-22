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
for ``J''`` that the equal-temperature path has to reach by an Ozaki expansion
used as quadrature; it holds at equal temperatures too, and
``tests/test_rtd_unequal.py`` asserts that this module reproduces the whole
equal-temperature kernel.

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
from ..specfunc import TWO_PI

# Terms of ``Q`` summed explicitly before the tail integral takes over. The
# terms fall as ``ln n / n^2`` and the tail carries the midpoint
# Euler--Maclaurin error, which falls as roughly the cube of this, so the
# accuracy is bought cheaply: measured against a converged reference, 32 terms
# reach 2e-6, 128 reach 5e-8 and 256 reach 7e-9 in a diagram. 256 is chosen
# because an order fit against the exact reference needs the diagram better
# than ~1e-7 to stay clean at the weakest coupling it grades.
#
# Since ``_ladder_digamma`` the *cost* of that margin is nearly free at one
# shared temperature, because the head's transcendental work no longer scales
# with this number -- only its reciprocals do. On the reference point, as
# seconds for a fluxed current and the relative error of that current against a
# converged 4096:
#
#     terms      8     32     64    128    256    512
#     seconds 0.65   0.64   0.65   0.68   0.87   1.11
#     error   1e-6   4e-9   2e-10  6e-12  1e-12  4e-13
#
# Under a real thermal bias the recurrence does not apply and the old linear
# cost returns, which is the one place this number is still worth thinking
# about.
RESIDUE_TERMS = 256

# Gauss--Legendre nodes for that tail, after ``n = edge * exp(t)`` turns it into
# an integral of ``(a + t) exp(-t)`` over ``[0, TAIL_REACH]``. Both are
# convergence parameters and both are asserted.
TAIL_NODES = 96
TAIL_REACH = 34.0

# Rows evaluated at once. The working set is ``(rows x terms)`` complex, twice
# over when differentiating, so this bounds memory at a few hundred megabytes.
CHUNK = 512

# Cut constants closer than this, relative to the temperature, take the
# removable-singularity branch. Same reasoning as ``integrals.DEGENERACY_FLOOR``:
# it is where the generic form loses more digits to cancellation than the limit
# form loses to truncation.
COINCIDENCE_FLOOR = 1.0e-8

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


def _lower_line_derivative(w, mu, temperature):
    """``d I_T / d w`` on the same branch [explainer:eq:dI]."""
    scaled = (w - mu) * (1.0 / temperature)
    occupation = _fermi(scaled)
    return (
        -1j / (TWO_PI * temperature)
        * ad.polygamma(0.5 - 1j * scaled / TWO_PI, 1)
        + 2j * math.pi * occupation * (1.0 - occupation) / temperature
    )


def _resolvent_pair(a1, a3, mu, temperature):
    """``L`` of [explainer:eq:Ldef]: one line against two resolvents.

    Cutoff free, because the two one-line integrals carry the same bandwidth
    logarithm. Its removable singularity at ``a1 = a3`` is the only one in this
    representation [explainer:eq:dTdegen].
    """
    spread = a1 - a3
    coincident = np.abs(ad.primal(spread)) < COINCIDENCE_FLOOR * temperature
    safe = ad.where(coincident, np.ones_like(ad.primal(spread)), spread)
    generic = (
        _lower_line(a1, mu, temperature) - _lower_line(a3, mu, temperature)
    ) / safe
    return ad.where(
        coincident, _lower_line_derivative(a1, mu, temperature), generic
    )


def _residue_terms(order, a1, a3, mu1, t1, gamma, ratio, inverse_t2,
                   digamma=None):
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
    single digamma plus a cumulative sum of reciprocals -- 256 transcendental
    evaluations per row replaced by one.

    That is the common case rather than a corner, because
    ``second_order.py::_evaluate`` routes a *flux* and *counting* through this
    module at one shared temperature too. Under a real thermal bias the step is
    an arbitrary real number, there is no recurrence, and this returns ``None``
    so the caller evaluates every site as before.

    Exact enough to be free: measured against ``psi`` at every site the walk
    agrees to 3e-15 over 256 steps, two orders inside the truncation floor of
    the sum it feeds [explainer:eq:Qsum].
    """
    if not np.all(ratio == 1.0):
        return None
    start = 1.0 + 1j * gamma * inverse_t2 / TWO_PI      # the site at order 0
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
            order, pole1, pole3, site_mu, site_t, gamma, ratio, inverse_t2,
            digamma=digamma,
        )

    head = contribution(
        np.arange(terms, dtype=float)[None, :],
        digamma=_ladder_digamma(gamma, ratio, inverse_t2, terms),
    ).sum(axis=1)

    edge = terms - 0.5
    points, weights = _tail_rule(nodes, reach)
    order = edge * np.exp(points)[None, :]
    jacobian = (weights[None, :] * order)
    return head + (contribution(order) * jacobian).sum(axis=1)


def _nested(a1, a2, a3, mu1, t1, mu2, t2, **options):
    """``(M^-, L)`` for the nested family [explainer:eq:Mminusclosed]."""
    left = _resolvent_pair(a1, a3, mu1, t1)
    return (
        _residue_sum(a1, a2, a3, mu1, t1, mu2, t2, **options)
        - 1j * math.pi / 2 * left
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
    exchange: bool, a1: np.ndarray, a2: np.ndarray, a3: np.ndarray,
    mu1: float, t1: float, mu2: float, t2: float, *,
    terms: int = RESIDUE_TERMS, nodes: int = TAIL_NODES,
    reach: float = TAIL_REACH,
) -> np.ndarray:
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
        ``(n_rows,)`` each; the three cut constants.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels.
    terms
        Residue terms before the integral tail takes over.
    nodes, reach
        Quadrature nodes and reach for that tail.

    Returns
    -------
    numpy.ndarray
        Complex, ``(n_rows,)``.
    """
    family = _crossed if exchange else _nested
    return family(
        a1, a2, a3, mu1, t1, mu2, t2,
        terms=terms, nodes=nodes, reach=reach,
    )


def _prepare(branch, energy1, energy2, energy3, mu1, t1, mu2, t2):
    return np.broadcast_arrays(*[
        np.asarray(value, dtype=float)
        for value in (branch, energy1, energy2, energy3, mu1, t1, mu2, t2)
    ])


def _evaluate_chunk(exchange, branch, energies, mu1, t1, mu2, t2, shift, options):
    """``M^-`` for one chunk, as a dual when ``shift`` is asked for.

    The Laplace variable shifts all three cut energies equally, and the branch
    index reflects them, so the tangent direction on every cut constant is
    ``s``. Seeding that once gives ``d/dE`` of both halves exactly, with no step
    size and no second copy of the algebra.
    """
    constants = []
    for energy in energies:
        value = (branch * energy).astype(complex)
        constants.append(
            ad.Dual(value, branch.astype(complex)) if shift else value
        )
    value, _ = master_minus(
        exchange, *constants, branch * mu1, t1, branch * mu2, t2, **options
    )
    return value


def diagram_integrals(
    exchange: bool, branch: np.ndarray, energy1: np.ndarray,
    energy2: np.ndarray, energy3: np.ndarray,
    mu1: float, t1: float, mu2: float, t2: float, *,
    terms: int = RESIDUE_TERMS, nodes: int = TAIL_NODES,
    reach: float = TAIL_REACH,
) -> tuple[np.ndarray, np.ndarray]:
    """``(J', J'')`` for a column of diagrams at arbitrary lead temperatures.

    ``J'`` is what the equal-temperature path computes as ``(pi/T) D``, and
    ``J''`` what it computes by pole expansion -- but cutoff free, so the two
    differ by the multiple of ``L`` the expansion carries and the kernel cancels
    [explainer:eq:polecutoff].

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
        Chemical potential and temperature of the two lines' channels.
    terms
        Residue terms before the integral tail takes over.
    nodes, reach
        Quadrature nodes and reach for that tail.

    Returns
    -------
    tuple of numpy.ndarray
        ``(J', J'')``, each real and ``(n_rows,)``.
    """
    options = dict(terms=terms, nodes=nodes, reach=reach)
    branch, *rest = _prepare(
        branch, energy1, energy2, energy3, mu1, t1, mu2, t2
    )
    energies, mu1, t1, mu2, t2 = rest[:3], rest[3], rest[4], rest[5], rest[6]
    real = np.empty(branch.shape, dtype=float)
    imaginary = np.empty(branch.shape, dtype=float)
    for start in range(0, branch.size, CHUNK):
        window = slice(start, start + CHUNK)
        value = _evaluate_chunk(
            exchange, branch[window], [energy[window] for energy in energies],
            mu1[window], t1[window], mu2[window], t2[window], False, options,
        )
        real[window] = branch[window] * np.imag(value)
        imaginary[window] = -np.real(value)
    return real, imaginary


def diagram_integrals_with_shift(
    exchange: bool, branch: np.ndarray, energy1: np.ndarray,
    energy2: np.ndarray, energy3: np.ndarray,
    mu1: float, t1: float, mu2: float, t2: float, *,
    terms: int = RESIDUE_TERMS, nodes: int = TAIL_NODES,
    reach: float = TAIL_REACH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(J', dJ'/dE, J'', dJ''/dE)`` under a uniform shift of the cut energies.

    Parameters
    ----------
    exchange
        ``True`` for the crossed topology, ``False`` for the nested one.
    branch
        ``(n_rows,)``; the middle branch index.
    energy1, energy2, energy3
        ``(n_rows,)`` each; the three cut energies.
    mu1, t1, mu2, t2
        Chemical potential and temperature of the two lines' channels.
    terms
        Residue terms before the integral tail takes over.
    nodes, reach
        Quadrature nodes and reach for that tail.

    Returns
    -------
    tuple of numpy.ndarray
        ``(J', dJ'/dE, J'', dJ''/dE)``, each real and ``(n_rows,)``.
    """
    options = dict(terms=terms, nodes=nodes, reach=reach)
    branch, *rest = _prepare(
        branch, energy1, energy2, energy3, mu1, t1, mu2, t2
    )
    energies, mu1, t1, mu2, t2 = rest[:3], rest[3], rest[4], rest[5], rest[6]
    parts = [np.empty(branch.shape, dtype=float) for _ in range(4)]
    for start in range(0, branch.size, CHUNK):
        window = slice(start, start + CHUNK)
        value = _evaluate_chunk(
            exchange, branch[window], [energy[window] for energy in energies],
            mu1[window], t1[window], mu2[window], t2[window], True, options,
        )
        parts[0][window] = branch[window] * np.imag(value.value)
        parts[1][window] = branch[window] * np.imag(value.tangent)
        parts[2][window] = -np.real(value.value)
        parts[3][window] = -np.real(value.tangent)
    return tuple(parts)
