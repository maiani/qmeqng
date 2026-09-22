"""Scalar functions the kernels are built from, evaluated over arrays.

Everything here takes and returns NumPy arrays. That is not a micro-optimisation:
the measured cost of a second-order point is ~80% pole sums and, inside one
such call, 83% Python-side per-call overhead rather than the special functions
themselves (AGENTS.md, "Performance matters in exactly one place"). Whole-column
evaluation is what removes that overhead, and it is only possible if the scalar
layer accepts columns.

The two named functions of the subject [explainer:eq:phifuncs]:

    f(x)   = 1 / (exp(x) + 1)                      Fermi function
    phi(x) = -Re psi(1/2 + i x / 2 pi)             wide-band principal value

with ``x`` an energy already divided by its channel's temperature. ``phi`` is the
cutoff-free part of the principal-value integral of Appendix A
[explainer:eq:PVresult]; the additive bandwidth logarithm is dropped because it
is proportional to the identity in each charge sector and cancels from the
complete kernel [explainer:eq:identitycollapse].

Two parities are used constantly and are asserted in ``tests/test_specfunc.py``:
``f(-x) = 1 - f(x)`` (the hole replacement, [explainer:eq:PVhole]) and ``phi`` is
**even**, so ``diff_phi`` is odd. The second one is easy to get wrong by
inspection and it is what makes the electron and hole vertex weights collapse
into one formula in ``rtd/first_order.py``.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from scipy.special import psi

TWO_PI = 2.0 * math.pi

# Arguments this far into a tail are saturated: exp() would overflow and the
# value is already 0 or 1 to well below double precision.
_EXP_LIMIT = 709.0

# |z| above which the polygamma asymptotic series is used directly. Below it the
# recurrence psi^(n)(z) = psi^(n)(z+1) - (-1)^n n! / z^(n+1) shifts the argument
# up until the series converges.
_SHIFT_THRESHOLD = 16.0

# Bernoulli numbers B_2, B_4, ... for the asymptotic series.
_BERNOULLI = (
    1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0,
    5.0 / 66.0, -691.0 / 2730.0, 7.0 / 6.0,
)


def fermi(x: np.ndarray | float) -> np.ndarray:
    """``1 / (exp(x) + 1)``, stable in both tails.

    ``exp(-logaddexp(0, x))`` never forms a large exponential, so no branch on
    the sign of ``x`` is needed and the result is exact at both ends.

    Parameters
    ----------
    x
        Real, any shape.

    Returns
    -------
    numpy.ndarray
        Real, shaped like ``x``.
    """
    return np.exp(-np.logaddexp(0.0, x))


def diff_fermi(x: np.ndarray | float) -> np.ndarray:
    """``d f / d x = -f (1 - f)``, written so it cannot overflow.

    Parameters
    ----------
    x
        Real, any shape.

    Returns
    -------
    numpy.ndarray
        Real, shaped like ``x``.
    """
    occupation = fermi(x)
    return -occupation * (1.0 - occupation)


def bose(x: np.ndarray | float) -> np.ndarray:
    """``1 / (exp(x) - 1)``.

    Diverges at ``x = 0``; every caller pairs it with a degenerate-limit branch
    that never evaluates it there (see ``rtd/integrals.py``).

    Parameters
    ----------
    x
        Real, any shape.

    Returns
    -------
    numpy.ndarray
        Real, shaped like ``x``.
    """
    argument = np.asarray(x, dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return np.where(argument > _EXP_LIMIT, 0.0, 1.0 / np.expm1(argument))


def phi(x: np.ndarray | float) -> np.ndarray:
    """Cutoff-free principal-value function, ``-Re psi(1/2 + i x / 2 pi)``.

    Even in ``x``, because ``psi(1/2 - i y) = conj(psi(1/2 + i y))`` for real
    ``y`` makes the real part even.

    Parameters
    ----------
    x
        Real, any shape.

    Returns
    -------
    numpy.ndarray
        Real, shaped like ``x``.
    """
    return -np.real(psi(0.5 + 1j * np.asarray(x) / TWO_PI))


def diff_phi(x: np.ndarray | float) -> np.ndarray:
    """``d phi / d x``; odd, since ``phi`` is even.

    Parameters
    ----------
    x
        Real, any shape.

    Returns
    -------
    numpy.ndarray
        Real, shaped like ``x``.
    """
    return np.imag(polygamma_complex(0.5 + 1j * np.asarray(x) / TWO_PI, 1)) / TWO_PI


def diff2_phi(x: np.ndarray | float) -> np.ndarray:
    """``d^2 phi / d x^2``; even.

    Parameters
    ----------
    x
        Real, any shape.

    Returns
    -------
    numpy.ndarray
        Real, shaped like ``x``.
    """
    return np.real(
        polygamma_complex(0.5 + 1j * np.asarray(x) / TWO_PI, 2)
    ) / (TWO_PI * TWO_PI)


@functools.lru_cache(maxsize=8)
def _series_coefficients(order: int) -> tuple[float, ...]:
    """Horner coefficients of the asymptotic series, highest power first.

    ``sum_k B_2k (2k+n-1)!/(2k)! / z^(2k+n)`` plus the leading ``(n-1)!/z^n``,
    written as ``(1/z^n) * P(1/z^2)`` with ``P`` in Horner order. The ``n!/(2
    z^(n+1))`` term carries an odd power and is added separately.
    """
    terms = [
        bernoulli
        * math.factorial(2 * (index + 1) + order - 1)
        / math.factorial(2 * (index + 1))
        for index, bernoulli in enumerate(_BERNOULLI)
    ]
    return tuple(reversed([float(math.factorial(order - 1))] + terms))


class _SeriesTable:
    """``_SERIES_COEFFICIENTS[order]``, memoised, so a call builds nothing."""

    def __getitem__(self, order: int) -> tuple[float, ...]:
        return _series_coefficients(order)


_SERIES_COEFFICIENTS = _SeriesTable()


def polygamma_complex(z: np.ndarray | complex, order: int) -> np.ndarray:
    """``psi^(order)(z)`` for complex ``z`` and ``order >= 1``, over arrays.

    ``scipy.special.polygamma`` has never accepted a complex argument, and the
    reason is structural rather than an oversight: it is evaluated as
    ``(-1)^(n+1) gamma(n+1) zeta(n+1, x)``, so ``x`` lands in the *offset* slot
    of the Hurwitz zeta, whose ufunc loops are ``['ff->f', 'Ff->F', 'dd->d',
    'Dd->D']`` -- complex is available for the exponent and not for the offset.
    ``scipy.special.psi`` itself is complex-capable, which is what makes the
    asymmetry surprising and the failure look like a regression.

    **Delete this on a scipy upgrade that fixes it.**
    ``tests/test_specfunc.py::test_scipy_still_has_no_complex_polygamma`` is an
    ``xfail`` that turns into an ``XPASS`` the day a release grows a complex
    offset loop, which is the notification. Verified against scipy 1.18.0.

    The construction below is the standard one: shift the argument up with

        psi^(n)(z) = psi^(n)(z + 1) - (-1)^n n! / z^(n+1)

    until ``|z|`` is large, then use the asymptotic expansion

        psi^(n)(z) ~ (-1)^(n-1) [ (n-1)!/z^n + n!/(2 z^(n+1))
                                  + sum_k B_2k (2k+n-1)! / ((2k)! z^(2k+n)) ].

    Two things about how that is arranged, both of which are worth a factor.

    **The shift loop runs on a compressed copy.** On the arguments a kernel
    produces only ~5% of elements have ``|z| < _SHIFT_THRESHOLD``; masking in
    place still costs a full-array ``abs``, ``where`` and allocation per
    iteration, so the loop used to move ~10 GB to do work on a twentieth of it.
    Gathering the small elements once and looping over *those* leaves one full
    pass and a cache-resident remainder.

    **The series is Horner in ``1/z^2``.** Written term by term it asks for
    ``z ** (2k + order)`` -- a complex power with a runtime exponent, which is
    an ``exp(log)`` rather than a multiply -- and at the largest arguments a
    kernel reaches (``|z| ~ 1e17``) the last of those is ``1e289``, one term
    short of overflow. Horner needs neither: seven multiply-adds, and the
    largest intermediate is ``1/z^2``.

    Parameters
    ----------
    z
        Complex, any shape.
    order
        The derivative order, at least one.

    Returns
    -------
    numpy.ndarray
        Complex, shaped like ``z``.
    """
    if order < 1:
        raise ValueError(
            "order must be at least 1; use scipy.special.psi for order 0"
        )
    argument = np.array(z, dtype=complex, copy=True, ndmin=0)
    scalar_input = argument.ndim == 0
    # Flat throughout: the gather below indexes elements, not rows, and callers
    # pass transition matrices as often as columns.
    shape = np.atleast_1d(argument).shape
    argument = np.atleast_1d(argument).reshape(-1)
    accumulated = np.zeros_like(argument)
    factorial = float(math.factorial(order))

    # Shift the small arguments up, on a gathered copy of just those. The loop
    # count is bounded by _SHIFT_THRESHOLD plus the largest starting modulus,
    # and each iteration compresses again, so an element leaves the work as
    # soon as it is large enough.
    position = np.flatnonzero(np.abs(argument) < _SHIFT_THRESHOLD)
    if position.size:
        small = argument[position]
        gathered = np.zeros_like(small)
        active = np.arange(small.size)
        for _ in range(int(_SHIFT_THRESHOLD) + 2):
            values = small[active]
            gathered[active] -= (
                (-1.0) ** order * factorial / values ** (order + 1)
            )
            values = values + 1.0
            small[active] = values
            active = active[np.abs(values) < _SHIFT_THRESHOLD]
            if not active.size:
                break
        accumulated[position] = gathered
        argument[position] = small

    # The asymptotic series, as a polynomial in 1/z^2 evaluated by Horner.
    inverse = 1.0 / argument
    square = inverse * inverse
    series = _SERIES_COEFFICIENTS[order][0]
    for coefficient in _SERIES_COEFFICIENTS[order][1:]:
        series = series * square + coefficient
    series *= inverse ** order
    series += factorial * 0.5 * inverse ** (order + 1)

    result = accumulated + (-1.0) ** (order - 1) * series
    return result[0] if scalar_input else result.reshape(shape)


def ozaki_poles_and_residues(contour_scale: float) -> np.ndarray:
    """Poles and residues of the finite Ozaki representation of ``tanh``.

    Returns an ``(n_poles, 2)`` array of ``(pole, residue)``. The pole count is
    chosen so the representation reaches ``contour_scale`` in units of
    temperature. This is **numerical quadrature**, not a physical bandwidth:
    nothing in the equal-temperature kernel depends on a lead bandwidth, and the
    convergence of the answer in ``contour_scale`` is a test, not an assumption.

    Ozaki, PRB 75, 035123 (2007); the continued-fraction coefficients below are
    his, and the quadratic solves for the number of poles that reaches the
    requested scale.

    Parameters
    ----------
    contour_scale
        How far the contour reaches, as a convergence parameter rather than a
        bandwidth.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_poles, 2)``: ``(pole, residue)`` per row.
    """
    coefficients = (2.54647909, 1.27324094, 0.52325856 - contour_scale)
    pole_count = int(max(np.roots(coefficients)))
    size = 2 * pole_count + 2
    off_diagonal = np.array(
        [
            1.0 / (2.0 * math.sqrt((2 * n - 1) * (2 * n + 1)))
            for n in range(1, size)
        ],
        dtype=float,
    )
    matrix = np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    positive = eigenvalues > 0.0
    poles = eigenvalues[positive]
    residues = eigenvectors[0, positive] ** 2 / (4.0 * poles**2)
    result = np.column_stack((poles, residues))
    result.setflags(write=False)
    return result
