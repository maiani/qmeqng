"""The imaginary part of the four-vertex integrals, by pole expansion.

A four-vertex diagram is ``J = J' + i J''``. The real part has the
equal-temperature closed forms of :mod:`qmeqng.rtd.integrals`; the imaginary
part has the closed form [explainer:eq:imagpart], ``J'' = -Re M^-``, which
:mod:`qmeqng.rtd.unequal_integrals` evaluates on every production path that
wants it. ``J''`` matters wherever a tunnelling amplitude carries a physical
phase -- a flux through a loop, non-collinear fields -- because the term
``-2 Im{A} J''`` is then a genuine ``O(Gamma^2)`` contribution; see
``tests/test_negf_orders.py``, where dropping it takes the convergence order
against the exact non-interacting reference from 3 back to 2.

This module evaluates ``J''`` by a different route and is off the production
path: it is the independent evaluation that grades [explainer:eq:imagpart] in
``tests/test_rtd_unequal.py``. It follows the Laplace-dependent complement of
[LeijnseWegewijs2008], Appendix D: an Ozaki pole expansion of ``tanh`` used as
**numerical quadrature**, extrapolated in the contour reach. The contour scale
is a convergence parameter, not a lead bandwidth, but the extrapolation does not
remove it entirely: each ``J''`` keeps a multiple of the bandwidth structure
``L``, with the constant [explainer:eq:polecutoff] fixed by the reach, and that
multiple cancels between branch partners in a kernel.

[LeijnseWegewijs2008] numbers vertices right to left. The mirror reduction fixes
its ``p_1 = +1``, so the ``branch`` argument here is that paper's ``p_2`` -- the
same middle branch index the closed forms take.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import psi

from .. import specfunc
from ..specfunc import TWO_PI

# Dimensionless reach of the Ozaki quadrature, in units of temperature. The
# three-scale Richardson combination below is exact for the leading two error
# terms, which is why a moderate reach suffices.
CONTOUR_SCALE = 5000.0

# Rows evaluated at once. The working set is (rows x poles) complex, so this
# bounds memory at a few hundred megabytes while keeping the batches large
# enough that per-call overhead is negligible.
CHUNK = 2048

# Cut arguments closer than this, over temperature, take the l'Hopital branch of
# the boundary term.
ENERGY_FLOOR = 1.0e-10


def _pole_energies(
    contour_scale: float, temperature: float
) -> tuple[np.ndarray, np.ndarray]:
    """Ozaki pole energies ``T / r_k`` within the reach, and their residues."""
    poles = specfunc.ozaki_poles_and_residues(contour_scale)
    reciprocal, residues = poles[:, 0], poles[:, 1]
    retained = 1.0 / reciprocal <= contour_scale
    return temperature / reciprocal[retained], residues[retained]


def _digamma_line(energy: np.ndarray, temperature: float) -> np.ndarray:
    """``psi(1/2 - i energy / 2 pi T)``."""
    return psi(0.5 - 1j * energy / (TWO_PI * temperature))


def _direct_sum(
    branch: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    z3: np.ndarray,
    temperature: float,
    mu1: np.ndarray,
    mu2: np.ndarray,
    contour_scale: float,
) -> np.ndarray:
    """Residue representation of the direct integral, before the ``-i``."""
    pole, residues = _pole_energies(contour_scale, temperature)
    accumulator = np.zeros(z1.shape, dtype=complex)
    if pole.size:
        first = math.log(contour_scale / TWO_PI) - psi(
            0.5
            + pole[None, :] / (TWO_PI * temperature)
            - 1j * (z2 + mu1 + mu2)[:, None] / (TWO_PI * temperature)
        )
        second = pole[None, :] - 1j * (z3 + mu1)[:, None]
        third = pole[None, :] - 1j * (z1 + mu1)[:, None]
        accumulator = (first / (second * third) * residues[None, :]).sum(axis=1)
    accumulator = accumulator * (-4.0 * TWO_PI * temperature * 1j)

    spread = (z3 - z1) / temperature
    coincident = np.abs(spread) < ENERGY_FLOOR
    safe = np.where(coincident, 1.0, spread)
    boundary = (
        (_digamma_line(z3 + mu1, temperature) - _digamma_line(z1 + mu1, temperature))
        / safe
        * (-TWO_PI * 1j / temperature)
    )
    degenerate = (
        -specfunc.polygamma_complex(0.5 - 1j * (z3 + mu1) / (TWO_PI * temperature), 1)
        / temperature
    )
    boundary = np.where(coincident, degenerate, boundary)

    return 0.25 * (branch * accumulator - boundary)


def _exchange_sum(
    branch: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    z3: np.ndarray,
    temperature: float,
    mu1: np.ndarray,
    mu2: np.ndarray,
    contour_scale: float,
) -> np.ndarray:
    """Residue representation of the exchange integral, before the ``-i``."""
    pole, residues = _pole_energies(contour_scale, temperature)
    accumulator = np.zeros(z1.shape, dtype=complex)
    if pole.size:
        first = psi(
            0.5
            + pole[None, :] / (TWO_PI * temperature)
            - 1j * (z2 + mu1 + mu2)[:, None] / (TWO_PI * temperature)
        )
        # Pole independent, so evaluated once per row rather than per pole.
        second = _digamma_line(z3 + mu2, temperature)[:, None]
        third = pole[None, :] + 1j * (-z2 + z3 - mu1)[:, None]
        fourth = pole[None, :] - 1j * (z1 + mu1)[:, None]
        accumulator = ((first - second) / (third * fourth) * residues[None, :]).sum(
            axis=1
        )
    return accumulator * (-4.0 * TWO_PI * temperature * 1j) * (0.25 * branch)


def _at_scale(
    exchange: bool,
    branch: np.ndarray,
    energy1: np.ndarray,
    energy2: np.ndarray,
    energy3: np.ndarray,
    temperature: float,
    mu1: np.ndarray,
    mu2: np.ndarray,
    contour_scale: float,
) -> np.ndarray:
    """``Im J`` at one contour reach."""
    summation = _exchange_sum if exchange else _direct_sum
    value = summation(
        branch,
        -energy1,
        -energy2,
        -energy3,
        temperature,
        mu1,
        mu2,
        contour_scale,
    )
    return np.imag(-1j * value)


def _extrapolate(pieces: list[np.ndarray]) -> np.ndarray:
    """``(f - 6 f_2 + 8 f_4) / 3``: exact on a scale-independent value."""
    return (pieces[0] - 6.0 * pieces[1] + 8.0 * pieces[2]) / 3.0


def imaginary_part(
    exchange: bool,
    branch: np.ndarray,
    energy1: np.ndarray,
    energy2: np.ndarray,
    energy3: np.ndarray,
    temperature: float,
    mu1: np.ndarray,
    mu2: np.ndarray,
    contour_scale: float = CONTOUR_SCALE,
) -> np.ndarray:
    """``Im J`` for a column of diagrams, extrapolated in the contour reach.

    The three-scale combination ``(f - 6 f_2 + 8 f_4) / 3`` annihilates the two
    leading powers of the residual contour dependence, and reproduces a
    scale-independent value exactly -- so the real part, were it passed through
    the same combination, would come out unchanged.

    ``mu1`` and ``mu2`` are the two lines' chemical potentials already carrying
    their electron--hole signs, matching the argument convention of the closed
    forms.

    Parameters
    ----------
    exchange
        ``True`` for the crossed topology, ``False`` for the nested one.
    branch
        ``(n_rows,)``; the middle branch index.
    energy1, energy2, energy3
        ``(n_rows,)`` each; the three cut energies.
    temperature
        The shared lead temperature.
    mu1, mu2
        The two lines' chemical potentials.
    contour_scale
        How far the Ozaki contour reaches, as a convergence parameter.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_rows,)``.
    """
    branch, energy1, energy2, energy3, mu1, mu2 = np.broadcast_arrays(
        *(
            np.asarray(value, dtype=float)
            for value in (branch, energy1, energy2, energy3, mu1, mu2)
        )
    )
    result = np.empty(energy1.shape, dtype=float)
    for start in range(0, energy1.size, CHUNK):
        window = slice(start, start + CHUNK)
        pieces = [
            _at_scale(
                exchange,
                branch[window],
                energy1[window],
                energy2[window],
                energy3[window],
                temperature,
                mu1[window],
                mu2[window],
                factor * contour_scale,
            )
            for factor in (1.0, 2.0, 4.0)
        ]
        result[window] = _extrapolate(pieces)
    return result
