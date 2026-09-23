"""The imaginary part of the four-vertex integrals, by pole expansion.

The closed forms in :mod:`qmeqng.rtd.integrals` give the **real** part of a
four-vertex diagram. That is all a kernel needs when the tunnelling amplitudes
are real, because the diagram enters the kernel as ``2 Re{A J}`` and a real
``A`` cannot see ``Im J``. With complex amplitudes -- for example a flux through a loop,
non-collinear fields, any physical phase -- the term ``-2 Im{A} Im{J}`` survives
and is a genuine ``O(Gamma^2)`` contribution. Omitting it leaves the RTD2
current wrong at second order in exactly the cases the phases matter, which is
measurable: see ``tests/test_negf_orders.py``, where dropping it takes the
convergence order against the exact non-interacting reference from 3 back to 2.

``Im J`` has no known cutoff-free closed form. It is evaluated here the way
Leijnse--Wegewijs' Laplace-dependent complement is: an Ozaki pole expansion of
``tanh`` used as **numerical quadrature**, extrapolated in the contour reach so
the answer is independent of it. Two consequences worth stating plainly:

* the contour scale is a convergence parameter, not a lead bandwidth. Nothing
  physical depends on it, and
  ``tests/test_rtd_second_order.py::test_the_contour_reach_is_a_convergence_parameter``
  asserts that doubling it does not move an observable.
* this is the expensive part of a second-order point -- historically ~80% of it.
  The evaluation below is batched over whole columns of the diagram table and
  chunked to bound memory, which is what makes it affordable; a closed form for
  the imaginary part would remove it entirely and is the single largest open
  performance item (``docs/derivations.md``).

Appendix D of Leijnse & Wegewijs, PRB 78, 235424 (2008), numbers vertices right
to left. The mirror reduction fixes its ``p_1 = +1``, so the ``branch`` argument
here is that paper's ``p_2`` -- the same middle branch index the closed forms
take.
"""
from __future__ import annotations

import math

import numpy as np

from .. import dual as ad


def _pole_axis(value):
    """Give a per-row quantity a trailing pole axis. Works on duals."""
    return value[:, None]


def _over_poles(value):
    """Sum over the pole axis. Works on duals."""
    return value.sum(axis=1)

TWO_PI = 2.0 * math.pi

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


def _poles(contour_scale: float) -> np.ndarray:
    from .. import specfunc

    return specfunc.ozaki_poles_and_residues(contour_scale)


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
    poles = _poles(contour_scale)
    contour_energy = contour_scale * temperature
    reciprocal, residues = poles[:, 0], poles[:, 1]
    retained = 1.0 / reciprocal <= contour_energy / temperature
    reciprocal, residues = reciprocal[retained], residues[retained]

    accumulator = np.zeros(ad.primal(z1).shape, dtype=complex)
    if reciprocal.size:
        x = temperature / reciprocal                      # (n_poles,)
        first = math.log(contour_energy / (TWO_PI * temperature)) - ad.digamma(
            0.5
            + x[None, :] / (TWO_PI * temperature)
            - 1j * _pole_axis(z2 + mu1 + mu2) / (TWO_PI * temperature)
        )
        second = x[None, :] - 1j * _pole_axis(z3 + mu1)
        third = x[None, :] - 1j * _pole_axis(z1 + mu1)
        accumulator = _over_poles(first / (second * third) * residues[None, :])
    accumulator = accumulator * (-4.0 * TWO_PI * temperature * 1j)

    spread = (z3 - z1) / temperature
    coincident = np.abs(ad.primal(spread)) < ENERGY_FLOOR
    safe = ad.where(coincident, np.ones_like(ad.primal(spread)), spread)
    boundary = (
        ad.digamma(0.5 - 1j * (z3 + mu1) / (TWO_PI * temperature))
        - ad.digamma(0.5 - 1j * (z1 + mu1) / (TWO_PI * temperature))
    ) / safe * (-TWO_PI * 1j / temperature)
    degenerate = -ad.polygamma(
        0.5 - 1j * (z3 + mu1) / (TWO_PI * temperature), 1
    ) / temperature
    boundary = ad.where(coincident, degenerate, boundary)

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
    poles = _poles(contour_scale)
    contour_energy = contour_scale * temperature
    reciprocal, residues = poles[:, 0], poles[:, 1]
    retained = 1.0 / reciprocal <= contour_energy / temperature
    reciprocal, residues = reciprocal[retained], residues[retained]

    accumulator = np.zeros(ad.primal(z1).shape, dtype=complex)
    if reciprocal.size:
        x = temperature / reciprocal
        first = ad.digamma(
            0.5
            + x[None, :] / (TWO_PI * temperature)
            - 1j * _pole_axis(z2 + mu1 + mu2) / (TWO_PI * temperature)
        )
        # Pole independent, so evaluated once per row rather than per pole.
        second = _pole_axis(ad.digamma(0.5 - 1j * (z3 + mu2) / (TWO_PI * temperature)))
        third = x[None, :] + 1j * _pole_axis(-z2 + z3 - mu1)
        fourth = x[None, :] - 1j * _pole_axis(z1 + mu1)
        accumulator = _over_poles(
            (first - second) / (third * fourth) * residues[None, :]
        )
    return (
        accumulator * (-4.0 * TWO_PI * temperature * 1j) * (0.25 * branch)
    )


def _at_scale_with_shift(
    exchange: bool,
    branch: np.ndarray,
    energy1: np.ndarray,
    energy2: np.ndarray,
    energy3: np.ndarray,
    temperature: float,
    mu1: np.ndarray,
    mu2: np.ndarray,
    contour_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """``(Im J, d Im J / d delta)`` at one contour reach.

    ``delta`` shifts all three cut *energies* equally, which is what the Laplace
    variable does to them, so the tangent is seeded on ``z = -E`` with direction
    ``-1``. The pole expansion differentiates itself: the same expressions run on
    complex duals, with no second copy of the residue algebra.
    """
    summation = _exchange_sum if exchange else _direct_sum
    value = summation(
        branch,
        ad.Dual.seed(-energy1.astype(complex), -1.0),
        ad.Dual.seed(-energy2.astype(complex), -1.0),
        ad.Dual.seed(-energy3.astype(complex), -1.0),
        temperature, mu1, mu2, contour_scale,
    )
    rotated = -1j * value
    return np.imag(rotated.value), np.imag(rotated.tangent)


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
        branch, -energy1, -energy2, -energy3, temperature, mu1, mu2,
        contour_scale,
    )
    return np.imag(-1j * value)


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
        np.asarray(branch, dtype=float),
        np.asarray(energy1, dtype=float),
        np.asarray(energy2, dtype=float),
        np.asarray(energy3, dtype=float),
        np.asarray(mu1, dtype=float),
        np.asarray(mu2, dtype=float),
    )
    result = np.empty(energy1.shape, dtype=float)
    for start in range(0, energy1.size, CHUNK):
        window = slice(start, start + CHUNK)
        pieces = [
            _at_scale(
                exchange, branch[window], energy1[window], energy2[window],
                energy3[window], temperature, mu1[window], mu2[window],
                factor * contour_scale,
            )
            for factor in (1.0, 2.0, 4.0)
        ]
        result[window] = _extrapolate(pieces)
    return result


def _extrapolate(pieces: list[np.ndarray]) -> np.ndarray:
    """``(f - 6 f_2 + 8 f_4) / 3``: exact on a scale-independent value."""
    return (pieces[0] - 6.0 * pieces[1] + 8.0 * pieces[2]) / 3.0


def imaginary_part_with_shift(
    exchange: bool,
    branch: np.ndarray,
    energy1: np.ndarray,
    energy2: np.ndarray,
    energy3: np.ndarray,
    temperature: float,
    mu1: np.ndarray,
    mu2: np.ndarray,
    contour_scale: float = CONTOUR_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """``(Im J, d Im J / d delta)`` for a column of diagrams.

    Parameters
    ----------
    exchange, branch, energy1, energy2, energy3, temperature, mu1, mu2, contour_scale
        As :func:`imaginary_part`.

    Returns
    -------
    tuple of numpy.ndarray
        ``(Im J, d Im J / d delta)``, each real and ``(n_rows,)``.
    """
    branch, energy1, energy2, energy3, mu1, mu2 = np.broadcast_arrays(
        np.asarray(branch, dtype=float),
        np.asarray(energy1, dtype=float),
        np.asarray(energy2, dtype=float),
        np.asarray(energy3, dtype=float),
        np.asarray(mu1, dtype=float),
        np.asarray(mu2, dtype=float),
    )
    value = np.empty(energy1.shape, dtype=float)
    shift = np.empty(energy1.shape, dtype=float)
    for start in range(0, energy1.size, CHUNK):
        window = slice(start, start + CHUNK)
        pairs = [
            _at_scale_with_shift(
                exchange, branch[window], energy1[window], energy2[window],
                energy3[window], temperature, mu1[window], mu2[window],
                factor * contour_scale,
            )
            for factor in (1.0, 2.0, 4.0)
        ]
        value[window] = _extrapolate([pair[0] for pair in pairs])
        shift[window] = _extrapolate([pair[1] for pair in pairs])
    return value, shift
