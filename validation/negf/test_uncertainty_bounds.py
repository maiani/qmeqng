"""The coherent-transport uncertainty bound, against the exact solution.

[BrandnerSaito2025] derives, for non-interacting fermionic coherent conductors
with time-reversal-symmetric microdynamics,

    Q_qu = (S_a / J_a) sinh[sigma / (2 k_B J_a)] >= 1          Eq. (2)

alongside the classical bound it replaces,

    Q_cl = sigma S / (2 k_B J^2) >= 1                          Eq. (1)

This file grades the *exact* scattering solution rather than a kernel, and that
is where the bound belongs: it is a theorem about coherent transport, not about
an approximation to it, so testing it on a truncated kernel outside the kernel's
domain would measure the truncation. ``tests/test_uncertainty_relations.py``
does the kernel side, where the classical bound is the relevant one.

Two things are asserted and one is not, and the difference matters.

**Asserted:** ``Q_qu >= 1`` across a sweep, and ``Q_qu >= Q_cl`` identically,
which follows from ``sinh(x) >= x`` and says that the quantum bound is the
*weaker* of the two. That ordering is the whole content of the result: the
classical bound is the sharper statement wherever it holds, and the quantum one
is what remains when fermionic energy filtering and Pauli blocking break it.

**Not asserted, and recorded as an expected failure:** that this repository can
exhibit a point where ``Q_cl < 1 <= Q_qu``. Until it can, ``Q_qu >= 1`` follows
from ``Q_cl >= 1`` and the ordering above, so it is a consequence of the
classical bound rather than an independent check -- which would be a misleading
thing to leave a green test implying. The paper reaches such points with a chain
of dots tuned to a boxcar transmission; a single Lorentzian resonance and a
serial double dot do not, and the search below says so with the families it
tried.

At uniform temperature the entropy production needs no energy current:
``sigma = (1/T) sum_a mu_a J_a``, because ``sum_a J_E^a = 0`` in a stationary
state. That is what keeps this file to the charge cumulants the solver already
provides.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from validation.negf.negf_solver import (
    NoninteractingModel, cumulants, lead_weights,
)


def two_terminal(hamiltonian, couplings, temperature, bias):
    """A model at uniform temperature with the bias applied symmetrically."""
    return NoninteractingModel(
        hamiltonian=np.asarray(hamiltonian, dtype=complex),
        couplings=np.asarray(couplings, dtype=complex),
        mu=np.array([+0.5 * bias, -0.5 * bias]),
        temperature=np.array([temperature, temperature]),
        lead_of_channel=np.array([0, 1]),
    )


def uncertainty_coefficients(model, lead=0):
    """``(Q_cl, Q_qu)`` of [BrandnerSaito2025, Eqs. (1) and (2)]."""
    counted = cumulants(model, lead_weights(model, lead), order=2)
    current, noise = float(np.real(counted[1])), float(np.real(counted[2]))
    per_lead = [
        float(np.real(cumulants(model, lead_weights(model, index), order=1)[1]))
        for index in range(model.nleads)
    ]
    temperature = float(model.temperature[0])
    entropy = float(np.dot(model.mu, per_lead)) / temperature
    classical = entropy * noise / (2.0 * current**2)
    quantum = (noise / current) * np.sinh(entropy / (2.0 * current))
    return classical, quantum


@lru_cache(maxsize=None)
def resonant_level_coefficients(level, width, temperature, bias):
    """Cached, because the sweeps below and the search at the end share points
    and each one is a pair of contour-integrated cumulants."""
    return uncertainty_coefficients(two_terminal(
        [[level]], [[np.sqrt(width), np.sqrt(width)]], temperature, bias
    ))


@lru_cache(maxsize=None)
def serial_pair_coefficients(hopping, width, temperature, bias):
    return uncertainty_coefficients(two_terminal(
        [[0.0, hopping], [hopping, 0.0]],
        [[np.sqrt(width), 0.0], [0.0, np.sqrt(width)]],
        temperature, bias,
    ))


LEVEL_POINTS = [
    (level, width, temperature, bias)
    for temperature in (0.05, 0.2)
    for width in (0.02, 0.2)
    for level in (0.0, 0.5, 1.0)
    for bias in (0.5, 2.0)
]

PAIR_POINTS = [
    (hopping, width, temperature, bias)
    for hopping in (0.3, 1.0)
    for width in (0.005, 0.02)
    for temperature in (0.01, 0.05)
    for bias in (0.1, 1.0)
]


@pytest.mark.parametrize("level,width,temperature,bias", LEVEL_POINTS)
def test_the_quantum_bound_holds_on_a_resonant_level(
    level, width, temperature, bias
):
    """``Q_qu >= 1`` for the exact solution of a single Lorentzian resonance.

    The sweep spans on- and off-resonance, widths from a fifth of the
    temperature to four times it, and biases from within the thermal window to
    well outside it -- so a wrong entropy production, a wrong noise convention
    or a wrong sign in either would leave the region where the bound is nearly
    saturated and fail.
    """
    _, quantum = resonant_level_coefficients(level, width, temperature, bias)
    assert quantum >= 1.0, quantum


@pytest.mark.parametrize("hopping,width,temperature,bias", PAIR_POINTS)
def test_the_quantum_bound_holds_on_a_serial_pair(
    hopping, width, temperature, bias
):
    """The same, with a two-peak transmission.

    Two narrow resonances inside the bias window is the crudest approach to the
    boxcar shape the paper needs for saturation, so this is where the classical
    bound would be expected to weaken first if it weakened at all here.
    """
    _, quantum = serial_pair_coefficients(hopping, width, temperature, bias)
    assert quantum >= 1.0, quantum


@pytest.mark.parametrize("level,width,temperature,bias", LEVEL_POINTS[:6])
def test_the_quantum_bound_is_the_weaker_of_the_two(
    level, width, temperature, bias
):
    """``Q_qu >= Q_cl``, because ``sinh(x) >= x``.

    An identity rather than a measurement, and it is asserted because it is the
    statement that makes the test below meaningful: the quantum bound can only
    add something where the classical one has already failed.
    """
    classical, quantum = resonant_level_coefficients(
        level, width, temperature, bias
    )
    assert quantum >= classical - 1e-12 * abs(classical)


@pytest.mark.xfail(strict=True, reason="no classical violation reached in the "
                                       "single-level or serial-pair families; "
                                       "see this module's docstring")
def test_the_classical_bound_fails_somewhere_in_these_families():
    """The point at which the quantum bound would become independent.

    [BrandnerSaito2025] reaches ``Q_cl < 1`` with a chain of dots whose
    transmission approaches a boxcar, and reports arbitrarily strong violations
    Neither family here reaches it: the smallest classical coefficient over
    both sweeps is ``1.04``, so the bound comes close to saturation without
    breaking.

    This is an expected failure rather than a note because the difference
    matters for what the green tests above are worth. While ``Q_cl >= 1``
    everywhere, ``Q_qu >= 1`` is implied by it and by the ordering identity, so
    those tests check the solver's cumulants and entropy production but not the
    quantum bound itself. Extending the families -- a longer chain with the
    paper's tuning is the obvious next step -- is what turns this green and
    makes them independent.
    """
    smallest = min(
        [resonant_level_coefficients(*point)[0] for point in LEVEL_POINTS]
        + [serial_pair_coefficients(*point)[0] for point in PAIR_POINTS]
    )
    assert smallest < 1.0, smallest
