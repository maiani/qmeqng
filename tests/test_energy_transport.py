"""Energy and heat currents, which exist only at first order.

The weight is the pinned line energy of [explainer:eq:heatfirstweight]: at one
line the flanking resolvents fix the line energy at the transition energy, so
no moment of it is needed and no cutoff enters. What is tested here is that
statement's consequences, separated by what each one can actually refute.

Conservation is the weakest of them -- it is blind to the symmetrisation, and
three different readings satisfy it -- so it is used only where it does
discriminate, which is the signed-versus-unsigned transfer. The external checks
live in ``validation/``: the exact non-interacting result grades the *order* of
the error, and QmeQ grades the transcription.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import lindblad, observables
from qmeqng.kernel import PairBasis
from qmeqng.methods import MethodError
from qmeqng.fockspace import FockSpace
from qmeqng.system import Channel, System

from systems import serial_double_dot, two_levels

# Redfield is absent on purpose, and ``test_redfield_refuses_rather_than
# _reusing_the_cut_weight`` says why: it is the vertex placement, and the
# weight derived here is the cut placement's.
SHIFTLESS = [
    pytest.param("RTD1", id="rtd1"),
    pytest.param(ng.ULE(lamb_shift="none"), id="ule"),
    pytest.param(ng.Davies(lamb_shift="none"), id="davies"),
]


def _totals(result):
    return (sum(result.current.values()),
            sum(result.energy_current.values()))


@pytest.mark.parametrize("method", SHIFTLESS)
def test_energy_is_conserved_when_no_hamiltonian_shift_is_added(method):
    """``sum_r E^r = 0``: the dot's energy is stationary.

    Exact here, and it is the one place the *unsigned* transfer of
    ``Kernel.unsigned_moment`` is forced -- see the next test.
    """
    system = two_levels(phases=True).at(0.05)
    result = ng.solve(system, method, counting=False, energy=True)
    charge, energy = _totals(result)
    assert abs(charge) < 1e-13
    assert abs(energy) < 1e-13


def test_signing_the_transfer_breaks_conservation():
    """Why the energy selector uses ``|q|`` and the charge one uses ``q``.

    ``eps_i - eps_j`` already reverses when the states are exchanged, so
    orienting the blocks as well counts the direction twice. That is not a
    convention: it is not conserved.
    """
    system = two_levels(phases=True).at(0.05)
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=False, lamb_shift_weight="none"
    )
    trace = observables.trace_row(kernel)
    state = observables.stationary_state(kernel.total, trace)
    epsilon = observables.pair_energies(kernel, system.energies)
    energy_row = np.zeros(basis.size, dtype=complex)
    energy_row[basis.populations] = epsilon[basis.populations]

    wrong = 0.0
    for index in range(system.n_channels):
        indicator = np.zeros(system.n_channels)
        indicator[index] = 1.0
        signed = kernel.moment(indicator)
        wrong += float(np.real(
            energy_row @ signed @ state - trace @ signed @ (epsilon * state)
        ))
    assert abs(wrong) > 1e-6


@pytest.mark.parametrize("phases", [False, True], ids=["real", "flux"])
def test_the_coherence_symmetrisation_does_not_change_the_answer(phases):
    """Any reading of ``eps`` off the diagonal gives the same number.

    Replacing the mean by either endpoint adds a term odd under
    ``(a, b) -> (b, a)`` while ``rho`` is Hermitian, so it is imaginary and the
    real part discards it. Conservation cannot see this choice, so it is
    asserted directly rather than through a sum rule.
    """
    system = two_levels(phases=phases).at(0.05)
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=False, lamb_shift_weight="none"
    )
    trace = observables.trace_row(kernel)
    state = observables.stationary_state(kernel.total, trace)
    left = system.energies[basis.pairs[:, 0]]
    right = system.energies[basis.pairs[:, 1]]

    values = []
    for epsilon in (0.5 * (left + right), left, right):
        energy_row = np.zeros(basis.size, dtype=complex)
        energy_row[basis.populations] = epsilon[basis.populations]
        indicator = np.zeros(system.n_channels)
        indicator[0] = 1.0
        selector = kernel.unsigned_moment(indicator)
        values.append(float(np.real(
            energy_row @ selector @ state
            - trace @ selector @ (epsilon * state)
        )))
    assert max(abs(v - values[0]) for v in values) < 1e-12
    assert abs(values[0]) > 1e-9, "a zero would satisfy this vacuously"


@pytest.mark.parametrize("method", SHIFTLESS)
def test_heat_is_the_energy_current_less_the_chemical_work(method):
    """``Q = E - mu I``, with each counter's own ``mu``."""
    system = two_levels(phases=True).at(0.05)
    result = ng.solve(system, method, counting=False, energy=True)
    for index, name in enumerate(system.channel_names):
        expected = (result.energy_current[name]
                    - system.mu[index] * result.current[name])
        assert result.heat_current[name] == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("method", SHIFTLESS)
def test_a_single_level_carries_its_own_energy(method):
    """One non-degenerate level: every electron carries ``eps``, so ``E = eps I``.

    An analytic identity rather than a sum rule, and it fixes the overall
    normalisation of the weight, which no conservation law can.
    """
    level, gamma = 0.37, 0.004
    space = FockSpace(["d"])
    channels = [
        Channel("L", mu=+0.6, temperature=0.1,
                coupling={"d": np.sqrt(gamma)}),
        Channel("R", mu=-0.6, temperature=0.1,
                coupling={"d": np.sqrt(0.7 * gamma)}),
    ]
    system = System.from_hamiltonian(
        space, level * space.n("d"), channels
    )
    result = ng.solve(system, method, counting=False, energy=True)
    for name in system.channel_names:
        assert result.energy_current[name] == pytest.approx(
            level * result.current[name], rel=1e-10, abs=1e-15
        )


@pytest.mark.parametrize("method", SHIFTLESS)
def test_the_entropy_production_is_not_negative(method):
    """``sigma = -sum_r Q_r / T_r >= 0``, at a bias and at a thermal bias.

    This is the only check that constrains the energy and charge currents
    *jointly*, so a wrong ``mu`` in the heat subtraction survives every other
    test here and fails this one.
    """
    for temperatures in ((0.5, 0.5), (0.8, 0.3), (0.3, 0.8)):
        model = two_levels(phases=True, temperature=temperatures)
        system = model.at(0.02)
        result = ng.solve(system, method, counting=False, energy=True)
        sigma = -sum(
            result.heat_current[name] / system.temperature[index]
            for index, name in enumerate(system.channel_names)
        )
        assert sigma > -1e-13, (temperatures, sigma)


def test_the_lamb_shift_breaks_conservation_at_its_own_order():
    """With ``H_LS`` on, ``sum_r E^r`` is not zero -- and that is not a defect.

    ``H_LS`` is an ``O(Gamma)`` Hamiltonian that does not commute with the
    dot's, so it moves energy at ``O(Gamma^2)``: the order a first-order kernel
    does not claim. Asserting the exponent is what distinguishes that from a
    sign error, which would violate at ``O(Gamma)`` alongside the current.
    """
    model = two_levels(phases=True)
    scales = (0.08, 0.04, 0.02, 0.01)
    energies, violations = [], []
    for scale in scales:
        result = ng.solve(
            model.at(scale), ng.ULE(), counting=False, energy=True
        )
        energies.append(abs(result.energy_current["c0"]))
        violations.append(abs(sum(result.energy_current.values())))

    def exponent(values):
        return np.polyfit(np.log(scales), np.log(values), 1)[0]

    assert exponent(energies) == pytest.approx(1.0, abs=0.1)
    assert exponent(violations) == pytest.approx(2.0, abs=0.1)


def test_second_order_refuses_rather_than_guessing():
    """At second order the line energy is integrated, not pinned.

    The moments that would need is open work, so asking for it raises instead
    of returning a first-order answer under a second-order name.
    """
    system = two_levels().at(0.05)
    with pytest.raises(MethodError, match="first order"):
        ng.solve(system, "RTD2", counting=False, energy=True)


def test_redfield_refuses_rather_than_reusing_the_cut_weight():
    """The weight is placement-specific, and Redfield is the other placement.

    Its kernel dresses each amplitude at its own transition energy, so the line
    energy its weight should carry is not the pinned transition energy of
    [explainer:eq:heatfirstweight]. Reusing that weight anyway produces a
    number that conserves, respects the second law and is still wrong: QmeQ's
    ``pyRedfield``, whose *charge* current this package now reproduces to
    5.6e-16, disagrees with it by about a percent. Conserving is not the same
    as correct, which is the whole reason this refuses.
    """
    system = two_levels(phases=True).at(0.05)
    with pytest.raises(MethodError, match="vertex placement"):
        ng.solve(system, "Redfield", counting=False, energy=True)


def test_the_energy_current_is_absent_unless_asked_for():
    """A silent ``None`` beats a silent zero."""
    system = two_levels().at(0.05)
    result = ng.solve(system, "RTD1", counting=False)
    assert result.energy_current is None
    assert result.heat_current is None


def test_a_serial_double_dot_at_large_bias_carries_energy_both_ways():
    """A case with an interaction, where the exact reference does not reach.

    At large bias the source injects at its own chemical potential and the
    drain collects at the other, so the heat currents have opposite signs while
    the energy current runs one way. Structural, but it is the interacting
    system this file otherwise lacks.
    """
    system = serial_double_dot(hopping=0.5, detuning=1.0)
    result = ng.solve(system, "RTD1", counting=False, energy=True)
    assert abs(sum(result.energy_current.values())) < 1e-10
    assert result.current["L"] > 0.0
    assert result.heat_current["L"] < 0.0 and result.heat_current["R"] < 0.0
