"""A Hamiltonian that pairs electrons, graded against its exact solution.

A pairing term ``Delta_d d^dag_up d^dag_dn + h.c.`` conserves the parity
``(-1)^N`` but not ``N``. The eigenstates mix ``N`` and ``N + 2``, the system has
no charges, and the pair basis keeps every same-parity pair
(:class:`~qmeqng.system.Sectors`). At ``U = 0`` the device is quadratic in Nambu
space, and :mod:`qmeqng.nambu` solves it exactly with the pairing on the device
and normal channels, sharing no code with the kernels. So the first-order
methods are held to the standard of ``tests/test_negf_orders.py``: a residual
that vanishes as ``Gamma^2``, in the current and in the noise.

The model is chosen so that nothing is special: a Zeeman splitting, a complex
pairing amplitude, complex couplings that differ between the spins and the
leads, and two lead temperatures.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import nambu
from qmeqng.fockspace import FockSpace
from qmeqng.system import Channel, DegenerateSubspaceWarning, System
from systems import interacting_dot, serial_double_dot

pytestmark = pytest.mark.negf

SPACE = FockSpace(["up", "dn"])
LEVEL, ZEEMAN = 0.3, 0.2
PAIRING = -0.25 * np.exp(0.4j)  # coefficient of d_up^dag d_dn^dag
MU = {"L": 0.6, "R": -0.4}
TEMPERATURE = {"L": 0.3, "R": 0.25}
COUPLING = {
    ("L", "up"): 0.9,
    ("L", "dn"): 0.7 * np.exp(0.3j),
    ("R", "up"): 0.5 * np.exp(-0.2j),
    ("R", "dn"): 0.8,
}
NAMES = [(lead, spin) for lead in ("L", "R") for spin in ("up", "dn")]
# Gamma / T <= 0.06 at the strongest point.
SCALES = np.array([0.02, 0.01, 0.005, 0.0025])
FIRST_ORDER = {
    "RTD1": "RTD1",
    "RTD1 kept": ng.RTD(order=1, coherences="keep"),
    "Redfield": "Redfield",
    "ULE": "ULE",
    "Davies": "Davies",
}


def _hamiltonian():
    term = PAIRING * SPACE.cdag("up") * SPACE.cdag("dn")
    return (
        (LEVEL + ZEEMAN / 2) * SPACE.n("up")
        + (LEVEL - ZEEMAN / 2) * SPACE.n("dn")
        + term
        + term.dag()
    )


def paired(scale: float) -> System:
    channels = [
        Channel(
            f"{lead}.{spin}",
            mu=MU[lead],
            temperature=TEMPERATURE[lead],
            coupling={spin: np.sqrt(scale) * COUPLING[lead, spin]},
        )
        for lead, spin in NAMES
    ]
    return System.from_hamiltonian(SPACE, _hamiltonian(), channels)


def exact(scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Currents and covariance of the same device, from the Nambu solver."""
    couplings = np.zeros((2, len(NAMES)), dtype=complex)
    for column, (lead, spin) in enumerate(NAMES):
        couplings[0 if spin == "up" else 1, column] = (
            np.sqrt(scale) * COUPLING[lead, spin]
        )
    model = nambu.NambuModel(
        np.diag([LEVEL + ZEEMAN / 2, LEVEL - ZEEMAN / 2]).astype(complex),
        couplings,
        np.array([MU[lead] for lead, _ in NAMES]),
        np.array([TEMPERATURE[lead] for lead, _ in NAMES]),
        np.zeros((len(NAMES), len(NAMES))),
        np.zeros(len(NAMES)),
        device_pairing=np.array([[0.0, PAIRING], [-PAIRING, 0.0]]),
    )
    currents, _ = nambu.stationary(model)
    return currents, nambu.normal_covariance(model)


@pytest.fixture(scope="module")
def reference() -> list[tuple[np.ndarray, np.ndarray]]:
    return [exact(scale) for scale in SCALES]


def fitted_order(errors) -> float:
    return float(np.polyfit(np.log(SCALES), np.log(errors), 1)[0])


def test_a_pairing_hamiltonian_is_solved_in_parity_sectors():
    system = paired(0.01)
    assert system.sectors.symmetry == "parity"
    assert system.parities.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize("name", FIRST_ORDER)
def test_every_first_order_method_converges_to_the_exact_paired_solution(
    name, reference
):
    """``Gamma^2``, in the current and in the noise, for all five methods."""
    current_errors, noise_errors = [], []
    for scale, (currents, covariance) in zip(SCALES, reference, strict=True):
        result = ng.solve(paired(scale), FIRST_ORDER[name])
        current_errors.append(np.abs(result.current_array - currents).max())
        noise_errors.append(np.abs(result.noise_array - covariance).max())
    for what, errors in (("current", current_errors), ("noise", noise_errors)):
        order = fitted_order(errors)
        assert 1.8 < order < 2.3, f"{name} {what}: order {order:.2f}"


def _in_parity_sectors(system: System) -> tuple[System, np.ndarray]:
    """The same number-conserving system, told only its parities."""
    order = np.lexsort((system.energies, system.parities))
    return System(
        energies=system.energies[order],
        charges=None,
        parities=system.parities[order],
        amplitudes=system.amplitudes[:, order][:, :, order],
        mu=system.mu,
        temperature=system.temperature,
        channel_names=system.channel_names,
        eigenvectors=system.eigenvectors[:, order],
        couplings=system.couplings,
    ), order


@pytest.mark.parametrize("model", [interacting_dot, serial_double_dot])
@pytest.mark.parametrize("name", FIRST_ORDER)
def test_parity_sectors_change_nothing_for_a_number_conserving_system(model, name):
    """A structural check at no physical cost. The coherences between ``N`` and
    ``N + 2`` that the parity layout adds are driven by nothing when the
    Hamiltonian and the channels conserve the charge, so they stay zero and
    every observable is the charge layout's."""
    system = model()
    relabelled, order = _in_parity_sectors(system)
    assert relabelled.sectors.symmetry == "parity"
    by_charge = ng.solve(system, FIRST_ORDER[name])
    by_parity = ng.solve(relabelled, FIRST_ORDER[name])
    scale = np.abs(by_charge.current_array).max()
    assert (
        np.abs(by_parity.current_array - by_charge.current_array).max() < 1e-10 * scale
    )
    noise_scale = np.abs(by_charge.noise_array).max()
    assert (
        np.abs(by_parity.noise_array - by_charge.noise_array).max()
        < 1e-10 * noise_scale
    )
    np.testing.assert_allclose(
        by_parity.populations,
        by_charge.populations[order],
        atol=1e-12,
    )
    charges = system.charges[order]
    across = charges[:, None] != charges[None, :]
    assert np.abs(by_parity.density[across]).max(initial=0.0) < 1e-12


@pytest.mark.parametrize("name", ["RTD1 kept", "Redfield"])
def test_the_coherent_kernel_accounts_for_the_charge_the_pairing_removes(name):
    """``sum_c I_c = -Tr(rho i[H, N])`` for the closures that keep every
    coherence. The pairing's charge removal appears only through the
    coherences between the Andreev states, so a closure that drops them --
    RTD1's populations, the secular generator -- or reweights them, as the
    ULE's geometric mean does, gets its currents right to ``Gamma^2`` and this
    balance wrong at first order. That is why no screen in
    :mod:`qmeqng.diagnostics` asserts it."""
    system = paired(0.01)
    result = ng.solve(system, FIRST_ORDER[name])
    energies = system.energies
    number = system.in_eigenbasis(SPACE.number)
    removed = float(
        np.real(
            np.trace(
                result.density @ (1j * (energies[:, None] - energies[None, :]) * number)
            )
        )
    )
    total = float(np.sum(result.current_array))
    assert abs(total + removed) < 1e-11 * np.abs(result.current_array).max()
    assert abs(total) > 1e-3 * np.abs(result.current_array).max()


@pytest.mark.parametrize("name", ["RTD1", "RTD1 kept", "Redfield", "Davies"])
def test_energy_is_conserved_on_a_paired_device(name):
    """``sum_c J_E,c = 0``. The pairing term is part of ``H_D``, which is
    diagonal in the eigenbasis the energy currents are weighted in, so the
    channels exchange energy with the device and nothing else. The ULE's Lamb
    shift breaks this at ``O(Gamma^2)`` on a paired device as on a normal one,
    which ``tests/test_energy_transport.py`` measures."""
    result = ng.solve(paired(0.01), FIRST_ORDER[name], energy=True)
    energies = result.energy_array
    assert abs(energies.sum()) < 1e-12 * np.abs(energies).max()


def test_the_diagnostics_screen_no_conservation_law_on_a_paired_device():
    result = ng.solve(paired(0.01), "Redfield")
    diagnostics = result.diagnostics
    assert diagnostics.sector == "parity"
    assert diagnostics.current_imbalance is None
    assert diagnostics.covariance_row_sum is None
    assert diagnostics.problems() == []


def test_second_order_refuses_a_pairing_hamiltonian():
    with pytest.raises(ng.MethodError, match="pairs electrons"):
        ng.solve(paired(0.01), "RTD2")
    with pytest.raises(ng.MethodError, match="pairs electrons"):
        ng.solve_coupling_sweep(paired(0.01), [0.5, 1.0], "RTD2")


def test_negf_reads_the_pairing_off_the_system(reference):
    """The pairing is read off the Fock-basis Hamiltonian,
    ``Delta[j, k] = <0| d_k d_j H |0>``, and the result is the Nambu solver's
    on the arrays written directly."""
    result = ng.solve(paired(SCALES[0]), "NEGF")
    currents, covariance = reference[0]
    np.testing.assert_allclose(result.current_array, currents, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(result.noise_array, covariance, rtol=1e-8, atol=1e-16)


def test_the_coupling_sweep_reads_parity_sectors():
    system = paired(0.01)
    method = ng.RTD(order=1, coherences="keep")
    swept = ng.solve_coupling_sweep(system, [0.5, 1.0, 2.0], method)
    for scale, result in zip([0.5, 1.0, 2.0], swept, strict=True):
        single = ng.solve(system.with_coupling_scale(scale), method)
        np.testing.assert_allclose(
            result.current_array,
            single.current_array,
            rtol=1e-10,
            atol=0.0,
        )


def test_a_degenerate_parity_sector_warns():
    """With pairing and no field, ``|up>`` and ``|dn>`` stay degenerate inside
    the odd sector, which is where the warning must name."""
    space = FockSpace(["up", "dn"])
    term = 0.2 * space.cdag("up") * space.cdag("dn")
    hamiltonian = (
        0.3 * (space.n("up") + space.n("dn"))
        + space.n("up") * space.n("dn")
        + term
        + term.dag()
    )
    channel = Channel("L", mu=0.0, temperature=0.1, coupling={"up": 0.1})
    with pytest.warns(DegenerateSubspaceWarning, match="parity sector 1"):
        System.from_hamiltonian(space, hamiltonian, [channel])
