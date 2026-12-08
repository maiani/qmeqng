"""The eigensystem contract: one ordering, one phase, one amplitude convention.

Every one of these is a documented failure mode of the subject rather than a
matter of taste, so each gets an assertion rather than a comment.
"""

from __future__ import annotations

import numpy as np
import pytest

from qmeqng.fockspace import FockSpace
from qmeqng.system import (
    SQRT_TWO_PI,
    Channel,
    DegenerateSubspaceWarning,
    System,
    SystemError,
)


@pytest.fixture
def space() -> FockSpace:
    return FockSpace(["a", "b"])


@pytest.fixture
def hamiltonian(space):
    return (
        0.4 * space.n("a")
        - 0.15 * space.n("b")
        + (0.2 + 0.1j) * space.transfer("a", "b")
        + (0.2 - 0.1j) * space.transfer("b", "a")
        + 1.3 * space.n("a") * space.n("b")
    )


@pytest.fixture
def channels():
    return [
        Channel("L", mu=0.3, temperature=0.07, coupling={"a": 0.2, "b": 0.1j}),
        Channel("R", mu=-0.3, temperature=0.05, coupling={"a": 0.05, "b": 0.17}),
    ]


def test_states_are_ordered_by_charge_then_energy(space, hamiltonian, channels):
    system = System.from_hamiltonian(space, hamiltonian, channels)
    assert np.all(np.diff(system.charges) >= 0)
    for indices in system.charge_sectors.values():
        assert np.all(np.diff(system.energies[indices]) >= 0)


def test_eigenvector_phase_is_fixed(space, hamiltonian, channels):
    """Without this the amplitudes carry an arbitrary per-state phase, and a
    regression test on a kernel block becomes impossible."""
    system = System.from_hamiltonian(space, hamiltonian, channels)
    for column in range(system.n_states):
        vector = system.eigenvectors[:, column]
        pivot = int(np.flatnonzero(np.abs(vector) > 1e-12)[0])
        assert vector[pivot].imag == pytest.approx(0.0, abs=1e-15)
        assert vector[pivot].real > 0.0


def test_two_diagonalisations_of_the_same_hamiltonian_agree_exactly(
    space, hamiltonian, channels
):
    first = System.from_hamiltonian(space, hamiltonian, channels)
    second = System.from_hamiltonian(space, hamiltonian, channels)
    assert np.array_equal(first.energies, second.energies)
    assert np.array_equal(first.amplitudes, second.amplitudes)


def test_amplitudes_are_the_creation_matrix(space, hamiltonian, channels):
    """``C^c_{ba} = <b| D_c^dag |a>``, and exactly zero off its support."""
    system = System.from_hamiltonian(space, hamiltonian, channels)
    vectors = system.eigenvectors
    for index, channel in enumerate(channels):
        creator = sum(
            weight * space.cdag(mode).matrix
            for mode, weight in zip(space.modes, channel.amplitude_vector(space))
        )
        assert np.allclose(
            system.amplitudes[index],
            vectors.conj().T @ creator @ vectors,
            atol=1e-15,
        )
    assert np.array_equal(
        system.creation_support,
        system.charges[:, None] == system.charges[None, :] + 1,
    )
    assert np.abs(system.amplitudes[:, ~system.creation_support]).max() == 0.0


def test_scaled_amplitudes_carry_the_diagram_normalisation(
    space, hamiltonian, channels
):
    system = System.from_hamiltonian(space, hamiltonian, channels)
    assert np.allclose(system.scaled_amplitudes * SQRT_TWO_PI, system.amplitudes)


def test_arrays_alone_make_a_valid_system():
    """The core must be testable with no model at all."""
    amplitude = np.zeros((1, 2, 2), dtype=complex)
    amplitude[0, 1, 0] = 0.3
    system = System(
        energies=np.array([0.0, 0.5]),
        charges=np.array([0, 1]),
        amplitudes=amplitude,
        mu=np.array([0.1]),
        temperature=np.array([0.05]),
        channel_names=("only",),
    )
    assert system.n_states == 2 and system.n_channels == 1
    assert system.channel("only") == 0
    assert system.equal_temperatures


def test_channel_lookup_and_temperature_checks(space, hamiltonian, channels):
    system = System.from_hamiltonian(space, hamiltonian, channels)
    assert system.channel("R") == 1
    with pytest.raises(SystemError, match="unknown channel"):
        system.channel("Z")
    assert not system.equal_temperatures


def test_non_hermitian_or_parity_breaking_hamiltonians_are_refused(space, channels):
    with pytest.raises(SystemError, match="not Hermitian"):
        System.from_hamiltonian(space, 0.3 * space.transfer("a", "b"), channels)
    with pytest.raises(SystemError, match="conserve fermion parity"):
        System.from_hamiltonian(space, space.cdag("a") + space.c("a"), channels)


def _pairing_hamiltonian(space):
    """A number-breaking, parity-conserving term on top of the fixture's levels."""
    pairing = 0.2 * space.cdag("a") * space.cdag("b")
    return (
        0.4 * space.n("a")
        - 0.15 * space.n("b")
        + 0.9 * space.n("a") * space.n("b")
        + pairing
        + pairing.dag()
    )


def test_a_pairing_hamiltonian_is_diagonalised_by_parity(space, channels):
    """No charges; states ordered by parity then energy; each eigenvector lives
    in one parity; ``H`` is reproduced; ``C`` is the rotated creator, and it
    now reaches both ways between the two parities."""
    hamiltonian = _pairing_hamiltonian(space)
    system = System.from_hamiltonian(space, hamiltonian, channels)
    assert system.charges is None and not system.conserves_charge
    assert system.parities.tolist() == [0, 0, 1, 1]
    assert system.sectors.symmetry == "parity"
    vectors = system.eigenvectors
    odd = space.basis_charges % 2 == 1
    for column, parity in zip(vectors.T, system.parities, strict=True):
        assert np.abs(column[odd if parity == 0 else ~odd]).max() == 0.0
    assert np.allclose(
        (vectors * system.energies) @ vectors.conj().T,
        hamiltonian.matrix,
        atol=1e-14,
    )
    assert np.array_equal(
        system.creation_support,
        system.parities[:, None] != system.parities[None, :],
    )
    creator = sum(
        weight * space.cdag(mode).matrix
        for mode, weight in zip(space.modes, channels[0].amplitude_vector(space))
    )
    rotated = vectors.conj().T @ creator @ vectors
    assert np.allclose(system.amplitudes[0], rotated, atol=1e-15)
    even, odd_states = system.parities == 0, system.parities == 1
    assert np.abs(rotated[np.ix_(odd_states, even)]).max() > 0.0
    assert np.abs(rotated[np.ix_(even, odd_states)]).max() > 0.0


def test_a_number_conserving_system_keeps_charge_sectors(space, hamiltonian, channels):
    system = System.from_hamiltonian(space, hamiltonian, channels)
    assert system.conserves_charge and system.sectors.symmetry == "charge"
    assert np.array_equal(system.parities, system.charges % 2)
    assert np.array_equal(system.sectors.labels, system.charges)


def test_arrays_describe_a_parity_system():
    """Without charges the parities are required, ordered, and 0 or 1, and an
    amplitude must change the parity."""
    amplitude = np.zeros((1, 2, 2), dtype=complex)
    amplitude[0, 1, 0] = amplitude[0, 0, 1] = 0.3
    arguments = dict(
        energies=np.array([0.0, 0.5]),
        charges=None,
        amplitudes=amplitude,
        mu=np.array([0.1]),
        temperature=np.array([0.05]),
        channel_names=("only",),
    )
    system = System(**arguments, parities=np.array([0, 1]))
    assert system.sectors.symmetry == "parity"
    with pytest.raises(SystemError, match="parities must have shape"):
        System(**arguments)
    with pytest.raises(SystemError, match="0 and 1"):
        System(**arguments, parities=np.array([0, 2]))
    with pytest.raises(SystemError, match="ordered by parity"):
        System(**arguments, parities=np.array([1, 0]))
    arguments["amplitudes"] = np.full((1, 2, 2), 0.1, dtype=complex)
    with pytest.raises(SystemError, match="changes the parity"):
        System(**arguments, parities=np.array([0, 1]))


def test_bad_channels_are_refused(space):
    with pytest.raises(SystemError, match="positive and finite"):
        Channel("L", mu=0.0, temperature=0.0, coupling={"a": 1.0})
    with pytest.raises(SystemError, match="couples to no mode"):
        Channel("L", mu=0.0, temperature=0.1, coupling={})
    with pytest.raises(SystemError, match="needs a name"):
        Channel("", mu=0.0, temperature=0.1, coupling={"a": 1.0})


def test_a_hermitian_amplitude_is_refused_by_its_lowering_entry():
    """``M = C + C^dag`` would be read as creations in both directions."""
    amplitude = np.zeros((1, 2, 2), dtype=complex)
    amplitude[0, 1, 0] = amplitude[0, 0, 1] = 0.3
    with pytest.raises(SystemError, match="lowering entry"):
        System(
            energies=np.array([0.0, 0.5]),
            charges=np.array([0, 1]),
            amplitudes=amplitude,
            mu=np.array([0.1]),
            temperature=np.array([0.05]),
            channel_names=("only",),
        )


def test_amplitudes_connecting_the_same_sector_are_refused():
    amplitude = np.zeros((1, 2, 2), dtype=complex)
    amplitude[0, 0, 0] = 0.3
    with pytest.raises(SystemError, match="changes the charge by exactly one"):
        System(
            energies=np.array([0.0, 0.5]),
            charges=np.array([0, 0]),
            amplitudes=amplitude,
            mu=np.array([0.1]),
            temperature=np.array([0.05]),
            channel_names=("only",),
        )


def test_a_degenerate_sector_warns_rather_than_failing(space, channels):
    """Eigenvectors inside a degenerate subspace are an arbitrary basis of it,
    so results are basis dependent unless its coherences are retained -- which
    is a warning about interpretation, not an error."""
    degenerate = 0.25 * (space.n("a") + space.n("b"))
    with pytest.warns(DegenerateSubspaceWarning, match="basis"):
        System.from_hamiltonian(space, degenerate, channels)


# -- inputs that used to be accepted ---------------------------------------
#
# Each of these was found by handing the public constructors malformed input
# and reading what came back. The failure mode that matters is not an
# exception, it is a confident number: an infinite temperature was accepted
# and produced a current of 1e-18, which reads as "no current" rather than as
# "this input was never checked".


def test_an_infinite_temperature_is_refused_like_a_negative_one():
    """``inf > 0`` passes an ordinary positivity test, and must not pass this."""
    with pytest.raises(SystemError, match="positive and finite"):
        Channel("L", mu=0.0, temperature=np.inf, coupling={"a": 0.1})
    with pytest.raises(SystemError, match="positive and finite"):
        System(
            energies=np.array([0.0, 0.4]),
            charges=np.array([0, 1]),
            amplitudes=np.zeros((1, 2, 2)),
            mu=np.array([0.0]),
            temperature=np.array([np.inf]),
            channel_names=("c",),
        )


def test_a_system_with_no_channels_is_refused():
    space = FockSpace(["a"])
    with pytest.raises(SystemError, match="at least one channel"):
        System.from_hamiltonian(space, 0.1 * space.n("a"), [])


def test_a_channel_entry_that_is_not_a_channel_is_refused():
    space = FockSpace(["a"])
    with pytest.raises(SystemError, match="Channel or a SuperconductingChannel"):
        System.from_hamiltonian(space, 0.1 * space.n("a"), [{"a": 0.1}])


def test_the_documented_state_order_is_enforced_not_merely_documented():
    """Every kernel assumes it; ``from_hamiltonian`` produces it; arrays must
    be told, because a hand-built system is where it can be violated."""
    with pytest.raises(SystemError, match="ordered by charge"):
        System(
            energies=np.array([0.0, 0.4]),
            charges=np.array([1, 0]),
            amplitudes=np.zeros((1, 2, 2)),
            mu=np.array([0.0]),
            temperature=np.array([0.05]),
            channel_names=("c",),
        )
    with pytest.raises(SystemError, match="energies must ascend"):
        System(
            energies=np.array([0.0, 0.9, 0.4]),
            charges=np.array([0, 1, 1]),
            amplitudes=np.zeros((1, 3, 3)),
            mu=np.array([0.0]),
            temperature=np.array([0.05]),
            channel_names=("c",),
        )


def test_charges_are_particle_numbers():
    with pytest.raises(SystemError, match="non-negative integers"):
        System(
            energies=np.array([0.0, 0.4]),
            charges=np.array([-1, 0]),
            amplitudes=np.zeros((1, 2, 2)),
            mu=np.array([0.0]),
            temperature=np.array([0.05]),
            channel_names=("c",),
        )
    with pytest.raises(SystemError, match="non-negative integers"):
        System(
            energies=np.array([0.0, 0.4]),
            charges=np.array([0.0, 1.0]),
            amplitudes=np.zeros((1, 2, 2)),
            mu=np.array([0.0]),
            temperature=np.array([0.05]),
            channel_names=("c",),
        )
