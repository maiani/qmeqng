"""The superconducting lead as data: what is stored, what is refused, and why.

These are structural statements; ``tests/test_nambu.py`` is where the pairing
is solved. The ones that carry physics are the frame checks: a Zeeman field off
the z axis is taken into the couplings, and that is legitimate only because the
rotation leaves the normal part of the lead and the singlet gap unchanged, which
is asserted here rather than assumed.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import noninteracting
from qmeqng.fockspace import FockSpace
from qmeqng.zeeman import field_vector, spin_frame
from qmeqng.system import Channel, SuperconductingChannel, System, SystemError

PAULI = np.array(
    [
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, -1.0j], [1.0j, 0.0]],
        [[1.0, 0.0], [0.0, -1.0]],
    ]
)
SINGLET = np.array([[0.0, 1.0], [-1.0, 0.0]])  # i sigma_y

UP = {"a.up": 0.2, "b.up": 0.1j}
DN = {"a.dn": 0.15, "b.dn": -0.05}


@pytest.fixture
def space() -> FockSpace:
    return FockSpace(["a.up", "a.dn", "b.up", "b.dn"])


@pytest.fixture
def hamiltonian(space):
    return (
        0.1 * (space.n("a.up") + space.n("a.dn"))
        - 0.2 * (space.n("b.up") + space.n("b.dn"))
        + 0.05 * (space.hop("a.up", "b.up") + space.hop("a.dn", "b.dn"))
        + 0.03 * (space.n("a.up") - space.n("a.dn"))
        + 0.7 * space.n("a.up") * space.n("a.dn")
    )


def _superconductor(delta=0.4 * np.exp(0.7j), zeeman=0.06):
    return SuperconductingChannel(
        names=("S.up", "S.dn"),
        mu=0.0,
        temperature=0.05,
        coupling=(UP, DN),
        delta=delta,
        zeeman=zeeman,
    )


def _plain():
    return [
        Channel("S.up", mu=0.0, temperature=0.05, coupling=UP),
        Channel("S.dn", mu=0.0, temperature=0.05, coupling=DN),
    ]


NORMAL = Channel("N", mu=0.3, temperature=0.05, coupling={"a.up": 0.1})


# -- the low-level channel ----------------------------------------------------
def test_the_components_are_channels_to_the_kernels(space, hamiltonian):
    paired = System.from_hamiltonian(space, hamiltonian, [_superconductor(), NORMAL])
    plain = System.from_hamiltonian(space, hamiltonian, [*_plain(), NORMAL])
    assert paired.channel_names == plain.channel_names == ("S.up", "S.dn", "N")
    for name in ("energies", "amplitudes", "mu", "temperature", "couplings"):
        np.testing.assert_array_equal(getattr(paired, name), getattr(plain, name))


def test_the_gap_is_stored_antisymmetric_and_the_split_on_the_first(
    space,
    hamiltonian,
):
    delta = 0.4 * np.exp(0.7j)
    system = System.from_hamiltonian(
        space, hamiltonian, [NORMAL, _superconductor(delta, zeeman=0.06)]
    )
    expected = np.zeros((3, 3), dtype=complex)
    expected[1, 2], expected[2, 1] = delta, -delta
    np.testing.assert_array_equal(system.pairing, expected)
    np.testing.assert_array_equal(system.band_offset, [0.0, 0.03, -0.03])
    assert system.superconducting


def test_a_zero_gap_is_a_normal_system_exactly(space, hamiltonian):
    """``pairing is None`` is the whole fast path, so a zero gap must reach it."""
    system = System.from_hamiltonian(
        space, hamiltonian, [_superconductor(delta=0.0, zeeman=0.0), NORMAL]
    )
    plain = System.from_hamiltonian(space, hamiltonian, [*_plain(), NORMAL])
    assert system.pairing is None and system.band_offset is None
    assert not system.superconducting
    np.testing.assert_array_equal(system.amplitudes, plain.amplitudes)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"names": ("S", "S")}, "distinct names"),
        ({"names": ("S.up", "S.dn", "S.x")}, "exactly two components"),
        ({"delta": 0.0, "zeeman": 0.1}, "no gap"),
        ({"zeeman": 0.1j}, "real and finite"),
        ({"delta": complex(np.inf, 0.0)}, "finite"),
        ({"coupling": (UP, {})}, "couples to no mode"),
        ({"temperature": 0.0}, "temperature"),
    ],
)
def test_a_superconducting_channel_refuses_what_it_cannot_mean(change, message):
    arguments = dict(
        names=("S.up", "S.dn"),
        mu=0.0,
        temperature=0.05,
        coupling=(UP, DN),
        delta=0.4,
        zeeman=0.0,
    )
    arguments.update(change)
    with pytest.raises(SystemError, match=message):
        SuperconductingChannel(**arguments)


# -- the array contract -------------------------------------------------------
def _bare(n_channels, pairing, band_offset, mu=None, temperature=None):
    amplitudes = np.zeros((n_channels, 2, 2), dtype=complex)
    amplitudes[:, 1, 0] = 0.1
    return System(
        energies=np.array([0.0, 0.4]),
        charges=np.array([0, 1]),
        amplitudes=amplitudes,
        mu=np.zeros(n_channels) if mu is None else np.asarray(mu, dtype=float),
        temperature=(
            np.full(n_channels, 0.05)
            if temperature is None
            else np.asarray(temperature, dtype=float)
        ),
        channel_names=tuple(f"c{index}" for index in range(n_channels)),
        pairing=pairing,
        band_offset=band_offset,
    )


def _pair(n_channels, *pairs):
    pairing = np.zeros((n_channels, n_channels), dtype=complex)
    for first, second, delta in pairs:
        pairing[first, second], pairing[second, first] = delta, -delta
    return pairing


def test_two_superconductors_at_one_mu_are_accepted():
    system = _bare(4, _pair(4, (0, 1, 0.3), (2, 3, 0.3j)), np.zeros(4))
    assert system.superconducting


@pytest.mark.parametrize(
    "arguments, message",
    [
        ((2, np.array([[0, 0.3], [0.3, 0]]), np.zeros(2)), "antisymmetric"),
        ((2, np.zeros((2, 2)), np.zeros(2)), "all-zero"),
        ((2, None, np.zeros(2)), "without pairing"),
        ((2, _pair(2, (0, 1, 0.3)), None), "need band_offset"),
        ((3, _pair(3, (0, 1, 0.3)), np.array([0.0, 0.0, 0.1])), "unpaired"),
        ((2, _pair(2, (0, 1, np.nan)), np.zeros(2)), "finite"),
    ],
)
def test_the_pairing_contract_is_enforced(arguments, message):
    with pytest.raises(SystemError, match=message):
        _bare(*arguments)


def test_partners_are_one_reservoir():
    with pytest.raises(SystemError, match="one reservoir"):
        _bare(2, _pair(2, (0, 1, 0.3)), np.zeros(2), mu=[0.0, 0.1])
    with pytest.raises(SystemError, match="one reservoir"):
        _bare(2, _pair(2, (0, 1, 0.3)), np.zeros(2), temperature=[0.05, 0.06])


def test_the_arrays_describe_more_than_one_superconducting_channel_builds():
    """Several partners per channel, and offsets that are not opposite, are well
    defined -- a multi-orbital reservoir, a band shifted as a whole -- so the
    description accepts them and leaves the refusal to the methods."""
    several = _bare(3, _pair(3, (0, 1, 0.3), (0, 2, 0.2j)), np.zeros(3))
    shifted = _bare(2, _pair(2, (0, 1, 0.3)), np.array([0.1, 0.05]))
    assert several.superconducting and shifted.superconducting


def test_superconductors_at_different_mu_are_described_and_not_solved():
    """The AC Josephson effect: well defined, time dependent, no stationary
    state. The System holds it; every stationary method says why it cannot."""
    system = _bare(
        4,
        _pair(4, (0, 1, 0.3), (2, 3, 0.3)),
        np.zeros(4),
        mu=[0.0, 0.0, 0.1, 0.1],
    )
    for method in ("RTD1", "NEGF"):
        with pytest.raises(ng.MethodError, match="AC Josephson"):
            ng.solve(system, method)


def test_a_rescaled_coupling_keeps_the_gap():
    system = _bare(2, _pair(2, (0, 1, 0.3)), np.array([0.02, -0.02]))
    scaled = system.with_coupling_scale(4.0)
    np.testing.assert_array_equal(scaled.pairing, system.pairing)
    np.testing.assert_array_equal(scaled.band_offset, system.band_offset)


# -- the high-level lead ------------------------------------------------------
def _lead(**changes):
    arguments = dict(
        name="S",
        mu=0.0,
        temperature=0.05,
        coupling={"a": 0.2, "b": 0.1j},
        spinful=True,
        delta=0.4 * np.exp(0.7j),
    )
    arguments.update(changes)
    return ng.Lead(**arguments)


def test_a_normal_lead_is_unchanged():
    lead = ng.Lead("L", mu=0.1, temperature=0.05, coupling={"a": 0.2}, spinful=True)
    assert all(isinstance(channel, Channel) for channel in lead.channels())
    assert lead.channel_names == ("L.up", "L.dn")


def test_a_gapped_lead_is_one_superconducting_channel_with_the_usual_names():
    lead = _lead()
    (channel,) = lead.channels()
    assert isinstance(channel, SuperconductingChannel)
    assert channel.names == lead.channel_names == ("S.up", "S.dn")
    assert channel.delta == lead.delta
    assert set(ng.counters_of([lead])["I_S"]) == set(channel.names)


def test_a_gap_needs_a_spinful_lead():
    with pytest.raises(ValueError, match="cannot pair with itself"):
        _lead(spinful=False)


def test_a_field_without_a_gap_is_refused():
    with pytest.raises(ValueError, match="no gap"):
        _lead(delta=0.0, zeeman=0.1)


def test_a_field_along_z_is_not_rotated_and_keeps_its_sign():
    normal = ng.Lead(
        "S", mu=0.0, temperature=0.05, coupling={"a": 0.2, "b": 0.1j}, spinful=True
    )
    (channel,) = _lead(zeeman=-0.2).channels()
    assert channel.zeeman == -0.2
    for component, plain in zip(channel.channels(), normal.channels(), strict=True):
        assert component.coupling == plain.coupling


@pytest.mark.parametrize(
    "field",
    [
        (0.1, 0.0, 0.0),
        (0.0, -0.3, 0.1),
        (0.2, 0.1, -0.4),
        (1e-4, 0.0, -1.0),
    ],
)
def test_the_spin_frame_diagonalises_the_field_with_determinant_one(field):
    field = np.asarray(field)
    rotation, splitting = spin_frame(field)
    assert np.isclose(np.linalg.det(rotation), 1.0, atol=1e-14)
    np.testing.assert_allclose(
        rotation @ np.diag([splitting, -splitting]) @ rotation.conj().T,
        np.einsum("i,ijk->jk", field, PAULI),
        atol=1e-14,
    )
    # The singlet gap keeps its phase in the rotated components.
    np.testing.assert_allclose(rotation.T @ SINGLET @ rotation, SINGLET, atol=1e-14)


def test_the_rotation_leaves_the_normal_part_of_the_lead_unchanged():
    """The level-width matrix is what a normal lead contributes; it must not move."""
    space = FockSpace(["a.up", "a.dn", "b.up", "b.dn"])

    def widths(lead):
        vectors = [
            component.amplitude_vector(space)
            for channel in lead.channels()
            for component in (
                channel.channels()
                if isinstance(channel, SuperconductingChannel)
                else (channel,)
            )
        ]
        return sum(np.outer(vector, vector.conj()) for vector in vectors)

    np.testing.assert_allclose(
        widths(_lead(zeeman=(0.2, -0.1, 0.3))), widths(_lead()), atol=1e-15
    )


def test_field_vector_reads_a_scalar_as_bz():
    np.testing.assert_array_equal(field_vector(0.3), [0.0, 0.0, 0.3])
    with pytest.raises(ValueError, match="three components"):
        field_vector((0.1, 0.2))


def test_hubbard_wires_a_superconducting_lead():
    dot = ng.Hubbard(sites=["a"], spinful=True, energy=0.1, zeeman=0.02)
    leads = [
        _lead(coupling={"a": 0.1}, zeeman=(0.05, 0.0, 0.0)),
        ng.Lead("N", mu=0.2, temperature=0.05, coupling={"a": 0.1}, spinful=True),
    ]
    system = dot.wire(leads)
    assert system.channel_names == ("S.up", "S.dn", "N.up", "N.dn")
    assert system.pairing[0, 1] == leads[0].delta
    np.testing.assert_array_equal(system.band_offset, [0.025, -0.025, 0.0, 0.0])


def test_a_normal_model_carries_no_pairing():
    dot = ng.Hubbard(sites=["a"], spinful=True, energy=0.1, zeeman=0.02)
    system = dot.wire(
        [ng.Lead("N", mu=0.2, temperature=0.05, coupling={"a": 0.1}, spinful=True)]
    )
    assert system.pairing is None and system.band_offset is None


# -- only NEGF solves it, and nothing else pretends to ----------------------
@pytest.fixture
def paired_system():
    dot = ng.Hubbard(sites=["a"], spinful=True, energy=0.1, zeeman=0.02)
    return dot.wire(
        [
            _lead(coupling={"a": 0.1}),
            ng.Lead("N", mu=0.2, temperature=0.05, coupling={"a": 0.1}, spinful=True),
        ]
    )


@pytest.mark.parametrize("method", ["RTD1", "RTD2", "Davies", "ULE", "Redfield"])
def test_every_kernel_method_refuses_a_paired_system(paired_system, method):
    with pytest.raises(ng.MethodError, match="paired by a superconducting gap"):
        ng.solve(paired_system, method)


@pytest.mark.parametrize("method", ["RTD2", "Davies"])
def test_the_coupling_sweep_refuses_a_paired_system(paired_system, method):
    with pytest.raises(ng.MethodError, match="paired by a superconducting gap"):
        ng.solve_coupling_sweep(paired_system, [0.5, 1.0], method)


def test_the_single_particle_model_refuses_a_paired_system(paired_system):
    with pytest.raises(noninteracting.InteractingSystemError, match="anomalous"):
        noninteracting.single_particle_model(paired_system)
