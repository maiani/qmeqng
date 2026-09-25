"""The Fock space's conventions, at machine precision rather than to a tolerance.

The Jordan--Wigner construction either satisfies the canonical anticommutation
relations exactly in floating point or it is wrong: every entry is 0 or +-1, so
there is nothing to round. Testing it with a tolerance would hide a transposed
factor.
"""
from __future__ import annotations

import numpy as np
import pytest

from qmeqng.fockspace import FockSpace, FockSpaceError, spin_orbital_names


@pytest.fixture
def space() -> FockSpace:
    return FockSpace(["a", "b", "c"])


def test_anticommutators_are_exact(space):
    identity = np.eye(space.dim)
    for first in space.modes:
        for second in space.modes:
            expected = identity if first == second else np.zeros_like(identity)
            anticommutator = (
                space.c(first).matrix @ space.cdag(second).matrix
                + space.cdag(second).matrix @ space.c(first).matrix
            )
            assert np.array_equal(anticommutator, expected)
            vanishing = (
                space.c(first).matrix @ space.c(second).matrix
                + space.c(second).matrix @ space.c(first).matrix
            )
            assert np.array_equal(vanishing, np.zeros_like(identity))


def test_mode_zero_is_the_most_significant_bit(space):
    """The layout every observable indexing decision depends on."""
    assert space.basis_index([]) == 0
    assert space.basis_index(["a"]) == 0b100
    assert space.basis_index(["c"]) == 0b001
    assert space.basis_index(space.modes) == space.dim - 1


def test_basis_charges_are_bit_counts(space):
    assert space.basis_charges.tolist() == [
        state.bit_count() for state in range(space.dim)
    ]
    assert np.array_equal(
        np.diag(space.number.matrix).real, space.basis_charges
    )


def test_sectors_partition_the_basis(space):
    sectors = space.sectors()
    assert sorted(sectors) == list(range(space.n_modes + 1))
    collected = np.concatenate([sectors[charge] for charge in sorted(sectors)])
    assert sorted(collected.tolist()) == list(range(space.dim))


def test_parity_sectors_are_the_even_and_odd_charges(space):
    charge, parity = space.sectors("charge"), space.sectors("parity")
    assert sorted(parity) == [0, 1]
    for label in (0, 1):
        expected = np.concatenate([charge[n] for n in charge if n % 2 == label])
        assert sorted(parity[label].tolist()) == sorted(expected.tolist())
    with pytest.raises(FockSpaceError, match="charge' or 'parity"):
        space.sectors("spin")


def test_number_operators_commute_with_each_other(space):
    for first in space.modes:
        for second in space.modes:
            left = space.n(first).matrix @ space.n(second).matrix
            right = space.n(second).matrix @ space.n(first).matrix
            assert np.array_equal(left, right)


def test_operator_arithmetic_is_matrix_arithmetic(space):
    a, b = space.n("a"), space.n("b")
    assert np.allclose((a * b).matrix, a.matrix @ b.matrix)
    assert np.allclose((a @ b).matrix, a.matrix @ b.matrix)
    assert np.allclose((2.0 * a).matrix, 2.0 * a.matrix)
    assert np.allclose((a + b).matrix, a.matrix + b.matrix)
    assert np.allclose((a - b).matrix, a.matrix - b.matrix)
    assert a.is_hermitian and b.is_hermitian


def test_hop_is_hermitian_but_a_complex_amplitude_times_it_is_not(space):
    """The trap `hop` documents: t * hop(a, b) is not a hopping term."""
    assert space.hop("a", "b").is_hermitian
    assert not ((0.3 + 0.4j) * space.hop("a", "b")).is_hermitian
    honest = (0.3 + 0.4j) * space.transfer("a", "b") + (
        0.3 - 0.4j
    ) * space.transfer("b", "a")
    assert honest.is_hermitian


def test_transfer_moves_one_particle(space):
    """`transfer(to, from)` raises the occupation of `to`."""
    filled = space.basis_index(["b"])
    moved = space.transfer("a", "b").matrix[:, filled]
    target = space.basis_index(["a"])
    assert abs(moved[target]) == pytest.approx(1.0)
    assert np.count_nonzero(moved) == 1


def test_quadratic_and_density_density_build_what_they_say(space):
    quadratic = space.quadratic({("a", "a"): 1.5, ("a", "b"): 0.25})
    expected = 1.5 * space.n("a").matrix + 0.25 * (
        space.cdag("a").matrix @ space.c("b").matrix
    )
    assert np.allclose(quadratic.matrix, expected)
    charging = space.density_density({("a", "b"): 3.0})
    assert np.allclose(
        charging.matrix, 3.0 * space.n("a").matrix @ space.n("b").matrix
    )


def test_unknown_mode_names_are_refused(space):
    with pytest.raises(FockSpaceError, match="unknown mode"):
        space.n("nonexistent")
    with pytest.raises(FockSpaceError, match="unique"):
        FockSpace(["a", "a"])
    with pytest.raises(FockSpaceError, match="at least one mode"):
        FockSpace([])


def test_operators_of_different_spaces_do_not_mix(space):
    other = FockSpace(["a", "b", "c"])
    with pytest.raises(FockSpaceError, match="different Fock spaces"):
        space.n("a") + other.n("a")


def test_spin_orbital_names_are_orbital_major():
    assert spin_orbital_names(("1", "2")) == ("1.up", "1.dn", "2.up", "2.dn")
