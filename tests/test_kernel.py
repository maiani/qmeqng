"""The density-matrix layout, and that counting moments really are derivatives.

The transfer decomposition ``W(chi) = sum_q exp(i q.chi) K_q`` is exact, so its
moments are exact derivatives. Differentiating :meth:`Kernel.tilted`
numerically and comparing is the check that they were assembled as claimed --
without it, ``moment`` is just a weighted sum that nobody has connected to a
counting field.
"""

from __future__ import annotations

import numpy as np
import pytest

from qmeqng.kernel import BasisTooLargeError, Kernel, PairBasis
from qmeqng.system import Sectors


@pytest.fixture
def basis() -> PairBasis:
    # Charges 0, 1, 1, 2: one sector with two states, so exactly two coherences.
    return PairBasis.from_charges(np.array([0, 1, 1, 2]))


def test_populations_come_first_and_coherences_are_same_charge(basis):
    assert basis.n_populations == 4
    assert basis.n_coherences == 2
    assert basis.pairs[: basis.n_populations].tolist() == [
        [0, 0],
        [1, 1],
        [2, 2],
        [3, 3],
    ]
    assert sorted(basis.pairs[basis.n_populations :].tolist()) == [[1, 2], [2, 1]]
    assert basis.size == 6


@pytest.mark.parametrize("n_modes", [2, 3, 4])
def test_parity_sectors_keep_every_same_parity_pair(n_modes):
    """``2^(2n - 1)`` pairs against ``binom(2n, n)``: the coherences between
    ``N`` and ``N + 2`` are in, and nothing between the two parities is."""
    from math import comb

    charges = np.array(sorted(state.bit_count() for state in range(2**n_modes)))
    by_charge = PairBasis.from_charges(charges)
    by_parity = PairBasis.from_sectors(Sectors("parity", np.sort(charges % 2)))
    assert by_charge.size == comb(2 * n_modes, n_modes)
    assert by_parity.size == 2 ** (2 * n_modes - 1)


def test_the_wall_names_the_layout_it_refuses():
    with pytest.raises(BasisTooLargeError, match="same-parity pairs.*2\\^\\(2n - 1\\)"):
        PairBasis.from_sectors(Sectors("parity", np.repeat([0, 1], 64)))


def test_population_index_is_the_state_index(basis):
    """Relied on by the second-order scatter, which writes population rows
    directly with state indices."""
    for state in range(basis.n_populations):
        assert basis.index[(state, state)] == state


def test_pack_and_unpack_round_trip(basis):
    rng = np.random.default_rng(0)
    density = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    density = density + density.conj().T
    # Only the same-charge entries are representable, so compare on those.
    packed = basis.pack(density)
    restored = basis.unpack(packed, 4)
    assert np.allclose(basis.pack(restored), packed)


def test_conjugate_permutation_expresses_hermiticity(basis):
    rng = np.random.default_rng(1)
    density = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    density = density + density.conj().T
    packed = basis.pack(density)
    assert np.allclose(packed[basis.conjugate_permutation], np.conj(packed))


def test_superoperator_reproduces_the_sandwich_it_claims(basis):
    rng = np.random.default_rng(2)
    left = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    right = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    density = np.zeros((4, 4), dtype=complex)
    density[basis.pairs[:, 0], basis.pairs[:, 1]] = rng.normal(size=basis.size)

    matrix = basis.superoperator(left, right)
    expected = left @ density @ right
    assert np.allclose(matrix @ basis.pack(density), basis.pack(expected))


def test_left_and_right_multiply_are_the_special_cases(basis):
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(4, 4))
    identity = np.eye(4, dtype=complex)
    assert np.allclose(
        basis.left_multiply(matrix), basis.superoperator(matrix, identity)
    )
    assert np.allclose(
        basis.right_multiply(matrix), basis.superoperator(identity, matrix)
    )


def test_free_liouvillian_is_the_bare_coherence_oscillation(basis):
    energies = np.array([0.0, 1.0, 2.5, 4.0])
    free = basis.free_liouvillian(energies)
    assert np.allclose(free, np.diag(np.diag(free))), "L_0 must be diagonal"
    assert np.allclose(np.diag(free)[basis.populations], 0.0)
    for position in range(basis.n_populations, basis.size):
        first, second = basis.pairs[position]
        assert free[position, position] == pytest.approx(
            -1j * (energies[first] - energies[second])
        )


@pytest.fixture
def kernel(basis) -> Kernel:
    rng = np.random.default_rng(4)
    blocks = {
        (0, 0): rng.normal(size=(basis.size, basis.size)).astype(complex),
        (1, 0): rng.normal(size=(basis.size, basis.size)).astype(complex),
        (-1, 0): rng.normal(size=(basis.size, basis.size)).astype(complex),
        (0, -1): rng.normal(size=(basis.size, basis.size)).astype(complex),
        (1, -1): rng.normal(size=(basis.size, basis.size)).astype(complex),
    }
    derivatives = {
        key: 1j * rng.normal(size=(basis.size, basis.size)) for key in blocks
    }
    return Kernel(basis=basis, blocks=blocks, derivatives=derivatives, n_channels=2)


def test_total_is_the_tilted_kernel_at_zero_field(kernel):
    assert np.allclose(kernel.total, kernel.tilted(np.zeros(2)))


def test_first_moment_is_the_first_derivative_of_the_tilted_kernel(kernel):
    step = 1e-5
    for weights in (np.array([1.0, 0.0]), np.array([0.5, -0.5])):
        numerical = (kernel.tilted(step * weights) - kernel.tilted(-step * weights)) / (
            2j * step
        )
        assert np.allclose(kernel.moment(weights), numerical, atol=1e-7)


def test_second_moment_is_the_second_derivative(kernel):
    step = 1e-4
    weights = np.array([1.0, 0.0])
    numerical = (
        -(
            kernel.tilted(step * weights)
            - 2.0 * kernel.tilted(np.zeros(2))
            + kernel.tilted(-step * weights)
        )
        / step**2
    )
    assert np.allclose(kernel.second_moment(weights, weights), numerical, atol=1e-6)


def test_mixed_second_moment_is_the_mixed_derivative(kernel):
    step = 1e-4
    first, second = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    def tilted(a, b):
        return kernel.tilted(a * step * first + b * step * second)

    numerical = -(tilted(1, 1) - tilted(1, -1) - tilted(-1, 1) + tilted(-1, -1)) / (
        4.0 * step**2
    )
    assert np.allclose(kernel.second_moment(first, second), numerical, atol=1e-6)


def test_addition_accumulates_block_by_block(kernel):
    doubled = kernel + kernel
    assert np.allclose(doubled.total, 2.0 * kernel.total)
    assert np.allclose(doubled.total_derivative, 2.0 * kernel.total_derivative)
    assert set(doubled.transfers()) == set(kernel.transfers())


def test_zeros_has_no_blocks(basis):
    empty = Kernel.zeros(basis, 2)
    assert np.allclose(empty.total, 0.0)
    assert empty.transfers() == ()


def test_rescaling_matches_adding_and_carries_the_lead_blocks(kernel):
    """A coupling rescale multiplies every coupling-proportional field."""
    lead_blocks = np.stack([kernel.total, -kernel.total])
    with_leads = Kernel(
        basis=kernel.basis,
        blocks=kernel.blocks,
        derivatives=kernel.derivatives,
        n_channels=2,
        lead_blocks=lead_blocks,
    )
    doubled = with_leads.scaled(2.0)
    assert np.allclose(doubled.total, (with_leads + with_leads).total)
    assert np.allclose(doubled.total_derivative, 2.0 * kernel.total_derivative)
    assert doubled.lead_blocks is not None
    assert np.allclose(doubled.lead_blocks, 2.0 * lead_blocks)


def test_unsigned_moment_ignores_the_direction(kernel):
    weights = np.array([1.0, 0.0])
    expected = sum(
        abs(transfer[0]) * block for transfer, block in kernel.blocks.items()
    )
    assert np.allclose(kernel.unsigned_moment(weights), expected)
