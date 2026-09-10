"""The two-vertex kernel, on the whole density matrix.

Four structural identities plus the golden rule. Each has caught something real
in this lineage, and the coherence-diagonal rule is the one that says the
``nn`` block -- which older assemblies never built -- is right.
"""
from __future__ import annotations

import numpy as np
import pytest

from qmeqng import specfunc
from qmeqng.fockspace import FockSpace
from qmeqng.kernel import PairBasis
from qmeqng.rtd.first_order import first_order_kernel, vertex_weight
from qmeqng.system import Channel, System

from systems import two_levels


@pytest.fixture
def system() -> System:
    return two_levels(phases=True).at(0.4)


@pytest.fixture
def kernel(system):
    return first_order_kernel(system, PairBasis.from_charges(system.charges))


def test_trace_is_preserved_at_z_and_in_its_derivative(kernel):
    """Probability conservation is structural here, not a normalisation step:
    if a column does not sum to zero, a diagram or a sign is missing
    [explainer:eq:tracepres]."""
    trace = np.zeros(kernel.basis.size)
    trace[kernel.basis.populations] = 1.0
    assert np.abs(trace @ kernel.total).max() < 1e-16
    assert np.abs(trace @ kernel.total_derivative).max() < 1e-16


def test_hermiticity_is_preserved(kernel):
    permutation = kernel.basis.conjugate_permutation
    assert np.allclose(
        kernel.total[np.ix_(permutation, permutation)],
        np.conj(kernel.total),
        atol=1e-16,
    )


def test_population_block_is_the_golden_rule(system, kernel):
    """[explainer:eq:W1]: the rate is ``|M|^2 f``, with the principal values
    cancelling between the two branches [explainer:eq:etasum]."""
    populations = kernel.basis.populations
    block = np.real(kernel.total[populations, populations])
    for channel in range(system.n_channels):
        amplitude = system.amplitudes[channel]
        for lower in range(system.n_states):
            for upper in range(system.n_states):
                if system.charges[upper] != system.charges[lower] + 1:
                    continue
                argument = (
                    system.energies[upper] - system.energies[lower]
                    - system.mu[channel]
                ) / system.temperature[channel]
                weight = abs(amplitude[upper, lower]) ** 2
                block[upper, lower] -= weight * specfunc.fermi(argument)
                block[lower, upper] -= weight * (1.0 - specfunc.fermi(argument))
    off_diagonal = block - np.diag(np.diag(block))
    assert np.abs(off_diagonal).max() < 1e-15


def test_population_block_is_real(kernel):
    populations = kernel.basis.populations
    assert np.abs(np.imag(kernel.total[populations, populations])).max() < 1e-16


def test_coherence_diagonal_is_half_the_two_outflow_rates(system, kernel):
    """The check that the coherence-to-coherence block is right: a coherence
    decays at the mean of its two states' escape rates."""
    populations = kernel.basis.populations
    outflow = -np.real(np.diag(kernel.total[populations, populations]))
    pairs = kernel.basis.pairs[kernel.basis.n_populations:]
    predicted = -0.5 * (outflow[pairs[:, 0]] + outflow[pairs[:, 1]])
    got = np.real(np.diag(kernel.total)[kernel.basis.n_populations:])
    assert np.allclose(got, predicted, rtol=1e-12, atol=1e-18)


def test_the_coherence_block_exists_and_is_not_diagonal(kernel):
    """``W_nn`` is a submatrix here rather than absent, which is what partial
    elimination needs [explainer:eq:K2]."""
    coherences = kernel.basis.coherences
    block = kernel.total[coherences, coherences]
    assert block.shape == (kernel.basis.n_coherences,) * 2
    assert np.abs(block).max() > 0.0


def test_the_lamb_shift_appears_only_in_the_coherence_sector(system, kernel):
    """Rates never see the Lamb shift; coherences do. Reversing the branch
    assignment flips its sign, invisibly in every population."""
    populations = kernel.basis.populations
    assert np.abs(np.imag(kernel.total[populations, populations])).max() < 1e-16
    coherences = kernel.basis.coherences
    assert np.abs(np.imag(kernel.total[coherences, coherences])).max() > 0.0


def test_unequal_lead_temperatures_cost_nothing_at_this_order():
    """Each vertex reads its own lead's Fermi function and nothing couples two
    channels, so a thermal bias needs no approximation here."""
    fock = FockSpace(["a"])
    warm = System.from_hamiltonian(
        fock, 0.2 * fock.n("a"),
        [
            Channel("L", mu=+0.3, temperature=0.09, coupling={"a": 0.2}),
            Channel("R", mu=-0.3, temperature=0.04, coupling={"a": 0.15}),
        ],
    )
    basis = PairBasis.from_charges(warm.charges)
    kernel = first_order_kernel(warm, basis)
    trace = np.zeros(basis.size)
    trace[basis.populations] = 1.0
    assert np.abs(trace @ kernel.total).max() < 1e-17
    # Each rate must use its own lead's temperature.
    block = np.real(kernel.total[basis.populations, basis.populations])
    for channel, temperature in enumerate(warm.temperature):
        argument = (0.2 - warm.mu[channel]) / temperature
        weight = abs(warm.amplitudes[channel][1, 0]) ** 2
        block[1, 0] -= weight * specfunc.fermi(argument)
    assert abs(block[1, 0]) < 1e-16


def test_transfers_are_one_electron_per_channel(system, kernel):
    for transfer in kernel.transfers():
        assert sum(abs(entry) for entry in transfer) <= 1
        assert all(abs(entry) <= 1 for entry in transfer)


@pytest.mark.parametrize("branch", [+1, -1])
@pytest.mark.parametrize("electron_hole", [+1, -1])
def test_vertex_weight_collapses_the_four_cases(branch, electron_hole):
    """One formula for all four vertex types, using only ``phi`` even and
    ``f(-x) = 1 - f(x)``."""
    scaled = np.array([-2.0, 0.3, 1.7])
    got = vertex_weight(branch, electron_hole, scaled)
    argument = electron_hole * scaled
    expected = np.pi * specfunc.fermi(argument) + branch * 1j * specfunc.phi(
        argument
    )
    assert np.allclose(got, expected)
