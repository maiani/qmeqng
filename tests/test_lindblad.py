"""The two GKLS closures, and the Lamb shift each of them chooses.

The dissipators are unambiguous; the Hamiltonian shift is not, off the diagonal,
and cannot be at this order [explainer:sec:threelamb]. So what is tested here is
(a) that both generators are genuinely of GKLS form, (b) that they share every
golden-rule rate, and (c) the three properties that pin the ULE correction:
zero on the diagonal, cutoff free, and second order in the energy mismatch.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import lindblad
from qmeqng.kernel import PairBasis

from systems import interacting_dot, two_levels


@pytest.fixture
def system():
    return two_levels(phases=True).at(0.2)


@pytest.mark.parametrize("secular", [False, True], ids=["ule", "davies"])
def test_the_generator_preserves_trace_and_hermiticity(system, secular):
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=secular,
        lamb_shift_weight="secular" if secular else "ule",
    )
    trace = np.zeros(basis.size)
    trace[basis.populations] = 1.0
    scale = np.abs(kernel.total).max()
    assert np.abs(trace @ kernel.total).max() < 1e-13 * scale
    permutation = basis.conjugate_permutation
    assert np.allclose(
        kernel.total[np.ix_(permutation, permutation)],
        np.conj(kernel.total),
        atol=1e-14 * scale,
    )


@pytest.mark.parametrize("secular", [False, True], ids=["ule", "davies"])
def test_a_memoryless_generator_has_no_laplace_dependence(system, secular):
    """So the non-Markovian term of the noise formula vanishes identically
    rather than being switched off by a flag."""
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=secular, lamb_shift_weight="none"
    )
    assert kernel.derivatives == {}
    assert np.abs(kernel.total_derivative).max() == 0.0


def test_the_ule_uses_one_jump_per_channel_and_direction(system):
    """Using one jump per *transition* instead is the fully secular equation,
    which cannot generate a coherence at all."""
    jumps = lindblad.jump_operators(system, secular=False)
    assert len(jumps) == 2 * system.n_channels
    transfers = sorted(transfer for _, _, transfer in jumps)
    assert transfers == [-1] * system.n_channels + [+1] * system.n_channels


def test_davies_splits_each_of_those_by_bohr_frequency(system):
    secular = lindblad.jump_operators(system, secular=True)
    nonsecular = lindblad.jump_operators(system, secular=False)
    assert len(secular) > len(nonsecular)
    # Each secular jump connects states of one transition energy only.
    for operator, _, _ in secular:
        rows, columns = np.nonzero(np.abs(operator) > 0.0)
        gaps = np.abs(system.energies[rows] - system.energies[columns])
        assert np.ptp(gaps) < 1e-8 * max(gaps.max(), 1.0)


def test_bohr_grouping_merges_only_within_the_tolerance():
    frequencies = np.array([1.0, 1.0 + 1e-12, 2.0, 2.0 - 1e-12, 5.0])
    groups = lindblad.bohr_groups(frequencies, 1e-9)
    assert sorted(len(group) for group in groups) == [1, 2, 2]
    apart = lindblad.bohr_groups(frequencies, 1e-15)
    assert len(apart) == 5


def test_davies_and_ule_share_every_population_rate(system):
    """The arithmetic and geometric means agree whenever the two transition
    energies coincide, so the two closures differ only off the secular
    diagonal [explainer:eq:geom]."""
    basis = PairBasis.from_charges(system.charges)
    populations = basis.populations
    blocks = [
        lindblad.gkls_kernel(
            system, basis, secular=secular, lamb_shift_weight="none"
        ).total[populations, populations]
        for secular in (True, False)
    ]
    scale = np.abs(blocks[0]).max()
    assert np.abs(blocks[0] - blocks[1]).max() < 1e-13 * scale


def test_the_secular_generator_cannot_populate_a_coherence(system):
    """Which is the physics a coherence-weighted observable probes."""
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=True, lamb_shift_weight="secular"
    )
    source = kernel.total[basis.coherences, basis.populations]
    assert np.abs(source).max() < 1e-14 * np.abs(kernel.total).max()
    nonsecular = lindblad.gkls_kernel(
        system, basis, secular=False, lamb_shift_weight="ule"
    )
    assert (
        np.abs(nonsecular.total[basis.coherences, basis.populations]).max() > 0.0
    )


def test_the_lamb_shift_is_hermitian_and_charge_block_diagonal(system):
    for weight in ("secular", "arithmetic", "ule"):
        shift = lindblad.lamb_shift(system, weight)
        assert np.allclose(shift, shift.conj().T, atol=1e-14)
        different = system.charges[:, None] != system.charges[None, :]
        assert np.abs(shift[different]).max() == 0.0


def test_the_secular_shift_is_diagonal_where_the_spectrum_is_not_degenerate(
    system,
):
    shift = lindblad.lamb_shift(system, "secular")
    off = shift - np.diag(np.diag(shift))
    assert np.abs(off).max() < 1e-14 * np.abs(np.diag(shift)).max()


def test_the_three_weights_agree_on_the_diagonal(system):
    """The level renormalisation is ordinary second-order perturbation theory
    and is not a matter of choice; only the off-diagonal is."""
    diagonals = [
        np.diag(lindblad.lamb_shift(system, weight)).real
        for weight in ("secular", "arithmetic", "ule")
    ]
    assert np.allclose(diagonals[0], diagonals[1], rtol=1e-10)
    assert np.allclose(diagonals[0], diagonals[2], rtol=1e-10)


def test_the_three_weights_differ_off_the_diagonal(system):
    arithmetic = lindblad.lamb_shift(system, "arithmetic")
    ule = lindblad.lamb_shift(system, "ule")
    off = ~np.eye(system.n_states, dtype=bool)
    assert np.abs((ule - arithmetic)[off]).max() > 0.0


def test_the_ule_correction_vanishes_on_the_diagonal():
    for argument in (-2.0, 0.0, 1.3):
        for hole in (False, True):
            assert lindblad.ule_shift_correction(argument, argument, hole) == 0.0


def test_the_ule_correction_is_second_order_in_the_mismatch():
    """It is half the principal value of a squared difference, so halving the
    mismatch must quarter it [see the module docstring]."""
    centre = 0.4
    values = [
        abs(lindblad.ule_shift_correction(centre + gap, centre - gap, False))
        for gap in (0.08, 0.04, 0.02)
    ]
    ratios = [values[0] / values[1], values[1] / values[2]]
    assert all(3.5 < ratio < 4.5 for ratio in ratios), ratios


def test_the_ule_correction_is_symmetric_in_its_arguments():
    first, second = -0.7, 1.9
    for hole in (False, True):
        assert lindblad.ule_shift_correction(
            first, second, hole
        ) == pytest.approx(
            lindblad.ule_shift_correction(second, first, hole), rel=1e-9
        )


def test_unknown_lamb_shift_weights_are_refused(system):
    with pytest.raises(ValueError, match="unknown Lamb-shift weight"):
        lindblad.lamb_shift(system, "whatever")
    assert np.abs(lindblad.lamb_shift(system, "none")).max() == 0.0


def test_the_density_matrix_is_a_density_matrix(system):
    """A GKLS generator cannot return a negative eigenvalue, unlike a truncated
    expansion; asserting it is how we know the form was imposed and not just
    intended."""
    for method in (ng.Davies(), ng.ULE()):
        result = ng.solve(system, method, counting=False)
        assert np.allclose(result.density, result.density.conj().T, atol=1e-12)
        assert np.trace(result.density).real == pytest.approx(1.0, abs=1e-10)
        eigenvalues = np.linalg.eigvalsh(result.density)
        assert eigenvalues.min() > -1e-10, eigenvalues


def test_lindblad_conserves_current_on_an_interacting_dot():
    system = interacting_dot()
    for method in (ng.Davies(), ng.ULE()):
        result = ng.solve(
            system, method,
            counters={"L": {"L.up": 1.0, "L.dn": 1.0},
                      "R": {"R.up": 1.0, "R.dn": 1.0}},
        )
        total = result.current["L"] + result.current["R"]
        assert abs(total) < 1e-12 * abs(result.current["L"])
