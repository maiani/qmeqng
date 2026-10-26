"""The reductions: partition independence, and where the truncation is not.

Schur complements compose, so the *exact* reduction cannot depend on which
coherences were eliminated [explainer:sec:partial]. What does depend on it is
the order-2 truncation, which takes the eliminated resolvent bare -- excellent
when the splitting exceeds the broadening, divergent when it does not. These
tests separate the two statements, because conflating them is what makes the
retention threshold look like a convention.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import reduce as reduction
from qmeqng.kernel import PairBasis
from qmeqng.rtd.first_order import first_order_kernel

from systems import quasi_degenerate, two_levels, valley_doublet


@pytest.fixture
def system():
    return two_levels(phases=True).at(0.3)


def test_exact_elimination_is_independent_of_the_partition(system):
    """The quotient property, on the object it actually applies to: with the
    full resolvent, eliminating a subset then the rest equals eliminating all."""
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    generator = basis.free_liouvillian(system.energies) + kernel.total
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )

    everything = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.ELIMINATE
    )
    one_at_a_time = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.KEEP
    )
    one_at_a_time[-1] = False        # eliminate a single coherence first
    partial = reduction.reduce_generator(
        generator, basis, system.energies, one_at_a_time, bare_resolvent=False
    )
    stepwise_basis = PairBasis(
        pairs=basis.pairs[partial.retained], n_populations=basis.n_populations
    )
    still_to_go = np.zeros(partial.retained.size, dtype=bool)
    still_to_go[: basis.n_populations] = True
    stepwise = reduction.reduce_generator(
        partial.generator, stepwise_basis, system.energies, still_to_go,
        bare_resolvent=False,
    )
    all_at_once = reduction.reduce_generator(
        generator, basis, system.energies, everything, bare_resolvent=False
    )
    scale = np.abs(all_at_once.generator).max()
    assert np.abs(stepwise.generator - all_at_once.generator).max() < 1e-10 * scale


def test_threshold_zero_reduces_auto_to_eliminate(system):
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )
    auto = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.AUTO, threshold=0.0
    )
    eliminate = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.ELIMINATE
    )
    assert np.array_equal(auto, eliminate)


def test_a_large_threshold_reduces_auto_to_keep(system):
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )
    auto = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.AUTO, threshold=1e12
    )
    assert np.array_equal(auto, np.ones(basis.size, dtype=bool))


def test_populations_are_always_retained(system):
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )
    for mode in reduction.MODES:
        mask = reduction.retention_mask(basis, system.energies, rates, mode=mode)
        assert np.all(mask[basis.populations])


def test_the_retained_set_is_closed_under_conjugation(system):
    """``(a, b)`` is retained exactly when ``(b, a)`` is.

    A precondition of ``second_order.coherence_blocks``, not a cosmetic one:
    each diagram's index-inverted partner is written to the mirrored entry, so
    a half-retained pair would leave that partner outside the block the
    reduction reads, and the retained kernel would not be Hermitian. It holds
    because the criterion compares a splitting against a broadening and both
    are symmetric in the pair -- which is easy to break while "improving" it.
    """
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )
    mirror = basis.conjugate_permutation
    for mode in reduction.MODES:
        for threshold in (0.0, 1.0, 1e3):
            mask = reduction.retention_mask(
                basis, system.energies, rates, mode=mode, threshold=threshold,
            )
            assert np.array_equal(mask, mask[mirror]), f"{mode} at {threshold}"


def test_unknown_modes_and_negative_thresholds_are_refused(system):
    basis = PairBasis.from_charges(system.charges)
    rates = np.ones(system.n_states)
    with pytest.raises(reduction.ReductionError, match="unknown mode"):
        reduction.retention_mask(basis, system.energies, rates, mode="sometimes")
    with pytest.raises(reduction.ReductionError, match="cannot be negative"):
        reduction.retention_mask(
            basis, system.energies, rates, mode=reduction.AUTO, threshold=-1.0
        )


@pytest.mark.parametrize(
    ("scale", "tolerance"), [(0.05, 2e-3), (0.0125, 5e-4)]
)
def test_away_from_degeneracy_all_three_modes_agree(scale, tolerance):
    """The three modes are the same block set reduced differently, so they may
    differ only through the order-2 truncation -- at relative ``O(Gamma/dE)``.
    Halving the coupling must therefore halve the spread, which is the shape of
    the statement and not just its size."""
    weak = two_levels(phases=True).at(scale)
    currents = {
        mode: ng.solve(
            weak, ng.RTD(order=2, coherences=mode), counting=False
        ).current["c0"]
        for mode in reduction.MODES
    }
    values = np.array(list(currents.values()))
    spread = np.abs(values - values.mean()).max() / abs(values.mean())
    assert spread < tolerance, currents


@pytest.mark.filterwarnings("ignore::qmeqng.system.DegenerateSubspaceWarning")
def test_auto_retains_exactly_the_quasi_degenerate_pairs():
    """The retention rule compares the splitting against the local broadening,
    so it must switch on as the splitting shrinks."""
    retained = {}
    for splitting in (2.0, 1e-4, 0.0):
        system = quasi_degenerate(splitting=splitting)
        result = ng.solve(
            system, ng.RTD(order=2, coherences="auto"), counting=False
        )
        retained[splitting] = result.retained_coherences
    assert retained[2.0] == 0, "a well-split pair is eliminated"
    assert retained[0.0] > 0, "a degenerate pair is retained"
    assert retained[1e-4] >= retained[2.0]


@pytest.mark.parametrize(
    ("level", "splitting", "scale"),
    [
        # The principal-value field is the broadening: the first-order escape
        # rates alone put this pair at ten broadenings and eliminate it, 3% off.
        (-0.25, 1e-3, "the first-order field"),
        # At the particle--hole point the field vanishes and cotunneling is the
        # broadening: eliminating the pair there doubles the current.
        (-0.5, 1e-5, "cotunneling"),
    ],
)
def test_auto_reads_every_scale_the_bare_resolvent_drops(level, splitting, scale):
    """A coherence is safe to eliminate only if its splitting is large against
    everything that couples to it, and in a Coulomb valley the first-order
    escape rates are the smallest of those scales, not the only one."""
    system = valley_doublet(level=level, splitting=splitting)
    results = {
        mode: ng.solve(system, ng.RTD(order=2, coherences=mode), counting=False)
        for mode in (reduction.AUTO, reduction.KEEP, reduction.ELIMINATE)
    }
    current = {mode: result.current["L0"] + result.current["L1"]
               for mode, result in results.items()}
    assert abs(current["eliminate"] / current["keep"] - 1) > 0.02, (
        f"this fixture is supposed to be where eliminating fails ({scale}); "
        "it no longer is, so the test is not testing what it says"
    )
    assert results["auto"].retained_coherences > 0, scale
    assert current["auto"] == pytest.approx(current["keep"], rel=1e-10)


@pytest.mark.parametrize("level", [0.0, -0.5])
def test_order_one_auto_keeps_a_driven_degenerate_pair(level):
    """Dropping a coherence is an O(Gamma / dE) approximation, so at order 1
    ``"auto"`` must retain a driven, degenerate pair just as order 2 does --
    otherwise the answer depends on which basis spans the degenerate doublet,
    which only relabels the states."""
    def current(angle, mode):
        system = valley_doublet(level=level, splitting=0.0, basis_angle=angle)
        result = ng.solve(system, ng.RTD(order=1, coherences=mode), counting=False)
        return result.current["L0"] + result.current["L1"], result.retained_coherences

    dropped = [current(angle, reduction.ELIMINATE)[0] for angle in (0.0, 0.7)]
    assert abs(dropped[1] / dropped[0] - 1) > 0.05, (
        "this fixture is supposed to be one where dropping the pair depends on "
        "the basis; it no longer is, so the test is not testing what it says"
    )
    (auto, retained), (rotated, _) = current(0.0, reduction.AUTO), current(0.7, reduction.AUTO)
    assert retained > 0
    assert auto == pytest.approx(current(0.0, reduction.KEEP)[0], rel=1e-12)
    assert rotated == pytest.approx(auto, rel=1e-9)


def test_order_one_auto_still_drops_a_split_pair():
    """Away from degeneracy order 1 drops the coherence, as the truncation says."""
    system = valley_doublet(level=-0.25, splitting=0.2)
    result = ng.solve(system, ng.RTD(order=1), counting=False)
    assert result.retained_coherences == 0


def test_the_threshold_is_a_convergence_parameter():
    """Raising it past the point where everything is retained must stop moving
    the answer -- that is what makes it a convergence parameter and not a
    convention."""
    system = quasi_degenerate(splitting=1e-3)
    values = [
        ng.solve(
            system,
            ng.RTD(order=2, coherences="auto", degeneracy_threshold=threshold),
            counting=False,
        ).current["L"]
        for threshold in (50.0, 500.0, 5000.0)
    ]
    assert np.allclose(values, values[0], rtol=1e-10)


def test_bare_and_full_resolvents_agree_away_from_degeneracy():
    """The bare resolvent drops ``Sigma_nn``, which costs ``O(Gamma/dE)``."""
    system = two_levels(phases=True).at(0.05)
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    generator = basis.free_liouvillian(system.energies) + kernel.total
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )
    mask = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.ELIMINATE
    )
    bare = reduction.reduce_generator(
        generator, basis, system.energies, mask, bare_resolvent=True
    )
    full = reduction.reduce_generator(
        generator, basis, system.energies, mask, bare_resolvent=False
    )
    scale = np.abs(full.generator).max()
    assert np.abs(bare.generator - full.generator).max() < 1e-2 * scale
    assert not np.allclose(bare.generator, full.generator), (
        "they differ at Gamma^3, which is the whole point of the truncation"
    )


def test_reducing_nothing_returns_the_generator_itself(system):
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    generator = basis.free_liouvillian(system.energies) + kernel.total
    keep = np.ones(basis.size, dtype=bool)
    result = reduction.reduce_generator(generator, basis, system.energies, keep)
    assert np.array_equal(result.generator, generator)
    assert result.eliminated.size == 0


def test_an_empty_retained_set_is_refused(system):
    basis = PairBasis.from_charges(system.charges)
    generator = np.zeros((basis.size, basis.size), dtype=complex)
    with pytest.raises(reduction.ReductionError, match="retained set is empty"):
        reduction.reduce_generator(
            generator, basis, system.energies, np.zeros(basis.size, dtype=bool)
        )


def test_reduced_kernel_stays_transfer_resolved(system):
    """The eliminated resolvent carries no counting field, so the reduction is
    exact on the transfer decomposition and every cumulant formula still
    applies to the result unchanged."""
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )
    mask = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.ELIMINATE
    )
    reduced, partition = reduction.reduce_kernel(kernel, system.energies, mask)
    assert reduced.basis.size == basis.n_populations
    assert partition.eliminated.size == basis.n_coherences
    # A path out and back can carry two electrons, so transfers compose.
    assert max(sum(abs(q) for q in t) for t in reduced.transfers()) >= 2
    trace = np.zeros(reduced.basis.size)
    trace[reduced.basis.populations] = 1.0
    assert np.abs(trace @ reduced.total).max() < 1e-14


def test_the_reduced_laplace_derivative_is_imaginary_on_the_populations(system):
    """The fold's derivative is stored in the vertices' orientation.

    Every block's ``dK/dz`` is stored as the true derivative divided by
    ``LAPLACE_ORIENTATION``, and on the population block that is purely
    imaginary, because a diagram and its index-inverted partner pair as
    ``d - conj(d)``. The Schur complement ``K_dn R K_nd`` keeps the property
    only if ``dR/dz`` is stored the same way; in the true orientation its term
    comes out real and enters the noise as a factor-``i`` error at
    ``Gamma^3``.
    """
    basis = PairBasis.from_charges(system.charges)
    kernel = first_order_kernel(system, basis)
    rates = reduction.escape_rates(
        kernel.total[basis.populations, basis.populations]
    )
    mask = reduction.retention_mask(
        basis, system.energies, rates, mode=reduction.ELIMINATE
    )
    reduced, _ = reduction.reduce_kernel(kernel, system.energies, mask)
    unreduced = kernel.total_derivative[np.ix_(mask, mask)]
    fold = reduced.total_derivative - unreduced
    assert np.abs(fold).max() > 1e-6, "too small to be testing anything"
    assert np.abs(fold.real).max() < 1e-12 * np.abs(fold).max()
