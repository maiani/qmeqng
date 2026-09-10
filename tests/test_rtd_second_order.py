"""The four-vertex block: structure, and that its parameters are convergence
parameters rather than conventions.

The correctness of the *value* is graded against the exact non-interacting
reference in ``test_negf_orders.py``; what is checked here is everything that
can be checked without an external reference.
"""
from __future__ import annotations

import numpy as np
import pytest

from qmeqng.kernel import PairBasis
from qmeqng.rtd import second_order
from qmeqng.rtd.second_order import second_order_kernel
from qmeqng.system import Channel, System

from systems import interacting_dot, two_levels


@pytest.fixture(params=[False, True], ids=["real", "phases"])
def system(request) -> System:
    return two_levels(phases=request.param).at(0.4)


@pytest.fixture
def kernel(system):
    return second_order_kernel(system, PairBasis.from_charges(system.charges))


def test_every_column_sums_to_zero(system, kernel):
    """The four-partner insertion makes this an identity
    [explainer:eq:fourpartners]; it is the cheapest test of a missing diagram."""
    trace = np.zeros(kernel.basis.size)
    trace[kernel.basis.populations] = 1.0
    scale = np.abs(kernel.total).max()
    assert np.abs(trace @ kernel.total).max() < 1e-12 * scale


def test_the_block_is_real(kernel):
    """A diagram enters as twice a real part, so an imaginary residue means the
    conjugate partner was not paired correctly."""
    assert np.abs(np.imag(kernel.total)).max() == 0.0


def test_the_laplace_derivative_is_purely_imaginary(kernel):
    """Structural: a real part means ``d/dz`` was taken where the kernel wanted
    ``-i d/dz``, which is one of the three convention errors this lineage has
    shipped."""
    assert np.abs(np.real(kernel.total_derivative)).max() == 0.0


def test_the_derivative_also_preserves_the_trace(kernel):
    trace = np.zeros(kernel.basis.size)
    trace[kernel.basis.populations] = 1.0
    scale = max(np.abs(kernel.total_derivative).max(), 1e-300)
    assert np.abs(trace @ kernel.total_derivative).max() < 1e-12 * scale


def test_only_the_population_block_is_filled(kernel):
    """``Sigma_dn`` and ``Sigma_nd`` are needed at two vertices only, and
    ``Sigma_nn`` starts at ``Gamma^3`` [explainer:eq:K2]."""
    coherences = kernel.basis.coherences
    populations = kernel.basis.populations
    assert np.abs(kernel.total[coherences, :]).max() == 0.0
    assert np.abs(kernel.total[:, coherences]).max() == 0.0
    assert np.abs(kernel.total[populations, populations]).max() > 0.0


def test_transfers_reach_two_electrons(kernel):
    """Pair tunnelling is absent from any first-order kernel and present here
    [explainer:eq:processID]."""
    totals = {sum(transfer) for transfer in kernel.transfers()}
    assert max(abs(entry) for entry in totals) == 2


def test_the_amplitude_floor_is_a_convergence_parameter(system):
    """Lowering it must not move the kernel."""
    basis = PairBasis.from_charges(system.charges)
    reference = second_order_kernel(
        system, basis, amplitude_floor=1e-30, counting=False
    ).total
    coarse = second_order_kernel(
        system, basis, amplitude_floor=1e-20, counting=False
    ).total
    scale = np.abs(reference).max()
    assert np.abs(coarse - reference).max() < 1e-10 * scale


def test_the_contour_reach_is_a_convergence_parameter(system):
    """``Im J`` carries the bandwidth logarithm, which cancels only in the
    assembled kernel -- so contour independence is a statement about the kernel
    and cannot be tested on one integral."""
    from qmeqng.rtd import pole_integrals

    basis = PairBasis.from_charges(system.charges)
    saved = pole_integrals.CONTOUR_SCALE
    try:
        values = []
        for reach in (2500.0, 5000.0):
            pole_integrals.CONTOUR_SCALE = reach
            values.append(second_order_kernel(system, basis, counting=False).total)
        scale = np.abs(values[0]).max()
        assert np.abs(values[1] - values[0]).max() < 1e-6 * scale
    finally:
        pole_integrals.CONTOUR_SCALE = saved


def test_counting_off_gives_the_same_value_and_no_derivative(system):
    basis = PairBasis.from_charges(system.charges)
    counted = second_order_kernel(system, basis, counting=True)
    plain = second_order_kernel(system, basis, counting=False)
    scale = np.abs(counted.total).max()
    assert np.abs(counted.total - plain.total).max() < 1e-12 * scale
    assert np.abs(plain.total_derivative).max() == 0.0
    assert np.abs(counted.total_derivative).max() > 0.0


@pytest.mark.parametrize(
    ("phases", "expected_calls"), [(False, 0), (True, 2)]
)
def test_only_a_physical_phase_pays_for_the_pole_expansion(
    monkeypatch, phases, expected_calls
):
    """``Im A`` is roundoff for a real Hamiltonian and physics for a flux. The
    expensive part is skipped in the first case, not merely unused."""
    system = two_levels(phases=phases).at(0.4)
    basis = PairBasis.from_charges(system.charges)
    from qmeqng.rtd import pole_integrals

    calls = []
    real_call = pole_integrals.imaginary_part

    def spy(*args, **kwargs):
        calls.append(1)
        return real_call(*args, **kwargs)

    monkeypatch.setattr(pole_integrals, "imaginary_part", spy)
    second_order_kernel(system, basis, counting=False)
    assert len(calls) == expected_calls


def test_a_roundoff_scale_phase_does_not_change_the_kernel():
    """A tunnel phase of 1e-18 is not physics, and the answer must not move."""
    from qmeqng.fockspace import FockSpace

    space = FockSpace(["a", "b"])
    def build(phase):
        hop = 0.18 + phase * 1j
        hamiltonian = (
            0.35 * space.n("a") - 0.22 * space.n("b")
            + hop * space.transfer("a", "b")
            + np.conj(hop) * space.transfer("b", "a")
        )
        return System.from_hamiltonian(space, hamiltonian, [
            Channel("L", mu=0.6, temperature=0.5,
                    coupling={"a": 0.9 * 0.6, "b": 0.35 * 0.6}),
            Channel("R", mu=-0.6, temperature=0.5,
                    coupling={"a": 0.4 * 0.6, "b": 1.0 * 0.6}),
        ])

    clean = second_order_kernel(build(0.0), counting=False).total
    noisy = second_order_kernel(build(2e-18), counting=False).total
    scale = np.abs(clean).max()
    assert np.abs(noisy - clean).max() < 1e-12 * scale


def test_unequal_temperatures_are_refused_with_a_pointer():
    """The closed forms rest on the Bose identity, which needs a shared
    exponential scale [explainer:sec:reduction]. Refusing beats silently
    using one lead's temperature for both."""
    from qmeqng.fockspace import FockSpace

    space = FockSpace(["a"])
    system = System.from_hamiltonian(
        space, 0.2 * space.n("a"),
        [
            Channel("L", mu=+0.3, temperature=0.09, coupling={"a": 0.2}),
            Channel("R", mu=-0.3, temperature=0.04, coupling={"a": 0.15}),
        ],
    )
    with pytest.raises(ValueError, match="equal-temperature"):
        second_order_kernel(system)


def test_an_interacting_dot_produces_cotunnelling(monkeypatch):
    """Deep in blockade the second-order block is what carries the current, so
    it must not be numerically empty there."""
    system = interacting_dot(scale=0.25)
    basis = PairBasis.from_charges(system.charges)
    kernel = second_order_kernel(system, basis, counting=False)
    difference = np.abs(
        system.charges[:, None] - system.charges[None, :]
    )
    elastic = kernel.total[basis.populations, basis.populations]
    assert np.abs(np.asarray(elastic)[difference == 0]).max() > 0.0
    assert np.abs(np.asarray(elastic)[difference == 2]).max() > 0.0, (
        "pair tunnelling should be present"
    )
    assert second_order.AMPLITUDE_FLOOR_SCALE > 0.0
