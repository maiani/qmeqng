"""What the finite-mode construction is, checked against itself.

``validation/negf`` has a file like this one for the same reason: a reference is
only worth what its own conventions are worth, and those have to be pinned by
something other than the code they are meant to certify. Nothing here imports
``qmeqng``.

The chain of evidence:

1. The operators are fermionic -- the anticommutators, not a comment about
   Jordan--Wigner order.
2. ``P`` and ``Q`` are projectors, and ``P L_T P = 0``, which is the identity
   that lets the outer ``Q`` be dropped from the self-energy.
3. **The perturbative self-energy is the expansion of the exact generator.**
   This is the one that matters. ``Sigma^(2)`` and ``Sigma^(4)`` are built from
   the operator expansion, vertex by vertex; the exact generator is built by
   inverting the full Liouvillian on the whole dot-and-lead space, which shares
   no line of code with them. Scaling ``H_T`` by ``lambda`` and taking
   ``(W - L_0)/lambda^2`` and ``(W - L_0 - lambda^2 Sigma^(2))/lambda^4`` must
   converge to them, and the residual must fall as ``lambda^2`` because the
   next term in the series is two orders up.
4. The same holds at a counting field, which is where the transfer bookkeeping
   lives and where a sign error would otherwise hide.

Point 3 is checked twice: that the residual *order* is right, which is the
statement that nothing of the wrong order is present, and that Richardson
extrapolation lands on the direct construction, which is the statement that the
coefficient is right too.
"""
from __future__ import annotations

import numpy as np
import pytest

from validation.bruteforce.nz import (
    FiniteLeadModel,
    LeadMode,
    annihilation_operators,
)

# Well above the discrete level spacing, so the resolvent is far from any pole
# and the expansion converges. A finite mode set has no continuum, so z cannot
# be taken to zero here and nothing below pretends otherwise.
LAPLACE = 0.8

# Small enough that lambda^6 is negligible against lambda^4, large enough that
# dividing by lambda^4 does not lose the answer to roundoff.
COUPLINGS = (0.08, 0.04, 0.02)


def model() -> FiniteLeadModel:
    """Two interacting dot modes, two channels, two lead levels each.

    Interacting, so ``validation/negf`` cannot reach it. Complex hopping and
    complex couplings, so a conjugation error has somewhere to show. Two
    channels at different ``mu`` and different ``T``, so nothing can be
    absorbed into a single reservoir.
    """
    generator = np.random.default_rng(7)
    dot = annihilation_operators(2)
    number = [operator.T @ operator for operator in dot]
    hop = 0.14 + 0.08j
    hamiltonian = (
        0.37 * number[0]
        - 0.21 * number[1]
        + 0.90 * number[0] @ number[1]
        + hop * dot[0].T @ dot[1]
        + np.conj(hop) * dot[1].T @ dot[0]
    )
    modes = []
    for channel, mu, temperature in ((0, 0.4, 0.5), (1, -0.4, 0.7)):
        for energy in (-0.55, 0.65):
            coupling = 0.5 * (
                generator.normal(size=2) + 1j * generator.normal(size=2)
            )
            modes.append(LeadMode(
                channel=channel,
                energy=energy,
                occupation=1.0 / (1.0 + np.exp((energy - mu) / temperature)),
                coupling=coupling,
            ))
    return FiniteLeadModel(
        dot_hamiltonian=hamiltonian, n_dot_modes=2, modes=modes
    )


def free_liouvillian(one: FiniteLeadModel) -> np.ndarray:
    """``-i[H_dot, .]`` on the dot Liouville space, which is ``P L_0 P``."""
    identity = np.eye(one.dot_dimension)
    return -1j * (
        np.kron(one.dot_hamiltonian, identity)
        - np.kron(identity, one.dot_hamiltonian.T)
    )


@pytest.mark.parametrize("n_modes", [1, 2, 3, 4])
def test_the_operators_are_fermionic(n_modes):
    """``{d_i, d_j^dag} = delta_ij`` and ``{d_i, d_j} = 0``, to the last bit.

    The Jordan--Wigner string is the only reason a dot operator may be embedded
    as ``kron(A, 1)`` with no string of its own, so it is checked rather than
    described.
    """
    operators = annihilation_operators(n_modes)
    identity = np.eye(1 << n_modes)
    for first, one in enumerate(operators):
        for second, other in enumerate(operators):
            expected = identity if first == second else 0.0 * identity
            np.testing.assert_array_equal(one @ other.T + other.T @ one, expected)
            np.testing.assert_array_equal(one @ other + other @ one, 0.0 * identity)


def test_the_reducible_vertex_vanishes():
    """``P L_T P = 0``: a single tunnelling event cannot return to the P sector.

    ``H_T`` changes the lead particle number by one and ``rho_L`` is diagonal in
    it, so the trace of one vertex is zero. Everything about the irreducible
    expansion rests on this, so it is measured rather than argued.
    """
    assert model().reducible_vertex_norm() < 1e-14


def test_the_projector_is_a_projector():
    """``P^2 = P``, on the whole dot-and-lead space."""
    one = model()
    generator = np.random.default_rng(3)
    operator = (
        generator.normal(size=(one.dimension, one.dimension))
        + 1j * generator.normal(size=(one.dimension, one.dimension))
    )
    once = one.project(operator)
    np.testing.assert_allclose(one.project(once), once, rtol=1e-12, atol=1e-14)


def test_an_odd_order_self_energy_is_refused():
    """There is no such thing: vertices come in pairs."""
    with pytest.raises(ValueError, match="even"):
        model().self_energy(3, LAPLACE)


@pytest.mark.parametrize("counting", [0.0, 0.37])
def test_the_expansion_of_the_exact_generator_is_the_self_energy(counting):
    """The check this module exists for, at both orders and at a counting field.

    Two constructions that share no code: the operator expansion, vertex by
    vertex with the reducible part projected out, and the resolvent of the full
    Liouvillian on the whole dot-and-lead space. If the first has a wrong
    fermionic sign, a wrong branch ordering or a wrong transfer, it cannot
    agree with the second.
    """
    one = model()
    free = free_liouvillian(one)
    second = one.self_energy(2, LAPLACE, counting)
    fourth = one.self_energy(4, LAPLACE, counting)

    def residual_second(coupling):
        exact = one.exact_generator(LAPLACE, counting, coupling=coupling)
        return (exact - free) / coupling**2

    def residual_fourth(coupling):
        exact = one.exact_generator(LAPLACE, counting, coupling=coupling)
        return (exact - free - coupling**2 * second) / coupling**4

    for name, residual, target in (
        ("second", residual_second, second),
        ("fourth", residual_fourth, fourth),
    ):
        errors = np.array([
            np.abs(residual(coupling) - target).max() / np.abs(target).max()
            for coupling in COUPLINGS
        ])
        # The next term in the series is two orders up, so halving the coupling
        # must quarter the residual. Anything of the *wrong* order would show
        # here as a slope that is not two.
        slope = np.polyfit(np.log(COUPLINGS), np.log(errors), 1)[0]
        assert 1.8 < slope < 2.2, (
            f"the {name}-order residual falls as lambda^{slope:.2f}, not "
            f"lambda^2; errors {errors} at couplings {COUPLINGS}"
        )
        # And the coefficient: two Richardson steps kill the lambda^2 and
        # lambda^4 terms, leaving the construction itself.
        large, middle, small = (residual(coupling) for coupling in COUPLINGS)
        once = (4.0 * middle - large) / 3.0
        twice = (4.0 * small - middle) / 3.0
        extrapolated = (4.0 * twice - once) / 3.0
        relative = (
            np.abs(extrapolated - target).max() / np.abs(target).max()
        )
        assert relative < 1e-3, (
            f"the extrapolated {name}-order generator misses the directly "
            f"constructed self-energy by {relative:.2e}"
        )


def test_a_counting_field_changes_the_self_energy():
    """Otherwise the test above would pass on a kernel that ignores chi."""
    one = model()
    bare = one.self_energy(2, LAPLACE, 0.0)
    tilted = one.self_energy(2, LAPLACE, 0.37)
    assert np.abs(tilted - bare).max() > 1e-3 * np.abs(bare).max()


def test_the_self_energy_preserves_trace_at_zero_counting_field():
    """``tr Sigma rho = 0``: the generator cannot change the dot's trace.

    At a counting field it may and must, which is what a current is, so the
    statement is made only at ``chi = 0``.
    """
    one = model()
    trace = np.zeros(one.dot_dimension**2)
    trace[:: one.dot_dimension + 1] = 1.0
    for order in (2, 4):
        columns = trace @ one.self_energy(order, LAPLACE)
        assert np.abs(columns).max() < 1e-10, (
            f"order {order} column sums reach {np.abs(columns).max():.2e}"
        )
