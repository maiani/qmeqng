"""This package's first-order kernel against the finite-mode self-energy.

The comparison is *exact*: both sides see the same handful of lead modes at the
same Laplace variable, so there is no continuum limit, no convergence study and
no tolerance beyond roundoff. One side enumerates a diagram, labels its states,
dresses its amplitudes and places a weight at the cut; the other writes ``P``,
``Q``, ``L_0`` and ``L_T`` down as matrices and inverts. Only the line integral
is shared, and only because it is substituted -- everything this test is about
stays as the package wrote it.

What it can see that the rest of the suite cannot: the kernel is compared
*block by block* at finite ``U``, with a flux, before any continuum limit. The
exact scattering reference in ``qmeqng.negf`` reaches none of that -- it is
``U = 0`` and it grades currents rather than kernels -- and the structural
invariants elsewhere constrain the kernel without ever saying what it should be.

## The bug it found

The first thing this comparison caught was in the reference, not in the
package: :mod:`.nz` had written the electron-entering amplitude as ``conj(g)``
where the convention it documents calls for ``g``, which is the *time reverse*
of the intended model. The finite-mode module's own consistency test cannot see
that, because both of its constructions call the same ``tunnelling()``; and no
test with real amplitudes can see it either, because the two differ only by a
phase. It showed up here as a single-level dot agreeing to ``1e-16`` and a
two-level dot with complex couplings disagreeing by 40 per cent. That is the
whole argument for owning two implementations rather than one.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng.kernel import PairBasis
from qmeqng.rtd import first_order
from qmeqng.rtd.first_order import first_order_kernel

from validation.bruteforce.discrete import (
    DiscreteLead,
    brute_force_model,
    in_pair_basis,
    substituted,
)
from validation.bruteforce.nz import annihilation_operators

# Well above the mode spacing, so the resolvent is far from any pole. A finite
# mode set has no continuum and z cannot go to zero here.
LAPLACE = 0.55

# Deliberately not symmetric, not ordered and not equally spaced: a mode set
# with any of those properties could hide a reflection error in the
# electron-hole handling, which is exactly the error that was made.
LEAD = DiscreteLead(
    positions=np.array([-1.3, 0.6, 2.1]),
    weights=np.array([0.8, 1.1, 0.6]),
)


def two_level(hop: complex, interaction: float, couplings: dict[str, list]):
    """The same dot twice: as a ``System`` and as a dot-Fock-basis matrix.

    Built independently on each side rather than converted, so that a mismatch
    in the Fock-space convention is a failure here rather than something the
    conversion hides.
    """
    space = ng.FockSpace(["a", "b"])
    hamiltonian = (
        0.31 * space.n("a")
        - 0.19 * space.n("b")
        + interaction * space.n("a") * space.n("b")
    )
    if hop:
        hamiltonian = (
            hamiltonian
            + hop * space.transfer("a", "b")
            + np.conj(hop) * space.transfer("b", "a")
        )
    dot = annihilation_operators(2)
    number = [operator.T @ operator for operator in dot]
    matrix = 0.31 * number[0] - 0.19 * number[1] + interaction * number[0] @ number[1]
    if hop:
        matrix = matrix + hop * dot[0].T @ dot[1] + np.conj(hop) * dot[1].T @ dot[0]
    return space, hamiltonian, matrix


def compare(
    space,
    hamiltonian,
    matrix,
    couplings,
    potentials,
    temperature,
    n_dot_modes=2,
    lead=LEAD,
    laplace=LAPLACE,
) -> float:
    """Largest relative difference between the two first-order kernels."""
    channels = [
        ng.Channel(
            name,
            mu=potentials[name],
            temperature=temperature,
            coupling=dict(zip(space.modes, couplings[name], strict=True)),
        )
        for name in couplings
    ]
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    basis = PairBasis.from_charges(system.charges)
    retained = np.arange(basis.n_populations, basis.size)
    with substituted(lead, temperature, laplace):
        kernel = first_order_kernel(system, basis, retained).total

    model = brute_force_model(
        dot_hamiltonian=matrix,
        n_dot_modes=n_dot_modes,
        lead=lead,
        chemical_potentials=[potentials[name] for name in couplings],
        couplings=[np.asarray(couplings[name]) for name in couplings],
        temperature=temperature,
    )
    exact = in_pair_basis(model.self_energy(2, laplace), system, basis)
    return float(np.abs(kernel - exact).max() / max(np.abs(exact).max(), 1e-300))


def test_a_single_level_agrees():
    """One state per charge, so nothing can hide in a basis rotation."""
    space = ng.FockSpace(["a"])
    hamiltonian = 0.31 * space.n("a")
    dot = annihilation_operators(1)
    matrix = 0.31 * (dot[0].T @ dot[0])
    relative = compare(
        space,
        hamiltonian,
        matrix,
        {"L": [0.9]},
        {"L": 0.45},
        0.7,
        n_dot_modes=1,
    )
    assert relative < 1e-12, relative


@pytest.mark.parametrize(
    "label, hop, interaction, couplings",
    [
        ("no hopping, no interaction", 0.0, 0.0, {"L": [0.9, 0.5], "R": [0.4, 1.0]}),
        ("interacting", 0.0, 0.8, {"L": [0.9, 0.5], "R": [0.4, 1.0]}),
        ("hybridised and interacting", 0.17, 0.8, {"L": [0.9, 0.5], "R": [0.4, 1.0]}),
        (
            "complex hopping, real couplings",
            0.17 + 0.09j,
            0.8,
            {"L": [0.9, 0.5], "R": [0.4, 1.0]},
        ),
        # The one that found the conjugation error. A loop phase needs both a
        # complex hop and complex couplings, and only this row has both.
        ("flux", 0.17 + 0.09j, 0.8, {"L": [0.9, 0.35 + 0.2j], "R": [0.4 - 0.25j, 1.0]}),
    ],
)
def test_the_first_order_kernel_is_the_finite_mode_self_energy(
    label, hop, interaction, couplings
):
    """Every block, at finite ``U``, with a flux, against an independent kernel."""
    space, hamiltonian, matrix = two_level(hop, interaction, couplings)
    relative = compare(
        space, hamiltonian, matrix, couplings, {"L": 0.45, "R": -0.35}, 0.7
    )
    assert relative < 1e-12, f"{label}: relative difference {relative:.3e}"


@pytest.mark.parametrize("temperature, laplace", [(0.4, 0.9), (1.1, 0.3)])
def test_it_holds_at_other_temperatures_and_laplace_arguments(temperature, laplace):
    """Neither ``T`` nor ``z`` is absorbed into the normalisation anywhere."""
    couplings = {"L": [0.9, 0.35 + 0.2j], "R": [0.4 - 0.25j, 1.0]}
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, couplings)
    relative = compare(
        space,
        hamiltonian,
        matrix,
        couplings,
        {"L": 0.45, "R": -0.35},
        temperature,
        laplace=laplace,
    )
    assert relative < 1e-12, relative


def test_a_non_thermal_occupation_is_carried_through():
    """The comparison constrains the occupations, not just the energies.

    Both sides are given the same non-thermal mode occupations. Nothing in
    either is allowed to reach for a Fermi function of its own, and if one did,
    this is where it would show.
    """
    couplings = {"L": [0.9, 0.35 + 0.2j], "R": [0.4 - 0.25j, 1.0]}
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, couplings)
    lead = DiscreteLead(
        positions=LEAD.positions,
        weights=LEAD.weights,
        occupations=np.array([0.31, 0.77, 0.12]),
    )
    relative = compare(
        space,
        hamiltonian,
        matrix,
        couplings,
        {"L": 0.45, "R": -0.35},
        0.7,
        lead=lead,
    )
    assert relative < 1e-12, relative


def test_the_comparison_can_fail():
    """A test that cannot fail is not evidence, so make it fail on purpose.

    Conjugating one lead coupling is the time reversal that the conjugation bug
    amounted to. It leaves the spectrum, every ``|g|^2`` and every rate alone,
    so the disagreement it produces here is the whole value of the check.
    """
    couplings = {"L": [0.9, 0.35 + 0.2j], "R": [0.4 - 0.25j, 1.0]}
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, couplings)
    reversed_couplings = {
        "L": [np.conj(value) for value in couplings["L"]],
        "R": couplings["R"],
    }
    channels = [
        ng.Channel(
            name,
            mu={"L": 0.45, "R": -0.35}[name],
            temperature=0.7,
            coupling=dict(zip(space.modes, reversed_couplings[name], strict=True)),
        )
        for name in reversed_couplings
    ]
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    basis = PairBasis.from_charges(system.charges)
    with substituted(LEAD, 0.7, LAPLACE):
        kernel = first_order_kernel(
            system, basis, np.arange(basis.n_populations, basis.size)
        ).total
    model = brute_force_model(
        dot_hamiltonian=matrix,
        n_dot_modes=2,
        lead=LEAD,
        chemical_potentials=[0.45, -0.35],
        couplings=[np.asarray(couplings[name]) for name in couplings],
        temperature=0.7,
    )
    exact = in_pair_basis(model.self_energy(2, LAPLACE), system, basis)
    relative = np.abs(kernel - exact).max() / np.abs(exact).max()
    assert relative > 1e-3, (
        "time-reversing one channel's couplings did not move the kernel, so "
        f"this comparison is blind to it (relative difference {relative:.2e})"
    )


def test_the_substitution_is_undone():
    """The context manager restores the continuum weight, whatever happens.

    It replaces a module attribute, so a leak would silently reconfigure every
    later test in the session rather than failing here.
    """
    original = first_order.vertex_weight
    with pytest.raises(RuntimeError):
        with substituted(LEAD, 0.7, LAPLACE):
            assert first_order.vertex_weight is not original
            raise RuntimeError("boom")
    assert first_order.vertex_weight is original
