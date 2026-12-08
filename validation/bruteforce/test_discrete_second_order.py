"""This package's second-order kernel against the finite-mode self-energy.

The four-vertex companion of ``test_discrete.py``, and exact in the same sense:
both sides see the same lead modes at the same Laplace variable, so the
comparison is to roundoff with no continuum limit taken. One side is
:meth:`.nz.FiniteLeadModel.self_energy` at order 4 -- ``P``, ``Q``, ``L_0`` and
``L_T`` as matrices, no diagram anywhere. The other is the package's own
enumeration, labelling, amplitude product, fermionic sign, insertion,
index-inverted partner and coherence-block scatter, with only
``second_order.line_integrals`` replaced by a sum over the modes.

What it reaches that nothing else in the suite does: an interacting
fourth-order kernel, compared block by block, with a flux, a thermal bias and a
counting field, against an independent construction.

What it does not grade, and where that is graded instead:

* the continuum closed forms themselves, which ``tests/test_rtd_unequal.py``
  grades against quadrature and against each other;
* the four-partner insertion of the population block, which is a continuum
  identity (see :mod:`.discrete_second_order`) and is graded against explicit
  enumeration in ``tests/test_rtd_second_order.py``. Here the ``dd`` block is
  enumerated, and :func:`test_the_four_partner_insertion_is_a_continuum_identity`
  shows why it has to be;
* the map inside ``line_integrals`` from lines to closed-form arguments, which
  is the function being replaced.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng.kernel import PairBasis
from qmeqng.rtd import integrals, second_order

from validation.bruteforce import discrete_second_order
from validation.bruteforce.discrete import (
    DiscreteLead,
    brute_force_model,
    in_pair_basis,
)
from validation.bruteforce.discrete_second_order import (
    finite_mode_kernel,
    substituted,
)
from validation.bruteforce.nz import annihilation_operators
from validation.bruteforce.test_discrete import two_level

LAPLACE = 0.55

# Not symmetric, not ordered, not equally spaced -- the properties that would
# let the continuum's reflection of a line's frequency pass unnoticed.
LEAD = DiscreteLead(
    positions=np.array([-1.3, 0.6, 2.1]),
    weights=np.array([0.8, 1.1, 0.6]),
)

POTENTIALS = {"L": 0.45, "R": -0.35}
FLUX_COUPLINGS = {"L": [0.9, 0.35 + 0.2j], "R": [0.4 - 0.25j, 1.0]}


def build(
    space,
    hamiltonian,
    matrix,
    couplings,
    temperatures,
    n_dot_modes,
    potentials=POTENTIALS,
):
    """The same dot as a ``System`` and as the finite-mode model."""
    channels = [
        ng.Channel(
            name,
            mu=potentials[name],
            temperature=temperatures[name],
            coupling=dict(zip(space.modes, couplings[name], strict=True)),
        )
        for name in couplings
    ]
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    model = brute_force_model(
        dot_hamiltonian=matrix,
        n_dot_modes=n_dot_modes,
        lead=LEAD,
        chemical_potentials=[potentials[name] for name in couplings],
        couplings=[np.asarray(couplings[name]) for name in couplings],
        temperature=[temperatures[name] for name in couplings],
    )
    return system, model


def relative(kernel_block, exact) -> float:
    return float(np.abs(kernel_block - exact).max() / max(np.abs(exact).max(), 1e-300))


def compare(system, model, laplace=LAPLACE, lead=LEAD):
    """``(relative difference, rows per topology)`` for the whole kernel."""
    basis = PairBasis.from_charges(system.charges)
    kernel, record = finite_mode_kernel(system, basis, lead, laplace)
    exact = in_pair_basis(model.self_energy(4, laplace), system, basis)
    return relative(kernel.total, exact), record


def test_a_single_level_agrees():
    """One state per charge: where the normalisation ``T_l w_k`` is pinned.

    Two lines carry two such weights, one per line at its own temperature, and
    nothing else is present to absorb an error in either.
    """
    space = ng.FockSpace(["a"])
    hamiltonian = 0.31 * space.n("a")
    dot = annihilation_operators(1)
    matrix = 0.31 * (dot[0].T @ dot[0])
    system, model = build(
        space,
        hamiltonian,
        matrix,
        {"L": [0.9]},
        {"L": 0.7},
        1,
        potentials={"L": 0.45},
    )
    difference, _ = compare(system, model)
    assert difference < 1e-12, difference


@pytest.mark.parametrize(
    "label, hop, interaction, couplings",
    [
        ("no hopping, no interaction", 0.0, 0.0, {"L": [0.9, 0.5], "R": [0.4, 1.0]}),
        ("interacting", 0.0, 0.8, {"L": [0.9, 0.5], "R": [0.4, 1.0]}),
        ("hybridised and interacting", 0.17, 0.8, {"L": [0.9, 0.5], "R": [0.4, 1.0]}),
        ("flux", 0.17 + 0.09j, 0.8, FLUX_COUPLINGS),
    ],
)
def test_the_second_order_kernel_is_the_finite_mode_self_energy(
    label, hop, interaction, couplings
):
    """Every block, both topologies, at finite ``U``, with and without a flux."""
    space, hamiltonian, matrix = two_level(hop, interaction, couplings)
    system, model = build(
        space, hamiltonian, matrix, couplings, {"L": 0.7, "R": 0.7}, 2
    )
    difference, record = compare(system, model)
    assert difference < 1e-12, f"{label}: relative difference {difference:.3e}"
    assert record["direct"] > 0 and record["exchange"] > 0, dict(record)


@pytest.mark.parametrize(
    "temperatures, laplace",
    [
        ({"L": 0.4, "R": 0.4}, 0.9),
        ({"L": 1.1, "R": 1.1}, 0.3),
        ({"L": 0.5, "R": 0.9}, LAPLACE),
    ],
    ids=["cold", "warm", "thermal bias"],
)
def test_it_holds_at_other_temperatures_and_laplace_arguments(temperatures, laplace):
    """Neither ``T`` nor ``z`` is absorbed anywhere, and a bias changes nothing.

    The thermal bias gives each line its own mode grid and its own weight
    ``T_l w_k``, which is the one place the two lines' temperatures could be
    confused with each other.
    """
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, FLUX_COUPLINGS)
    system, model = build(space, hamiltonian, matrix, FLUX_COUPLINGS, temperatures, 2)
    difference, _ = compare(system, model, laplace=laplace)
    assert difference < 1e-12, difference


@pytest.fixture(scope="module")
def fluxed():
    """The flux model under a thermal bias, with its kernel, built once."""
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, FLUX_COUPLINGS)
    system, model = build(
        space, hamiltonian, matrix, FLUX_COUPLINGS, {"L": 0.5, "R": 0.9}, 2
    )
    basis = PairBasis.from_charges(system.charges)
    kernel, _ = finite_mode_kernel(system, basis, LEAD, LAPLACE)
    return system, model, basis, kernel


def test_the_counting_field_is_the_transfer_vectors(fluxed):
    """``sum_q e^{i chi q} K_q`` against the tilted self-energy.

    An electron entering the dot carries ``e^{+i chi}`` in :mod:`.nz`, and the
    package's transfer vectors count electrons into the dot, so the two
    orientations agree without a sign between them. This is what grades
    ``line_transfer`` and the outer-branch bookkeeping of every entry, which a
    total at ``chi = 0`` cannot see.
    """
    system, model, basis, kernel = fluxed
    for chi in (0.7, -1.9):
        tilted = sum(
            np.exp(1j * chi * sum(transfer)) * block
            for transfer, block in kernel.blocks.items()
        )
        exact = in_pair_basis(
            model.self_energy(4, LAPLACE, counting=chi), system, basis
        )
        assert relative(tilted, exact) < 1e-12, chi


def test_the_laplace_derivative_is_the_finite_mode_one(fluxed):
    """``dK/dzeta`` with ``zeta = i z``, against a difference quotient of ``nz``.

    The package's derivatives are taken in ``zeta``, as
    :func:`qmeqng.rtd.first_order.vertex_weight_dz` states, so the reference is
    ``-i dSigma/dz``. The quotient is fourth order, and
    the tolerance is its truncation, not the kernel's.
    """
    system, model, basis, kernel = fluxed
    step = 1e-3

    def exact(laplace):
        return in_pair_basis(model.self_energy(4, laplace), system, basis)

    slope = (
        -exact(LAPLACE + 2 * step)
        + 8 * exact(LAPLACE + step)
        - 8 * exact(LAPLACE - step)
        + exact(LAPLACE - 2 * step)
    ) / (12 * step)
    assert relative(kernel.total_derivative, -1j * slope) < 1e-8


def test_the_comparison_can_fail():
    """Conjugating one channel's couplings is a time reversal.

    It leaves the spectrum, every ``|g|^2`` and every rate alone, and at first
    order it was the error the finite-mode reference itself had.
    """
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, FLUX_COUPLINGS)
    reversed_couplings = {
        "L": [np.conj(value) for value in FLUX_COUPLINGS["L"]],
        "R": FLUX_COUPLINGS["R"],
    }
    system, _ = build(
        space, hamiltonian, matrix, reversed_couplings, {"L": 0.7, "R": 0.7}, 2
    )
    _, model = build(
        space, hamiltonian, matrix, FLUX_COUPLINGS, {"L": 0.7, "R": 0.7}, 2
    )
    difference, _ = compare(system, model)
    assert difference > 1e-3, (
        "time-reversing one channel did not move the kernel, so this "
        f"comparison is blind to it (relative difference {difference:.2e})"
    )


def test_folding_the_lines_as_the_continuum_does_is_caught(monkeypatch):
    """Choosing each occupation by ``eta`` alone, and dropping ``p_0``.

    That is the continuum's reflection of a line's frequency, legitimate on an
    infinite symmetric measure: every opening branch treated as ``+1``. The
    structural invariants cannot see it -- the columns still sum to zero and
    the index-inverted partners still pair -- and this comparison has to.
    """
    honest = discrete_second_order.line_integrals_on

    def folded(lead, laplace, record):
        evaluate = honest(lead, laplace, record)

        def call(exchange, energies, electron_hole, opening_branch, *rest, **options):
            return evaluate(
                exchange,
                energies,
                electron_hole,
                np.ones_like(opening_branch),
                *rest,
                **options,
            )

        return call

    monkeypatch.setattr(discrete_second_order, "line_integrals_on", folded)
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, FLUX_COUPLINGS)
    system, model = build(
        space, hamiltonian, matrix, FLUX_COUPLINGS, {"L": 0.7, "R": 0.7}, 2
    )
    difference, _ = compare(system, model)
    assert difference > 1e-2, difference


def test_the_four_partner_insertion_is_a_continuum_identity():
    """The shipped ``dd`` block is not the finite-mode one, and that is right.

    It fills its ``p_0 = -1`` entries from the ``p_0 = +1`` value, which is
    exact only when a line's bare ``1`` integrates to zero -- true on a wide
    band, false on three modes. So on a finite lead the shipped block must
    *disagree* with the reference, and by the enumerated one's agreement the
    whole disagreement is that insertion. If this ever passed with a small
    difference, the enumerated block would no longer be testing anything the
    shipped one does not.
    """
    space, hamiltonian, matrix = two_level(0.17 + 0.09j, 0.8, FLUX_COUPLINGS)
    system, model = build(
        space, hamiltonian, matrix, FLUX_COUPLINGS, {"L": 0.7, "R": 0.7}, 2
    )
    basis = PairBasis.from_charges(system.charges)
    populations = slice(0, basis.n_populations)
    exact = in_pair_basis(model.self_energy(4, LAPLACE), system, basis)
    temperature = float(np.min(system.temperature))
    with substituted(LEAD, LAPLACE):
        shipped, _ = second_order.population_block(
            system,
            basis,
            counting=True,
            amplitude_floor=second_order.AMPLITUDE_FLOOR_SCALE * temperature**2,
            temperature=temperature,
        )
        enumerated, _ = discrete_second_order.enumerated_population_block(system, basis)
    scale = np.abs(exact).max()

    def gap(blocks):
        total = sum(blocks.values())
        return float(
            np.abs(
                total[populations, populations] - exact[populations, populations]
            ).max()
            / scale
        )

    assert gap(enumerated) < 1e-12
    assert gap(shipped) > 1e-2


def test_the_substitution_is_undone():
    """Three module attributes are replaced; a leak would reconfigure the session."""
    saved = (second_order.line_integrals, integrals.direct, integrals.exchange)
    with pytest.raises(RuntimeError):
        with substituted(LEAD, LAPLACE):
            assert second_order.line_integrals is not saved[0]
            with pytest.raises(AssertionError):
                integrals.direct()
            raise RuntimeError("boom")
    assert (second_order.line_integrals, integrals.direct, integrals.exchange) == saved
