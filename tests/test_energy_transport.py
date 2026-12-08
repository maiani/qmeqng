"""Energy and heat currents, which exist only at first order.

The weight is the pinned line energy of [explainer:eq:heatfirstweight]: at one
line the flanking resolvents fix the line energy at the transition energy, so
no moment of it is needed and no cutoff enters. What is tested here is that
statement's consequences, separated by what each one can actually refute.

Conservation is the weakest of them -- it is blind to the symmetrisation, and
three different readings satisfy it -- so it is used only where it does
discriminate, which is the signed-versus-unsigned transfer. The external checks
live in ``validation/``: the exact non-interacting result grades the *order* of
the error, and QmeQ grades the transcription.

Onsager--Casimir reciprocity closes the file, and it is the only check here
that grades the charge--energy *cross* coefficients against each other rather
than grading a current against itself. It also bounds what first order can
certify: the currents are even in the flux at this order, so the ``-B`` half of
the relation is written down but is not yet independent of the ``+B`` half.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import lindblad, observables
from qmeqng.kernel import PairBasis
from qmeqng.rtd.first_order import first_order_kernel
from qmeqng.fockspace import FockSpace
from qmeqng.system import Channel, System

from systems import (
    degenerate_pair,
    serial_double_dot,
    three_leads,
    time_reversed,
    two_levels,
)

# Redfield is absent on purpose: it is the vertex placement, which has no
# energy counting field, and the weight derived here is the cut placement's.
SHIFTLESS = [
    pytest.param("RTD1", id="rtd1"),
    pytest.param(ng.ULE(lamb_shift="none"), id="ule"),
    pytest.param(ng.Davies(lamb_shift="none"), id="davies"),
]

# ``Redfield`` reads the same weight at each vertex instead of at the cut, and
# joins every check that does not assume the cut's exact conservation -- which
# is the one thing the vertex placement gives up, and is asserted separately.
PLACEMENTS = SHIFTLESS + [pytest.param(ng.Redfield(), id="redfield")]


def _split_pair_dot(scale: float):
    """Two hybridised modes with an interaction, both leads reaching both.

    The configuration in which the placements differ at all: a same-charge pair
    split by the hopping, so the index the cut leaves untouched is a coherence
    label, and an interaction, which is what makes the disagreement reach an
    observable [explainer:sec:cutplacement].
    """
    space = FockSpace(["a", "b"])
    amplitude = np.sqrt(scale)
    hamiltonian = (
        0.20 * space.n("a")
        - 0.35 * space.n("b")
        + 0.28 * space.transfer("a", "b")
        + 0.28 * space.transfer("b", "a")
        + 3.0 * space.n("a") * space.n("b")
    )
    channels = [
        Channel(
            "L",
            mu=+0.55,
            temperature=0.25,
            coupling={"a": amplitude * 0.31, "b": amplitude * 0.17},
        ),
        Channel(
            "R",
            mu=-0.55,
            temperature=0.25,
            coupling={"a": amplitude * 0.13, "b": amplitude * 0.27},
        ),
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


def _totals(result):
    return (sum(result.current.values()), sum(result.energy_current.values()))


@pytest.mark.parametrize("method", SHIFTLESS)
def test_energy_is_conserved_when_no_hamiltonian_shift_is_added(method):
    """``sum_r E^r = 0``: the dot's energy is stationary.

    Exact here, and it is the one place the *unsigned* transfer of
    ``Kernel.unsigned_moment`` is forced -- see the next test.
    """
    system = two_levels(phases=True).at(0.05)
    result = ng.solve(system, method, counting=False, energy=True)
    charge, energy = _totals(result)
    assert abs(charge) < 1e-13
    assert abs(energy) < 1e-13


def test_signing_the_transfer_breaks_conservation():
    """Why the energy selector uses ``|q|`` and the charge one uses ``q``.

    ``eps_i - eps_j`` already reverses when the states are exchanged, so
    orienting the blocks as well counts the direction twice. That is not a
    convention: it is not conserved.
    """
    system = two_levels(phases=True).at(0.05)
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=False, lamb_shift_weight="none"
    )
    trace = observables.trace_row(kernel)
    state = observables.stationary_state(kernel.total, trace)
    epsilon = observables.pair_energies(kernel, system.energies)
    energy_row = np.zeros(basis.size, dtype=complex)
    energy_row[basis.populations] = epsilon[basis.populations]

    wrong = 0.0
    for index in range(system.n_channels):
        indicator = np.zeros(system.n_channels)
        indicator[index] = 1.0
        signed = kernel.moment(indicator)
        wrong += float(
            np.real(energy_row @ signed @ state - trace @ signed @ (epsilon * state))
        )
    assert abs(wrong) > 1e-6


@pytest.mark.parametrize("phases", [False, True], ids=["real", "flux"])
def test_the_coherence_symmetrisation_does_not_change_the_answer(phases):
    """Any reading of ``eps`` off the diagonal gives the same number.

    Replacing the mean by either endpoint adds a term odd under
    ``(a, b) -> (b, a)`` while ``rho`` is Hermitian, so it is imaginary and the
    real part discards it. Conservation cannot see this choice, so it is
    asserted directly rather than through a sum rule.
    """
    system = two_levels(phases=phases).at(0.05)
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=False, lamb_shift_weight="none"
    )
    trace = observables.trace_row(kernel)
    state = observables.stationary_state(kernel.total, trace)
    left = system.energies[basis.pairs[:, 0]]
    right = system.energies[basis.pairs[:, 1]]

    values = []
    for epsilon in (0.5 * (left + right), left, right):
        energy_row = np.zeros(basis.size, dtype=complex)
        energy_row[basis.populations] = epsilon[basis.populations]
        indicator = np.zeros(system.n_channels)
        indicator[0] = 1.0
        selector = kernel.unsigned_moment(indicator)
        values.append(
            float(
                np.real(
                    energy_row @ selector @ state - trace @ selector @ (epsilon * state)
                )
            )
        )
    assert max(abs(v - values[0]) for v in values) < 1e-12
    assert abs(values[0]) > 1e-9, "a zero would satisfy this vacuously"


@pytest.mark.parametrize("method", PLACEMENTS)
def test_heat_is_the_energy_current_less_the_chemical_work(method):
    """``Q = E - mu I``, with each counter's own ``mu``."""
    system = two_levels(phases=True).at(0.05)
    result = ng.solve(system, method, counting=False, energy=True)
    for index, name in enumerate(system.channel_names):
        expected = result.energy_current[name] - system.mu[index] * result.current[name]
        assert result.heat_current[name] == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("method", PLACEMENTS)
def test_a_single_level_carries_its_own_energy(method):
    """One non-degenerate level: every electron carries ``eps``, so ``E = eps I``.

    An analytic identity rather than a sum rule, and it fixes the overall
    normalisation of the weight, which no conservation law can.
    """
    level, gamma = 0.37, 0.004
    space = FockSpace(["d"])
    channels = [
        Channel("L", mu=+0.6, temperature=0.1, coupling={"d": np.sqrt(gamma)}),
        Channel("R", mu=-0.6, temperature=0.1, coupling={"d": np.sqrt(0.7 * gamma)}),
    ]
    system = System.from_hamiltonian(space, level * space.n("d"), channels)
    result = ng.solve(system, method, counting=False, energy=True)
    for name in system.channel_names:
        assert result.energy_current[name] == pytest.approx(
            level * result.current[name], rel=1e-10, abs=1e-15
        )


@pytest.mark.parametrize("method", PLACEMENTS)
def test_the_entropy_production_is_not_negative(method):
    """``sigma = -sum_r Q_r / T_r >= 0``, at a bias and at a thermal bias.

    This is the only check that constrains the energy and charge currents
    *jointly*, so a wrong ``mu`` in the heat subtraction survives every other
    test here and fails this one.
    """
    for temperatures in ((0.5, 0.5), (0.8, 0.3), (0.3, 0.8)):
        model = two_levels(phases=True, temperature=temperatures)
        system = model.at(0.02)
        result = ng.solve(system, method, counting=False, energy=True)
        sigma = -sum(
            result.heat_current[name] / system.temperature[index]
            for index, name in enumerate(system.channel_names)
        )
        assert sigma > -1e-13, (temperatures, sigma)


def test_the_lamb_shift_breaks_conservation_at_its_own_order():
    """With ``H_LS`` on, ``sum_r E^r`` is not zero -- and that is not a defect.

    ``H_LS`` is an ``O(Gamma)`` Hamiltonian that does not commute with the
    dot's, so it moves energy at ``O(Gamma^2)``: the order a first-order kernel
    does not claim. Asserting the exponent is what distinguishes that from a
    sign error, which would violate at ``O(Gamma)`` alongside the current.
    """
    model = two_levels(phases=True)
    scales = (0.08, 0.04, 0.02, 0.01)
    energies, violations = [], []
    for scale in scales:
        result = ng.solve(model.at(scale), ng.ULE(), counting=False, energy=True)
        energies.append(abs(result.energy_current["c0"]))
        violations.append(abs(sum(result.energy_current.values())))

    def exponent(values):
        return np.polyfit(np.log(scales), np.log(values), 1)[0]

    assert exponent(energies) == pytest.approx(1.0, abs=0.1)
    assert exponent(violations) == pytest.approx(2.0, abs=0.1)


# -- second order: continuity plus the contact term ---------------------------

SECOND_ORDER_SCALES = np.array([0.02, 0.01, 0.005, 0.0025])


def _chain(phase_on_shared: bool, temperatures=(0.5, 0.5)):
    """Three levels in a chain, lead L on levels 0 and 1, lead R on 1 and 2.

    Level 1 is shared, so the two tunnelling Hamiltonians do not commute and
    the contact term is non-zero; the hop phase and a coupling phase close a
    loop, so its tunnel products are complex.
    """
    hop = 0.15 * np.exp(0.7j)
    single_particle = np.array(
        [[0.2, hop, 0.0], [np.conj(hop), -0.25, 0.12], [0.0, 0.12, 0.05]]
    )
    shared = 0.4 * np.exp(-0.6j) if phase_on_shared else 0.4
    coupling = np.array([[0.7, 0.5 * np.exp(1.1j), 0.0], [0.0, shared, 0.6]])
    return single_particle, coupling, np.array([0.6, -0.6]), np.array(temperatures)


def _chain_system(single_particle, coupling, mu, temperature, scale):
    space = FockSpace([f"m{j}" for j in range(3)])
    hamiltonian = space.zero
    for j in range(3):
        for k in range(3):
            if single_particle[j, k] == 0:
                continue
            term = space.n(f"m{j}") if j == k else space.transfer(f"m{j}", f"m{k}")
            hamiltonian = hamiltonian + single_particle[j, k] * term
    channels = [
        Channel(
            f"c{c}",
            mu=float(mu[c]),
            temperature=float(temperature[c]),
            coupling={
                f"m{j}": np.sqrt(scale) * coupling[c, j]
                for j in range(3)
                if coupling[c, j] != 0
            },
        )
        for c in range(2)
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


def _landauer_energy(single_particle, coupling, mu, temperature, scale):
    from qmeqng.negf import NoninteractingModel, current_analytic

    model = NoninteractingModel(
        hamiltonian=single_particle,
        couplings=np.sqrt(scale) * coupling.T,
        mu=mu,
        temperature=temperature,
        lead_of_channel=np.arange(mu.size),
    )
    return current_analytic(model, np.array([1.0, 0.0]), energy_power=1)


def _fixture_case(model):
    """A ``tests/systems`` fixture as ``(system at scale, exact at scale)``."""
    return (
        model.at,
        lambda scale: _landauer_energy(
            model.single_particle,
            model.couplings_at(1.0),
            model.mu,
            np.asarray(model.temperature),
            scale,
        ),
    )


def _chain_case(*arguments):
    parameters = _chain(*arguments)
    return (
        lambda scale: _chain_system(*parameters, scale),
        lambda scale: _landauer_energy(*parameters, scale),
    )


SECOND_ORDER_CASES = {
    "two levels, real": lambda: _fixture_case(two_levels(phases=False)),
    "two levels, flux": lambda: _fixture_case(two_levels(phases=True)),
    "shared level, flux": lambda: _chain_case(True),
    "shared level, flux, thermal bias": lambda: _chain_case(True, (0.4, 0.8)),
    "degenerate, flux": lambda: _fixture_case(degenerate_pair(0.0, phases=True)),
}


@pytest.mark.parametrize("label", list(SECOND_ORDER_CASES))
def test_the_second_order_energy_current_converges_at_third_order(label):
    """``Gamma^3`` against the exact Landauer energy current, flux included.

    The error of an ``O(Gamma^2)`` current is ``O(Gamma^3)``. What each case
    adds: a flux makes the contact term's tunnel products complex, a shared
    level makes the contact term non-zero, a thermal bias gives the two
    ``Phi`` in [explainer:eq:contactphidifference] different temperatures, and
    exact degeneracy puts ``O(1)`` coherences of the stationary state into the
    contact term. The flux case with a shared level is the one the complex
    contraction [explainer:eq:contactcomplex] decides: a boundary-value term
    that drops the occupation ratio converges only as ``Gamma^1.8`` there.
    """
    system_at, exact_at = SECOND_ORDER_CASES[label]()
    errors = []
    for scale in SECOND_ORDER_SCALES:
        system = system_at(scale)
        result = ng.solve(system, "RTD2", counting=False, energy=True)
        errors.append(
            abs(result.energy_current[system.channel_names[0]] - exact_at(scale))
        )
    order = np.polyfit(np.log(SECOND_ORDER_SCALES), np.log(errors), 1)[0]
    assert order == pytest.approx(3.0, abs=0.1), f"{label}: order {order:.2f}"


def test_the_second_order_energy_current_is_conserved_with_a_flux_and_a_bias():
    """``sum_alpha J_alpha = 0``: the contact term is antisymmetric pair by pair."""
    system = _chain_system(*_chain(True, (0.4, 0.8)), 0.02)
    result = ng.solve(system, "RTD2", counting=False, energy=True)
    energies = np.array(list(result.energy_current.values()))
    assert abs(energies.sum()) < 1e-11 * np.abs(energies).max()


def test_the_contact_term_vanishes_without_a_shared_level():
    """``[H_T,alpha, H_T,beta]`` is proportional to ``sum_m conj(g_bm) g_am``.

    With no level coupled to two leads it is zero, so the whole second-order
    energy current is the device-energy contraction of the lead-resolved kernel.
    """
    single_particle, coupling, mu, temperature = _chain(True)
    coupling = coupling.copy()
    coupling[1, 1] = 0.0
    system = _chain_system(single_particle, coupling, mu, temperature, 0.02)
    density = np.diag(np.full(system.n_states, 1.0 / system.n_states))
    contact = observables._contact_energy_currents(density.astype(complex), system)
    assert np.all(contact == 0.0)


def test_the_two_placements_agree_only_where_the_cut_has_nothing_to_choose():
    """Redfield reads the weight at its vertices, and that is a real difference.

    Where no same-charge pair is split there is no choice to make -- the index
    the cut leaves untouched is a population label either way -- and the two
    agree to machine precision. Split the pair and they part, by a few per cent
    here, which is the same condition that separates the *kernels*
    [explainer:sec:cutplacement] though not the same size: how far apart the
    two weights land is a property of the model and not of the splitting alone.
    So the weight is not a presentational choice, and reusing the cut's on this
    kernel would give a number that conserves and respects the second law and
    is still wrong.
    """
    space = FockSpace(["d"])
    single = System.from_hamiltonian(
        space,
        0.37 * space.n("d"),
        [
            Channel("L", mu=+0.6, temperature=0.1, coupling={"d": 0.2}),
            Channel("R", mu=-0.6, temperature=0.1, coupling={"d": 0.17}),
        ],
    )
    cut = ng.solve(single, "RTD1", counting=False, energy=True)
    vertex = ng.solve(single, "Redfield", counting=False, energy=True)
    for name in cut.energy_current:
        assert vertex.energy_current[name] == pytest.approx(
            cut.energy_current[name], rel=1e-13
        )

    split = two_levels(phases=True).at(0.08)
    cut = ng.solve(split, "RTD1", counting=False, energy=True)
    vertex = ng.solve(split, "Redfield", counting=False, energy=True)
    apart = abs(vertex.energy_current["c0"] - cut.energy_current["c0"])
    assert 1e-3 < apart / abs(cut.energy_current["c0"]) < 1e-1


def test_the_vertex_placement_gives_up_conservation_at_its_own_order():
    """``sum_r E^r`` is not zero for Redfield, and that is the trade.

    The cut's weight is pinned by the flanking resolvents, which is exactly the
    statement that the energy leaving one side of the cut is the energy
    arriving at the other, so the cut placement conserves identically. The
    vertex placement reads each amplitude at its own transition energy and has
    no such identity available. Asserting the exponent is what separates that
    from a sign error: the violation is ``O(Gamma^2)``, one order beyond what a
    first-order kernel claims, while a misplaced weight would break it at
    ``O(Gamma)`` alongside the current itself.

    It is the interaction that costs it, not the split pair: on the
    non-interacting two-level dot the vertex placement still conserves to
    roundoff while disagreeing with the cut by a few per cent, so conservation
    and agreement are independent properties and neither implies the other.
    """
    scales = (0.08, 0.04, 0.02, 0.01)
    energies, violations = [], []
    for scale in scales:
        system = _split_pair_dot(scale)
        vertex = ng.solve(system, "Redfield", counting=False, energy=True)
        cut = ng.solve(system, "RTD1", counting=False, energy=True)
        energies.append(abs(vertex.energy_current["L"]))
        violations.append(abs(sum(vertex.energy_current.values())))
        assert abs(sum(cut.energy_current.values())) < 1e-15

    def exponent(values):
        return np.polyfit(np.log(scales), np.log(values), 1)[0]

    assert exponent(energies) == pytest.approx(1.0, abs=0.1)
    assert exponent(violations) == pytest.approx(2.0, abs=0.1)

    free = ng.solve(
        two_levels(phases=True).at(0.08), "Redfield", counting=False, energy=True
    )
    assert abs(sum(free.energy_current.values())) < 1e-15


def test_the_cut_placement_refuses_a_line_energy_kernel():
    """There is no second kernel to build at the cut: the weight is a
    contraction of the first one, because the line is pinned there."""
    system = two_levels(phases=True).at(0.05)
    basis = PairBasis.from_charges(system.charges)
    with pytest.raises(ValueError, match="vertex placement"):
        first_order_kernel(system, basis, placement="cut", line_energy=True)


def test_the_energy_current_is_absent_unless_asked_for():
    """A silent ``None`` beats a silent zero."""
    system = two_levels().at(0.05)
    result = ng.solve(system, "RTD1", counting=False)
    assert result.energy_current is None
    assert result.heat_current is None


def test_a_serial_double_dot_at_large_bias_carries_energy_both_ways():
    """A case with an interaction, where the exact reference does not reach.

    At large bias the source injects at its own chemical potential and the
    drain collects at the other, so the heat currents have opposite signs while
    the energy current runs one way. Structural, but it is the interacting
    system this file otherwise lacks.
    """
    system = serial_double_dot(hopping=0.5, detuning=1.0)
    result = ng.solve(system, "RTD1", counting=False, energy=True)
    assert abs(sum(result.energy_current.values())) < 1e-10
    assert result.current["L"] > 0.0
    assert result.heat_current["L"] < 0.0 and result.heat_current["R"] < 0.0


# The response coefficients below are taken about *equilibrium* -- one
# temperature, one chemical potential, every affinity zero -- which is where a
# response coefficient is defined, so the fixture's own bias point is replaced.
# ``three_leads`` supplies the flux and a third channel; two leads would make
# the charge-charge block a single number and leave nothing for the transpose
# to move.
EQUILIBRIUM_TEMPERATURE = 0.5
EQUILIBRIUM_MU = 0.2
RESPONSE_SCALE = 0.02
# The reference lead is the last one, whose affinity pair conservation removes,
# so a three-lead device is described by the four below.
AFFINITIES = [(kind, lead) for kind in ("N", "E") for lead in (0, 1)]

RECIPROCAL = [
    pytest.param("RTD1", id="rtd1"),
    pytest.param(ng.Davies(lamb_shift="none"), id="davies"),
]


def _displaced(model, affinities, scale):
    """The system at the affinities ``{(kind, lead): value}``, others zero.

    Entropy production is exactly bilinear in the affinities conjugate to the
    currents, ``sigma = sum_r [I_r A_N^r + E_r A_E^r]`` with

        ``A_N^r = mu_r / T_r - mu_ref / T_ref``,
        ``A_E^r = 1 / T_ref - 1 / T_r``,

    and the last lead as the reference, whose pair conservation removes. The
    *energy* current is what pairs with ``A_E``: heat differs from it by
    ``mu_r I_r``, which ``A_N``'s partner already carries, and the two coincide
    only at ``mu_ref = 0`` -- so the equilibrium here is deliberately off that
    point.
    """
    leads = len(model.mu)
    temperature = np.full(leads, EQUILIBRIUM_TEMPERATURE)
    charge = np.zeros(leads)
    for (kind, lead), value in affinities.items():
        if kind == "E":
            temperature[lead] = 1.0 / (1.0 / EQUILIBRIUM_TEMPERATURE - value)
        else:
            charge[lead] = value
    mu = temperature * (charge + EQUILIBRIUM_MU / EQUILIBRIUM_TEMPERATURE)
    return replace(model, mu=mu, temperature=temperature).at(scale)


def _response(model, method, step, *, scale=RESPONSE_SCALE, heat=False, charge=False):
    """``L_ij = dJ_i / dA_j`` at equilibrium, by central differences.

    Rows and columns are ordered alike, ``(I_0, I_1, E_0, E_1)`` against
    ``(A_N^0, A_N^1, A_E^0, A_E^1)``, so the reciprocity statement is the plain
    transpose. ``heat`` substitutes the heat current for the energy one, which
    is the wrong conjugate and is used as a control. ``charge`` keeps only the
    ``(I, A_N)`` block, which is the part that survives without energy
    counting, so second order and ``Redfield`` can be graded on it too.
    """
    columns = []
    for entry in AFFINITIES[:2] if charge else AFFINITIES:
        halves = []
        for sign in (+1.0, -1.0):
            system = _displaced(model, {entry: sign * step}, scale)
            result = ng.solve(system, method, counting=False, energy=not charge)
            counted = system.channel_names[:-1]
            row = [result.current[name] for name in counted]
            if not charge:
                energy = result.heat_current if heat else result.energy_current
                row += [energy[name] for name in counted]
            halves.append(np.array(row))
        columns.append((halves[0] - halves[1]) / (2.0 * step))
    return np.column_stack(columns)


@pytest.mark.parametrize("method", RECIPROCAL)
def test_the_response_matrix_is_reciprocal_under_flux_reversal(method):
    """``L_ij(B) = L_ji(-B)``: the one relation that ties ``E`` to ``I``.

    Every other check here grades the energy current against itself -- a sum
    rule over leads, a closed form on one level, a sign through the entropy.
    Reciprocity instead fixes the charge--energy *cross* coefficients against
    each other, so a weight that is right up to a constant factor, which the
    single-level identity would catch only on its own diagonal, is caught here
    off it.

    What is left over is the difference quotient's own ``O(h^2)`` truncation,
    not the kernel's: cutting the step by three cuts the residual by nine.
    """
    model = three_leads()
    reversed_ = time_reversed(model)
    forward, residuals = {}, {}
    for step in (3e-3, 1e-3):
        forward[step] = _response(model, method, step)
        residuals[step] = np.max(
            np.abs(forward[step] - _response(reversed_, method, step).T)
        )
    fine = forward[1e-3]
    scale = np.max(np.abs(fine))

    assert np.max(np.abs(fine[:2, 2:])) > 0.1 * scale, "no cross response"
    assert residuals[1e-3] < 1e-7 * scale
    assert residuals[3e-3] > 5.0 * residuals[1e-3]


def test_the_heat_current_is_not_the_conjugate_of_the_thermal_affinity():
    """Guards the test above from being satisfied by either current.

    ``Q = E - mu I`` differs from ``E`` by a term of order the displacement
    itself once ``mu_ref = 0``, so at an equilibrium with no chemical potential
    the two conjugates are indistinguishable in the limit and the reciprocity
    test would pass on the wrong one. The equilibrium here is deliberately off
    that point, and the wrong conjugate then misses by 20%.
    """
    model = three_leads()
    forward = _response(model, "RTD1", 1e-3, heat=True)
    reversed_ = _response(time_reversed(model), "RTD1", 1e-3, heat=True)
    scale = np.max(np.abs(forward))
    assert np.max(np.abs(forward - reversed_.T)) > 1e-3 * scale


def test_the_first_order_response_is_even_in_the_flux():
    """Which half of ``L_ij(B) = L_ji(-B)`` the test above actually exercises.

    On this non-degenerate spectrum the first-order stationary state carries no
    coherence at all -- the density matrix comes back exactly diagonal -- so it
    is fixed by ``|M|^2`` rates, and conjugating every amplitude leaves those
    alone. The evenness is therefore exact rather than small, and it is not a
    covariance of the kernel: the first-order generator itself does move under
    the reversal, in its ``dn`` and ``nd`` blocks, and only the state does not.

    So ``L(-B) = L(B)``, the Casimir relation collapses onto the symmetric
    Onsager one, and the ``-B`` half cannot yet be graded apart from the ``+B``
    half. What is missing is real and not merely unresolved: with three leads
    the exact current *does* have a flux-odd part, one power of ``Gamma`` down,
    which ``RTD2`` recovers to a few per cent and this order returns none of.
    ``validation/negf/test_flux_parity.py`` grades all of that against the
    scattering result.

    ULE is excluded rather than covered, because its closure populates
    coherences at this order and they carry the loop phase; the test below
    takes that up. The flux is not inert here either -- removing it moves ``L``
    by 12% -- so what the reversal cannot see is the *sign* of the loop phase,
    not the phase.
    """
    forward = _response(three_leads(), "RTD1", 1e-3)
    reversed_ = _response(time_reversed(three_leads()), "RTD1", 1e-3)
    scale = np.max(np.abs(forward))
    assert np.max(np.abs(forward - reversed_)) < 1e-10 * scale

    real = _response(three_leads(phases=False), "RTD1", 1e-3)
    assert np.max(np.abs(forward - real)) > 0.05 * scale


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(ng.ULE(lamb_shift="none"), id="ule"),
        pytest.param(ng.ULE(), id="ule-shift"),
    ],
)
def test_the_universal_lindblad_closure_breaks_reciprocity_at_its_own_order(
    method,
):
    """ULE is not reciprocal, and the violation is the flux-odd sector.

    Alone among the first-order kernels here, ULE's geometric-mean closure
    populates coherences, and a coherence between states reached through
    different leads carries the loop phase. Its response matrix therefore has a
    flux-odd part where ``RTD1`` and ``Davies`` have none -- and Casimir asks
    that part to be *antisymmetric*, which it is not. Splitting the residual
    says so: essentially all of it is ``L_odd + L_odd^T``, while the even
    sector stays symmetric one further power of ``Gamma`` down. That is the
    concrete content of the violation, and it is why a kernel with no flux-odd
    part at all cannot fail this test.

    The fitted exponent is then the claim: a violation growing one power of
    ``Gamma`` faster than ``L`` itself lives beyond the order a first-order
    kernel asserts, while a transcription error would violate at ``O(Gamma)``
    alongside it. Having a flux-odd part at this order is not itself the
    defect, since the exact current has one too, and its *size* is not either:
    ``validation/negf/test_flux_parity.py`` shows the whole flux-odd part is a
    fifth of a first-order kernel's own error bar, so no closure at this order
    resolves it. The shape is the defect. What is graded is the bare ULE
    observable; ``docs/references.md`` records the memory-dressing transform
    this package does not apply, and why it cannot change that conclusion.

    Both Lamb-shift weights are swept and both give the same exponent, so what
    violates is the dissipator and not the shift -- unlike conservation, which
    the shift alone breaks.
    """
    model = three_leads()
    reversed_ = time_reversed(model)
    scales = (0.08, 0.04, 0.02, 0.01)
    sizes, violations = [], []
    for scale in scales:
        forward = _response(model, method, 1e-3, scale=scale)
        backward = _response(reversed_, method, 1e-3, scale=scale)
        sizes.append(np.max(np.abs(forward)))
        violations.append(np.max(np.abs(forward - backward.T)))

    def exponent(values):
        return np.polyfit(np.log(scales), np.log(values), 1)[0]

    assert exponent(sizes) == pytest.approx(1.0, abs=0.1)
    assert exponent(violations) == pytest.approx(2.0, abs=0.1)

    forward = _response(model, method, 1e-3)
    backward = _response(reversed_, method, 1e-3)
    even, odd = 0.5 * (forward + backward), 0.5 * (forward - backward)
    assert np.max(np.abs(odd + odd.T)) > 10.0 * np.max(np.abs(even - even.T)), (
        "not the odd sector"
    )
    assert np.max(np.abs(forward - backward.T)) == pytest.approx(
        np.max(np.abs(odd + odd.T)), rel=0.1
    )


@pytest.mark.parametrize(
    "method, expected",
    [
        pytest.param("RTD1", None, id="rtd1"),
        pytest.param(ng.Davies(lamb_shift="none"), None, id="davies"),
        pytest.param(ng.Redfield(), 1.0, id="redfield"),
        pytest.param(ng.ULE(lamb_shift="none"), 1.0, id="ule"),
        pytest.param(ng.RTD(order=2), 2.0, id="rtd2"),
    ],
)
def test_each_kernel_violates_reciprocity_one_order_beyond_its_own(
    method,
    expected,
):
    """The charge block, where every kernel here can be graded on equal terms.

    Dropping the energy affinities leaves ``L^NN``, which needs no energy
    counting, so ``Redfield`` -- which refuses an energy current -- and second
    order come in. The result is one clean statement per closure: the relative
    residual is ``O(Gamma^n)`` for a kernel exact to ``O(Gamma^n)``, so each
    violates exactly one order beyond what it claims.

    ``Redfield`` at ``O(Gamma)`` reproduces `Seja2016`, which found Redfield
    and 1vN violating Onsager by an amount scaling one order past their own --
    there in the zero-field symmetric form, here at reversed flux. ``RTD1`` and
    ``Davies`` do not violate it at any order, because their stationary state
    is diagonal and therefore flux-even; ``expected`` is ``None`` for them and
    the assertion is roundoff instead of an exponent.
    """
    model = three_leads()
    reversed_ = time_reversed(model)
    scales = (0.08, 0.04, 0.02)
    residuals = []
    for scale in scales:
        forward = _response(model, method, 1e-3, scale=scale, charge=True)
        backward = _response(reversed_, method, 1e-3, scale=scale, charge=True)
        residuals.append(np.max(np.abs(forward - backward.T)) / np.max(np.abs(forward)))

    if expected is None:
        assert max(residuals) < 1e-10, residuals
        return
    assert min(residuals) > 1e-6, "nothing to fit an exponent to"
    exponent = np.polyfit(np.log(scales), np.log(residuals), 1)[0]
    assert exponent == pytest.approx(expected, abs=0.15), (exponent, residuals)
