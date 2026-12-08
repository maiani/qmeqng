"""A problem is defined at any size, and each method builds what it needs.

The contract of :class:`qmeqng.problem.Problem`: defining one allocates nothing
that grows with the Fock space; the kernel methods build the many-body
eigensystem at solve time and refuse there when it would not fit; ``"NEGF"``
solves the single-particle terms directly, and forms a density matrix only
when one is read. Also here: spin-matrix hopping, the way spin--orbit coupling
enters the high-level layer, and the exact scattering matrix, graded against
the NEGF current it must differentiate to.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import negf, noninteracting
from qmeqng.problem import MAX_FOCK_BYTES, Problem
from qmeqng.system import (
    Channel,
    DegenerateSubspaceWarning,
    SuperconductingChannel,
    SystemError,
)

PAULI = (
    np.eye(2),
    np.array([[0.0, 1.0], [1.0, 0.0]]),
    np.array([[0.0, -1.0j], [1.0j, 0.0]]),
    np.array([[1.0, 0.0], [0.0, -1.0]]),
)


def _rotation(angle, axis):
    """``exp(-i angle n.sigma / 2)``, an SU(2) spin rotation."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    generator = sum(
        component * sigma for component, sigma in zip(axis, PAULI[1:], strict=True)
    )
    return np.cos(angle / 2) * PAULI[0] - 1.0j * np.sin(angle / 2) * generator


def _double_dot(**changes):
    parameters = dict(
        sites=("1", "2"),
        spinful=True,
        energy={"1": 0.1, "2": -0.2},
        hopping={("1", "2"): 0.15},
        zeeman={"1": 0.05},
    )
    parameters.update(changes)
    dot = ng.Hubbard(**parameters)
    leads = [
        ng.Lead("L", mu=0.3, temperature=0.1, coupling={"1": 0.2}, spinful=True),
        ng.Lead(
            "R",
            mu=-0.2,
            temperature=0.15,
            coupling={"2": 0.25 * np.exp(0.4j)},
            spinful=True,
        ),
    ]
    return dot, leads


def _quiet():
    return warnings.catch_warnings()


# -- definition ----------------------------------------------------------------
def test_wiring_diagonalises_nothing_and_a_large_problem_is_defined_at_once():
    chain = ng.Hubbard.chain(40, spinful=True, hopping=1.0, energy=0.1, charging=4.0)
    leads = [
        ng.Lead("L", mu=0.2, temperature=0.1, coupling={1: 0.3}, spinful=True),
        ng.Lead("R", mu=-0.2, temperature=0.1, coupling={40: 0.3}, spinful=True),
    ]
    started = time.perf_counter()
    problem = chain.wire(leads)
    assert time.perf_counter() - started < 1.0
    assert problem.n_modes == 80 and problem.channel_names == (
        "L.up",
        "L.dn",
        "R.up",
        "R.dn",
    )
    assert not problem.quadratic
    assert problem.fock_bytes() > MAX_FOCK_BYTES
    with pytest.raises(ng.BasisTooLargeError, match="NEGF"):
        problem.system()
    with pytest.raises(ng.BasisTooLargeError):
        ng.solve(problem, "RTD1")
    with pytest.raises(ng.MethodError, match="two-body"):
        ng.solve(problem, "NEGF")


def test_a_large_non_interacting_problem_is_solved_without_a_fock_space():
    """Forty spinful sites: 80 modes, 2^80 states, and the exact solution.

    The uniform chain between its two leads is checked against the plain-array
    core on the same matrices, and its density matrix is never formed -- not
    by the solve, and not by the diagnostics.
    """
    chain = ng.Hubbard.chain(40, spinful=True, hopping=1.0, energy=0.1)
    leads = [
        ng.Lead("L", mu=0.2, temperature=0.1, coupling={1: 0.3}, spinful=True),
        ng.Lead("R", mu=-0.2, temperature=0.1, coupling={40: 0.3}, spinful=True),
    ]
    problem = chain.wire(leads)
    result = ng.solve(problem, "NEGF", counters=ng.counters_of(leads, spin=False))
    model = negf.NoninteractingModel(
        problem.one_body,
        problem.couplings.T,
        problem.mu,
        problem.temperature,
        np.arange(problem.n_channels),
    )
    currents, _ = negf.channel_currents(model)
    assert result.current["I_L"] == pytest.approx(currents[:2].sum(), rel=1e-12)
    assert result.current["I_L"] == pytest.approx(-result.current["I_R"], rel=1e-10)
    assert result.correlation.shape == (80, 80)
    assert result.diagnostics.problems() == []
    assert not result.state.formed
    assert not result.state.formable()
    with pytest.raises(ng.BasisTooLargeError):
        result.density


def test_the_problem_carries_what_the_system_would():
    dot, leads = _double_dot(charging=1.0)
    problem = dot.wire(leads)
    with _quiet():
        warnings.simplefilter("ignore", DegenerateSubspaceWarning)
        system = problem.system()
    assert problem.system() is system
    assert problem.channel_names == system.channel_names
    np.testing.assert_array_equal(problem.mu, system.mu)
    np.testing.assert_array_equal(problem.temperature, system.temperature)
    np.testing.assert_allclose(problem.couplings, system.couplings)
    assert problem.pairing is None and system.pairing is None


def test_the_terms_are_the_operator():
    """``Problem.hamiltonian`` against the operator written directly."""
    space = ng.FockSpace(["a", "b", "c"])
    rng = np.random.default_rng(7)
    h = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    h = 0.5 * (h + h.conj().T)
    exchange = 0.3 + 0.2j
    terms = {
        ("a", "b", "b", "a"): 1.5,  # n_a n_b
        ("a", "c", "b", "c"): exchange,  # a correlated hop
        ("b", "c", "a", "c"): np.conj(exchange),  # its Hermitian partner
    }
    problem = Problem(
        modes=space.modes,
        one_body=h,
        channels=(Channel("L", 0.1, 0.1, {"a": 0.2}),),
        two_body=terms,
        offset=0.25,
    )
    direct = 0.25 * np.eye(space.dim)
    for p, first in enumerate(space.modes):
        for q, second in enumerate(space.modes):
            direct = direct + h[p, q] * (space.cdag(first) * space.c(second)).matrix
    direct = direct + 1.5 * (space.n("a") * space.n("b")).matrix
    direct = (
        direct
        + exchange
        * (space.cdag("a") * space.cdag("c") * space.c("b") * space.c("c")).matrix
    )
    direct = (
        direct
        + np.conj(exchange)
        * (space.cdag("b") * space.cdag("c") * space.c("a") * space.c("c")).matrix
    )
    np.testing.assert_allclose(problem.hamiltonian(space).matrix, direct, atol=1e-14)


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ({("a", "b", "b", "c"): 1.0}, "not Hermitian"),
        ({("a", "a", "b", "c"): 1.0}, "vanishes"),
        ({("a", "x", "x", "a"): 1.0}, "unknown"),
    ],
)
def test_two_body_terms_that_mean_nothing_are_refused(terms, message):
    with pytest.raises(SystemError, match=message):
        Problem(
            modes=("a", "b", "c"),
            one_body=np.zeros((3, 3)),
            channels=(Channel("L", 0.0, 0.1, {"a": 0.1}),),
            two_body=terms,
        )


def test_a_channel_on_an_unknown_mode_is_refused():
    with pytest.raises(SystemError, match="unknown mode"):
        Problem(
            modes=("a",),
            one_body=np.zeros((1, 1)),
            channels=(Channel("L", 0.0, 0.1, {"b": 0.1}),),
        )


# -- solving --------------------------------------------------------------------
@pytest.mark.parametrize("method", ["RTD1", "Redfield", "Davies", "NEGF"])
def test_a_problem_solves_as_its_system_does(method):
    dot, leads = _double_dot()
    problem = dot.wire(leads)
    counters = ng.counters_of(leads)
    with _quiet():
        warnings.simplefilter("ignore", DegenerateSubspaceWarning)
        from_problem = ng.solve(problem, method, counters=counters)
        from_system = ng.solve(problem.system(), method, counters=counters)
        np.testing.assert_allclose(
            from_problem.current_array, from_system.current_array, atol=1e-14
        )
        np.testing.assert_allclose(
            from_problem.noise_array, from_system.noise_array, atol=1e-14
        )
        np.testing.assert_allclose(
            from_problem.density, from_system.density, atol=1e-12
        )


def test_the_exact_state_is_formed_when_it_is_read():
    dot, leads = _double_dot()
    result = ng.solve(dot.wire(leads), "NEGF")
    assert not result.state.formed
    result.diagnostics.problems()
    assert not result.state.formed
    assert np.trace(result.density).real == pytest.approx(1.0, abs=1e-12)
    assert result.state.formed
    model = noninteracting.single_particle_model(result.problem)
    np.testing.assert_allclose(
        result.correlation, negf.correlation_matrix(model), atol=1e-14
    )


def test_a_coupling_sweep_takes_a_problem():
    dot, leads = _double_dot()
    problem = dot.wire(leads)
    for method in ("RTD1", "NEGF"):
        swept = ng.solve_coupling_sweep(problem, [0.5, 1.0], method, counting=False)
        direct = ng.solve(problem.with_coupling_scale(0.5), method, counting=False)
        np.testing.assert_allclose(
            swept[0].current_array, direct.current_array, rtol=1e-10
        )


# -- spin--orbit hopping ----------------------------------------------------------
def test_a_spin_matrix_hopping_is_the_operator_it_names():
    rotation = 0.3 * _rotation(0.8, (0.0, 1.0, 0.0))
    dot = ng.Hubbard(sites=("1", "2"), spinful=True, hopping={("1", "2"): rotation})
    space = dot.space()
    direct = np.zeros((space.dim, space.dim), dtype=complex)
    for s, first in enumerate(("up", "dn")):
        for t, second in enumerate(("up", "dn")):
            hop = space.cdag(f"1.{first}") * space.c(f"2.{second}")
            direct = direct + rotation[s, t] * hop.matrix
    direct = direct + direct.conj().T
    np.testing.assert_allclose(dot.hamiltonian(space).matrix, direct, atol=1e-15)


def test_a_rotation_on_an_open_bond_is_a_gauge():
    """With no field anywhere, an SU(2) rotation of one bond is undone by
    rotating the spins of one side, with its spin-isotropic lead, so every
    spin-summed current is unchanged. Parallel fields on both dots are a spin
    axis on each side of the bond, which the rotation turns against each
    other, and then it is physical."""
    counters = None
    results = []
    for field in (0.0, 0.3):
        currents = []
        for rotation in (np.eye(2), _rotation(1.1, (1.0, 1.0, 0.0))):
            dot = ng.Hubbard(
                sites=("1", "2"),
                spinful=True,
                energy={"1": 0.1, "2": -0.1},
                hopping={("1", "2"): 0.2 * rotation},
                zeeman=field,
            )
            leads = [
                ng.Lead(
                    "L", mu=0.3, temperature=0.1, coupling={"1": 0.2}, spinful=True
                ),
                ng.Lead(
                    "R", mu=-0.3, temperature=0.1, coupling={"2": 0.2}, spinful=True
                ),
            ]
            counters = ng.counters_of(leads, spin=False)
            currents.append(
                ng.solve(dot.wire(leads), "NEGF", counters=counters).current["I_L"]
            )
        results.append(currents)
    assert results[0][0] == pytest.approx(results[0][1], rel=1e-12)
    assert abs(results[1][0] - results[1][1]) > 1e-4


def test_a_hopping_matrix_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="2 x 2"):
        ng.Hubbard(sites=("1", "2"), spinful=True, hopping={("1", "2"): np.eye(3)})
    with pytest.raises(ValueError, match="spinless"):
        ng.Hubbard(sites=("1", "2"), hopping={("1", "2"): np.eye(2)}, spinful=False)


# -- the exact scattering matrix ------------------------------------------------------
def _minimal_kitaev(
    t, pair=1.0, gap=1e3, bias=(0.0, 0.0), temperature=0.002, level=(0.0, 0.0)
):
    """Two spinless dots, hopping ``t``, and a large-gap superconductor
    coupled to both, one component per dot, which pairs them with
    ``pair^2 / 2`` [explainer:eq:largegapderived]."""
    channels = (
        Channel("L", bias[0], temperature, {"1": 0.3}),
        Channel("R", bias[1], temperature, {"2": 0.3}),
        SuperconductingChannel(
            ("S.a", "S.b"), 0.0, temperature, ({"1": pair}, {"2": pair}), delta=gap
        ),
    )
    return Problem(
        modes=("1", "2"),
        one_body=np.array([[level[0], t], [t, level[1]]]),
        channels=channels,
    )


@pytest.mark.parametrize(("t", "sign"), [(0.2, +1.0), (0.8, -1.0)])
def test_the_conductance_matrix_is_the_derivative_of_the_exact_current(t, sign):
    """``G_ij = dI_i / dV_j`` against a centred difference of the NEGF current.

    Crossed Andreev reflection (``t < Delta``) makes ``G_LR`` positive, elastic
    cotunnelling (``t > Delta``) negative, as in [Dvir2023].
    """
    step, temperature = 1e-3, 5e-4
    for bias in (0.05, 0.3):

        def current(left, right):
            problem = _minimal_kitaev(t, bias=(left, right), temperature=temperature)
            return ng.solve(problem, "NEGF", counting=False).current["L"]

        nonlocal_ = (current(0.0, bias + step) - current(0.0, bias - step)) / (2 * step)
        local = (current(bias + step, 0.0) - current(bias - step, 0.0)) / (2 * step)
        matrix = ng.scattering_matrix(_minimal_kitaev(t), [bias])
        assert 2 * np.pi * nonlocal_ == pytest.approx(
            matrix.conductance("L", "R")[0], rel=2e-3, abs=1e-6
        )
        assert 2 * np.pi * local == pytest.approx(
            matrix.conductance("L", "L")[0], rel=2e-3
        )
        assert sign * matrix.conductance("L", "R")[0] > 0.0


def test_the_scattering_matrix_is_unitary_below_the_gap_and_absorbs_above():
    problem = _minimal_kitaev(0.4, gap=2.0)
    matrix = ng.scattering_matrix(problem, [0.3, 1.2, 3.0])
    s = matrix.matrix[0]
    tolerance = 1e-13
    np.testing.assert_allclose(s.conj().T @ s, np.eye(4), atol=tolerance)
    absorbed = matrix.absorption(["L", "R"])
    assert abs(absorbed[0]) < tolerance and absorbed[2] > 1e-3


def test_without_superconductors_the_scattering_matrix_is_landauer():
    dot, leads = _double_dot()
    problem = dot.wire(leads)
    model = noninteracting.single_particle_model(problem)
    for energy in (-0.3, 0.05, 0.4):
        matrix = ng.scattering_matrix(problem, [energy])
        np.testing.assert_allclose(
            matrix.block(list(problem.channel_names), list(problem.channel_names))[0],
            model.scattering_matrix(energy),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            matrix.probability(leads[1], leads[0], "he"), 0.0, atol=1e-28
        )


def test_the_greens_function_carries_the_local_density_of_states():
    """``-Im G_jj / pi`` integrates to one per mode; the hole block mirrors it."""
    problem = _minimal_kitaev(0.4, gap=2.0)
    energies = np.linspace(-400.0, 400.0, 400001)
    g = ng.greens_function(problem, energies)
    density = -np.imag(g[:, 0, 0]) / np.pi
    tail = (
        2 * (0.3**2 / 2) / (np.pi * 400.0)
    )  # the Lorentzian weight outside the window
    assert np.trapezoid(density, energies) + tail == pytest.approx(1.0, abs=2e-3)
    mirrored = ng.greens_function(problem, [-0.37])[0]
    assert -np.imag(mirrored[2, 2]) == pytest.approx(
        -np.imag(g[np.argmin(np.abs(energies - 0.37)), 0, 0]), rel=1e-3
    )


@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_a_bound_pole_does_not_broaden_a_coincident_transport_resonance(angle):
    level, width = 10.0, 1e-12
    bright = np.array([np.cos(angle), np.exp(0.71j) * np.sin(angle)])
    modes = ("a", "b")
    coupling = dict(zip(modes, np.sqrt(width) * bright, strict=True))
    channels = [Channel(lead, 0.0, 1.0, coupling) for lead in ("L", "R")]
    problem = Problem(modes, level * np.eye(2), channels)
    energies = [level, level + 0.2]
    matrix = ng.scattering_matrix(problem, energies)
    assert matrix.probability("L", "R")[0] == pytest.approx(1.0, abs=1e-14)
    green = ng.greens_function(problem, energies)
    assert width * (bright.conj() @ green[0, :2, :2] @ bright) == pytest.approx(-1j)
    assert np.isfinite(green).all()
