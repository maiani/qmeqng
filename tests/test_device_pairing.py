"""A pairing term on the device, as a problem states it, and its three Hamiltonians.

A :class:`~qmeqng.problem.Problem` holds its Hamiltonian as terms on a
:class:`~qmeqng.fockspace.SingleParticleBasis`: the one-body ``h``, the pairing
``Delta``, the interaction ``V``. Three functions give it back: the quadratic
part as the Bogoliubov--de Gennes matrix on the single-particle basis, and the
interaction and the whole as operators on the Fock space. The quadratic part
is fixed by one identity,

    sum h_pq d^dag_p d_q + (1/2) sum (Delta_pq d^dag_p d^dag_q + h.c.)
        = (1/2) Psi^dag H_BdG Psi + (1/2) tr h,

which is checked here on the Fock space itself, with the Nambu spinor built from
its operators. Then the physics. The large-gap limit of a superconducting lead
is exactly a pairing term [explainer:eq:largegapderived], so a problem that
states the term and one that carries the lead converge as ``1/|Delta|``, both
through ``solve``. And ``"NEGF"`` reads the pairing from a problem and from a
system alike.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import nambu
from qmeqng.fockspace import (
    FockSpace,
    FockSpaceError,
    SingleParticleBasis,
    bdg_hamiltonian,
)
from qmeqng.problem import Problem, interaction_operator, quadratic_operator
from qmeqng.system import (
    Channel,
    DegenerateSubspaceWarning,
    SuperconductingChannel,
    SystemError,
)

RNG_SEED = 20260925


def _hermitian(rng, n, scale=1.0):
    matrix = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return scale * 0.5 * (matrix + matrix.conj().T)


def _antisymmetric(rng, n, scale=1.0):
    matrix = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return scale * 0.5 * (matrix - matrix.T)


def _normal_channels(modes, rng, scale=0.3):
    return tuple(
        Channel(
            f"{lead}{index}",
            mu=mu,
            temperature=temperature,
            coupling={
                mode: scale * complex(rng.normal(), rng.normal()) for mode in modes
            },
        )
        for index, (lead, mu, temperature) in enumerate(
            (("L", 0.4, 0.2), ("R", -0.3, 0.15))
        )
    )


# -- the single-particle basis ----------------------------------------------
def test_the_fock_space_is_built_on_the_single_particle_basis():
    basis = SingleParticleBasis(["a", "b", "c"])
    space = FockSpace(basis)
    assert space.basis is basis and space.modes == basis.modes
    assert FockSpace(["a", "b", "c"]).basis == basis
    assert [space.position(mode) for mode in basis] == [0, 1, 2]
    assert basis.matrix({("a", "c"): 2.0, ("c", "a"): 3.0})[
        [0, 2], [2, 0]
    ].tolist() == [2.0, 3.0]
    with pytest.raises(FockSpaceError, match="unknown mode"):
        basis.position("d")
    with pytest.raises(FockSpaceError, match="unique"):
        SingleParticleBasis(["a", "a"])


def test_a_problem_carries_its_single_particle_basis():
    rng = np.random.default_rng(RNG_SEED)
    problem = Problem(
        modes=("x", "y"),
        one_body=_hermitian(rng, 2),
        channels=_normal_channels(("x", "y"), rng),
    )
    assert problem.basis == SingleParticleBasis(["x", "y"])
    assert problem.space().basis == problem.basis


# -- the three Hamiltonians -------------------------------------------------
def _nambu_spinor(space):
    """``Psi = (d_1 .. d_n, d_1^dag .. d_n^dag)`` as Fock-space matrices."""
    annihilation = [space.c(mode).matrix for mode in space.modes]
    return annihilation + [matrix.conj().T for matrix in annihilation]


def test_the_quadratic_part_is_the_bdg_matrix():
    """``(1/2) Psi^dag H Psi + (1/2) tr h`` is the Fock-space quadratic part,
    for a complex ``h`` and a complex pairing on three modes."""
    rng = np.random.default_rng(RNG_SEED + 1)
    modes = ("a", "b", "c")
    h, delta = _hermitian(rng, 3), _antisymmetric(rng, 3, 0.4)
    problem = Problem(
        modes=modes,
        one_body=h,
        channels=_normal_channels(modes, rng),
        device_pairing=delta,
        offset=0.7,
    )
    bdg = problem.single_particle_hamiltonian()
    assert bdg.shape == (6, 6)
    np.testing.assert_allclose(bdg, bdg.conj().T, atol=1e-15)
    np.testing.assert_allclose(bdg, bdg_hamiltonian(h, delta), atol=0.0)

    space = problem.space()
    spinor = _nambu_spinor(space)
    from_bdg = (
        0.7 * np.eye(space.dim)
        + 0.5 * np.trace(h) * np.eye(space.dim)
        + 0.5
        * sum(
            bdg[a, b] * spinor[a].conj().T @ spinor[b]
            for a in range(6)
            for b in range(6)
        )
    )
    quadratic = quadratic_operator(space, problem.one_body, 0.7, problem.device_pairing)
    np.testing.assert_allclose(quadratic.matrix, from_bdg, atol=1e-13)
    # Without an interaction the whole Hamiltonian is the quadratic part.
    np.testing.assert_allclose(problem.hamiltonian(space).matrix, from_bdg, atol=1e-13)
    assert np.abs(problem.interaction_hamiltonian(space).matrix).max() == 0.0


def test_the_whole_is_the_quadratic_part_plus_the_interaction():
    rng = np.random.default_rng(RNG_SEED + 2)
    modes = ("up", "dn")
    delta = np.array([[0.0, 0.3 * np.exp(0.5j)], [-0.3 * np.exp(0.5j), 0.0]])
    problem = Problem(
        modes=modes,
        one_body=np.diag([0.2, -0.1]).astype(complex),
        channels=_normal_channels(modes, rng),
        device_pairing=delta,
        two_body={("up", "dn", "dn", "up"): 1.3},
    )
    space = problem.space()
    interaction = problem.interaction_hamiltonian(space)
    np.testing.assert_allclose(
        interaction.matrix,
        1.3 * (space.n("up") * space.n("dn")).matrix,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        interaction.matrix,
        interaction_operator(space, problem.two_body).matrix,
        atol=0.0,
    )
    quadratic = quadratic_operator(space, problem.one_body, 0.0, problem.device_pairing)
    np.testing.assert_allclose(
        problem.hamiltonian(space).matrix,
        quadratic.matrix + interaction.matrix,
        atol=1e-15,
    )
    pairing_term = delta[0, 1] * (space.cdag("up") * space.cdag("dn"))
    expected = (
        0.2 * space.n("up")
        - 0.1 * space.n("dn")
        + pairing_term
        + pairing_term.dag()
        + 1.3 * space.n("up") * space.n("dn")
    )
    np.testing.assert_allclose(
        problem.hamiltonian(space).matrix, expected.matrix, atol=1e-15
    )


# -- the pairing a problem accepts ------------------------------------------
@pytest.mark.parametrize(
    "pairing, message",
    [
        (np.ones((2, 2)), "antisymmetric"),
        (np.zeros((3, 3)), r"must be \(2, 2\)"),
        (np.array([[0.0, np.inf], [-np.inf, 0.0]]), "finite"),
    ],
)
def test_a_pairing_that_means_nothing_is_refused(pairing, message):
    rng = np.random.default_rng(RNG_SEED + 3)
    with pytest.raises(SystemError, match=message):
        Problem(
            modes=("a", "b"),
            one_body=np.zeros((2, 2)),
            channels=_normal_channels(("a", "b"), rng),
            device_pairing=pairing,
        )


def test_no_pairing_is_the_number_conserving_problem():
    rng = np.random.default_rng(RNG_SEED + 4)
    channels = _normal_channels(("a", "b"), rng)
    levels = np.diag([0.1, 0.4]).astype(complex)
    plain = Problem(modes=("a", "b"), one_body=levels, channels=channels)
    zero = Problem(
        modes=("a", "b"),
        one_body=levels,
        channels=channels,
        device_pairing=np.zeros((2, 2)),
    )
    assert zero.device_pairing is None and zero.conserves_charge
    assert plain.system().sectors.symmetry == "charge"
    np.testing.assert_allclose(
        zero.hamiltonian().matrix, plain.hamiltonian().matrix, atol=0.0
    )


# -- solving a paired problem -----------------------------------------------
def _paired_orbital(scale=0.05, pairing=0.25 * np.exp(0.4j), interaction=None):
    """One spinful orbital with a pairing term, a field and two normal leads."""
    modes = ("up", "dn")
    delta = np.array([[0.0, pairing], [-pairing, 0.0]])
    channels = tuple(
        Channel(
            f"{lead}.{spin}",
            mu=mu,
            temperature=temperature,
            coupling={spin: np.sqrt(scale) * amplitude},
        )
        for lead, mu, temperature, amplitudes in (
            ("L", 0.6, 0.3, {"up": 0.9, "dn": 0.7 * np.exp(0.3j)}),
            ("R", -0.4, 0.25, {"up": 0.5 * np.exp(-0.2j), "dn": 0.8}),
        )
        for spin, amplitude in amplitudes.items()
    )
    return Problem(
        modes=modes,
        one_body=np.diag([0.4, 0.2]).astype(complex),
        channels=channels,
        device_pairing=delta,
        two_body=interaction or {},
    )


def test_a_paired_problem_builds_a_parity_system():
    problem = _paired_orbital()
    assert not problem.conserves_charge
    system = problem.system()
    assert system.sectors.symmetry == "parity" and system.charges is None
    for method in ("RTD1", "Redfield"):
        np.testing.assert_allclose(
            ng.solve(problem, method).current_array,
            ng.solve(system, method).current_array,
            rtol=1e-12,
            atol=0.0,
        )


def test_negf_solves_a_paired_problem_exactly():
    """From the problem's terms with no Fock space, from its system by reading
    the pairing off the Fock basis, and on the arrays directly: one answer."""
    problem = _paired_orbital()
    from_terms = ng.solve(problem, "NEGF")
    from_system = ng.solve(problem.system(), "NEGF")
    model = nambu.NambuModel(
        problem.one_body,
        problem.couplings.T,
        problem.mu,
        problem.temperature,
        np.zeros((4, 4)),
        np.zeros(4),
        device_pairing=problem.device_pairing,
    )
    currents, _ = nambu.stationary(model)
    np.testing.assert_allclose(from_terms.current_array, currents, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        from_system.current_array, currents, rtol=1e-10, atol=1e-16
    )
    np.testing.assert_allclose(
        from_system.noise_array,
        from_terms.noise_array,
        rtol=1e-8,
        atol=1e-16,
    )
    assert abs(from_terms.current_array.sum()) > 1e-3 * np.abs(currents).max()
    np.testing.assert_allclose(
        from_terms.density,
        from_system.density,
        atol=1e-10,
    )
    # Every same-parity coherence is in the exact state, as Redfield keeps them.
    kept = ng.solve(problem, "Redfield", counting=False).retained_coherences
    assert (
        from_terms.retained_coherences == from_system.retained_coherences == kept == 4
    )


def test_the_first_order_methods_converge_to_negf_on_a_paired_problem():
    """``Gamma^2``, as ``tests/test_parity_sectors.py`` finds for a system."""
    scales = np.array([0.02, 0.01, 0.005, 0.0025])
    errors = []
    for scale in scales:
        problem = _paired_orbital(scale)
        exact = ng.solve(problem, "NEGF").current_array
        errors.append(np.abs(ng.solve(problem, "Redfield").current_array - exact).max())
    order = np.polyfit(np.log(scales), np.log(errors), 1)[0]
    assert 1.8 < order < 2.3, order


def test_an_interacting_paired_problem_is_solved_by_the_kernels_alone():
    problem = _paired_orbital(interaction={("up", "dn", "dn", "up"): 1.5})
    assert not problem.quadratic
    result = ng.solve(problem, "Redfield")
    assert np.all(np.isfinite(result.current_array))
    with pytest.raises(ng.MethodError, match="non-interacting"):
        ng.solve(problem, "NEGF")
    with pytest.raises(ng.MethodError, match="pairs electrons"):
        ng.solve(problem, "RTD2")


def test_a_large_gap_lead_is_a_pairing_term_through_solve():
    """[explainer:eq:largegapderived]: a superconductor coupled with amplitudes
    ``g_up, g_dn`` leaves ``Delta_d = -(1/2) e^{i phi} (g_up g_dn^T - g_dn g_up^T)``
    on the device as its gap grows. Two orbitals, complex couplings, a normal
    lead; the difference falls as ``1/|Delta|``."""
    rng = np.random.default_rng(RNG_SEED + 5)
    modes = ("1", "2")
    h = _hermitian(rng, 2, 0.4)
    phase = 0.8
    g_up = {"1": 0.5 * np.exp(0.3j), "2": 0.2}
    g_dn = {"1": -0.3, "2": 0.4 * np.exp(-0.6j)}
    normal = tuple(
        Channel(
            name,
            mu=mu,
            temperature=temperature,
            coupling={
                mode: 0.4 * complex(rng.normal(), rng.normal()) for mode in modes
            },
        )
        for name, mu, temperature in (("N1", 0.3, 0.1), ("N2", -0.1, 0.07))
    )
    basis = SingleParticleBasis(modes)
    up = np.array([g_up.get(mode, 0.0) for mode in basis], dtype=complex)
    dn = np.array([g_dn.get(mode, 0.0) for mode in basis], dtype=complex)
    projector = np.outer(up, dn) - np.outer(dn, up)
    static = Problem(
        modes=modes,
        one_body=h,
        channels=normal,
        device_pairing=-0.5 * np.exp(1j * phase) * projector,
    )
    reference = ng.solve(static, "NEGF", counting=False).current_array

    errors = []
    for gap in (1e3, 1e4):
        lead = SuperconductingChannel(
            ("S.a", "S.b"),
            mu=0.0,
            temperature=0.05,
            coupling=(g_up, g_dn),
            delta=gap * np.exp(1j * phase),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DegenerateSubspaceWarning)
            problem = Problem(modes=modes, one_body=h, channels=normal + (lead,))
        currents = ng.solve(problem, "NEGF", counting=False).current_array
        errors.append(
            max(
                np.abs(currents[:2] - reference).max(),
                abs(currents[2:].sum() + reference.sum()),
            )
        )
    assert errors[1] < 1e-4
    assert 8.0 < errors[0] / errors[1] < 12.0


def test_a_paired_device_beside_a_superconductor_at_another_potential_is_refused():
    """The device pairing is static in the frame of a superconductor at
    ``mu = 0``; a superconducting channel at ``mu = 0.2`` winds against it."""
    problem = _paired_orbital()
    lead = SuperconductingChannel(
        ("S.up", "S.dn"),
        mu=0.2,
        temperature=0.1,
        coupling=({"up": 0.1}, {"dn": 0.1}),
        delta=1.0,
    )
    shifted = Problem(
        modes=problem.modes,
        one_body=problem.one_body,
        channels=problem.channels + (lead,),
        device_pairing=problem.device_pairing,
    )
    with pytest.raises(ng.MethodError, match="winds against it"):
        ng.solve(shifted, "NEGF", counting=False)


@pytest.mark.parametrize("use_system", [False, True])
def test_device_pairing_prevents_inferring_a_superconducting_lead_count(use_system):
    lead = SuperconductingChannel(
        ("S.up", "S.dn"),
        mu=0,
        temperature=0.2,
        coupling=({"up": 0.5}, {"dn": 0.5}),
        delta=1j,
    )
    dot = Problem(
        modes=("up", "dn"),
        one_body=np.diag([0.2, 0.2]),
        channels=(lead,),
        device_pairing=np.array([[0, 0.5], [-0.5, 0]]),
    )
    source = dot.system() if use_system else dot
    counters = {"S": {"S.up": 1, "S.dn": 1}}
    current = ng.solve(source, "NEGF", counters=counters, counting=False).current["S"]
    assert abs(current) > 0.1
    for options in ({"counting": True}, {"counting": False, "cumulant_order": 1}):
        with pytest.raises(ng.MethodError, match="device pairing exchanges charge"):
            ng.solve(source, "NEGF", counters=counters, **options)
