"""The API contract of ``docs/api.md``, asserted rather than described.

Each of these corresponds to a numbered friction point in QmeQ's API that the
design set out to remove, so each is a promise this package makes and can break.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import qmeqng as ng

from systems import two_levels


@pytest.fixture
def system():
    return two_levels(phases=True).at(0.3)


def test_an_unknown_method_raises_instead_of_falling_back(system):
    """QmeQ warns and substitutes 'Pauli' for an unrecognised kerntype."""
    with pytest.raises(ng.MethodError, match="unknown method"):
        ng.solve(system, "Paulii")
    with pytest.raises(ng.MethodError, match="unknown method"):
        ng.solve(system, "RTD3")


def test_an_unimplemented_order_says_what_would_be_needed():
    with pytest.raises(ng.MethodError, match="closed-form integrals"):
        ng.RTD(order=3)
    with pytest.raises(ng.MethodError, match="unknown coherence mode"):
        ng.RTD(order=2, coherences="mostly")


def test_string_names_are_sugar_for_the_objects(system):
    by_name = ng.solve(system, "RTD2", counting=False)
    by_object = ng.solve(system, ng.RTD(order=2), counting=False)
    assert by_name.current == by_object.current
    assert by_name.method == by_object.method == "RTD2"


def test_solving_does_not_mutate_the_system(system):
    before = (
        system.energies.copy(),
        system.amplitudes.copy(),
        system.mu.copy(),
        system.temperature.copy(),
    )
    ng.solve(system, "RTD2")
    assert np.array_equal(system.energies, before[0])
    assert np.array_equal(system.amplitudes, before[1])
    assert np.array_equal(system.mu, before[2])
    assert np.array_equal(system.temperature, before[3])


def test_the_system_and_the_result_are_frozen(system):
    result = ng.solve(system, "RTD1", counting=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        system.energies = np.zeros(2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.method = "something else"


def test_results_are_keyed_by_name_not_by_integer(system):
    result = ng.solve(system, "RTD1")
    assert set(result.current) == {"c0", "c1"}
    assert set(result.counters) == {"c0", "c1"}
    assert result.noise[("c0", "c1")] == result.noise[("c1", "c0")]
    assert result.current_array.shape == (2,)
    assert result.noise_array.shape == (2, 2)


def test_counters_are_arbitrary_linear_combinations(system):
    """There is no privileged set of counted quantities."""
    result = ng.solve(
        system,
        "RTD1",
        counters={
            "total": {"c0": 1.0, "c1": 1.0},
            "left": {"c0": 1.0},
            "weird": {"c0": 0.25, "c1": -3.0},
        },
    )
    assert set(result.current) == {"total", "left", "weird"}
    # The total charge into the dot vanishes in the stationary state.
    assert abs(result.current["total"]) < 1e-12
    # A weighted counter is exactly that weighting of the channel currents.
    channels = ng.solve(system, "RTD1", counting=False).current
    assert result.current["weird"] == pytest.approx(
        0.25 * channels["c0"] - 3.0 * channels["c1"], rel=1e-10
    )


def test_the_density_matrix_is_a_density_matrix_not_a_packed_vector(system):
    """QmeQ's phi0 is a real packed vector whose layout is documented in a
    module a user has no reason to open."""
    result = ng.solve(system, "RTD1", counting=False)
    assert result.density.shape == (system.n_states,) * 2
    assert result.density.dtype == complex
    assert np.trace(result.density).real == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(result.populations, np.real(np.diag(result.density)))


def test_expectation_accepts_a_fock_basis_operator(system):
    """Rotating into the eigenbasis is the library's job, not the caller's."""
    space = ng.FockSpace(["a", "b"])
    occupation = space.n("a") + space.n("b")
    result = ng.solve(system, "RTD1", counting=False)
    charge = float(np.real(np.sum(system.charges * result.populations)))
    assert result.expectation(occupation) == pytest.approx(charge, abs=1e-10)


def test_an_array_built_system_refuses_a_fock_basis_operator():
    """It has no Fock basis to rotate from, and saying so beats guessing."""
    amplitude = np.zeros((1, 2, 2), dtype=complex)
    amplitude[0, 1, 0] = 0.2
    system = ng.System(
        energies=np.array([0.0, 0.3]),
        charges=np.array([0, 1]),
        amplitudes=amplitude,
        mu=np.array([0.1]),
        temperature=np.array([0.05]),
        channel_names=("only",),
    )
    result = ng.solve(system, "RTD1", counting=False)
    with pytest.raises(ng.SystemError, match="no Fock basis"):
        result.expectation(np.eye(2))


def test_counting_can_be_skipped_and_then_there_is_no_noise(system):
    plain = ng.solve(system, "RTD2", counting=False)
    assert plain.noise is None and plain.noise_array is None
    counted = ng.solve(system, "RTD2", counting=True)
    assert counted.noise is not None
    # The current must not depend on whether noise was asked for.
    assert plain.current["c0"] == pytest.approx(counted.current["c0"], rel=1e-12)


def test_the_result_says_how_many_coherences_it_retained(system):
    assert (
        ng.solve(
            system, ng.RTD(order=2, coherences="eliminate"), counting=False
        ).retained_coherences
        == 0
    )
    assert (
        ng.solve(
            system, ng.RTD(order=2, coherences="keep"), counting=False
        ).retained_coherences
        == 2
    )


def test_redfield_is_a_name_for_a_configuration_not_a_second_implementation(
    system,
):
    named = ng.solve(system, "Redfield", counting=False)
    spelled = ng.solve(system, ng.RTD(order=1, coherences="keep"), counting=False)
    assert named.current["c0"] == pytest.approx(spelled.current["c0"], rel=1e-14)
    assert (named.method, spelled.method) == ("Redfield", "RTD1")


def test_a_non_unique_stationary_state_raises_rather_than_returning_junk():
    """A decoupled sector makes the problem ill-posed, not merely hard."""
    space = ng.FockSpace(["a", "b"])
    hamiltonian = 0.2 * space.n("a") + 0.3 * space.n("b")
    channels = [
        ng.Channel("only", mu=0.0, temperature=0.05, coupling={"a": 0.1}),
    ]
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    from qmeqng.observables import StationaryStateError

    with pytest.raises(StationaryStateError, match="not unique"):
        ng.solve(system, "RTD1", counting=False)


def test_a_degenerate_spectrum_is_told_what_to_do_about_it():
    """The most ordinary model there is: a spinful dot at zero field.

    Deep in the blockade the one-electron doublet is both degenerate *and*
    dynamically isolated -- the level sits far below both chemical potentials,
    so the charge cannot change and the subspace cannot be left. Every method
    refuses it, which is correct, and the bare "not unique" message would send
    the reader hunting for a bug in a model that does not have one.

    The two causes need opposite responses, so the message names both, and
    drops the one about retaining coherences when they were already retained.
    """
    space = ng.FockSpace(["up", "dn"])
    hamiltonian = -1.2 * (space.n("up") + space.n("dn")) + 4.0 * space.n(
        "up"
    ) * space.n("dn")
    channels = [
        ng.Channel(f"{lead}.{spin}", mu=mu, temperature=0.05, coupling={spin: 0.1})
        for lead, mu in (("L", +0.15), ("R", -0.15))
        for spin in ("up", "dn")
    ]
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    from qmeqng.observables import StationaryStateError

    with pytest.raises(StationaryStateError) as dropped:
        ng.solve(system, ng.RTD(order=1, coherences="eliminate"), counting=False)
    assert "Redfield" in str(dropped.value)
    assert "dynamically isolated" in str(dropped.value)

    for method in ("Redfield", ng.RTD(order=1)):
        with pytest.raises(StationaryStateError) as retained:
            ng.solve(system, method, counting=False)
        # Retaining them was the other branch's advice and it is not this one's.
        assert "Redfield" not in str(retained.value)
        assert "dynamically isolated" in str(retained.value)


def test_the_public_names_are_the_documented_ones():
    for name in (
        "Channel",
        "Davies",
        "FockSpace",
        "Hubbard",
        "Kernel",
        "Lead",
        "MethodError",
        "Operator",
        "PairBasis",
        "RTD",
        "Redfield",
        "Result",
        "System",
        "SystemError",
        "ULE",
        "biased",
        "channels_of",
        "counters_of",
        "dark_mode_number",
        "solve",
        "spin_orbital_names",
    ):
        assert hasattr(ng, name), name
    assert sorted(ng.__all__) == sorted(set(ng.__all__))


def test_the_module_and_the_function_named_solve_do_not_collide():
    """A package exporting ``solve`` must not also have a ``solve`` submodule:
    monkeypatching one would silently set an attribute on the other."""
    from qmeqng import methods

    assert ng.solve is methods.solve
    assert not hasattr(ng.solve, "__path__")
