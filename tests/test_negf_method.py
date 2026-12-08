"""The ``"NEGF"`` method: the adapter from a ``System``, and what it returns.

The exact solver in :mod:`qmeqng.negf` is graded by
``validation/negf/test_negf_solver.py``, and its orientation by every fluxed
case of ``test_negf_orders.py``. What is left is the one piece of code between
it and a ``System``, :mod:`qmeqng.noninteracting`, which a shared convention
error would pass through unseen. So it is graded here against things known
without it: a Lorentzian transmission and a digamma occupation worked out by
hand, the fixtures' own single-particle matrices, and the Gaussian-state
identities its density matrix has to satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import digamma, expit

import qmeqng as ng
from qmeqng import negf
from qmeqng.noninteracting import (
    InteractingSystemError,
    density_matrix,
    single_particle_model,
)

from systems import two_levels

EPSILON, MU, TEMPERATURE = 0.3, -0.1, 0.4
COUPLING = {"L": 0.7 * np.exp(0.4j), "R": 0.5 * np.exp(-1.1j)}


def one_level(potentials=None, temperature=TEMPERATURE, charging=0.0):
    """A spinless level, or a spinful one when there is a charging energy."""
    potentials = potentials or {"L": MU, "R": MU}
    if charging:
        space = ng.FockSpace(["up", "dn"])
        hamiltonian = EPSILON * (space.n("up") + space.n("dn")) + charging * (
            space.n("up") * space.n("dn")
        )
        coupling = {"up": COUPLING["L"], "dn": COUPLING["R"]}
        channels = [ng.Channel("L", mu=MU, temperature=temperature, coupling=coupling)]
        return ng.System.from_hamiltonian(space, hamiltonian, channels)
    space = ng.FockSpace(["a"])
    channels = [
        ng.Channel(
            name, mu=potentials[name], temperature=temperature, coupling={"a": value}
        )
        for name, value in COUPLING.items()
    ]
    return ng.System.from_hamiltonian(space, EPSILON * space.n("a"), channels)


def test_a_single_level_has_the_lorentzian_transmission():
    """``T(E) = Gamma_L Gamma_R / ((E - eps)^2 + Gamma^2 / 4)``, ``Gamma_c = |g_c|^2``.

    This is where the normalisation of the conversion is fixed: the amplitude
    a ``Channel`` is given is the coefficient of ``d^dagger``, and its modulus
    squared is the level width with no factor of ``2 pi`` left over.
    """
    model = single_particle_model(one_level())
    widths = {name: abs(value) ** 2 for name, value in COUPLING.items()}
    total = sum(widths.values())
    for energy in (-0.7, 0.1, 0.3, 0.9):
        scattering = model.scattering_matrix(energy)
        expected = (
            widths["L"] * widths["R"] / ((energy - EPSILON) ** 2 + total**2 / 4.0)
        )
        assert abs(scattering[1, 0]) ** 2 == pytest.approx(expected, rel=1e-13)


def test_a_single_level_in_equilibrium_has_the_digamma_occupation():
    """``n = 1/2 + Im psi(1/2 + (Gamma/2 - i(eps - mu)) / (2 pi T)) / pi``.

    The Lorentzian spectral function integrated against a Fermi function, in
    closed form; it tends to ``1/2 - arctan((eps - mu)/(Gamma/2)) / pi`` as
    ``T -> 0``. It grades :func:`qmeqng.negf.correlation_matrix` and the
    density matrix built from it, tails included.
    """
    result = ng.solve(one_level(), "NEGF")
    total = sum(abs(value) ** 2 for value in COUPLING.values())
    argument = 0.5 + (total / 2.0 - 1j * (EPSILON - MU)) / (2.0 * np.pi * TEMPERATURE)
    expected = 0.5 + np.imag(digamma(argument)) / np.pi
    assert result.populations[1] == pytest.approx(expected, rel=1e-10)
    assert result.current["L"] == pytest.approx(0.0, abs=1e-14)


def test_the_adapter_reads_the_fixtures_own_single_particle_model():
    """The same matrices the fixtures wrote down, read back off the ``System``.

    ``tests/systems.py`` builds each model twice, as a many-body Hamiltonian
    and as the ``h`` and ``g`` it came from, so this compares the adapter
    against an independent statement of the same model -- with a flux, where
    conjugating the couplings would be a time reversal rather than a no-op.
    """
    fixture = two_levels(phases=True)
    model = single_particle_model(fixture.at(0.3))
    np.testing.assert_allclose(model.hamiltonian, fixture.single_particle, atol=1e-13)
    np.testing.assert_allclose(model.couplings, fixture.couplings_at(0.3).T, atol=1e-13)


def test_the_density_matrix_is_the_gaussian_state_of_its_correlations():
    """``tr(rho d_k^dagger d_j) = N_jk``, with unit trace and no negative weight."""
    system = two_levels(phases=True).at(0.8)
    model = single_particle_model(system)
    correlation = negf.correlation_matrix(model)
    density = density_matrix(system, correlation)
    # The Fock basis depends only on the mode count, so unnamed modes address
    # the fixture's own basis by position.
    space = ng.FockSpace([str(mode) for mode in range(model.nstates)])
    for j in range(model.nstates):
        for k in range(model.nstates):
            operator = system.in_eigenbasis(
                space.cdag(str(k)).matrix @ space.c(str(j)).matrix
            )
            assert np.trace(density @ operator) == pytest.approx(
                correlation[j, k], abs=1e-12
            )
    assert np.trace(density).real == pytest.approx(1.0, abs=1e-13)
    assert np.linalg.eigvalsh(density).min() > -1e-13


def test_the_covariance_is_bilinear_in_the_counting_weights():
    """A counter's variance is ``w @ S @ w``, and so is the direct cumulant."""
    system = two_levels(phases=True).at(0.5)
    model = single_particle_model(system)
    covariance = negf.channel_covariance(model)
    for weights in (np.array([1.0, 0.0]), np.array([0.5, -0.5])):
        direct = np.real(negf.cumulants(model, weights, order=2)[2])
        assert weights @ covariance @ weights == pytest.approx(direct, rel=1e-9)


def test_energy_is_conserved_and_heat_is_energy_less_mu_current():
    system = one_level({"L": 0.4, "R": -0.3}, temperature=0.3)
    result = ng.solve(system, "NEGF", energy=True)
    assert sum(result.energy_current.values()) == pytest.approx(0.0, abs=1e-14)
    for index, name in enumerate(system.channel_names):
        assert result.heat_current[name] == pytest.approx(
            result.energy_current[name] - system.mu[index] * result.current[name],
            abs=1e-15,
        )


def test_an_interacting_system_is_refused():
    with pytest.raises(ng.MethodError, match="non-interacting"):
        ng.solve(one_level(charging=0.6), "NEGF")


def test_an_interaction_written_with_a_one_body_shift_is_still_refused():
    """``U (n - 1)^2`` has a quadratic part, and is interacting all the same."""
    space = ng.FockSpace(["up", "dn"])
    number = space.n("up") + space.n("dn")
    shifted = number - 1.0
    hamiltonian = EPSILON * number + 0.6 * shifted * shifted
    channels = [
        ng.Channel("L", mu=MU, temperature=TEMPERATURE, coupling={"up": 0.5, "dn": 0.5})
    ]
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    with pytest.raises(ng.MethodError, match="non-interacting"):
        ng.solve(system, "NEGF")


def test_a_system_without_a_fock_basis_is_refused():
    built = one_level()
    arrays = ng.System(
        energies=built.energies,
        charges=built.charges,
        amplitudes=built.amplitudes,
        mu=built.mu,
        temperature=built.temperature,
        channel_names=built.channel_names,
    )
    with pytest.raises(InteractingSystemError, match="from_hamiltonian"):
        single_particle_model(arrays)


def test_strong_coupling_is_not_flagged_for_an_exact_method():
    """``Gamma / T`` far outside every expansion's domain, and nothing to report.

    The weak-coupling screen is about the method, not the system, so the same
    point flags ``RTD1`` and passes ``NEGF``; the coupling ratio is still
    measured for both.
    """
    system = two_levels(phases=True).at(4.0)
    exact = ng.solve(system, "NEGF")
    approximate = ng.solve(system, "RTD1")
    assert exact.diagnostics.coupling_ratio > 1.0
    assert exact.diagnostics.problems() == []
    assert any("weak-coupling" in line for line in approximate.diagnostics.problems())


@pytest.mark.parametrize(
    "method", ["NEGF", "RTD1", "RTD2", "Redfield", "Davies", "ULE"]
)
def test_a_decoupled_mode_is_refused_the_same_way_by_every_method(method):
    """A mode no channel reaches has an occupation nothing fixes.

    That is a property of the problem, not of the method, so every method --
    the exact one included -- reports it as the same error, which a caller can
    catch once rather than per method.
    """
    space = ng.FockSpace(["a", "b"])
    channels = [
        ng.Channel(name, mu=mu, temperature=TEMPERATURE, coupling={"a": 0.3})
        for name, mu in (("L", 0.2), ("R", -0.2))
    ]
    system = ng.System.from_hamiltonian(
        space, EPSILON * space.n("a") - 0.2 * space.n("b"), channels
    )
    with pytest.raises(ng.StationaryStateError):
        ng.solve(system, method)


def _symmetric_level(width, origin=0.0, bias=0.0, temperature=1.0):
    return ng.Problem(
        modes=("d",),
        one_body=np.diag([origin]),
        channels=tuple(
            ng.Channel(name, origin + shift, temperature, {"d": np.sqrt(width)})
            for name, shift in (("L", bias / 2), ("R", -bias / 2))
        ),
    )


@pytest.mark.parametrize("width", [1e-8, 1e-12])
def test_narrow_level_noise_obeys_equilibrium_fluctuation_dissipation(width):
    # For equal partial widths and width << T, the Lorentzian has area pi*width
    # and f(1-f) = 1/4 at resonance. S = 2*T*dI/dV = width/4 at T = 1.
    noise = ng.solve(_symmetric_level(width), "NEGF").noise["L", "L"]
    step = 1e-4
    current = ng.solve(
        _symmetric_level(width, bias=step), "NEGF", counting=False
    ).current["L"]
    assert noise == pytest.approx(width / 4, rel=2e-8, abs=0)
    assert noise == pytest.approx(2 * current / step, rel=2e-8, abs=0)


def test_energy_origin_preserves_a_weakly_coupled_stationary_state():
    def solve(origin):
        return ng.solve(
            _symmetric_level(2e-12, origin, 0.02, 0.05), "NEGF", counting=False
        )

    base, shifted = solve(0.0), solve(10.0)
    assert shifted.current["L"] == pytest.approx(base.current["L"], rel=1e-11, abs=0)
    np.testing.assert_allclose(shifted.correlation, base.correlation, rtol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e-12])
def test_resonant_scattering_is_independent_of_energy_units(scale):
    problem = _symmetric_level(scale, temperature=scale)
    matrix = ng.scattering_matrix(problem, [0.0, scale])
    np.testing.assert_allclose(matrix.probability("L", "R"), [1.0, 0.5], rtol=1e-13)
    np.testing.assert_allclose(matrix.absorption("L"), 0.0, atol=1e-14)
    np.testing.assert_allclose(scale * ng.greens_function(problem, [0.0])[0, 0, 0], -1j)


@pytest.mark.parametrize("method", ["Davies", "RTD1"])
@pytest.mark.parametrize("weight", [1.0, 1e-6])
def test_first_four_cumulants_of_a_symmetric_sequential_level(method, weight):
    # In the high-bias limit the two alternating hops have equal rate gamma,
    # giving the generating eigenvalue gamma * (exp(i*chi/2) - 1). Use
    # gamma / bias = 1e-11 so the finite-bias RTD memory term is negligible.
    rate = 0.01
    result = ng.solve(
        _symmetric_level(rate, bias=1e9),
        method,
        counters={"left": {"L": weight}},
        cumulant_order=4,
    )
    expected = rate * (weight / 2) ** np.arange(1, 5)
    np.testing.assert_allclose(result.cumulants["left"], expected, rtol=2e-9, atol=0)


@pytest.mark.parametrize("order", [0, 5, 12, 32, 2.5])
@pytest.mark.parametrize("method", ["RTD1", "NEGF"])
def test_unresolved_cumulant_orders_are_refused(method, order):
    with pytest.raises(ng.MethodError, match="integer from 1 to 4"):
        ng.solve(_symmetric_level(0.1), method, cumulant_order=order)


def test_normal_negf_fourth_cumulant_matches_single_level_transfer_probabilities():
    # At each energy the outcomes are -1, 0, +1 with raw moments m3=m1, m4=m2.
    width, bias = 0.3, 0.7

    def fourth(energy):
        transmission = width**2 / (energy**2 + width**2)
        left, right = expit(bias / 2 - energy), expit(-bias / 2 - energy)
        mean = transmission * (left - right)
        second = transmission * (left * (1 - right) + right * (1 - left))
        return (
            second - 4 * mean**2 - 3 * second**2 + 12 * mean**2 * second - 6 * mean**4
        )

    expected = quad(fourth, -np.inf, np.inf, epsabs=1e-12)[0] / (2 * np.pi)
    weight = 1e-6
    result = ng.solve(
        _symmetric_level(width, bias=bias),
        "NEGF",
        counters={"L": {"L": weight}},
        cumulant_order=4,
    )
    assert result.cumulants["L"][3] / weight**4 == pytest.approx(expected, rel=1e-7)
