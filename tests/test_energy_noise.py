"""Energy and heat noise, and the fluctuation--dissipation theorem they obey.

Every covariance here is the analytic second cumulant of a tilted generator:
the moment formula of :func:`qmeqng.observables.cumulants`, with the moments of
the tilt. For energy the tilt weights each first-order entry by the energy its
line carried, which one line pins at the pair-energy difference
[explainer:eq:heatfirstweight, eq:pinnedmoments]: no bandwidth enters, so the
result is cutoff free by construction. The first test pins the Cauchy
extraction of higher cumulants to the same formula.

Two independent checks grade it. The exact non-interacting solution, whose
counting field weights each transfer by ``a + b E`` energy by energy, fixes the
*order*: a first-order kernel's covariances must approach it as ``Gamma^2``.
And the fluctuation--dissipation theorem fixes the *structure* at any ``U``:
at equilibrium ``S_NN = 2T dI/dmu``, ``S_NQ = 2T^2 dI/dT`` and
``S_QQ = 2T^2 dJ_Q/dT``, lead by lead.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import observables

from systems import degenerate_pair, single_level, spin_blockade, two_levels

SCALES = np.array([0.02, 0.01, 0.005, 0.0025])
PAIRS = [("N", "N"), ("N", "E"), ("N", "Q"), ("E", "E"), ("E", "Q"), ("Q", "Q")]


def covariances(result, name):
    """The six covariances of one counter, as ``(N, E, Q)`` pairs."""
    noise = result.noise[(name, name)]
    return np.array(
        [
            noise,
            result.charge_energy_noise[(name, name)],
            result.charge_heat_noise[(name, name)],
            result.energy_noise[(name, name)],
            _energy_heat(result, name),
            result.heat_noise[(name, name)],
        ]
    )


def _energy_heat(result, name):
    """``S_EQ`` from ``Q = E - mu N``: ``S_EE - mu S_EN``."""
    index = result.system.channel_names.index(name)
    mu = result.system.mu[index]
    return (
        result.energy_noise[(name, name)]
        - mu * result.charge_energy_noise[(name, name)]
    )


def test_the_eigenvalue_engine_is_the_analytic_second_cumulant():
    """The Cauchy extraction and the moment formula agree to roundoff.

    At second order, with a flux, and with the exactly degenerate coherences
    that ``coherences="auto"`` retains -- the cases where the memory term and
    the reduction both matter.
    """
    captured = {}
    original = observables.cumulants

    def spy(kernel, generator, state, weights):
        captured["kernel"] = kernel
        return original(kernel, generator, state, weights)

    observables.cumulants = spy
    try:
        for system in (
            two_levels(phases=True).at(0.05),
            degenerate_pair(0.0, phases=True).at(0.03),
        ):
            result = ng.solve(system, "RTD2")
            name = system.channel_names[0]
            weights = np.eye(system.n_channels)[0]
            first, second = observables.counting_cumulants(
                observables.charge_tilt(captured["kernel"], weights), 2
            )
            assert first == pytest.approx(result.current[name], rel=1e-12)
            assert second == pytest.approx(result.noise[(name, name)], rel=1e-12)
    finally:
        observables.cumulants = original


# The exact reference depends only on the model and the coupling, and three
# methods are graded against the same one.
_EXACT: dict[tuple[int, float], ng.Result] = {}


def _exact(model, scale):
    key = (id(model), float(scale))
    if key not in _EXACT:
        _EXACT[key] = ng.solve(model.at(scale), "NEGF", energy=True)
    return _EXACT[key]


@pytest.mark.parametrize(
    "method",
    ["RTD1", ng.Davies(lamb_shift="none"), ng.ULE(lamb_shift="none")],
    ids=["rtd1", "davies", "ule"],
)
@pytest.mark.parametrize(
    "model", [single_level(), two_levels(phases=True)], ids=["single", "flux"]
)
def test_first_order_energy_and_heat_noise_is_second_order_accurate(method, model):
    """Every covariance of ``N``, ``E`` and ``Q`` against the exact one.

    ``Gamma^2``, the order of a first-order kernel's error, for the charge,
    energy and heat noise and all three cross terms.
    """
    errors = []
    for scale in SCALES:
        system = model.at(scale)
        name = system.channel_names[0]
        approximate = ng.solve(system, method, energy=True)
        errors.append(
            np.abs(
                covariances(approximate, name) - covariances(_exact(model, scale), name)
            )
        )
    errors = np.array(errors)
    for column, pair in enumerate(PAIRS):
        order = np.polyfit(np.log(SCALES), np.log(errors[:, column]), 1)[0]
        assert 1.85 < order < 2.25, f"{pair}: order {order:.2f}"


def fluctuation_dissipation(system, method, step=1e-4):
    """``(noise, 2T x response)`` for ``NN``, ``NQ`` and ``QQ`` at lead 0."""
    temperature = system.temperature[0]
    name = system.channel_names[0]

    def at(dmu=0.0, dtemperature=0.0):
        mu = system.mu.copy()
        mu[0] += dmu
        temperatures = system.temperature.copy()
        temperatures[0] += dtemperature
        return ng.solve(
            replace(system, mu=mu, temperature=temperatures),
            method,
            energy=True,
            counting=False,
        )

    def derivative(quantity, **shift):
        ((key, value),) = shift.items()
        plus, minus = at(**{key: value}), at(**{key: -value})
        return (quantity(plus) - quantity(minus)) / (2.0 * value)

    def charge(result):
        return result.current[name]

    def heat(result):
        return result.heat_current[name]

    result = ng.solve(system, method, energy=True)
    return [
        (result.noise[(name, name)], 2.0 * temperature * derivative(charge, dmu=step)),
        (
            result.charge_heat_noise[(name, name)],
            2.0 * temperature**2 * derivative(charge, dtemperature=step),
        ),
        (
            result.heat_noise[(name, name)],
            2.0 * temperature**2 * derivative(heat, dtemperature=step),
        ),
    ]


@pytest.mark.parametrize(
    "method",
    ["NEGF", "RTD1", ng.Davies(lamb_shift="none")],
    ids=["negf", "rtd1", "davies"],
)
def test_the_fluctuation_dissipation_theorem_holds_exactly(method):
    """Charge, charge--heat and heat, at equilibrium with a flux.

    Exact for these three, to the difference quotient's own ``O(h^2)``: the
    first-order kernels obey local detailed balance at the pinned transition
    energies, so their equilibrium noise is ``2T`` times their own response,
    whether or not either is accurate.
    """
    system = two_levels(phases=True, bias=0.0).at(0.02)
    for noise, response in fluctuation_dissipation(system, method):
        assert noise == pytest.approx(response, rel=1e-6)


def test_the_ule_breaks_the_fluctuation_dissipation_theorem_beyond_its_order():
    """The geometric-mean closure breaks detailed balance, by ``O(Gamma)``.

    Relative to the noise, the violation shrinks with the coupling -- it is
    beyond the order the closure claims, the same shape as its Onsager
    violation -- and it is not zero, so the test above is not vacuous.
    """
    violations = []
    for scale in (0.02, 0.005):
        system = two_levels(phases=True, bias=0.0).at(scale)
        pairs = fluctuation_dissipation(system, ng.ULE(lamb_shift="none"))
        violations.append(max(abs(n - r) / abs(r) for n, r in pairs))
    assert violations[0] > 1e-4
    assert violations[1] < 0.5 * violations[0]


def test_the_heat_noise_is_the_energy_noise_less_mu_times_the_charge():
    """``S_QQ = S_EE - 2 mu S_NE + mu^2 S_NN``, a linear identity of the tilt."""
    system = two_levels(phases=True).at(0.02)
    name = system.channel_names[0]
    mu = system.mu[0]
    for method in ("RTD1", "NEGF"):
        r = ng.solve(system, method, energy=True)
        expected = (
            r.energy_noise[(name, name)]
            - 2.0 * mu * r.charge_energy_noise[(name, name)]
            + mu**2 * r.noise[(name, name)]
        )
        assert r.heat_noise[(name, name)] == pytest.approx(expected, rel=1e-9)


def _unshared_chain(scale, mu=(0.6, -0.6), temperatures=(0.5, 0.5)):
    """Three levels with a flux; lead L on levels 0 and 1, lead R on 2 only.

    No level couples to both leads, so the contact term vanishes as an
    operator [explainer:eq:contactoperator] and the second-order energy
    counting field is the device-energy one.
    """
    from test_energy_transport import _chain, _chain_system

    single_particle, coupling, _, _ = _chain(True)
    coupling = coupling.copy()
    coupling[1, 1] = 0.0
    return _chain_system(
        single_particle, coupling, np.array(mu), np.array(temperatures), scale
    )


def _thermally_biased(scale):
    return replace(two_levels(phases=True).at(scale), temperature=np.array([0.7, 0.35]))


def _interacting_double_dot(scale):
    """Two levels at ``U = 3``, a flux, and both leads on both levels."""
    space = ng.FockSpace(["a", "b"])
    hamiltonian = (
        0.2 * space.n("a")
        - 0.35 * space.n("b")
        + 0.28 * (space.transfer("a", "b") + space.transfer("b", "a"))
        + 3.0 * space.n("a") * space.n("b")
    )
    couplings = (
        {"a": 0.31, "b": 0.17 * np.exp(0.8j)},
        {"a": 0.13 * np.exp(-0.5j), "b": 0.27},
    )
    channels = [
        ng.Channel(
            name,
            mu=0.0,
            temperature=0.25,
            coupling={mode: np.sqrt(scale) * value for mode, value in coupling.items()},
        )
        for name, coupling in zip(("L", "R"), couplings)
    ]
    return ng.System.from_hamiltonian(space, hamiltonian, channels)


# U = 0, so graded against the exact solution. Every model but the first has a
# level coupled to both leads, where the contact term enters the noise.
EXACT_MODELS = {
    "no shared level": _unshared_chain,
    "shared level, flux": lambda scale: two_levels(phases=True).at(scale),
    "shared level, thermal bias": _thermally_biased,
    "shared level, degenerate": lambda scale: degenerate_pair(0.0, phases=True).at(
        scale
    ),
}


@pytest.mark.parametrize("build", EXACT_MODELS.values(), ids=EXACT_MODELS.keys())
def test_second_order_energy_and_heat_noise_is_third_order_accurate(build):
    """``Gamma^3`` for all six covariances of ``N``, ``E`` and ``Q``.

    The device energy is counted at the vertices by discrete eigenenergy
    changes [explainer:eq:deviceenergytilt] and the contact term by its
    composite line [explainer:eq:contactmoments], so no bandwidth enters.
    """
    errors = []
    for scale in SCALES:
        system = build(scale)
        approximate = ng.solve(system, "RTD2", energy=True)
        exact = ng.solve(system, "NEGF", energy=True)
        name = system.channel_names[0]
        reference = covariances(exact, name)
        error = np.abs(covariances(approximate, name) - reference)
        errors.append(error)
        if scale == SCALES[-1]:
            # A convergence exponent does not bound its coefficient. Require a
            # useful weak-coupling approximation, including the mixed moments.
            np.testing.assert_array_less(error, 0.01 * np.abs(reference) + 1e-14)
    errors = np.array(errors)
    for column, pair in enumerate(PAIRS):
        order = np.polyfit(np.log(SCALES), np.log(errors[:, column]), 1)[0]
        assert 2.85 < order < 3.2, f"{pair}: order {order:.2f}"


EQUILIBRIUM_MODELS = {
    "no shared level": lambda scale: _unshared_chain(scale, mu=(0.1, 0.1)),
    "shared level": lambda scale: two_levels(phases=True, bias=0.0).at(scale),
    "shared level, U = 3": _interacting_double_dot,
}


@pytest.mark.parametrize(
    "build", EQUILIBRIUM_MODELS.values(), ids=EQUILIBRIUM_MODELS.keys()
)
def test_the_second_order_fdt_holds_to_the_order_of_the_kernel(build):
    """At ``RTD2`` the theorem holds for heat to ``O(Gamma^2)`` relative.

    A truncated kernel need not obey it exactly, and ``RTD2`` does not: its
    charge noise, which no energy counting field touches, misses at the same
    relative order. What is asserted is that the charge--heat and heat noise
    miss by that order, at any interaction, and that the miss is small.
    """
    relative = []
    for scale in (0.02, 0.005):
        pairs = fluctuation_dissipation(build(scale), "RTD2")
        relative.append([abs(n - r) / abs(r) for n, r in pairs[1:]])
    relative = np.array(relative)
    assert np.all(relative[0] < 1e-3), relative[0]
    orders = np.log(relative[0] / relative[1]) / np.log(4.0)
    assert np.all((1.8 < orders) & (orders < 2.2)), orders


def test_the_contact_moment_traces_to_the_contact_current():
    """``Tr M_C rho`` is the contact current, on every population.

    The composite line [explainer:eq:compositeline] and the Langreth
    derivation of the mean [explainer:eq:contactcomplex] are independent, and
    agree exactly wherever the vertex placement is exact. With no shared level
    the contact term vanishes as an operator, and so do its moments.
    """
    from qmeqng.kernel import PairBasis
    from qmeqng.observables import _contact_energy_currents
    from qmeqng.rtd.contact import contact_moments

    system = _thermally_biased(0.1)
    basis = PairBasis.from_charges(system.charges)
    moments = contact_moments(system, basis)
    trace = np.zeros(basis.size)
    trace[basis.populations] = 1.0
    for state in range(system.n_states):
        density = np.zeros((system.n_states, system.n_states))
        density[state, state] = 1.0
        expected = _contact_energy_currents(density, system)
        traced = [trace @ moments.first[c][:, state] for c in range(system.n_channels)]
        np.testing.assert_allclose(traced, expected, atol=1e-15)

    unshared = _unshared_chain(0.1)
    empty = contact_moments(unshared, PairBasis.from_charges(unshared.charges))
    assert not np.any(empty.first) and not np.any(empty.second)
    assert not np.any(empty.contact_dz_trace)


def test_the_contact_moments_carry_no_band_edge(monkeypatch):
    """Shifting every occupation's principal value by a common ``ln D`` changes nothing.

    It enters both vertex orderings of a composite line with opposite signs
    [explainer:eq:contactmarkov], at any thermal bias.
    """
    from qmeqng.kernel import PairBasis
    from qmeqng.rtd import contact

    system = replace(
        _interacting_double_dot(0.05),
        temperature=np.array([0.3, 0.2]),
        mu=np.array([0.4, -0.4]),
    )
    basis = PairBasis.from_charges(system.charges)
    reference = contact.contact_moments(system, basis)
    original = contact._principal_value
    monkeypatch.setattr(
        contact,
        "_principal_value",
        lambda *args: original(*args) - 4.2,
    )
    shifted = contact.contact_moments(system, basis)
    for field in ("first", "charge_energy", "second"):
        difference = getattr(shifted, field) - getattr(reference, field)
        assert (
            np.abs(difference).max() < 1e-14 * np.abs(getattr(reference, field)).max()
        )


@pytest.mark.parametrize(
    "setting,value", [("_REACH", 90.0), ("_EPSABS", 1e-16), ("_EPSREL", 1e-13)]
)
def test_contact_quadrature_refinement_preserves_each_moment(
    setting, value, monkeypatch
):
    """Refining the product integral and free-contact noise preserves the blocks.

    The interacting, complex-amplitude fixture has unequal lead temperatures.
    Each call builds fresh caches; the comparison covers the first moment and
    both mixed and energy second moments, not only their stationary traces.
    """
    from qmeqng.kernel import PairBasis
    from qmeqng.rtd import contact

    system = replace(
        _interacting_double_dot(0.05),
        temperature=np.array([0.3, 0.2]),
        mu=np.array([0.4, -0.4]),
    )
    basis = PairBasis.from_charges(system.charges)
    reference = contact.contact_moments(system, basis)
    monkeypatch.setattr(contact, setting, value)
    refined = contact.contact_moments(system, basis)
    for field in ("first", "charge_energy", "second"):
        np.testing.assert_allclose(
            getattr(refined, field),
            getattr(reference, field),
            rtol=1e-9,
            atol=1e-14,
            err_msg=f"{setting}: {field}",
        )


# The population-only first-order closure: spin blockade has spin pairs split by
# about Gamma, which the default retains, and a retained *split* pair's line
# energy is pinned at the cut, so the lead symmetry then holds only to O(dE)
# (docs/derivations.md §4.12).
@pytest.mark.parametrize(
    "method",
    [ng.RTD(order=1, coherences="eliminate"), ng.Davies(lamb_shift="none")],
    ids=["rtd1", "davies"],
)
def test_the_energy_covariances_are_the_same_at_both_leads(method):
    """``S_{N_L E_L} = S_{N_R E_R}`` and ``S_{E_L E_L} = S_{E_R E_R}``, exactly.

    Charge and dot energy are bounded, so the two leads' transfers differ by a
    total derivative. Counted per lead, over both spin channels, in spin
    blockade under a bias, where several relaxation eigenvalues lie close to
    zero and a counting contour of fixed radius changes eigenvalue branch.
    """
    system = spin_blockade()
    counters = {lead: {f"{lead}.up": 1.0, f"{lead}.dn": 1.0} for lead in ("L", "R")}
    result = ng.solve(system, method, counters=counters, energy=True)
    mu = {
        "L": system.mu[system.channel_names.index("L.up")],
        "R": system.mu[system.channel_names.index("R.up")],
    }
    charge_energy = {
        lead: result.charge_heat_noise[(lead, lead)]
        + mu[lead] * result.noise[(lead, lead)]
        for lead in ("L", "R")
    }
    energy = {lead: result.energy_noise[(lead, lead)] for lead in ("L", "R")}
    scale = max(
        abs(result.noise[("L", "L")]) * max(abs(v) for v in mu.values()),
        *map(abs, energy.values()),
    )
    assert charge_energy["L"] == pytest.approx(charge_energy["R"], abs=1e-8 * scale)
    assert energy["L"] == pytest.approx(energy["R"], abs=1e-8 * scale)
