"""Energy and heat noise, and the fluctuation--dissipation theorem they obey.

Every covariance here is a second derivative of the leading eigenvalue of a
tilted generator, taken by :func:`qmeqng.observables.counting_cumulants`. For
charge that is the same number as the analytic formula of
:func:`qmeqng.observables.cumulants`, which is what the first test pins. For
energy the tilt weights each first-order entry by the energy its line carried,
which one line pins at the pair-energy difference [explainer:eq:heatfirstweight]:
no moment and no bandwidth enter, so the result is cutoff free by construction.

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

from systems import degenerate_pair, single_level, two_levels

SCALES = np.array([0.02, 0.01, 0.005, 0.0025])
PAIRS = [("N", "N"), ("N", "E"), ("N", "Q"), ("E", "E"), ("E", "Q"), ("Q", "Q")]


def covariances(result, name):
    """The six covariances of one counter, as ``(N, E, Q)`` pairs."""
    noise = result.noise[(name, name)]
    return np.array([
        noise,
        result.charge_energy_noise[(name, name)],
        result.charge_heat_noise[(name, name)],
        result.energy_noise[(name, name)],
        _energy_heat(result, name),
        result.heat_noise[(name, name)],
    ])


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


@pytest.mark.parametrize("method", ["RTD1", ng.Davies(lamb_shift="none"),
                                    ng.ULE(lamb_shift="none")],
                         ids=["rtd1", "davies", "ule"])
@pytest.mark.parametrize("model", [single_level(), two_levels(phases=True)],
                         ids=["single", "flux"])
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
        errors.append(np.abs(
            covariances(approximate, name) - covariances(_exact(model, scale), name)
        ))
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
            replace(system, mu=mu, temperature=temperatures), method,
            energy=True, counting=False,
        )

    def derivative(quantity, **shift):
        (key, value), = shift.items()
        plus, minus = at(**{key: value}), at(**{key: -value})
        return (quantity(plus) - quantity(minus)) / (2.0 * value)

    charge = lambda r: r.current[name]           # noqa: E731
    heat = lambda r: r.heat_current[name]        # noqa: E731
    result = ng.solve(system, method, energy=True)
    return [
        (result.noise[(name, name)],
         2.0 * temperature * derivative(charge, dmu=step)),
        (result.charge_heat_noise[(name, name)],
         2.0 * temperature**2 * derivative(charge, dtemperature=step)),
        (result.heat_noise[(name, name)],
         2.0 * temperature**2 * derivative(heat, dtemperature=step)),
    ]


@pytest.mark.parametrize("method", ["NEGF", "RTD1", ng.Davies(lamb_shift="none")],
                         ids=["negf", "rtd1", "davies"])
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


def test_second_order_energy_and_heat_noise_is_third_order_accurate():
    """``Gamma^3`` for all six covariances of ``N``, ``E`` and ``Q``.

    The device-energy counting field [explainer:eq:deviceenergytilt] tilts each
    vertex by a discrete eigenenergy change, so no bandwidth enters, and with
    no shared level it is the whole second-order energy counting field.
    """
    errors = []
    for scale in SCALES:
        system = _unshared_chain(scale)
        approximate = ng.solve(system, "RTD2", energy=True)
        exact = ng.solve(system, "NEGF", energy=True)
        name = system.channel_names[0]
        errors.append(np.abs(covariances(approximate, name) - covariances(exact, name)))
    errors = np.array(errors)
    for column, pair in enumerate(PAIRS):
        order = np.polyfit(np.log(SCALES), np.log(errors[:, column]), 1)[0]
        assert 2.85 < order < 3.2, f"{pair}: order {order:.2f}"


def test_the_second_order_fdt_holds_to_the_order_of_the_kernel():
    """At ``RTD2`` the theorem holds to ``O(Gamma^2)`` relative, for heat as for charge.

    A truncated kernel need not obey it exactly, and ``RTD2`` does not: its
    *charge* noise, which the energy counting field does not touch, misses by
    the same relative amount. What is asserted is that the heat noise is no
    worse, and that the violation falls as ``Gamma^2``.
    """
    violations = []
    for scale in (0.02, 0.005):
        system = _unshared_chain(scale, mu=(0.1, 0.1))
        pairs = fluctuation_dissipation(system, "RTD2")
        relative = [abs(n - r) / abs(r) for n, r in pairs]
        assert max(relative[1:]) < 3.0 * relative[0], relative
        violations.append(max(relative))
    order = np.log(violations[0] / violations[1]) / np.log(4.0)
    assert 1.8 < order < 2.2, order


def test_a_shared_level_is_refused_rather_than_guessed():
    """With a level coupled to two leads the contact correlations are needed.

    Until they are derived, ``RTD2`` returns no energy noise there rather than
    the device-energy part alone.
    """
    result = ng.solve(two_levels(phases=True).at(0.02), "RTD2", energy=True)
    assert result.energy_noise is None
    assert result.energy_current is not None


@pytest.mark.xfail(strict=True, raises=TypeError,
                   reason="contact correlations of the energy counting field "
                          "are not derived yet")
def test_the_second_order_heat_noise_obeys_the_fdt_with_a_shared_level():
    """The test the contact correlations have to pass, written out.

    With a shared level the contact term enters the noise through
    ``2 S_DC + S_CC`` (AGENTS.md, step 1). Strict, so it fails once they land
    and is removed then.
    """
    system = two_levels(phases=True, bias=0.0).at(0.02)
    for noise, response in fluctuation_dissipation(system, "RTD2"):
        assert noise == pytest.approx(response, rel=1e-3)
