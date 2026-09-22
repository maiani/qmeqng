"""First-order energy and heat currents against the exact non-interacting result.

The anchor here descends from neither this package nor QmeQ: it is the Landauer
form of the scattering problem, exact in the coupling. A first-order kernel is
therefore graded by the *order* of its disagreement, not its size --- the error
must fall as ``Gamma^2`` beside a current that falls as ``Gamma``, and that
exponent is the system-independent statement.

The energy weight is one factor of ``E`` inside the same integrand, because the
scattering energy is already its integration variable. Heat is
``(E - mu)``, and since that integral separates exactly into
``E - mu I``, the heat current inherits this test rather than needing its own:
what it does *not* inherit is whether the ``mu`` in the subtraction is the one
in the Fermi function, which ``tests/test_energy_transport.py`` covers with the
entropy production.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from validation.negf.negf_solver import (
    NoninteractingModel, current_analytic, lead_weights,
)

from systems import two_levels

SCALES = (0.08, 0.04, 0.02, 0.01, 0.005)


def _pair(model, scale):
    """The same Hamiltonian as an ng system and as a scattering model."""
    system = model.at(scale)
    exact = NoninteractingModel(
        hamiltonian=model.single_particle,
        couplings=model.couplings_at(scale).T,
        mu=model.mu,
        temperature=model.temperature,
        lead_of_channel=np.array([0, 1]),
    )
    return system, exact


def _exponent(values):
    return float(np.polyfit(np.log(SCALES), np.log(values), 1)[0])


@pytest.mark.negf
@pytest.mark.parametrize("phases", [False, True], ids=["real", "flux"])
# Both placements, because the exact result grades an *order* rather than a
# value and both claim the same one. They disagree with each other by
# ``O(Gamma^2)`` -- which is what this test's tolerance is -- so this cannot
# separate them, and does not try to; ``validation/qmeq_crosscheck`` is what
# grades the vertex weight itself.
@pytest.mark.parametrize("method", ["RTD1", "Redfield"])
def test_the_energy_current_converges_at_second_order(phases, method):
    model = two_levels(phases=phases)
    charge_errors, energy_errors, currents = [], [], []
    for scale in SCALES:
        system, exact = _pair(model, scale)
        weights = lead_weights(exact, 0)
        result = ng.solve(system, method, counting=False, energy=True)
        name = system.channel_names[0]

        charge_errors.append(abs(
            result.current[name] - current_analytic(exact, weights)
        ))
        energy_errors.append(abs(
            result.energy_current[name]
            - current_analytic(exact, weights, energy_power=1)
        ))
        currents.append(abs(result.energy_current[name]))

    assert _exponent(currents) == pytest.approx(1.0, abs=0.05)
    assert _exponent(charge_errors) == pytest.approx(2.0, abs=0.1)
    assert _exponent(energy_errors) == pytest.approx(2.0, abs=0.1)


@pytest.mark.negf
def test_the_heat_integral_separates_exactly():
    """``int (E - mu)(...) = int E(...) - mu int (...)``, in the reference.

    Asserted on the exact side so that the identity this package relies on is
    checked against the quadrature rather than assumed of it.
    """
    model = two_levels(phases=True)
    _, exact = _pair(model, 0.02)
    weights = lead_weights(exact, 0)
    mu = float(exact.mu[0])
    combined = current_analytic(exact, weights, energy_power=1, mu_shift=mu)
    separated = (current_analytic(exact, weights, energy_power=1)
                 - mu * current_analytic(exact, weights))
    assert combined == pytest.approx(separated, rel=1e-9, abs=1e-15)


@pytest.mark.negf
def test_the_heat_current_converges_at_second_order():
    model = two_levels(phases=True)
    errors = []
    for scale in SCALES:
        system, exact = _pair(model, scale)
        weights = lead_weights(exact, 0)
        result = ng.solve(system, "RTD1", counting=False, energy=True)
        reference = current_analytic(
            exact, weights, energy_power=1, mu_shift=float(exact.mu[0])
        )
        errors.append(abs(result.heat_current[system.channel_names[0]]
                          - reference))
    assert _exponent(errors) == pytest.approx(2.0, abs=0.1)
