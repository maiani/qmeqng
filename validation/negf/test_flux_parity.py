"""The flux-odd part of the current, against the exact scattering result.

Reversing a flux is not a gauge choice, and what a kernel does with it is only
gradeable against something exact. Two terminals with one channel each cannot
provide that: a two-by-two unitary ``S`` has ``|S_LR| = |S_RL|``, and
microreversibility ``S(B)^T = S(-B)`` then makes the transmission even in the
flux at every coupling. The exact current has *no* flux-odd part there, so any
a kernel reports is its own. Three leads remove the accident, and the exact
flux-odd part is then ``O(Gamma^2)`` beside a current that is ``O(Gamma)``.

That order is what places the whole question one step beyond a first-order
kernel, which is why ``tests/test_energy_transport.py`` can write
``L_ij(B) = L_ji(-B)`` but cannot yet grade its ``-B`` half against its ``+B``
half.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from validation.negf.negf_solver import (
    NoninteractingModel, current_analytic, lead_weights,
)

from systems import three_leads, time_reversed, two_levels

SCALES = (0.08, 0.04, 0.02, 0.01)


def _exact_current(model, scale, lead):
    exact = NoninteractingModel(
        hamiltonian=model.single_particle,
        couplings=model.couplings_at(scale).T,
        mu=model.mu,
        temperature=model.temperature,
        lead_of_channel=np.arange(len(model.mu)),
    )
    return float(current_analytic(exact, lead_weights(exact, lead)))


def _odd(model, scale, *, method=None, lead=0):
    """``I(B) - I(-B)`` in one lead, from a kernel or from the exact result."""
    if method is None:
        return (_exact_current(model, scale, lead)
                - _exact_current(time_reversed(model), scale, lead))
    name = model.at(scale).channel_names[lead]
    return (ng.solve(model.at(scale), method, counting=False).current[name]
            - ng.solve(time_reversed(model).at(scale), method,
                       counting=False).current[name])


def _exponent(values):
    return float(np.polyfit(np.log(SCALES), np.log(np.abs(values)), 1)[0])


@pytest.mark.negf
def test_two_terminals_have_no_flux_odd_current_at_all():
    """Unitarity, not an approximation: the exact current is even in the flux.

    So the two-terminal device cannot grade a flux-odd part, it can only
    declare one spurious -- which is what makes the three-lead fixture below
    necessary rather than merely richer.
    """
    model = two_levels(phases=True)
    for scale in SCALES:
        current = _exact_current(model, scale, 0)
        assert abs(current) > 1e-4, "a zero current would satisfy this vacuously"
        assert abs(_odd(model, scale)) < 1e-14 * abs(current)


@pytest.mark.negf
def test_three_leads_have_one_and_it_is_second_order():
    """With three leads the exact transmission is no longer even in the flux.

    The flux-odd part is one power of ``Gamma`` down on the current, which is
    the statement that places it beyond a first-order kernel: at leading order
    the dot propagator is Hermitian and ``|G_ab| = |G_ba|``, and it is the
    ``i Gamma / 2`` correction to it that separates the two.
    """
    model = three_leads()
    odd = [_odd(model, scale) for scale in SCALES]
    currents = [_exact_current(model, scale, 0) for scale in SCALES]
    assert _exponent(currents) == pytest.approx(1.0, abs=0.1)
    assert _exponent(odd) == pytest.approx(2.0, abs=0.1)


@pytest.mark.negf
@pytest.mark.parametrize(
    "method",
    [pytest.param("RTD1", id="rtd1"),
     pytest.param(ng.Davies(lamb_shift="none"), id="davies")],
)
def test_a_first_order_kernel_returns_exactly_none_of_it(method):
    """And that is right at its order, but it is not a small error -- it is all.

    On this non-degenerate spectrum the first-order stationary state carries no
    coherence at all, so it is fixed by ``|M|^2`` rates, and conjugating every
    amplitude leaves those alone. The evenness is therefore exact rather than
    approximate: the kernel does not resolve the sign of a loop phase in any
    observable, which is the same blind spot ``tests/test_qmeq_crosscheck.py``
    names for Pauli rates.
    """
    model = three_leads()
    for scale in SCALES:
        produced = abs(_odd(model, scale, method=method))
        assert produced < 1e-13 * abs(_exact_current(model, scale, 0))
        assert produced < 1e-8 * abs(_odd(model, scale))
    state = ng.solve(model.at(SCALES[0]), method, counting=False).density
    assert np.abs(state - np.diag(np.diag(state))).max() == 0.0


@pytest.mark.negf
def test_the_second_order_kernel_recovers_it():
    """``RTD2`` is where the flux-odd part first lives, and it lands on the
    exact one: the ratio is within a few per cent and improves as the coupling
    falls, which is the residual of the next order rather than a discrepancy.
    """
    model = three_leads()
    ratios = [
        _odd(model, scale, method=ng.RTD(order=2)) / _odd(model, scale)
        for scale in SCALES
    ]
    assert all(abs(ratio - 1.0) < 0.05 for ratio in ratios), ratios
    assert abs(ratios[-1] - 1.0) < abs(ratios[0] - 1.0)


@pytest.mark.negf
def test_the_ule_closure_produces_one_of_its_own():
    """ULE populates coherences at first order, and they carry the loop phase.

    That puts a flux-odd part in a first-order answer at the order where the
    exact result has one, so it is uncontrolled rather than merely absent --
    and uncontrolled is the right word: at three leads it overshoots the exact
    value by about half and does not converge onto it, and at two terminals it
    is nonzero where the exact value is identically zero.
    """
    model = three_leads()
    ratios = [
        _odd(model, scale, method=ng.ULE(lamb_shift="none")) / _odd(model, scale)
        for scale in SCALES
    ]
    assert all(1.3 < ratio < 1.7 for ratio in ratios), ratios
    assert abs(ratios[-1] - 1.0) > 0.3, "it would have to converge to be right"

    flat = two_levels(phases=True)
    spurious = [
        abs(_odd(flat, scale, method=ng.ULE(lamb_shift="none")))
        for scale in SCALES
    ]
    assert _exponent(spurious) == pytest.approx(2.0, abs=0.15)
    assert spurious[0] > 1e-9


@pytest.mark.negf
def test_the_flux_odd_part_is_below_a_first_order_error_bar():
    """The measurement that decides what any of the above is worth.

    A first-order kernel's own disagreement with the exact current is about
    five times the *whole* flux-odd part, at every coupling and with a ratio
    that does not drift -- both are ``O(Gamma^2)``, so the ordering is
    structural rather than a happy accident of these parameters. Nothing at
    first order therefore resolves the flux-odd sector: ``RTD1`` returning
    exactly zero for it and ULE returning half again too much are both well
    inside the same bar, and neither is an accuracy statement about the
    closure. ``RTD2``, which does claim that order, lands within a per cent.

    This is what stops the ULE overshoot from being a pathology. What survives
    as a real difference is the *symmetry*: an exact relation is respected or
    it is not, and ``tests/test_energy_transport.py`` grades that separately.
    """
    model = three_leads()
    ratios = []
    for scale in SCALES:
        reference = abs(_odd(model, scale))
        name = model.at(scale).channel_names[0]
        exact = _exact_current(model, scale, 0)
        first = abs(ng.solve(model.at(scale), "RTD1",
                             counting=False).current[name] - exact)
        second = abs(ng.solve(model.at(scale), ng.RTD(order=2),
                              counting=False).current[name] - exact)
        ratios.append(first / reference)
        assert second < 0.02 * reference, (scale, second / reference)
    assert all(ratio > 3.0 for ratio in ratios), ratios
    assert max(ratios) / min(ratios) < 1.1, ratios
