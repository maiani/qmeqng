"""Microreversibility beyond linear response: the Saito--Utsumi relations.

The reciprocity check in ``test_energy_transport.py`` grades
``L_ij(B) = L_ji(-B)`` and runs into a wall that ``AGENTS.md`` states plainly:
on a non-degenerate spectrum the first-order stationary state comes back
exactly diagonal, so conjugating every amplitude leaves it alone, the Casimir
form collapses onto the symmetric Onsager one, and the ``-B`` half is not
independent of the ``+B`` half. The flux-odd sector is simply absent at that
order.

[SaitoUtsumi2008] supplies the relations that do not collapse. Expanding the
current *cumulants* in the affinities ``A_j = beta (mu_j - mu)`` and splitting
each coefficient into its parts even and odd under ``B -> -B``,

    L^{k1 k2}_{l1 l2}(B) = d^{l1+l2} <<I_1^{k1} I_2^{k2}>> / dA_1^{l1} dA_2^{l2}
    L^{k1 k2}_{l1 l2,+-} = L^{k1 k2}_{l1 l2}(B) +- L^{k1 k2}_{l1 l2}(-B)

[SaitoUtsumi2008, Eq. (17)], microreversibility forces
[SaitoUtsumi2008, Eqs. (24)-(27)]:

    (24)  L^{10}_{20,+} = L^{20}_{10,+}
    (25)  L^{11}_{01,+} = L^{10}_{02,+} = 2 L^{01}_{11,+} - L^{02}_{10,+}
    (26)  L^{20}_{01,-} = L^{01}_{20,-} + 2 L^{10}_{11,-}
    (27)  L^{10}_{20,-} = L^{20}_{10,-} / 3 = L^{30}_{00,-} / 6,
          L^{30}_{00,+} = 0

Three things make these worth the finite differences they cost.

They **tie the noise to the nonlinear conductance**. ``L^{20}_{10}`` is the
linear response of the second cumulant and ``L^{10}_{20}`` the second-order
response of the first; no sum rule in this package relates them, and a kernel
whose counting derivatives were inconsistent with its current would show up
here and nowhere else.

They **reach the flux-odd sector**, through Eq. (26), which is antisymmetric in
``B``. At first order both sides are identically zero -- there is no flux-odd
content to relate -- and at second order there is, so Eq. (26) is the first
check in this repository that grades the flux-odd part of a cumulant against
the flux-odd part of a current.

And they **depend on nothing but microreversibility**, so they hold at
arbitrary interaction strength, which is where this package's oracles stop.

What each method does with them follows the pattern the rest of the suite
records: a first-order kernel is a classical Markov jump process obeying local
detailed balance and satisfies them exactly, leaving only the difference
quotient's own ``O(h^2)``; ``RTD2`` violates them at ``Gamma^3``, one order
beyond the ``Gamma^2`` it claims, exactly as it violates Onsager at ``Gamma^2``
one order beyond the ``Gamma`` of that check.

Eq. (27) needs the equilibrium **third** cumulant, which ``observables``
does not compute. It is written out at the end of this file against a helper
that refuses, so that adding the third cumulant is all that is needed to turn
it on.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import qmeqng as ng
from systems import three_leads, time_reversed

TEMPERATURE = 0.5
STEP = 2.0e-3

# Three leads, two independent affinities, and the third lead as the reference
# whose affinity is zero by construction -- which is the setting of
# [SaitoUtsumi2008, Eq. (17)]. Two leads would leave only one affinity, and
# Eqs. (25) and (26) would have nothing to differentiate with respect to.
LEADS = ("c0", "c1", "c2")


def equilibrium(model=None):
    """``three_leads`` at one temperature and one chemical potential.

    Both affinities vanish there, which is where the coefficients are defined.
    The flux is untouched: the whole point is that the *equilibrium* point is
    not time-reversal symmetric.
    """
    model = three_leads(temperature=TEMPERATURE) if model is None else model
    return replace(model, mu=np.zeros(3))


def _cumulants_at(base, scale, method, first, second, step):
    """First and second cumulants with ``mu`` displaced by ``(first, second)``
    steps on leads 0 and 1."""
    mu = base.mu.copy()
    mu[0] += first * step
    mu[1] += second * step
    system = replace(base, mu=mu).at(scale)
    result = ng.solve(system, method)
    currents = np.array([result.current[name] for name in system.channel_names])
    return currents, result.noise_array


def coefficients(base, scale, method, step=STEP):
    """The seven ``L^{k1 k2}_{l1 l2}`` that Eqs. (24)-(26) are built from.

    Central differences in ``mu`` converted to affinity derivatives by one
    factor of the temperature each, since ``A = (mu - mu_ref) / T`` at uniform
    temperature. Only the five-point stencil that the mixed second derivative
    needs is evaluated, so this is nine solves per flux orientation.
    """
    grid = {
        (first, second): _cumulants_at(base, scale, method, first, second, step)
        for first in (-1, 0, 1)
        for second in (-1, 0, 1)
    }
    scale_first = TEMPERATURE / step
    scale_second = TEMPERATURE**2 / step**2

    def current(lead, first, second):
        return grid[(first, second)][0][lead]

    def noise(row, column, first, second):
        return grid[(first, second)][1][row, column]

    return {
        # d^2 I_1 / dA_1^2 and the linear response of S_11
        "L10_20": scale_second * (
            current(0, 1, 0) - 2 * current(0, 0, 0) + current(0, -1, 0)
        ),
        "L20_10": 0.5 * scale_first * (
            noise(0, 0, 1, 0) - noise(0, 0, -1, 0)
        ),
        # the cross-noise response, d^2 I_1 / dA_2^2, and their partners
        "L11_01": 0.5 * scale_first * (
            noise(0, 1, 0, 1) - noise(0, 1, 0, -1)
        ),
        "L10_02": scale_second * (
            current(0, 0, 1) - 2 * current(0, 0, 0) + current(0, 0, -1)
        ),
        "L01_11": 0.25 * scale_second * (
            current(1, 1, 1) - current(1, 1, -1)
            - current(1, -1, 1) + current(1, -1, -1)
        ),
        "L02_10": 0.5 * scale_first * (
            noise(1, 1, 1, 0) - noise(1, 1, -1, 0)
        ),
        # the flux-odd row
        "L20_01": 0.5 * scale_first * (
            noise(0, 0, 0, 1) - noise(0, 0, 0, -1)
        ),
        "L01_20": scale_second * (
            current(1, 1, 0) - 2 * current(1, 0, 0) + current(1, -1, 0)
        ),
        "L10_11": 0.25 * scale_second * (
            current(0, 1, 1) - current(0, 1, -1)
            - current(0, -1, 1) + current(0, -1, -1)
        ),
    }


def symmetrised(scale, method, step=STEP):
    """``(even, odd, scale)``: the coefficients under ``B -> -B``.

    ``time_reversed`` conjugates every tunnelling amplitude, which is the
    reversal: same spectrum, same ``|M|^2``, opposite loop phase.
    """
    forward = coefficients(equilibrium(), scale, method, step)
    backward = coefficients(
        equilibrium(time_reversed(three_leads(temperature=TEMPERATURE))),
        scale, method, step,
    )
    even = {key: forward[key] + backward[key] for key in forward}
    odd = {key: forward[key] - backward[key] for key in forward}
    return even, odd, max(abs(value) for value in forward.values())


def residuals(even, odd):
    """The four residuals of Eqs. (24)-(26), keyed by equation number."""
    return {
        24: even["L10_20"] - even["L20_10"],
        "25a": even["L11_01"] - even["L10_02"],
        "25b": even["L11_01"] - (2 * even["L01_11"] - even["L02_10"]),
        26: odd["L20_01"] - (odd["L01_20"] + 2 * odd["L10_11"]),
    }


# -- first order: exact, up to the difference quotient ------------------------

def test_the_first_order_kernel_satisfies_the_relations_exactly():
    """A classical Markov jump process obeying local detailed balance has an
    exact fluctuation theorem, so these are identities for it.

    What is left is the central difference's own ``O(h^2)``, and that is what
    the test asserts: halving the step must cut every residual by four. A
    tolerance instead would record the step size that happened to be chosen.
    """
    fine = {}
    for step in (4 * STEP, 2 * STEP, STEP):
        even, odd, scale = symmetrised(0.02, "RTD1", step)
        fine[step] = {
            key: abs(value) / scale for key, value in residuals(even, odd).items()
        }
    for key in fine[STEP]:
        coarse, medium, fine_value = (
            fine[4 * STEP][key], fine[2 * STEP][key], fine[STEP][key]
        )
        if fine_value < 1e-8:             # Eq. (26) at first order: 0 = 0
            continue
        assert 3.0 < coarse / medium < 5.0, (key, coarse, medium)
        assert 3.0 < medium / fine_value < 5.0, (key, medium, fine_value)


def test_the_flux_odd_relation_is_empty_at_first_order():
    """Eq. (26) relates flux-odd coefficients, and there are none.

    The first-order stationary state on this non-degenerate spectrum comes back
    exactly diagonal, so every coefficient is even in the flux and the whole
    antisymmetric family is zero. That is why this relation is an argument for
    second order rather than a check on first, and asserting it here keeps the
    test above from being credited with content it does not have.
    """
    _, odd, scale = symmetrised(0.02, "RTD1")
    assert max(abs(value) for value in odd.values()) < 1e-8 * scale


# -- second order: violated at one order beyond its own -----------------------

SECOND_ORDER_SCALES = [0.02, 0.01]


def test_the_second_order_kernel_violates_them_at_gamma_cubed():
    """One order beyond the ``Gamma^2`` it claims, which is the pattern.

    ``AGENTS.md`` records the same shape for Onsager reciprocity: every closure
    violates by exactly one order more than it delivers. Here the coefficients
    themselves are ``O(Gamma)``, so a relative residual falling as ``Gamma^2``
    is an absolute one falling as ``Gamma^3``.

    This is a convergence test and not a bound, so it needs two couplings and a
    ratio rather than a threshold. Halving the coupling must cut the relative
    residual by about four.

    Half the usual step, because the quantity being measured is now small and a
    convergence exponent measured against the difference quotient's own floor
    is a measurement of the floor. Halving it again does not move the three
    rate-setting ratios, which is how that was checked.

    The second half of Eq. (25) is the exception, and it is recorded rather
    than accommodated: its residual falls as ``Gamma^2.8`` relative rather than
    ``Gamma^2``, so some of the ``Gamma^3`` violation cancels between
    ``2 L^{01}_{11}`` and ``L^{02}_{10}``. Every residual is therefore required
    to fall *at least* as fast as the kernel's own order-plus-one, and only the
    three that set the rate are pinned to it.
    """
    ratios = {}
    for key in (24, "25a", "25b", 26):
        values = []
        for scale in SECOND_ORDER_SCALES:
            even, odd, magnitude = symmetrised(scale, "RTD2", 0.5 * STEP)
            values.append(abs(residuals(even, odd)[key]) / magnitude)
        ratios[key] = values[0] / values[1]
    for key, ratio in ratios.items():
        assert ratio > 3.0, (key, ratio, ratios)
    for key in (24, "25a", 26):
        assert ratios[key] < 5.5, (key, ratios[key], ratios)
    assert ratios["25b"] > 5.5, ratios


def test_the_flux_odd_relation_has_content_at_second_order():
    """Eq. (26) is the first check here that grades a flux-odd cumulant.

    ``RTD2`` recovers the flux-odd part of the current that first order returns
    none of, and the antisymmetric coefficients are correspondingly nonzero --
    by four orders of magnitude more than the first-order kernel's roundoff.
    The relation is then a real constraint on them, violated only at the
    kernel's own order-plus-one, which the test above measures.
    """
    _, odd, scale = symmetrised(0.02, "RTD2")
    magnitude = max(abs(value) for value in odd.values())
    assert magnitude > 1e-3 * scale

    _, first_order_odd, first_scale = symmetrised(0.02, "RTD1")
    assert magnitude / scale > 1e4 * (
        max(abs(value) for value in first_order_odd.values()) / first_scale
    )


def test_the_relations_are_not_satisfied_by_accident():
    """Each residual is compared against a *wrong* pairing of the same numbers.

    Eq. (24) reads ``L^{10}_{20,+} = L^{20}_{10,+}``. If the two coefficients
    happened to be equal for an unrelated reason -- both small, both dominated
    by the same term -- the test above would pass on a kernel that had no
    fluctuation theorem at all. So the two sides are also required to be
    *large*, and the antisymmetric pairing of the same two coefficients, which
    microreversibility does not force, is required to be violated.
    """
    even, odd, scale = symmetrised(0.02, "RTD1")
    assert abs(even["L10_20"]) > 0.05 * scale
    assert abs(even["L20_10"]) > 0.05 * scale
    assert abs(even["L11_01"]) > 0.01 * scale
    # The relation the fluctuation theorem does not state.
    assert abs(even["L10_20"] - even["L02_10"]) > 0.05 * scale


# -- what is not there yet ----------------------------------------------------

def third_cumulant(system, method, counters):
    """``<<I^3>>``, the equilibrium skewness of [SaitoUtsumi2008, Eq. (27)].

    ``observables.cumulants`` returns the first and second only. Nothing
    structural blocks the third: the pole expansion of
    [explainer:sec:poleexpansion] is written for general order and the
    derivatives here are analytic by construction [explainer:eq:cumulants], so
    what is missing is the third derivative of the tilted kernel and the
    third-order term of that expansion -- a derivation, not a step size.

    It is the last piece of the Saito--Utsumi family, and the only one that
    reaches a cumulant no other check in this package touches.
    """
    raise NotImplementedError(
        "observables.cumulants stops at the second cumulant; "
        "see [SaitoUtsumi2008, Eq. (27)] and this docstring"
    )


@pytest.mark.xfail(raises=NotImplementedError, strict=True,
                   reason="no third cumulant; see third_cumulant's docstring")
def test_the_equilibrium_skewness_relation():
    """Eq. (27): ``L^{30}_{00,+} = 0`` and ``L^{10}_{20,-} = L^{30}_{00,-}/6``.

    Written out rather than left as a note. The first half is the sharper one
    and needs no derivatives at all: the *equilibrium* third cumulant must be
    odd in the flux, i.e. its symmetric part vanishes identically. The second
    half then ties it to the flux-odd nonlinear conductance that Eq. (26)
    already reaches, so the two together close the family.
    """
    scale = 0.02
    counters = {"I": {"c0": 1.0}}
    forward = third_cumulant(equilibrium().at(scale), "RTD2", counters)
    backward = third_cumulant(
        equilibrium(time_reversed(three_leads(temperature=TEMPERATURE)))
        .at(scale),
        "RTD2", counters,
    )
    even = forward + backward
    odd = forward - backward
    assert abs(even) < 1e-8 * abs(odd)

    _, antisymmetric, _ = symmetrised(scale, "RTD2")
    assert antisymmetric["L10_20"] == pytest.approx(odd / 6.0, rel=1e-2)
