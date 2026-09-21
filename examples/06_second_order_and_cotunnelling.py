#!/usr/bin/env python3
"""Cotunnelling: the current the first order says is zero.

Deep in a Coulomb valley a first-order kernel gives essentially no current,
because no single tunnelling event conserves energy. Charge still flows, by a
virtual excursion through the forbidden state -- two tunnelling events that
only conserve energy together. That is a second-order process, so it appears at
``Gamma^2`` and no first-order method can see it.

``RTD2`` is the real-time diagrammatic kernel at second order. Comparing it
with ``RTD1`` in and out of the valley shows both that the two agree on
resonance, where first order is the leading behaviour, and that they differ by
orders of magnitude inside the valley, where it is not.
"""
from __future__ import annotations

import warnings

import numpy as np

import qmeqng as ng
from qmeqng.system import DegenerateSubspaceWarning

warnings.filterwarnings("ignore", category=DegenerateSubspaceWarning)

CHARGING, BIAS, TEMPERATURE = 5.0, 0.4, 0.2


def build(gate: float, gamma: float):
    dot = ng.Hubbard(sites=("d",), energy=0.0, charging=CHARGING).gated(gate)
    leads = ng.biased(
        [ng.Lead(side, mu=0.0, temperature=TEMPERATURE,
                 coupling={"d": np.sqrt(gamma)})
         for side in ("L", "R")],
        bias=BIAS,
    )
    return dot.wire(leads), ng.counters_of(leads)


def current(gate: float, gamma: float, method: str) -> float:
    system, counters = build(gate, gamma)
    result = ng.solve(system, method, counting=False, counters=counters)
    return float(result.current["I_L"])


def main() -> None:
    gamma = 0.02
    print(f"U = {CHARGING}, bias = {BIAS}, T = {TEMPERATURE}, "
          f"Gamma = {gamma}\n")
    print(f"{'gate':>8}{'RTD1':>16}{'RTD2':>16}{'RTD2/RTD1':>14}  where")
    places = [
        (0.0, "on resonance"),
        (1.0, "shoulder"),
        (2.5, "middle of the valley"),
    ]
    for gate, label in places:
        first = current(gate, gamma, "RTD1")
        second = current(gate, gamma, "RTD2")
        print(f"{gate:8.2f}{first:16.9f}{second:16.9f}"
              f"{second / first:14.2f}  {label}")

    print("\nThe two agree where first order is the leading term and disagree")
    print("by orders of magnitude where it is not. The test is the scaling:")
    print("a sequential current is linear in Gamma, a cotunnelling one is")
    print("quadratic, so the difference between them must scale as Gamma^2.\n")

    print(f"{'Gamma':>8}{'RTD1':>16}{'RTD2 - RTD1':>18}"
          f"{'ratio to Gamma':>16}{'to Gamma^2':>14}")
    reference = None
    for gamma in (0.04, 0.02, 0.01, 0.005):
        first = current(2.5, gamma, "RTD1")
        second = current(2.5, gamma, "RTD2")
        excess = second - first
        if reference is None:
            reference = (gamma, first, excess)
        linear = (first / reference[1]) / (gamma / reference[0])
        quadratic = (excess / reference[2]) / (gamma / reference[0]) ** 2
        print(f"{gamma:8.3f}{first:16.9f}{excess:18.9f}"
              f"{linear:16.3f}{quadratic:14.3f}")

    print("\nThe first-order current is linear in Gamma to three digits and")
    print("the excess is quadratic to three digits. That is the identification")
    print("of the extra current as a second-order process, not a fit.")


if __name__ == "__main__":
    main()
