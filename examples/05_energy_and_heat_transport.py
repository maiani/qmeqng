#!/usr/bin/env python3
"""Energy and heat: what a charge current cannot tell you.

A charge current says how much charge moves. It does not say how much energy
moves with it, and the difference is what makes a dot a thermoelectric device.
Two quantities carry that information:

* the **energy current** ``E``, the rate at which the transferred electrons
  carry energy into the device;
* the **heat current** ``Q = E - mu I``, the part that is not chemical work,
  and the one that enters the second law.

``solve(..., energy=True)`` computes both. At first order the weight is the
energy of the tunnelling line, pinned by the resolvents flanking it, so no
integral over it is needed. At second order the line energy is integrated, and
``RTD2`` computes the stationary current from the conservation identity instead
-- the lead-resolved kernel contracted with the device energy, plus a contact term
-- which is exact through ``Gamma^2``. This tutorial stays at first order.
"""
from __future__ import annotations

import warnings

import numpy as np

import qmeqng as ng
from qmeqng.methods import MethodError
from qmeqng.system import DegenerateSubspaceWarning

warnings.filterwarnings("ignore", category=DegenerateSubspaceWarning)

CHARGING, GAMMA = 5.0, 0.02


def build(gate, bias, temperatures):
    dot = ng.Hubbard(sites=("d",), energy=0.0, charging=CHARGING).gated(gate)
    leads = ng.biased(
        [ng.Lead("L", mu=0.0, temperature=temperatures[0],
                 coupling={"d": np.sqrt(GAMMA)}),
         ng.Lead("R", mu=0.0, temperature=temperatures[1],
                 coupling={"d": np.sqrt(GAMMA)})],
        bias=bias,
    )
    return dot.wire(leads), leads


def solve(gate, bias, temperatures):
    system, leads = build(gate, bias, temperatures)
    return ng.solve(system, "RTD1", counting=False, energy=True,
                    counters=ng.counters_of(leads))


def main() -> None:
    print("A dot with a hot left lead and no bias. Charge flows anyway,")
    print("because the hot side has more electrons above the level and")
    print("more holes below it: that is the Seebeck effect.\n")

    result = solve(gate=2.0, bias=0.0, temperatures=(0.4, 0.2))
    for name in ("I_L", "I_R"):
        print(f"   {name} = {result.current[name]:+.9f}")
    for name in ("I_L", "I_R"):
        print(f"   E_{name[-1]} = {result.energy_current[name]:+.9f}   "
              f"Q_{name[-1]} = {result.heat_current[name]:+.9f}")
    print(f"   sum E = {sum(result.energy_current.values()):+.2e}"
          "   (the dot's energy is stationary)")

    print("\nThe thermopower is the bias that stops the charge current. The")
    print("heat current does not stop with it: the dot still conducts heat")
    print("with no net charge flow, which is what separates the two")
    print("transport coefficients.\n")
    print(f"   {'bias':>8}{'I_L':>16}{'Q_L':>16}")
    for bias in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        result = solve(gate=2.0, bias=bias, temperatures=(0.4, 0.2))
        print(f"   {bias:8.2f}{result.current['I_L']:16.9f}"
              f"{result.heat_current['I_L']:16.9f}")

    # Bisect for the stopping bias, so the claim above is a number and not a
    # gesture at a table.
    low, high = 0.0, 2.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        if solve(2.0, middle, (0.4, 0.2)).current["I_L"] < 0.0:
            low = middle
        else:
            high = middle
    stopping = 0.5 * (low + high)
    result = solve(gate=2.0, bias=stopping, temperatures=(0.4, 0.2))
    print(f"\n   I_L vanishes at bias {stopping:.6f}, where")
    print(f"   Q_L = {result.heat_current['I_L']:+.9f} and "
          f"Q_R = {result.heat_current['I_R']:+.9f}")

    print("\nThe second law, as an inequality the solver never imposed:")
    print("entropy production sigma = -sum_r Q_r / T_r is non-negative at")
    print("every operating point, including where the charge current is")
    print("negative.\n")
    print(f"   {'bias':>8}{'T_L':>6}{'T_R':>6}{'I_L':>15}{'sigma':>15}")
    for bias, temperatures in ((0.0, (0.4, 0.2)), (0.2, (0.4, 0.2)),
                               (-0.3, (0.4, 0.2)), (0.2, (0.2, 0.4)),
                               (0.4, (0.3, 0.3))):
        result = solve(gate=2.0, bias=bias, temperatures=temperatures)
        sigma = -sum(
            result.heat_current[f"I_{side}"] / temperature
            for side, temperature in zip("LR", temperatures)
        )
        print(f"   {bias:8.2f}{temperatures[0]:6.1f}{temperatures[1]:6.1f}"
              f"{result.current['I_L']:15.9f}{sigma:15.9f}")

    print("\nSecond order refuses rather than guessing:")
    system, leads = build(2.0, 0.2, (0.4, 0.2))
    try:
        ng.solve(system, "RTD2", counting=False, energy=True)
    except MethodError as error:
        print(f"   MethodError: {str(error)[:66]}...")


if __name__ == "__main__":
    main()
