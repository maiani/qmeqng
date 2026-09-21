#!/usr/bin/env python3
"""Coulomb blockade: why one orbital gives two resonances, not one.

A single orbital with charging energy ``U`` costs ``eps`` to fill the first
time and ``eps + U`` the second. Sweeping the gate at small bias therefore
produces two conductance peaks separated by ``U``, with a plateau between them
where the dot holds exactly one electron and transport is blocked. ``gated``
*lowers* every on-site energy by its argument, so the resonances sit at
``gate = 0`` and ``gate = +U``, not at negative gate.

The plateau is the interesting part: the current there is not small because the
coupling is small, but because adding a second electron costs more energy than
the bias supplies. First-order kernels send it to zero; Tutorial 06 shows what
restores it.
"""
from __future__ import annotations

import warnings

import numpy as np

import qmeqng as ng
from qmeqng.system import DegenerateSubspaceWarning

# The two spin states of the singly occupied sector are exactly degenerate, so
# the solver warns that a basis inside it is arbitrary. Every observable here
# is summed over spin and cannot see that choice, so the warning is expected
# rather than suppressed evidence. Tutorial 09 is the one about reading it.
warnings.filterwarnings("ignore", category=DegenerateSubspaceWarning)

CHARGING, BIAS, TEMPERATURE, GAMMA = 5.0, 0.4, 0.15, 0.02


def build(gate: float):
    """One spinful orbital at a given gate, symmetrically biased."""
    dot = ng.Hubbard(sites=("d",), energy=0.0, charging=CHARGING).gated(gate)
    leads = ng.biased(
        [
            ng.Lead("L", mu=0.0, temperature=TEMPERATURE,
                    coupling={"d": np.sqrt(GAMMA)}),
            ng.Lead("R", mu=0.0, temperature=TEMPERATURE,
                    coupling={"d": np.sqrt(GAMMA)}),
        ],
        bias=BIAS,
    )
    return dot, leads


def occupation(result, system) -> float:
    return float(np.sum(system.charges * result.populations))


def main() -> None:
    print(f"one orbital, U = {CHARGING}, bias = {BIAS}, T = {TEMPERATURE}")
    print("the two resonances sit at gate = 0 and gate = +U\n")

    print(f"{'gate':>8}{'I_L':>16}{'<N>':>9}  what it is")
    landmarks = [
        (-1.5, "empty: the level sits above the window"),
        (0.0, "first resonance: eps crosses the window"),
        (+0.5 * CHARGING, "blockade: one electron, a second costs U"),
        (+CHARGING, "second resonance: eps + U crosses the window"),
        (+CHARGING + 1.5, "full: both levels below the window"),
    ]
    for gate, label in landmarks:
        dot, leads = build(gate)
        system = dot.wire(leads)
        result = ng.solve(system, "RTD1", counting=False,
                          counters=ng.counters_of(leads))
        print(f"{gate:8.2f}{result.current['I_L']:16.9f}"
              f"{occupation(result, system):9.4f}  {label}")

    print("\nthe blockade is an energy cost, not a small coupling: the current")
    print("at the plateau falls off exponentially in U/T while the resonances")
    print("do not move")
    print(f"\n{'T':>8}{'I at resonance':>18}{'I in blockade':>16}{'ratio':>12}")
    for temperature in (0.6, 0.3, 0.15):
        currents = []
        for gate in (0.0, 0.5 * CHARGING):
            dot = ng.Hubbard(
                sites=("d",), energy=0.0, charging=CHARGING
            ).gated(gate)
            leads = ng.biased(
                [ng.Lead(side, mu=0.0, temperature=temperature,
                         coupling={"d": np.sqrt(GAMMA)})
                 for side in ("L", "R")],
                bias=BIAS,
            )
            result = ng.solve(dot.wire(leads), "RTD1", counting=False,
                              counters=ng.counters_of(leads))
            currents.append(result.current["I_L"])
        print(f"{temperature:8.2f}{currents[0]:18.9f}{currents[1]:16.9f}"
              f"{currents[1] / currents[0]:12.3e}")


if __name__ == "__main__":
    main()
