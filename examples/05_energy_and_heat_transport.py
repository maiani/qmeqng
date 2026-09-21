#!/usr/bin/env python3
"""Energy and heat transport -- WRITTEN AGAINST AN API THAT DOES NOT EXIST YET.

This tutorial is a specification, not a working example. qmeq-ng computes
charge and spin currents and their noise; it does not yet compute energy or
heat currents, which is open item 1 in ``AGENTS.md``. Running this file today
fails, and its gate in ``tests/test_examples.py`` is marked ``xfail(strict)``
so that it flips to a pass the day the feature lands and nothing else has to
be remembered.

What it specifies
-----------------
``counters_of`` weights each transfer by a number attached to its *channel*,
which is why charge and spin fit it and energy does not: the energy carried by
a transfer is a property of the transition, ``E_final - E_initial``, not of the
channel it went through. So the feature is not a new argument to
``counters_of`` but a counter kind the kernel builds from the spectrum:

    energy = ng.energy_counters_of(leads)   # -> "E_L", "E_R"
    heat   = ng.heat_counters_of(leads)     # -> "Q_L", "Q_R"

Both return the same shape ``solve`` already takes, so the existing machinery
gives their noise and cross-correlations for free. The definitions the
implementation owes:

* the energy current into lead ``l`` counts each transfer with the weight
  ``E_final - E_initial`` of the dot transition that accompanied it;
* the heat current is ``Q_l = E_l - mu_l N_l``, the energy that is not
  chemical work, which is the quantity that enters the second law;
* in the stationary state ``sum_l E_l = 0``, the same conservation the charge
  counters already satisfy, and the checks below assert it.

Why it is worth having
----------------------
Heat currents are what make a dot a thermoelectric device. With a temperature
difference and no bias a charge current still flows -- that is the Seebeck
effect -- and with a bias against it the dot can pump heat. Neither is visible
in a charge current alone, and both are first-order effects that these kernels
already contain; only the observable is missing.
"""
from __future__ import annotations

import warnings

import numpy as np

import qmeqng as ng
from qmeqng.system import DegenerateSubspaceWarning

warnings.filterwarnings("ignore", category=DegenerateSubspaceWarning)

CHARGING, GAMMA = 5.0, 0.02


def build(gate: float, bias: float, temperatures: tuple[float, float]):
    dot = ng.Hubbard(sites=("d",), energy=0.0, charging=CHARGING).gated(gate)
    leads = ng.biased(
        [ng.Lead("L", mu=0.0, temperature=temperatures[0],
                 coupling={"d": np.sqrt(GAMMA)}),
         ng.Lead("R", mu=0.0, temperature=temperatures[1],
                 coupling={"d": np.sqrt(GAMMA)})],
        bias=bias,
    )
    return dot.wire(leads), leads


def main() -> None:
    print("Energy and heat currents across a thermally biased dot.\n")

    system, leads = build(gate=0.5, bias=0.0, temperatures=(0.4, 0.2))
    counters = {
        **ng.counters_of(leads),
        **ng.energy_counters_of(leads),
        **ng.heat_counters_of(leads),
    }
    result = ng.solve(system, "RTD1", counters=counters)

    print("no bias, hot left lead: charge flows anyway (Seebeck)")
    print(f"   I_L = {result.current['I_L']:.9f}")
    print(f"   E_L = {result.current['E_L']:.9f}")
    print(f"   Q_L = {result.current['Q_L']:.9f}")
    print(f"   E_L + E_R = {result.current['E_L'] + result.current['E_R']:.2e}"
          "   (energy conservation)")

    print("\nthe thermopower: the bias that stops the charge current")
    print(f"{'bias':>8}{'I_L':>16}{'Q_L':>16}")
    for bias in (0.0, 0.1, 0.2, 0.3):
        system, leads = build(gate=0.5, bias=bias, temperatures=(0.4, 0.2))
        counters = {**ng.counters_of(leads), **ng.heat_counters_of(leads)}
        result = ng.solve(system, "RTD1", counting=False, counters=counters)
        print(f"{bias:8.2f}{result.current['I_L']:16.9f}"
              f"{result.current['Q_L']:16.9f}")

    print("\nat the stopping bias the charge current vanishes while the heat")
    print("current does not: the dot still conducts heat with no net charge")
    print("flow, which is what separates the two transport coefficients")

    print("\nheat pumping: bias the dot against the thermal gradient and heat")
    print("leaves the cold lead")
    print(f"{'bias':>8}{'Q_cold':>16}{'sign':>8}")
    for bias in (-0.6, -0.3, 0.0, 0.3):
        system, leads = build(gate=0.5, bias=bias, temperatures=(0.4, 0.2))
        counters = ng.heat_counters_of(leads)
        result = ng.solve(system, "RTD1", counting=False, counters=counters)
        cold = result.current["Q_R"]
        print(f"{bias:8.2f}{cold:16.9f}{'out' if cold > 0 else 'in':>8}")


if __name__ == "__main__":
    main()
