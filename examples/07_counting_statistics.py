#!/usr/bin/env python3
"""The second cumulant: what the average current cannot tell you.

A current is a first moment. It says how much charge flows and nothing about
whether the transfers are independent, bunched, or spaced out. The zero-frequency
noise is the second cumulant of the same counting statistics, and the ratio
``F = S/I`` -- the Fano factor -- is the standard way to read it:

* ``F = 1`` is Poissonian, transfers independent of each other;
* ``F < 1`` is sub-Poissonian, regularised by an occupied dot blocking the next
  electron;
* ``F > 1`` is super-Poissonian, bunched, which needs more than one transport
  channel with different rates.

``counters`` names the linear combinations of transfers being counted, so the
noise comes back as a matrix over those names and its cross terms are available
too.
"""
from __future__ import annotations

import warnings

import numpy as np

import qmeqng as ng
from qmeqng.system import DegenerateSubspaceWarning

warnings.filterwarnings("ignore", category=DegenerateSubspaceWarning)

CHARGING, TEMPERATURE = 5.0, 0.05


def single_orbital(gamma_left: float, gamma_right: float, bias: float):
    dot = ng.Hubbard(sites=("d",), energy=0.0, charging=CHARGING)
    leads = ng.biased(
        [ng.Lead("L", mu=0.0, temperature=TEMPERATURE,
                 coupling={"d": np.sqrt(gamma_left)}),
         ng.Lead("R", mu=0.0, temperature=TEMPERATURE,
                 coupling={"d": np.sqrt(gamma_right)})],
        bias=bias,
    )
    return dot.wire(leads), ng.counters_of(leads)


def main() -> None:
    print("A very asymmetric junction is nearly Poissonian: the slow barrier")
    print("sets the rate and the fast one never makes the dot wait.\n")
    print(f"{'G_L/G_R':>10}{'I_L':>16}{'S_L':>16}{'Fano':>10}")
    for ratio in (1.0, 4.0, 20.0, 100.0):
        system, counters = single_orbital(0.02 * ratio, 0.02, bias=4.0)
        result = ng.solve(system, "RTD1", counters=counters)
        current = result.current["I_L"]
        noise = result.noise[("I_L", "I_L")]
        print(f"{ratio:10.1f}{current:16.9f}{noise:16.9f}"
              f"{noise / current:10.4f}")

    print("\nAt equal barriers the dot is occupied half the time and blocks")
    print("the next electron, which regularises the train and pushes the Fano")
    print("factor below one. The limit for a symmetric single level is 1/2 for")
    print("a spinless one; spin degeneracy raises it, because two channels")
    print("share the dot.")

    print("\nThe two leads' counts are perfectly anticorrelated in the")
    print("stationary state, because charge that leaves one arrives at the")
    print("other. That is a property of the counting statistics, not an")
    print("input:")
    system, counters = single_orbital(0.08, 0.02, bias=4.0)
    result = ng.solve(system, "RTD1", counters=counters)
    auto_left = result.noise[("I_L", "I_L")]
    auto_right = result.noise[("I_R", "I_R")]
    cross = result.noise[("I_L", "I_R")]
    print(f"   S_LL = {auto_left:.9f}")
    print(f"   S_RR = {auto_right:.9f}")
    print(f"   S_LR = {cross:.9f}")
    print(f"   S_LL + S_LR = {auto_left + cross:.2e}  (must vanish)")

    print("\nThe methods that disagree about coherences disagree about the")
    print("second cumulant too, and by more than they disagree about the")
    print("current -- which is why noise is the sharper discriminator.\n")
    splitting = 0.004
    dot = ng.Hubbard(
        sites=("1", "2"),
        energy={"1": +0.5 * splitting, "2": -0.5 * splitting},
        charging=CHARGING, interaction=CHARGING,
        zeeman={"1": 0.004, "2": 0.0032},
    )
    leads = ng.biased(
        [ng.Lead("L", mu=0.0, temperature=0.02,
                 coupling={"1": 0.04, "2": 0.04}),
         ng.Lead("R", mu=0.0, temperature=0.02,
                 coupling={"1": 0.04, "2": -0.04})],
        bias=0.4,
    )
    system = dot.wire(leads)
    counters = ng.counters_of(leads)
    print(f"   {'method':10s}{'I_L':>16}{'S_L':>16}{'Fano':>10}")
    reference = {}
    for name in ("Davies", "ULE", "Redfield", "RTD1", "RTD2"):
        result = ng.solve(system, name, counters=counters)
        current = result.current["I_L"]
        noise = result.noise[("I_L", "I_L")]
        reference[name] = (current, noise / current)
        print(f"   {name:10s}{current:16.9f}{noise:16.9f}"
              f"{noise / current:10.4f}")
    spread_current = (max(v[0] for v in reference.values())
                      / min(v[0] for v in reference.values()) - 1.0)
    spread_fano = (max(v[1] for v in reference.values())
                   / min(v[1] for v in reference.values()) - 1.0)
    print(f"\n   the currents span {spread_current:.1%}, "
          f"the Fano factors {spread_fano:.1%}")


if __name__ == "__main__":
    main()
