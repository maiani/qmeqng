#!/usr/bin/env python3
"""Where the methods disagree, and the observable that can see it.

Every method here shares the same golden-rule rates, so a current at weak
coupling does not discriminate between them. Two things do:

* **a coherence-weighted observable.** The occupation of the orbital
  combination the drain does *not* couple to is not diagonal in the energy
  eigenbasis, so it reads the same-charge coherences directly. A secular
  generator cannot populate them at all.
* **the second cumulant**, which is a statement about correlations between
  successive transfers rather than about any single rate.

Run it on a near-degenerate double dot, where the coherences matter most, and
sweep the coupling so the disagreements can be seen to scale.
"""
from __future__ import annotations

import numpy as np

import qmeqng as ng

SPLITTING, CHARGING, BIAS, TEMPERATURE = 0.004, 5.0, 0.4, 0.02
METHODS = ("Davies", "ULE", "Redfield", "RTD1", "RTD2")


def build(scale: float):
    """Two nearly degenerate orbitals; the drain couples to one combination."""
    dot = ng.Hubbard(
        sites=("1", "2"),
        energy={"1": +0.5 * SPLITTING, "2": -0.5 * SPLITTING},
        charging=CHARGING,
        interaction=CHARGING,
        zeeman={"1": 0.004, "2": 0.0032},
    )
    amplitude = np.sqrt(scale) * 0.04
    leads = ng.biased(
        [
            ng.Lead("L", mu=0.0, temperature=TEMPERATURE,
                    coupling={"1": amplitude, "2": amplitude}),
            ng.Lead("R", mu=0.0, temperature=TEMPERATURE,
                    coupling={"1": amplitude, "2": -amplitude}),
        ],
        bias=BIAS,
    )
    return dot, leads


def main() -> None:
    print("The drain couples to the antisymmetric combination, so the")
    print("symmetric one is dark to it. Its occupation is pure coherence.\n")

    for scale in (1.0, 0.25):
        dot, leads = build(scale)
        system = dot.wire(leads)
        counters = ng.counters_of(leads)
        dark = ng.dark_mode_number(
            dot.space(), dict(zip(("1", "2"), (0.04, -0.04)))
        )
        print(f"coupling scale {scale}")
        print(f"   {'method':10s}{'I_L':>14}{'S_L':>14}"
              f"{'S/I':>8}{'<N>':>8}{'<N_dark>':>10}")
        for name in METHODS:
            result = ng.solve(system, name, counters=counters)
            current = result.current["I_L"]
            noise = result.noise[("I_L", "I_L")]
            occupation = float(np.sum(system.charges * result.populations))
            print(f"   {name:10s}{current:14.9f}{noise:14.9f}"
                  f"{noise / current:8.3f}{occupation:8.4f}"
                  f"{result.expectation(dark):10.5f}")
        print()

    print("Davies is secular, so it cannot populate a coherence at all:")
    dot, leads = build(1.0)
    system = dot.wire(leads)
    for name in ("Davies", "ULE"):
        result = ng.solve(system, name, counting=False)
        off_diagonal = result.density - np.diag(np.diag(result.density))
        print(f"   {name:8s} largest off-diagonal element of rho: "
              f"{np.abs(off_diagonal).max():.3e}")

    print("\nThe partial reduction keeps exactly the pairs it must, and the")
    print("threshold is a convergence parameter -- raising it stops mattering:")
    print(f"   {'threshold':>10}{'retained':>10}{'I_L':>16}")
    for threshold in (0.0, 5.0, 50.0, 500.0):
        result = ng.solve(
            system,
            ng.RTD(order=2, coherences="auto", degeneracy_threshold=threshold),
            counting=False,
            counters=ng.counters_of(leads),
        )
        print(f"   {threshold:10.1f}{result.retained_coherences:10d}"
              f"{result.current['I_L']:16.9f}")


if __name__ == "__main__":
    main()
