#!/usr/bin/env python3
"""A spinful single orbital: the shortest thing worth computing.

Builds a model, wires it to leads, solves it, and reads off a current -- the
four steps every later tutorial repeats. One orbital with charging energy is
the smallest system where an interaction does something.

Coming from QmeQ, the translation is one line: its ``tleads`` entry ``t`` and
this package's ``coupling`` entry ``g`` are related by ``g = sqrt(2 pi) t``, so
a QmeQ model written with ``t0 = sqrt(gam/2 pi)`` becomes ``g = sqrt(gam)``
here. Nothing else converts -- there is no bandwidth to set, because these
kernels are cutoff free, and no ``itype``, because there is one
principal-value convention. The numerical agreement that claim rests on is
checked under ``validation/``, not here.
"""
from __future__ import annotations

import numpy as np

import qmeqng as ng

GATE, FIELD, CHARGING = 0.0, 0.0, 20.0
BIAS, TEMPERATURE = 0.5, 1.0
GAMMA = 0.5


def build() -> tuple[ng.Hubbard, list[ng.Lead]]:
    """One orbital, two spins, two leads. Four channels, because spin is
    conserved in the reservoirs and up and down are counted separately."""
    dot = ng.Hubbard(
        sites=("d",),
        energy=GATE,
        zeeman=FIELD,
        charging=CHARGING,
    )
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


def main() -> None:
    dot, leads = build()
    system = dot.wire(leads)
    counters = ng.counters_of(leads)

    print(f"{system.n_states} many-body states, "
          f"charges {system.charges.tolist()}")
    print(f"energies {np.round(system.energies, 6).tolist()}")
    print(f"channels {list(system.channel_names)}\n")

    print(f"{'method':10s} {'I_L':>14s} {'S_L':>14s} {'Fano':>8s} {'<N>':>8s}")
    for name in ("RTD1", "Redfield", "Davies", "ULE", "RTD2"):
        result = ng.solve(system, name, counters=counters)
        current = result.current["I_L"]
        noise = result.noise[("I_L", "I_L")]
        occupation = float(np.sum(system.charges * result.populations))
        print(f"{name:10s} {current:14.9f} {noise:14.9f} "
              f"{noise / current:8.4f} {occupation:8.4f}")

    # The spin current vanishes at zero field, and both leads must agree.
    result = ng.solve(system, "RTD1", counters=counters)
    print(f"\nI_L + I_R = {result.current['I_L'] + result.current['I_R']:.2e}"
          "   (charge conservation)")
    print(f"spin current at zero field = {result.current['I_L_spin']:.2e}")


if __name__ == "__main__":
    main()
