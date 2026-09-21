#!/usr/bin/env python3
"""A spinless double dot: two sites, one lead each, interaction between them.

Spinless because the physics of interest -- interference between the two
paths -- does not need spin, and ``spins=None`` is how the high-level layer
says so: one channel per lead rather than two, and no Zeeman term or on-site
charging to write.

Sweeps the interdot hopping against the gate, which is the figure that example
plots, and prints the current at a few points rather than drawing it.
"""
from __future__ import annotations

import numpy as np

import qmeqng as ng

CHARGING, BIAS, TEMPERATURE, GAMMA = 5.0, 0.5, 2.0, 1.0


def build(gate: float, hopping: float) -> tuple[ng.Hubbard, list[ng.Lead]]:
    dot = ng.Hubbard(
        sites=("l", "r"),
        energy=gate,
        hopping={("l", "r"): hopping},
        interaction={("l", "r"): CHARGING},
        spins=None,
    )
    leads = ng.biased(
        [
            ng.Lead("L", mu=0.0, temperature=TEMPERATURE,
                    coupling={"l": np.sqrt(GAMMA)}, spins=None),
            ng.Lead("R", mu=0.0, temperature=TEMPERATURE,
                    coupling={"r": np.sqrt(GAMMA)}, spins=None),
        ],
        bias=BIAS,
    )
    return dot, leads


def main() -> None:
    dot, leads = build(gate=0.0, hopping=2.0)
    system = dot.wire(leads)
    print(f"{system.n_states} states (spinless, so 2^2 not 2^4), "
          f"channels {list(system.channel_names)}\n")

    print("current through the interdot resonance, in units of Gamma")
    print(f"{'Omega/Gamma':>12}  " + "  ".join(
        f"{'Vg/U=' + format(value, '4.2f'):>12}" for value in (-0.5, 0.0, 0.5)
    ))
    for hopping in (0.5, 1.0, 2.0, 4.0):
        row = []
        for gate_over_u in (-0.5, 0.0, 0.5):
            dot, leads = build(gate=gate_over_u * CHARGING, hopping=hopping)
            result = ng.solve(dot.wire(leads), "RTD1", counting=False,
                              counters=ng.counters_of(leads))
            row.append(result.current["I_L"] / GAMMA)
        print(f"{hopping / GAMMA:12.2f}  " + "  ".join(
            f"{value:12.6f}" for value in row
        ))


if __name__ == "__main__":
    main()
