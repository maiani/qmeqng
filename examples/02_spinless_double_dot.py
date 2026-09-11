#!/usr/bin/env python3
"""A spinless double dot: two sites, one lead each, interaction between them.

QmeQ's ``example2_spinless_double_dot.py``. Spinless because the physics of
interest -- interference between the two paths -- does not need spin, and
``spins=None`` is how the high-level layer says so: one channel per lead rather
than two, and no Zeeman term or on-site charging to write.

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

    compare_with_qmeq()


def compare_with_qmeq() -> None:
    try:
        import qmeq
    except ImportError:
        print("\n(QmeQ not installed; skipping the cross-check)")
        return
    amplitude = np.sqrt(GAMMA / (2.0 * np.pi))
    print(f"\n{'gate':>6}{'hopping':>9} {'qmeq-ng':>14} {'QmeQ Pauli':>14} "
          f"{'rel':>10}")
    for gate, hopping in ((0.0, 2.0), (-2.5, 1.0), (2.5, 4.0)):
        builder = qmeq.Builder(
            nsingle=2,
            hsingle={(0, 0): gate, (1, 1): gate, (0, 1): hopping},
            coulomb={(0, 1, 1, 0): CHARGING},
            nleads=2,
            tleads={(0, 0): amplitude, (1, 1): amplitude},
            mulst={0: BIAS / 2, 1: -BIAS / 2},
            tlst={0: TEMPERATURE, 1: TEMPERATURE},
            dband=1.0e5,
            kerntype="pyPauli",
            itype=1,
        )
        builder.solve()
        reference = float(builder.current[0])
        dot, leads = build(gate, hopping)
        ours = ng.solve(dot.wire(leads), "RTD1", counting=False,
                        counters=ng.counters_of(leads)).current["I_L"]
        relative = abs(ours - reference) / max(abs(reference), 1e-30)
        print(f"{gate:6.2f}{hopping:9.2f} {ours:14.9f} {reference:14.9f} "
              f"{relative:10.2e}")


if __name__ == "__main__":
    main()
