#!/usr/bin/env python3
"""A spinful single orbital: the shortest thing worth computing.

QmeQ's ``example1a_spinful_single_orbital.py``, said in qmeq-ng, and checked
against QmeQ where the two approaches are the same approximation.

Amplitude conventions differ and the translation is one line: QmeQ's ``tleads``
entry ``t`` and this package's ``coupling`` entry ``g`` are related by
``g = sqrt(2 pi) t``, so a QmeQ example written with ``t0 = sqrt(gam/2 pi)``
becomes ``g = sqrt(gam)`` here. Nothing else needs converting -- there is no
bandwidth to set, because the kernels are cutoff free.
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

    compare_with_qmeq(system, counters)


def compare_with_qmeq(system, counters) -> None:
    """QmeQ's Pauli approach is the same approximation as ``RTD1``.

    Both are the population-only golden-rule kernel, so they must agree to
    machine precision -- not approximately. QmeQ's ``Redfield`` pairs with this
    package's ``Redfield`` the same way.

    Its ``1vN`` pairs with neither: the first-order von Neumann approach is a
    third approximation. It happens to coincide with both on *this* model,
    because a single orbital at zero field has no coherence for them to differ
    over -- which is why it is printed here alongside and not asserted.
    """
    try:
        import qmeq
    except ImportError:
        print("\n(QmeQ not installed; skipping the cross-check)")
        return

    amplitude = np.sqrt(GAMMA / (2.0 * np.pi))
    builder = qmeq.Builder(
        nsingle=2,
        hsingle={(0, 0): GATE + FIELD / 2, (1, 1): GATE - FIELD / 2},
        coulomb={(0, 1, 1, 0): CHARGING},
        nleads=4,
        tleads={(0, 0): amplitude, (1, 0): amplitude,
                (2, 1): amplitude, (3, 1): amplitude},
        mulst={0: BIAS / 2, 1: -BIAS / 2, 2: BIAS / 2, 3: -BIAS / 2},
        tlst={index: TEMPERATURE for index in range(4)},
        dband=1.0e5,
        kerntype="pyPauli",
        itype=1,
    )
    print(f"\n{'comparison':22s} {'qmeq-ng':>14s} {'QmeQ':>14s} {'rel':>10s}")
    for theirs, mine in (
        ("pyPauli", "RTD1"), ("pyRedfield", "Redfield"), ("py1vN", "Redfield"),
    ):
        builder.kerntype = theirs
        builder.solve()
        # QmeQ's channel order is (L up, R up, L down, R down).
        reference = float(builder.current[0] + builder.current[2])
        ours = ng.solve(system, mine, counters=counters,
                        counting=False).current["I_L"]
        relative = abs(ours - reference) / max(abs(reference), 1e-30)
        print(f"{theirs + ' vs ' + mine:22s} {ours:14.9f} {reference:14.9f} "
              f"{relative:10.2e}")


if __name__ == "__main__":
    main()
