#!/usr/bin/env python3
"""Where the methods disagree, and an analytic result that grades them.

Every method here shares the same golden-rule rates, so a current at weak
coupling does not discriminate between them. Two things do:

* **a coherence-weighted observable.** The occupation of the orbital
  combination the drain does *not* couple to is not diagonal in the energy
  eigenbasis, so it reads the same-charge coherences directly. A secular
  generator cannot populate them at all.
* **an exactly known limit.** A serial double dot at large bias has a closed
  form, so the methods can be graded rather than only compared with each other.

Run the first on a near-degenerate double dot, where the coherences matter
most, and sweep the coupling so the disagreement can be seen to scale. The
second cumulant is the other discriminator; Tutorial 07 takes that up.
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
        print(f"   {'method':10s}{'I_L':>16}{'<N>':>9}{'<N_dark>':>11}")
        for name in METHODS:
            result = ng.solve(system, name, counting=False, counters=counters)
            occupation = float(np.sum(system.charges * result.populations))
            print(f"   {name:10s}{result.current['I_L']:16.9f}"
                  f"{occupation:9.4f}{result.expectation(dark):11.5f}")
        print()

    print("Davies is secular, so it cannot populate a coherence at all:")
    dot, leads = build(1.0)
    system = dot.wire(leads)
    for name in ("Davies", "ULE"):
        result = ng.solve(system, name, counting=False)
        off_diagonal = result.density - np.diag(np.diag(result.density))
        print(f"   {name:8s} largest off-diagonal element of rho: "
              f"{np.abs(off_diagonal).max():.3e}")

    large_bias_check()


def large_bias_check() -> None:
    """The methods graded against a result that is not one of them.

    A serial double dot at infinite bias, with charging large enough to forbid
    double occupation, has the closed form of T. H. Stoof and Yu. V. Nazarov,
    Phys. Rev. B 53, 1050 (1996), Eq. (8),

        I = T^2 G_R / (T^2 (2 + G_R/G_L) + G_R^2/4 + eps^2)

    with T the interdot hopping and eps the detuning. Every method that keeps
    the same-charge coherences must reproduce it exactly; one that drops them
    cannot, and the size of its error is the size of the interference it threw
    away.
    """
    charging, bias, temperature = 1.0e3, 100.0, 0.05
    print("Graded against Stoof-Nazarov Eq. (8), the exact large-bias current")
    print("of a serial double dot. Coherent methods must be exact here.\n")
    print(f"   {'2T/G':>6}{'eps':>6}  " + "".join(
        f"{name:>16}" for name in ("exact", "ULE", "Davies")
    ))
    for hopping, detuning in ((0.1, 0.0), (0.5, 0.0), (2.0, 0.0),
                              (0.5, 1.0), (0.5, 2.0)):
        gamma = 0.5
        dot = ng.Hubbard(
            sites=("l", "r"),
            energy={"l": +0.5 * detuning, "r": -0.5 * detuning},
            hopping={("l", "r"): hopping},
            interaction={("l", "r"): charging},
            spins=None,
        )
        leads = ng.biased(
            [ng.Lead("L", mu=0.0, temperature=temperature,
                     coupling={"l": np.sqrt(gamma)}, spins=None),
             ng.Lead("R", mu=0.0, temperature=temperature,
                     coupling={"r": np.sqrt(gamma)}, spins=None)],
            bias=bias,
        )
        system = dot.wire(leads)
        counters = ng.counters_of(leads)
        exact = hopping**2 * gamma / (
            3 * hopping**2 + gamma**2 / 4 + detuning**2
        )
        values = []
        for method in (ng.ULE(lamb_shift="none"), ng.Davies(lamb_shift="none")):
            result = ng.solve(system, method, counting=False,
                              counters=counters)
            values.append(result.current["I_L"])
        print(f"   {2 * hopping / gamma:6.1f}{detuning:6.1f}  "
              f"{exact:16.9f}" + "".join(f"{v:16.9f}" for v in values))

    print("\nThe ULE reproduces it to machine precision. The secular Davies")
    print("generator returns G/3 = 0.1667 for every hopping in the first")
    print("three rows: it treats the two one-electron eigenstates as")
    print("independently populated channels, so its current saturates and")
    print("does not vanish as the dots decouple. At 2T/G = 0.4 that is three")
    print("times the exact answer, and the ratio grows without bound as the")
    print("hopping falls. Detuning splits the eigenstates and the secular")
    print("error shrinks, which is the criterion for using it at all.")

    print("\nKeeping the ULE Lamb shift moves the current off that formula:")
    print(f"   {'eps':>6}{'shift off':>16}{'shift on':>16}{'rel':>10}")
    for detuning in (0.0, 1.0, 2.0):
        gamma, hopping = 0.5, 0.5
        dot = ng.Hubbard(
            sites=("l", "r"),
            energy={"l": +0.5 * detuning, "r": -0.5 * detuning},
            hopping={("l", "r"): hopping},
            interaction={("l", "r"): charging},
            spins=None,
        )
        leads = ng.biased(
            [ng.Lead("L", mu=0.0, temperature=temperature,
                     coupling={"l": np.sqrt(gamma)}, spins=None),
             ng.Lead("R", mu=0.0, temperature=temperature,
                     coupling={"r": np.sqrt(gamma)}, spins=None)],
            bias=bias,
        )
        system = dot.wire(leads)
        counters = ng.counters_of(leads)
        off, on = (
            ng.solve(system, method, counting=False,
                     counters=counters).current["I_L"]
            for method in (ng.ULE(lamb_shift="none"), ng.ULE())
        )
        print(f"   {detuning:6.1f}{off:16.9f}{on:16.9f}"
              f"{abs(on - off) / off:10.2e}")
    print("\nThat is a renormalisation, not an error: the shift is a")
    print("Hamiltonian, and the same closed form is exact again at the")
    print("detuning and hopping it renormalises. tests/test_lindblad.py")
    print("asserts that identity to 1e-9 and derives the shift's size.")


if __name__ == "__main__":
    main()
