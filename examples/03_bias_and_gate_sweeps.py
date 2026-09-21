#!/usr/bin/env python3
"""Stability diagrams: the Coulomb diamonds, printed rather than plotted.

Tutorial 02 swept the gate at one bias. Sweeping both at once is how a dot is
actually characterised: the differential conductance ``dI/dV`` is large only
where a charge transition sits inside the bias window, which carves the
gate-bias plane into diamonds of fixed electron number.

The diamond edges have slopes set by how the gate and the bias each move the
levels, so their widths read off ``U`` directly. This prints the map as
characters, so it survives an ssh session and a diff; the numbers behind it are
the same ones a contour plot would use.
"""
from __future__ import annotations

import warnings

import numpy as np

import qmeqng as ng
from qmeqng.system import DegenerateSubspaceWarning

# Spin degeneracy again; see Tutorial 02.
warnings.filterwarnings("ignore", category=DegenerateSubspaceWarning)

CHARGING, TEMPERATURE, GAMMA = 5.0, 0.2, 0.02
DELTA_V = 0.02


def current(gate: float, bias: float) -> float:
    dot = ng.Hubbard(sites=("d",), energy=0.0, charging=CHARGING).gated(gate)
    leads = ng.biased(
        [ng.Lead(side, mu=0.0, temperature=TEMPERATURE,
                 coupling={"d": np.sqrt(GAMMA)})
         for side in ("L", "R")],
        bias=bias,
    )
    result = ng.solve(dot.wire(leads), "RTD1", counting=False,
                      counters=ng.counters_of(leads))
    return float(result.current["I_L"])


def conductance(gate: float, bias: float) -> float:
    """Symmetric finite difference in bias, so neighbouring grid points do not
    couple the way a gradient over a stored map would."""
    return (current(gate, bias + DELTA_V)
            - current(gate, bias - DELTA_V)) / (2 * DELTA_V)


def main() -> None:
    gates = np.linspace(-2.0, CHARGING + 2.0, 29)
    biases = np.linspace(-1.5 * CHARGING, 1.5 * CHARGING, 21)

    grid = np.array([[conductance(gate, bias) for gate in gates]
                     for bias in biases])
    scale = grid.max()
    shades = " .:-=+*#"

    print(f"differential conductance, U = {CHARGING}, T = {TEMPERATURE}")
    print(f"gate {gates[0]:+.1f} .. {gates[-1]:+.1f} across, "
          f"bias {biases[0]:+.1f} .. {biases[-1]:+.1f} down")
    print(f"peak dI/dV = {scale:.6f}\n")
    for bias, row in zip(biases[::-1], grid[::-1]):
        marks = "".join(
            shades[min(int(len(shades) * value / scale), len(shades) - 1)]
            for value in row
        )
        print(f"{bias:+7.2f} |{marks}|")
    print(f"{'':7s}  " + "".join(
        "^" if abs(gate) < 0.2 or abs(gate - CHARGING) < 0.2 else " "
        for gate in gates
    ) + "   ^ = the two charge degeneracies")

    print("\nthe diamond edge: dI/dV in the N=1 valley peaks when the bias")
    print("reaches the addition energy, and falls away on either side")
    print(f"{'bias':>8}{'dI/dV in the N=1 valley':>26}")
    for bias in (0.5, 2.0, 4.0, 5.0, 6.0):
        value = conductance(0.5 * CHARGING, bias)
        print(f"{bias:8.2f}{value:26.9f}")
    print(f"\nthe peak sits at bias = {CHARGING} = U, which is how a stability")
    print("diagram measures a charging energy without fitting anything")


if __name__ == "__main__":
    main()
