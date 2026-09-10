#!/usr/bin/env python3
"""Freeze the inherited solver's numbers as a drift guard for the rewrite.

This is a *characterisation* fixture: it records what the code did on the day
the rewrite started, so that a refactor which changes a number has to say so
out loud. It is not evidence that any of these numbers is right -- the
correctness evidence is in ``validation/`` (an independent NEGF solver and a
QmeQ cross-check) and in the structural invariants in ``tests/``.

Run with an explicit destination:

    python scripts/freeze_baseline.py tests/data/baseline.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT / "src", ROOT):
    sys.path.insert(0, str(path))

from validation.reference import contracts, rtd, solver  # noqa: E402

# Operating points chosen to exercise every regime the rewrite must preserve:
# complex tunnel phases, a noncollinear field, a near-degenerate spin pair, an
# unequal-temperature point, and a quasi-degenerate coherent point.
POINTS = (
    ("cotunnelling", dict(gate=0.15, bias=0.06, thermal_bias=0.0, coupling_scale=0.5)),
    ("noncollinear", dict(gate=0.2625, bias=0.08, thermal_bias=0.0, coupling_scale=0.5)),
    ("psb_collinear", dict(gate=1.0, bias=0.6, thermal_bias=0.0, coupling_scale=0.12)),
    ("asymmetric", dict(gate=-0.6, bias=0.0, thermal_bias=0.06, coupling_scale=1.0)),
    ("coherent_b", dict(gate=0.0, bias=0.4, thermal_bias=0.0, coupling_scale=1.0)),
)
ORDERS_BY_POINT = {
    "cotunnelling": (1, 2),
    "noncollinear": (1, 2),
    "psb_collinear": (1, 2),
    "asymmetric": (1,),      # unequal temperatures: order 1 only, by construction
    "coherent_b": (1,),
}


def make_point(name, device, overrides):
    return contracts.Point(
        query_id=0, point=0, device_name=name, device=device,
        kernels=("RTD1",), **overrides,
    )


def main(destination: Path) -> None:
    packet = contracts.load_packet("validation/reference/tests/fixtures/packet.json")
    arrays: dict[str, np.ndarray] = {}

    for name, overrides in POINTS:
        point = make_point(name, packet.devices[name], overrides)
        eigen, amplitudes, mu, temperatures = solver._rtd_kernel_inputs(point)
        arrays[f"{name}/energies"] = eigen.energies
        arrays[f"{name}/charges"] = eigen.charges
        arrays[f"{name}/amplitudes"] = np.array(amplitudes)
        arrays[f"{name}/mu"] = np.array(mu)
        arrays[f"{name}/temperatures"] = np.array(temperatures)

        for order in ORDERS_BY_POINT[name]:
            kernel = rtd.RTDKernel(
                eigen.energies, eigen.charges, amplitudes, mu, temperatures,
                order=order, counting_statistics=True,
            )
            kernel.build()
            populations = kernel.stationary_populations()
            currents, covariance = kernel.current_noise_matrix(populations)
            tag = f"{name}/rtd{order}"
            arrays[f"{tag}/lead_resolved"] = kernel.lead_resolved
            arrays[f"{tag}/counting_first"] = kernel.counting_first
            arrays[f"{tag}/counting_second"] = kernel.counting_second
            arrays[f"{tag}/counting_kernel_dz"] = kernel.counting_kernel_dz
            arrays[f"{tag}/populations"] = populations
            arrays[f"{tag}/currents"] = currents
            arrays[f"{tag}/covariance"] = covariance
            arrays[f"{tag}/coherences"] = kernel.stationary_coherences(populations)
            observables = solver.solve_point_rtd(point, order)
            arrays[f"{tag}/observables"] = np.array(
                [observables[column] for column in contracts.OBSERVABLE_COLUMNS]
            )

        lindblad = solver.solve_point_lindblad(point)
        arrays[f"{name}/lindblad/observables"] = np.array(
            [lindblad[column] for column in contracts.OBSERVABLE_COLUMNS]
        )

    arrays["observable_columns"] = np.array(contracts.OBSERVABLE_COLUMNS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    print(f"wrote {len(arrays)} arrays to {destination}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: freeze_baseline.py <destination.npz>")
    main(Path(sys.argv[1]))
