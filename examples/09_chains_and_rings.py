#!/usr/bin/env python3
"""A chain with leads on its ends: not a dot, and the same machinery.

Nothing in the kernels knows what a dot is, so a wire is the same call with a
different graph. ``Hubbard.chain`` builds the nearest-neighbour hopping, and
which sites the leads touch is what makes this two-terminal -- geometry is a
property of the leads, not of the model.

Two things this example is honest about.

**The wall.** Every kernel is a dense matrix on the same-charge pair basis,
whose size is ``binom(2n, n)`` in the number of modes: 70 at four modes, 3432 at
seven, 12870 at eight. So a spinful four-site chain (eight modes) needs 2.6 GB
per kernel and is refused rather than swapped to death. Seven modes is
comfortable; see ``MAX_BASIS_SIZE`` in ``qmeqng.kernel``.

**The degeneracies.** A uniform chain is degenerate in every charge sector by
symmetry, so eliminating its coherences would divide by zero. That is exactly
what ``coherences="auto"`` is for, and it is the default; the warning printed
below is the library telling you that individual kernel blocks are basis
dependent in those sectors, which is true, and that observables computed with
those coherences retained are not, which is also true.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

import qmeqng as ng
from qmeqng.leads import SPINFUL

HOPPING, BIAS, TEMPERATURE, GAMMA = 0.3, 0.4, 0.05, 0.01


def wire(n_sites: int, *, spinful: bool, disorder: float = 0.0, **parameters):
    """A chain whose two end sites each carry a lead."""
    spins = SPINFUL if spinful else None
    energies = {
        f"s{index}": -0.5 + disorder * index for index in range(1, n_sites + 1)
    }
    chain = ng.Hubbard.chain(
        n_sites, hopping=HOPPING, energy=energies, spins=spins, **parameters
    )
    first, last = chain.sites[0], chain.sites[-1]
    leads = ng.biased(
        [
            ng.Lead("L", mu=0.0, temperature=TEMPERATURE,
                    coupling={first: np.sqrt(GAMMA)}, spins=spins),
            ng.Lead("R", mu=0.0, temperature=TEMPERATURE,
                    coupling={last: np.sqrt(GAMMA)}, spins=spins),
        ],
        bias=BIAS,
    )
    return chain, leads


def sweep(label: str, sizes, **options) -> None:
    print(f"\n{label}")
    print(f"{'sites':>6}{'modes':>7}{'states':>8}{'pairs':>8}"
          f"{'I_L':>15}{'seconds':>9}")
    for n_sites in sizes:
        chain, leads = wire(n_sites, **options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ng.system.DegenerateSubspaceWarning)
            system = chain.wire(leads)
            basis = ng.PairBasis.from_charges(system.charges)
            started = time.perf_counter()
            result = ng.solve(system, "RTD1", counting=False,
                              counters=ng.counters_of(leads))
            elapsed = time.perf_counter() - started
        print(f"{n_sites:6d}{len(chain.modes):7d}{system.n_states:8d}"
              f"{basis.size:8d}{result.current['I_L']:15.9f}{elapsed:9.2f}")


def main() -> None:
    sweep("spinless chain, uniform", (2, 3, 4, 5, 6), spinful=False)
    sweep("spinless chain, with a site-energy gradient (no degeneracies)",
          (2, 3, 4, 5, 6), spinful=False, disorder=0.08)
    sweep("spinful chain with on-site charging", (2, 3),
          spinful=True, charging=1.0)

    print("\nwhat happens past the wall:")
    chain, leads = wire(4, spinful=True, charging=1.0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ng.solve(chain.wire(leads), "RTD1", counting=False)
    except ng.BasisTooLargeError as error:
        print(f"   {error}")

    print("\na ring, to show the graph is arbitrary:")
    ring = ng.Hubbard.ring(4, hopping=HOPPING, energy=-0.5, spins=None)
    leads = ng.biased(
        [
            ng.Lead("L", mu=0.0, temperature=TEMPERATURE,
                    coupling={"s1": np.sqrt(GAMMA)}, spins=None),
            ng.Lead("R", mu=0.0, temperature=TEMPERATURE,
                    coupling={"s3": np.sqrt(GAMMA)}, spins=None),
        ],
        bias=BIAS,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ng.system.DegenerateSubspaceWarning)
        result = ng.solve(ring.wire(leads), "RTD1", counting=False,
                          counters=ng.counters_of(leads))
    print(f"   four sites, bonds {sorted(ring.hopping)}")
    print(f"   leads on opposite corners: I_L = {result.current['I_L']:.9f}")


if __name__ == "__main__":
    main()
