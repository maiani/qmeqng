"""Time the second-order path, against QmeQ, in one process.

Absolute seconds drift with machine load, so what this script is for is
*ratios measured side by side*. It builds one model in QmeQ's own vocabulary,
converts it with :mod:`qmeqng.compat` so that both solvers see the same
eigensystem, checks that they agree on the current before believing any
timing, and then times the four combinations that matter:

* **current only / with counting** -- counting needs ``dJ''/dE`` whatever the
  amplitudes are, so it never reaches the quadrant that skips the imaginary
  half.
* **real amplitudes / a physical flux** -- ``Im A`` multiplies ``J''``, so a
  real Hamiltonian is the one case where the imaginary half is not formed at
  all. That is the dispatch in ``rtd/second_order.py::_evaluate``, and this is
  the measurement it is made on.

QmeQ is timed on **both** its backends. Its pure-Python path is the stated
target in ``AGENTS.md`` and is the like-for-like comparison, since this package
has no compiled backend; its Cython path is what a QmeQ user actually runs, and
is the honest bar. Quoting only the first would be flattering.

``--first-order`` times this package alone: the first-order methods, with and
without counting, and the coupling sweep, on the reference point and on a
six-mode ring. There is no second implementation in the process to divide by,
so a change is judged by running it at both commits on the same machine and
comparing the two tables.

Run: python3 scripts/benchmark.py [--repeats N] [--stages | --first-order]
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qmeqng as ng
from qmeqng.compat import system_from_qmeq
from qmeqng.kernel import PairBasis
from qmeqng.rtd import diagrams, second_order

# The reference second-order point: two spinful orbitals, so 4 modes, 16
# many-body states and 4 channels. Spin-orbital order is 1up, 1dn, 2up, 2dn.
GATE, HOPPING, BIAS, TEMPERATURE = 0.2625, 0.15, 0.08, 0.05
ZEEMAN = 0.045  # splits the spin sectors, so no coherence is retained
CHARGING, INTERORBITAL = 1.0, 0.6
# Weak enough that eliminating the same-charge coherences is a controlled step
# rather than a marginal one -- the splitting beats the escape broadening by a
# factor of seven here. Cost does not depend on it; the domain does.
COUPLING = 0.25 * np.sqrt(0.5) * np.array([0.09, 0.0325])


def reference_point(flux: bool) -> dict:
    """One QmeQ ``Builder`` argument dict; ``flux`` puts a phase on the loop."""
    levels = (0.1 - GATE, -0.1 - GATE)
    hsingle = {}
    for orbital, energy in enumerate(levels):
        for spin in (0, 1):
            mode = 2 * orbital + spin
            hsingle[mode, mode] = energy + (0.5 if spin == 0 else -0.5) * ZEEMAN
    for spin in (0, 1):
        hsingle[spin, 2 + spin] = HOPPING
    coulomb = {
        (0, 1, 1, 0): CHARGING,
        (2, 3, 3, 2): CHARGING,
        (0, 2, 2, 0): INTERORBITAL,
        (1, 3, 3, 1): INTERORBITAL,
    }
    phases = (np.exp(0.29j), np.exp(-0.41j)) if flux else (1.0, 1.0)
    tleads = {}
    for lead in range(4):
        left, spin = lead < 2, lead % 2
        near, far = (0, 1) if left else (1, 0)
        tleads[lead, spin] = COUPLING[near] * (phases[0] if left else 1.0)
        tleads[lead, 2 + spin] = COUPLING[far] * (1.0 if left else phases[1])
    return dict(
        nsingle=4,
        hsingle=hsingle,
        coulomb=coulomb,
        nleads=4,
        tleads=tleads,
        mulst={lead: (+0.5 if lead < 2 else -0.5) * BIAS for lead in range(4)},
        tlst={lead: TEMPERATURE for lead in range(4)},
    )


def diagram_rows(system) -> int:
    """How many diagram rows the second-order assembly evaluates."""
    total = 0
    for family in diagrams.families(2):
        for channels in product(range(system.n_channels), repeat=2):
            rows = second_order._rows_for(
                family,
                system,
                channels,
                system.charge_sectors,
                second_order.AMPLITUDE_FLOOR_SCALE * TEMPERATURE**2,
                float(np.min(system.temperature)),
            )
            if rows is not None:
                total += rows.size
    return total


def best_of(call, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - start)
    return best


def qmeq_run(qmeq, model: dict, kerntype: str):
    extra = {}
    if kerntype.endswith("RTDnoise"):
        # QmeQ's counting is opt-in per lead; count the two source channels so
        # both sides compute the same second cumulant.
        extra["countingleads"] = [0, 1]
    builder = qmeq.Builder(
        **model,
        dband=1.0e6,
        kerntype=kerntype,
        itype=1,
        principal_part="digamma",
        **extra,
    )
    builder.solve()
    return np.asarray(builder.current, dtype=float)


STAGES = {
    "first_order_kernel": "first order",
    "second_order_kernel": "second order",
    "reduce_kernel": "reduction",
}


def stage_shares() -> int:
    """Where a solve spends itself, by stage, on the same reference point.

    A share is a property of a ratio, not of the code in the numerator, so it
    goes stale when *any* stage moves and it has to be re-measured rather than
    cited -- `ARCHITECTURE.md` E3 is the entry that records what happens when
    it is not. The wall here carries the profiler's own overhead and is not
    comparable with the timings the plain run prints; only the shares are.
    """
    method = ng.RTD(order=2, coherences="eliminate")
    print(
        f"{'quadrant':>22} {'wall':>7} {'second order':>13} "
        f"{'reduction':>10} {'first order':>12}   (profiled)"
    )
    for flux in (False, True):
        system = system_from_qmeq(**reference_point(flux))
        for counting in (False, True):
            profile = cProfile.Profile()
            profile.enable()
            ng.solve(system, method, counting=counting)
            profile.disable()
            stats = pstats.Stats(profile)
            shares: dict[str, float] = {}
            for (_, _, name), entry in stats.stats.items():
                if name in STAGES:
                    shares[STAGES[name]] = shares.get(STAGES[name], 0.0) + entry[3]
            wall = stats.total_tt
            label = ("flux" if flux else "real") + (
                ", with counting" if counting else ", current only"
            )
            print(
                f"{label:>22} {wall:6.2f}s "
                f"{100 * shares.get('second order', 0.0) / wall:12.0f}% "
                f"{100 * shares.get('reduction', 0.0) / wall:9.0f}% "
                f"{100 * shares.get('first order', 0.0) / wall:11.0f}%"
            )
    return 0


def first_order_models():
    """The normal systems the first-order timings are taken on.

    The reference point, with its flux, is 4 modes and 70 same-charge pairs. A
    spinful three-site ring threaded by a flux is 6 modes and 924 pairs, big
    enough that the kernel assembly and the dense solve both register.
    """
    yield "reference point, flux", system_from_qmeq(**reference_point(True))
    ring = ng.Hubbard.chain(
        3,
        spinful=True,
        closed=True,
        flux=0.7,
        hopping=0.3,
        energy=-0.4,
        zeeman=0.05,
        charging=1.5,
    )
    leads = ng.biased(
        [
            ng.Lead("L", mu=0.0, temperature=0.2, coupling={1: 0.1}, spinful=True),
            ng.Lead("R", mu=0.0, temperature=0.3, coupling={2: 0.08}, spinful=True),
        ],
        bias=0.5,
    )
    yield "three-site ring, flux", ring.wire(leads).system()


FIRST_ORDER = (
    ("RTD1", "RTD1"),
    ("RTD1 keep", ng.RTD(order=1, coherences="keep")),
    ("Redfield", "Redfield"),
    ("Davies", "Davies"),
    ("ULE", "ULE"),
)
SWEEP_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)


def first_order_timings(repeats: int) -> int:
    """Best-of-``repeats`` wall times of the first-order methods."""
    print(f"{'method':>12} {'current only':>13} {'with counting':>14}")
    for label, system in first_order_models():
        pairs = len(PairBasis.from_charges(system.charges).pairs)
        print(
            f"{label}: {system.n_states} states, {pairs} same-charge pairs, "
            f"{system.n_channels} channels"
        )
        for name, method in FIRST_ORDER:
            times = [
                best_of(
                    lambda: ng.solve(system, method, counting=counting),
                    repeats,
                )
                for counting in (False, True)
            ]
            print(f"{name:>12} {times[0]:12.4f}s {times[1]:13.4f}s")
        sweep = best_of(
            lambda: ng.solve_coupling_sweep(system, SWEEP_SCALES, "RTD1"),
            repeats,
        )
        print(
            f"{'RTD1 sweep':>12} {'':>13} {sweep:13.4f}s  ({len(SWEEP_SCALES)} scales)"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--stages",
        action="store_true",
        help="print stage shares of a solve instead of the comparison",
    )
    parser.add_argument(
        "--first-order",
        action="store_true",
        help="time the first-order methods on this package alone",
    )
    arguments = parser.parse_args()

    if arguments.stages:
        return stage_shares()
    if arguments.first_order:
        return first_order_timings(arguments.repeats)

    try:
        import qmeq
    except ImportError:
        qmeq = None
        print("QmeQ not importable; timing this package only.\n")

    if qmeq is not None:
        status = getattr(qmeq, "get_backend_status", dict)()
        print(f"QmeQ backend: {status.get('active', 'unknown')}\n")

    method = ng.RTD(order=2, coherences="eliminate")
    for label, flux in (("real amplitudes", False), ("physical flux", True)):
        model = reference_point(flux)
        system = system_from_qmeq(**model)
        rows = diagram_rows(system)
        print(
            f"{label}: {system.n_states} states, {system.n_channels} channels, "
            f"{rows} diagram rows"
        )

        if qmeq is not None:
            mine = ng.solve(system, method, counting=False).current_array
            theirs = qmeq_run(qmeq, model, "pyRTD")
            error = np.abs(mine - theirs).max() / np.abs(theirs).max()
            print(f"  currents agree to {error:.1e} -- timings are comparable")
            if error > 1e-9:
                print("  REFUSING to quote timings: the two solve different problems")
                return 1

        for counting in (False, True):
            what = "with counting " if counting else "current only  "
            ours = best_of(
                lambda: ng.solve(system, method, counting=counting),
                arguments.repeats,
            )
            line = f"  {what} qmeq-ng {ours:7.2f}s"
            if qmeq is not None:
                pure = "pyRTDnoise" if counting else "pyRTD"
                compiled = pure[2:]
                for kerntype in (pure, compiled):
                    bar = best_of(
                        lambda: qmeq_run(qmeq, model, kerntype),
                        arguments.repeats,
                    )
                    line += f"   {kerntype} {bar:7.2f}s ({ours / bar:5.2f}x)"
            print(line)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
