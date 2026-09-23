# qmeq-ng

A next-generation quantum master equation solver: Lindblad and real-time
diagrammatic (RTD) kernels with full counting statistics, for an interacting
device with a generic particle-number-conserving Hamiltonian.

## Provenance

This is a copy of the reference solver from

    terminal-bench-science/tasks/physical-sciences/physics/dqd-transport
    at commit bd27c980

which was written as the **answer key** for that benchmark task. The physics is
unchanged by the copy; the derivations behind it are written up separately in
the `qmeq-explainer` note.

> **Read before making this repository public.** It contains a complete,
> validated second-order RTD kernel with counting statistics for exactly the
> model that benchmark grades. Publishing it makes the `dqd-transport` task
> solvable by lookup. That may well be the right trade — but it should be a
> deliberate decision, not a side effect of `git push`.

### What the copy changed (no physics)

- **Benchmark canary markers stripped.** Those markers exist to tag benchmark
  material; they must not travel into an unrelated package, and publication
  would leak them verbatim.
- The package was renamed to `qmeqng`, and per-file `sys.path` surgery into
  the benchmark tree was replaced by `tests/conftest.py`.
- The hidden packet is benchmark-private and is not vendored. The task's
  visible input and its published reference rows are vendored in
  `tests/data/dqd_reference/`, with the source commit recorded; `AGENTS.md`
  says why and what they are evidence of.
- The benchmark's double-dot model and packet schema live under
  `validation/qmeq_crosscheck/`, author-side. The package itself builds the
  double dot as one `Hubbard` model among many.

## Layout

    src/qmeqng/
      system.py          the contract every kernel consumes: eigensystem + channels
      fockspace.py       fermionic Fock space over named modes
      hubbard.py         a Hubbard model on an arbitrary graph of sites
      leads.py           leads, their channels, and the counters that recombine them
      kernel.py          the density-matrix layout and the transfer-resolved kernel
      lindblad.py        GKLS generators: Davies and the universal Lindblad equation
      rtd/
        diagrams.py      real-time diagrams enumerated from the rules, any order
        first_order.py   the two-vertex kernel on the whole density matrix
        second_order.py  the four-vertex blocks, assembled over a diagram table
        integrals.py     equal-temperature closed forms of the four-vertex integrals
        unequal_integrals.py, unequal_temperature.py
                         the same integrals at a thermal bias
        pole_integrals.py
                         an independent evaluation of Im J, off the production path
      reduce.py          eliminating coherences: one block set, three reductions
      observables.py     stationary state and cumulants
      methods.py         methods, results, and solve(system, method) -> Result
      sweep.py           one system at many couplings without rebuilding the kernel
      diagnostics.py     whether a solved point is inside its method's domain
      compat.py          reading QmeQ's model vocabulary
      specfunc.py, dual.py
                         special functions, and dual numbers for Laplace derivatives
    tests/               physics tests; run in CI
    validation/          independent references, author-side; see validation/NOTE.md
      negf/              exact non-interacting scattering reference
      bruteforce/        exact finite-mode Nakajima--Zwanzig kernel, and the bridges
                         that evaluate this package's diagrams on the same lead
      qmeq_crosscheck/   comparison against QmeQ
    examples/            tutorial notebooks, each run by tests/test_examples.py
    scripts/             benchmark against QmeQ, fixture import
    docs/                API, methods, derivations and references

## Lindblad shift validation

The ULE uses Nathan--Rudner D7 with corrected D8 from the
[2021 erratum, Eq. (6)](https://doi.org/10.1103/PhysRevB.104.119901).
For lower and upper intermediate charge sectors the corrections are
`delta_f(-x1,-x2)` and `delta_f(y1,y2)`, respectively. Direct geometric
principal-value tests cover each family separately, its assembly, diagonal
perturbation theory, and the common bandwidth logarithm. Agreement with QmeQ
or the benchmark is an additional consistency check, not independent proof.

The vendored benchmark bundle remains an immutable historical characterization;
its superseded Lindblad rows are not current correctness targets. The live
benchmark's regenerated keys are checked by its author-side qmeq-ng verifier.
See [the derivation notes](docs/derivations.md) for energy conventions.

## What is next

The plan lives in `AGENTS.md`, under "What is open".

## Requirements

Python 3, NumPy, SciPy. The QmeQ cross-check under `validation/` additionally
needs QmeQ, and is author-side only.
