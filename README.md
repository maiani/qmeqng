# qmeq-ng

Quantum master equations for transport through an interacting nanostructure,
with full counting statistics. The device is any finite fermionic model, with
or without a pairing term; the leads are non-interacting reservoirs, normal or
superconducting, each at its own chemical potential and temperature. One call,
`ng.solve(system, method)`, returns the stationary state, the charge, spin,
energy and heat currents, and the counting statistics of charge and spin.

## Methods

| method | what it is |
|---|---|
| `RTD1` | first-order real-time diagrammatics: the golden rule with a Lamb shift |
| `Redfield` | Bloch–Redfield: first order, every coherence retained |
| `Davies` | the secular GKLS generator; positivity guaranteed |
| `ULE` | the universal Lindblad equation: coherences retained, positivity guaranteed |
| `RTD2` | second-order real-time diagrammatics: cotunnelling, with coherences retained or eliminated |
| `NEGF` | exact, for a non-interacting device, including superconducting leads in Nambu form |

Every method but `NEGF` is a weak-coupling expansion. Where each one is derived
for, and how it fails outside that domain, is
[docs/methods.md](docs/methods.md). `result.diagnostics` reports whether a
solved point is inside its method's domain, and `result.diagnostics.check()`
raises if it is not.

## Quick start

```python
import qmeqng as ng

# One spinful orbital with charging energy U, between two biased leads.
dot = ng.Hubbard(sites=("d",), spinful=True, energy=0.0, zeeman=0.2, charging=20.0)
leads = ng.biased([
    ng.Lead("L", mu=0.0, temperature=1.0, coupling={"d": 0.1}, spinful=True),
    ng.Lead("R", mu=0.0, temperature=1.0, coupling={"d": 0.1}, spinful=True),
], bias=5.0)
counters = ng.counters_of(leads)

for method in ("RTD1", "Redfield", "Davies", "ULE", "RTD2"):
    result = ng.solve(dot.wire(leads), method, counters=counters)
    print(method, result.current["I_L"], result.noise[("I_L", "I_L")])

# Without the interaction the same device is solved exactly.
free = ng.Hubbard(sites=("d",), spinful=True, energy=0.0, zeeman=0.2, charging=0.0)
exact = ng.solve(free.wire(leads), "NEGF", counters=counters)
```

`Hubbard` covers dots, chains and rings. For anything it cannot express, the
low-level layer (`FockSpace`, `Channel`, `System`) takes a Hamiltonian written
as an operator expression. [docs/api.md](docs/api.md) describes both layers.

## Installation

Python 3.14 or later. Install from a checkout:

    pip install -e .                 # NumPy and SciPy only
    pip install -e ".[notebooks]"    # to run the tutorials
    pip install -e ".[dev]"          # tests, notebooks, ruff, build

## Documentation

- [docs/](docs/index.md): the API, which method to use, the derivations
  ledger, and the literature with stable citation keys. `tests/test_docs_sync.py`
  runs every Python block in these pages.
- [examples/](examples/README.md): fourteen tutorial notebooks, from a single
  orbital to a minimal Kitaev chain. Five of them reproduce published results.
- The module docstrings are the reference manual: each one states the
  convention its module fixes and the test that checks it.
- The `qmeq-explainer` note is the source of record for the derivations. Code
  cites it by LaTeX label, for example `[explainer:eq:Wfinal]`.

## Tests

    pytest tests/                    # physics tests; run in CI
    pytest validation/ -q            # author-side; needs ".[validation]"

Second-order points take seconds each, so the full suite runs for minutes.

## Layout

    src/qmeqng/
      problem.py         what is to be solved: Hamiltonian terms and their channels
      system.py          the contract every kernel consumes: eigensystem + channels
      fockspace.py       fermionic Fock space over named modes
      hubbard.py         a Hubbard model on an arbitrary graph of sites
      zeeman.py          a Zeeman field and the spin frame along it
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
        contact.py       the contact term of the energy counting field
      reduce.py          eliminating coherences: one block set, three reductions
      observables.py     stationary state and cumulants
      noninteracting.py, negf.py, nambu.py, exact.py
                         the exact NEGF method, its scattering matrix, and
                         superconducting leads in Nambu form
      methods.py         the methods, and solve(system, method) -> Result
      result.py          Result and its StationaryState
      sweep.py           one system at many couplings without rebuilding the kernel
      diagnostics.py     whether a solved point is inside its method's domain
      compat.py          reading QmeQ's model vocabulary
      specfunc.py, dual.py
                         special functions, and dual numbers for Laplace derivatives
    tests/               physics tests; run in CI
    validation/          independent references, author-side; see validation/NOTE.md
      negf/              the exact solver graded on its own: conventions, closed
                         forms, convergence orders
      bruteforce/        exact finite-mode Nakajima--Zwanzig kernel, and the bridges
                         that evaluate this package's diagrams on the same lead
      qmeq_crosscheck/   comparison against QmeQ
    examples/            tutorial notebooks, each run by tests/test_examples.py
    scripts/             benchmark against QmeQ, notebook execution, fixture import
    docs/                API, methods, derivations and references

## Relationship to QmeQ

qmeq-ng is a successor to QmeQ in intent, not a fork. It contains none of QmeQ's
code and makes no promise of API compatibility. `qmeqng.compat.system_from_qmeq`
reads a model written in QmeQ's constructor vocabulary. `validation/qmeq_crosscheck/`
compares the two solvers on the author side, and the package never imports QmeQ.

## The benchmark

This code began as the reference solution of the `dqd-transport` task in
`terminal-bench-science`. The task's visible input and its published reference
rows are vendored in `tests/data/dqd_reference/` as a characterisation
fixture, together with the source commit.

> **Read before making this repository public.** It contains a complete,
> validated second-order RTD kernel with counting statistics for exactly the
> model that benchmark grades. Publishing it makes the `dqd-transport` task
> solvable by lookup. That may well be the right trade, but it should be a
> deliberate decision, not a side effect of `git push`.

The benchmark-private packet stays out of this repository, and the benchmark's
canary markers must not be reintroduced. `AGENTS.md`, "The benchmark
relationship", sets out the rules.

## Status

Pre-alpha. The open work is in `AGENTS.md`, under "What is open".

## License

MIT; see [LICENSE.md](LICENSE.md).
