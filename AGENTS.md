# AGENTS.md

Operational guidance for anyone — human or agent — working in qmeq-ng. For what
the code currently is and where it came from, read [README.md](README.md); this
file fixes the objective, the scope, and the rules that are not up for
negotiation per commit.

## Objective

A **readable, generic, verifiable** quantum master equation solver: second-order
generators and real-time diagrammatic kernels with full counting statistics, for
an arbitrary particle-number-conserving dot Hamiltonian coupled to
noninteracting leads.

Successor to QmeQ in intent, not a fork of it. We are free to choose better
conventions, orderings and interfaces, and we do not owe QmeQ API
compatibility. What we do owe is that every number this code produces can be
justified and checked.

Of the three goals, **readability comes first**, because it is the one that was
lost in the code this repository inherited and the one that makes the other two
achievable. A kernel block nobody can read is a kernel block nobody can verify.

## Scope

In scope:

- generic finite Fock-space models with `[H, N] = 0`; the double dot is one
  model in `models/`, not the subject;
- second-order generators and the three closures — secular/Davies,
  Bloch–Redfield, and the universal Lindblad equation — kept distinct rather
  than conflated;
- RTD kernels at order 1 and 2, with order 3 as a stated goal;
- counting statistics for charge and spin, with energy and heat as a stated
  goal;
- the reductions: population-only, partial (slow/fast), and full retention of
  coherences;
- unequal lead temperatures;
- observables including coherence-sensitive ones, which are the observables
  that actually discriminate between methods.

Out of scope, and not by accident:

- strong coupling: no RG, no NRG, no Kondo regime;
- superconducting or BCS leads — they break particle-number conservation and
  the charge-sector block structure the whole design rests on, so they are a
  different program;
- time-dependent driving and Floquet, beyond leaving the door open;
- being a drop-in QmeQ replacement.

## Rules

**Readability is a requirement, not a preference.** One inspectable function per
diagram class. No monolithic builders that accumulate into shared mutable state:
prefer pure functions that take an eigensystem plus channel data and return an
array. If a block cannot be computed and printed on its own, it cannot be
tested on its own, and the design is wrong.

**The performance target is QmeQ, and it is measured against both of its
backends.** `scripts/benchmark.py` builds one model in QmeQ's own vocabulary,
converts it with `qmeqng.compat` so both solvers see the same eigensystem,
refuses to quote a timing unless the two currents agree, and times them in one
process. The reference point is two spinful orbitals: 16 states, 4 channels,
22 016 diagram rows, coherences eliminated on both sides.

QmeQ's pure-Python path is the like-for-like comparison, since this package has
no compiled backend. Its Cython path is what a QmeQ user actually runs, and is
the honest bar. Quote both; quoting only the first is flattering.

| | qmeq-ng | QmeQ pure Python | QmeQ Cython |
|---|---|---|---|
| real amplitudes, current only | 0.30 s | `pyRTD` 0.43 s | `RTD` **0.02 s** |
| real amplitudes, with counting | 2.11 s | `pyRTDnoise` 37.8 s | `RTDnoise` 29.6 s |
| flux, current only | 0.96 s | `pyRTD` 9.5 s | `RTD` 3.0 s |
| flux, with counting | 2.12 s | `pyRTDnoise` 36.8 s | `RTDnoise` 30.2 s |

One run, one process; the absolute numbers drift several tens of per cent with
machine state, which is why the ratios are the claim and the script prints
them. Against pure Python the bar is beaten by 1.4x to 18x. Against Cython
there is **one** hole and three wins: the cheap quadrant is ~15x slower (on
~20 ms, so read that loosely), and the other three are 3.1x to 14x faster than
compiled QmeQ. Where the two differ by *language* the compiler wins; where they
differ by *algorithm* the algorithm wins by more than the compiler is worth.

Two structural changes got here, and neither was a compiler. The diagram set
became a table evaluated over columns, which recovered the per-call overhead
that used to be 83% of a pole-sum call. And `Im J` acquired a closed form
[explainer:eq:imagpart], which replaced the Ozaki expansion on every path that
wants it; `rtd/pole_integrals.py` is now kept only as the independent
evaluation that grades that closed form.

The marginal cost of counting is no longer near 1.0, and that is the fix
rather than a regression: the current-only path used to compute the counting
integrals and discard them.

| | current only | with counting | factor |
|---|---|---|---|
| QmeQ Cython | 0.02 s | 29.6 s | ~1500x |
| qmeq-ng, real amplitudes | 0.30 s | 2.11 s | 7.0x |
| qmeq-ng, with a flux | 0.96 s | 2.12 s | 2.2x |

**Where the time goes now, and what the floor is.** Re-measured on the same
point after the special-function pass:

| quadrant | wall | second order | reduction | first order |
|---|---|---|---|---|
| real, current only | 0.35 s | 64% | 29% | 4% |
| flux, current only | 1.01 s | 86% | 11% | 1% |
| real, with counting | 2.21 s | 93% | 5% | 1% |

The floor used to be `psi` throughput, and the way through a floor is fewer
evaluations rather than faster ones. Two changes took it, both pure NumPy, both
leaving the answer bit-identical or inside the sum's own truncation:

* **`polygamma_complex` shifts on a gathered subset and Horners its series.**
  Only ~5% of a kernel's arguments have `|z| < 16`, but masking in place still
  costs a full `abs`, `where` and allocation per iteration -- ~10 GB of traffic
  to do work on a twentieth of the data. And the series asked for `z ** (2k+n)`,
  a complex power with a runtime exponent, reaching `1e289` at the largest
  arguments a kernel produces. 2.4x on its own, output unchanged to 1e-17.
* **The ladder head uses the digamma recurrence.** Its sites are spaced by
  `T_1 / T_2`, which is exactly 1 whenever the two lines share a temperature --
  the common case, since the dispatch above sends a flux and counting here at
  one temperature too. `psi(z+1) = psi(z) + 1/z` then gives 256 sites from one
  digamma and a cumulative sum of reciprocals.

Together: **`psi` calls fell from 7.80 M to 2.19 M and `polygamma` from 7.85 M
to 2.24 M**, and the three expensive quadrants got 2.1-2.2x faster. The cheap
one did not move, because it barely touches either function -- it is 64% row
building and 29% `reduce_kernel`, and that is where the remaining work is.

The one convergence parameter in that path, the ladder length
`RESIDUE_TERMS`, is now nearly free up to ~128 terms because the head's
transcendental work no longer scales with it; the cost and accuracy curve is
recorded next to the constant. It is still a real convergence parameter -- WP6
recorded it as buying "almost nothing in a kernel", measured on one model, and
on the reference point a cut to 8 terms moves the current by 1.4e-6. Choose it
by measurement, and note the recurrence does not apply under a real thermal
bias, where the old linear cost returns.

What is left in the special functions is now ~1.1 s of `psi` per counting
point, still `scipy`'s compiled Cephes. Measured alternatives, on 7.85 M
complex arguments, all agreeing with their reference to 4-7e-16:

| | M args/s |
|---|---|
| `scipy.special.psi` | 3.45 |
| JAX, jit, CPU | 5.73 |
| numba, fused, 1 thread | 6.66 |
| numba, fused, 20 threads | 57.0 |

So a compiled backend is worth ~3x more on the expensive quadrants and nothing
on the cheap one, and `numba` is the shape that fits: no build step, no
generated sources, no `.pyx` twin to keep consistent, and `prange` where QmeQ
needs an OpenMP shim. JAX ties it single-threaded and loses badly threaded,
because the shift loop is data-dependent *per element* and XLA has no
per-element control flow -- `lax.while_loop` carries the whole array until the
worst element finishes, which is the multi-pass structure just removed.
Decided against for now: it is a dependency and an optional second
implementation, for a factor smaller than the two algorithmic ones already
taken.

**Keep the diagram set as data and evaluate over columns.** This is the
standing instruction the numbers above came from, and it stays whatever they
say next: a table with one row per diagram, integrals evaluated over whole
arrays. What batching buys is the Python-side overhead around the mathematics,
which is what made a scalar inner loop cost four times its own arithmetic; it
does not make `psi` itself faster. But *how* the batch is written matters
separately, as `polygamma_complex` showed: an array large enough to leave cache
pays for every extra pass over it, so the arrangement to aim for is one pass
over the data, not merely one call. Do not hand-optimise scalar loops instead;
that is how the inherited code became unreadable, and it is the option that
buys least.

**Blocks are physics; elimination is linear algebra.** Keep them in separate
modules. Schur complements compose, so one block assembly must serve every
reduction. A reduction is never allowed to be the only way to obtain a block.

**Every physics claim carries a check, and the checks live in the test suite**,
not in comments. The ones that have already caught real errors here:

- every kernel column sums to zero, at every Laplace argument;
- the generator preserves Hermiticity, pairing `(a,b)` against `(b,a)`;
- the first-order population block reproduces the golden rule;
- the coherence diagonal equals half the sum of the two states' outflow rates;
- different reductions of the same block set agree;
- the unequal-temperature path reproduces the equal-temperature *kernel*, both
  as `ΔT → 0` at a measured rate and outright when forced onto an unbiased
  system, and still converges at `Γ³` against the exact reference at a bias;
- enlarging the retained coherence set changes nothing at the retained order.

**Never adjust a reference value to make a test pass.** If arrays must change,
say which physical or convention change requires it. A characterisation fixture
records what the code does; it is not evidence that the code is right.

**Document conventions where they are used.** The amplitude normalisation
`t = M/sqrt(2 pi)`, the eigenbasis phase convention, the sign and orientation of
the Laplace derivative, and the cut-energy rule are the documented failure modes
of this subject — three of them have already produced silent errors in this
lineage. A convention that is not written next to the code that depends on it
will be violated.

**Cite sources for non-obvious formulas**, with the equation or section, and
explain any local sign or index adaptation instead of implying a verbatim
transcription. The derivations of record are in the `qmeq-explainer` note; the
code should point at it rather than re-deriving in comments.

## The benchmark relationship

This code began as the answer key for a live benchmark task
(`terminal-bench-science`, `dqd-transport`). Two consequences:

- **Publication is a deliberate decision, not a default.** Making this
  repository public makes that task solvable by lookup. Decide it on purpose.
- **Benchmark-private data stays out**: the hidden packet and the hidden
  reference values do not belong here, and the `harbor-canary` markers must not
  be reintroduced — they tag benchmark material and would be leaked verbatim.
- **The published reference values are vendored on purpose.**
  `tests/data/dqd_reference/` holds the task's visible input and its 86
  published reference rows, imported by `scripts/import_benchmark_reference.py`
  with the source commit recorded. They are a *characterisation* fixture: they
  record what the benchmark's own reference implementation computed, across
  three kernels and ten devices, which is coverage nothing else here provides.
  They are not evidence of physical correctness — two of those rows' families
  are now known to be wrong, and `tests/test_dqd_reference.py` says which and
  why. Vendoring them sharpens the first point above: publishing this
  repository makes the task solvable by lookup.

Cross-validation against QmeQ is legitimate here and lives under
`validation/`; it is author-side only and must never become an import
dependency of `src/`.

## Testing

    pip install -e .
    pytest tests/                      # physics tests
    pytest validation/ -q              # needs QmeQ, author-side

Second-order points cost seconds each, so a full suite is minutes, not
seconds. Mark genuinely slow tests rather than deleting coverage. Run the
structural invariants above on every change to a kernel block — they are cheap
and they are what catches transcription errors.

## Open items

Tracked in README.md under "Next steps". The two that gate everything else: get
the benchmark I/O out of the core, and rebuild the first-order kernel as a
single enumeration so that the coherence-to-coherence block exists at all.
