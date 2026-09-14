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
| real amplitudes, current only | 0.18 s | `pyRTD` 0.28 s | `RTD` **0.01 s** |
| real amplitudes, with counting | 2.66 s | `pyRTDnoise` 24.3 s | `RTDnoise` 19.3 s |
| flux, current only | 1.02 s | `pyRTD` 5.6 s | `RTD` 1.8 s |
| flux, with counting | 2.54 s | `pyRTDnoise` 20.7 s | `RTDnoise` 16.6 s |

Against pure Python the bar is met or beaten everywhere. Against Cython there is
**one** hole and three wins: the cheap quadrant is ~20x slower (on ~10 ms, so
read the ratio loosely), and the other three are 1.7-7.3x faster than compiled
QmeQ. Where the two differ by *language* the compiler wins; where they differ by
*algorithm* -- the closed form for `Im J`, and skipping it when it is multiplied
by zero -- the algorithm wins by more than the compiler is worth. That is the
order to keep working in. Note also that QmeQ's own compiler buys it 20x on the
cheap quadrant and only 1.2x on noise, so its noise cost is not in its compiled
loops either.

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
| QmeQ Cython | 0.01 s | 19.3 s | ~1900x |
| qmeq-ng, real amplitudes | 0.18 s | 2.66 s | 15x |
| qmeq-ng, with a flux | 1.02 s | 2.54 s | 2.5x |

**Where the time goes now, and what the floor is.** The old profile --- Ozaki
pole sums ~80%, closed forms ~20%, first-order assembly 1.3% --- describes code
that no longer exists. Re-measured on the same point:

| quadrant | wall | second order | reduction | first order |
|---|---|---|---|---|
| real, current only | 0.18 s | 64% | 30% | 4% |
| flux, current only | 1.02 s | 94% | 5% | 1% |
| real, with counting | 2.66 s | 97% | 2% | 0% |

Inside "second order" the ladder sum of [explainer:eq:Qsum] is 77% of the flux
quadrant and 86% of the counting one; in the cheap quadrant it is not evaluated
at all and what is left is row building and the closed forms.

And the ladder sum is now **throughput bound, not overhead bound**, which is the
statement the table above used to contradict. The flux/current point evaluates
7.80 M complex `psi`; at the 7.22 M/s that `scipy.special.psi` sustains on one
large array, that is 1.08 s of arithmetic inside a 1.07 s wall. There is no
call overhead left to recover. With counting it also evaluates 7.85 M
`polygamma_complex` at 10.9 M/s, so the special-function floor is ~1.8 s of a
2.6 s point and the remaining third is dual-number arithmetic.

So the way through the floor is **fewer evaluations, not faster ones**, and the
one knob that changes the count is the ladder length `RESIDUE_TERMS`. Its cost
and its accuracy on the reference point, against a converged `terms=4096`:

| terms | seconds | relative error |
|---|---|---|
| 8 | 0.45 | 1.4e-6 |
| 32 | 0.51 | 4.3e-9 |
| 64 | 0.58 | 1.6e-10 |
| 128 | 0.73 | 5.9e-12 |
| **256** (shipped) | 1.02 | 3.4e-13 |

The shipped value sits just past the knee and close to the accuracy floor:
halving it buys 1.4x and gives up seventeen-fold accuracy, which would put the
kernel above the 1e-11 the QmeQ cross-check asserts. **This corrects a claim in
WP6**, which measured the same knob on a two-level thermally biased model,
found the kernel insensitive to a thirty-two-fold cut, and concluded that 256
"buys almost nothing in a kernel". The branch-odd cancellation behind that is
real and partial, and how much of the truncation error it removes is model
dependent -- on the reference point, four orders of magnitude survive. Treat
the sum length as a genuine convergence parameter.

Real reductions from here would be structural: a closed form for the ladder
tail (the Euler--Maclaurin remainder is currently summed), or reusing `psi`
evaluations between the value and its Laplace derivative, which presently
duplicate their arguments. Compiled backends come after those, not instead of
them: a structural factor should not be paid for with a compiler.

**Keep the diagram set as data and evaluate over columns.** This is the
standing instruction the numbers above came from, and it stays whatever they
say next: a table with one row per diagram, integrals evaluated over whole
arrays. Batching does not make the mathematics faster -- `psi` sustains the
same rate on 200 elements as on 12 million -- it deletes the Python-side
overhead around it, which is what made a scalar inner loop cost four times its
own arithmetic. Do not hand-optimise those loops instead; that is how the
inherited code became unreadable, and it is the option that buys least.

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
