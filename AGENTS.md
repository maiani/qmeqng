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

**The performance target is QmeQ's pure-Python path, and it is measured.**
On the reference second-order point (16 states, 4 channels, 22 016 diagrams),
all three timed in one process so the ratios are meaningful:

| | seconds |
|---|---|
| QmeQ `pyRTD`, order 2, current only | 8.8 |
| QmeQ `pyRTDnoise`, order 2, with counting | 16.4 |
| qmeq-ng, full point including noise | 29.0 |

So on noise -- the quantity this code actually computes -- we are **1.8x**
above the bar, and on current only we are about 2x above it. Absolute numbers
drift with machine load; quote ratios measured in one process.

The marginal cost of counting is where the two differ most:

| | current only | with noise | factor |
|---|---|---|---|
| QmeQ pure Python | 8.8 s | 16.4 s | 1.9x |
| qmeq-ng | 16.2 s | 16.7 s | 1.03x |

That 1.03x is not virtue, it is dead work: the second-order assembly computes
the counting integrals unconditionally and discards them when counting is off,
so the current-only path subsidises a noise calculation nobody asked for. The
marginal architecture is right; the fix is subtraction.

Route to the target, in order of payoff: skip the counting integrals when
counting is off (current-only lands near parity); batch the evaluation over
diagrams, recovering the per-call overhead quantified below (3-4x on both
paths); replace the finite-difference Laplace derivative with the analytic one
so the 1.03x marginal factor survives the speedup. Compiled backends -- Cython
as QmeQ does it, or something newer -- come after that, not instead of it: a
structural factor should not be paid for with a compiler.

**Performance matters in exactly one place, and the numbers are known.**
Measured on a real second-order point:

| | cost | share |
|---|---|---|
| Ozaki pole sums (66 048 calls) | ~20 s | ~80% |
| closed-form integrals | ~5 s | ~20% |
| entire first-order assembly | 0.23 s | 1.3% |

And inside one pole-sum call (365 us): 62 us is the 197 `psi` evaluations,
303 us -- **83%** -- is Python-side per-call overhead. So the dominant cost is
not the special functions; it is the scalar-at-a-time call structure around
them. `psi` runs at ~3.2 M/s whether called on 197 elements or 12 million, so
batching does not make the mathematics faster: it deletes the overhead.

Two consequences for how to write this code. Write the assembly so that the
diagram set is *data* -- a table with one row per diagram -- and evaluate the
integrals over whole columns; that recovers the 83% and is a prerequisite for
ever recovering it. Do not hand-optimise scalar inner loops: that is how the
inherited code became unreadable, and it is the option that buys least, since
the scalar path is already paying most of its time to overhead.

Past that, the floor is `psi` throughput (~4 s for the current three-scale
Richardson scheme), and the way through a floor is fewer evaluations, not
faster ones: analytic Laplace derivatives instead of finite differences remove
two thirds of the calls, and the closed forms remove the Richardson
extrapolation entirely where they apply.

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
- the unequal-temperature forms reproduce the equal-temperature ones as
  `ΔT → 0`;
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
