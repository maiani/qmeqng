# AGENTS.md

Operational guidance for AI agents working in qmeq-ng. It fixes the objective,
the scope, and the rules that are not up for negotiation per commit. The live
plan is "What is open" at the end of this file; the derivations of record are
the `qmeq-explainer` note, and the findings that changed the code are
`docs/derivations.md`.

`docs/references.md` is the stable-key list for the external literature. If a
`bibliography/` directory is present it is a local, gitignored reading stash
built from that list with `pynakes`: the papers' arXiv LaTeX sources sit in
`bibliography/references.files/<Key>.source/`, and reading those beats reading
a PDF. It is absent from a fresh clone by design; `bibliography/README.md` says
how to rebuild it.

## Objective

A **readable, generic, verifiable** quantum master equation solver: second-order
generators and real-time diagrammatic kernels with full counting statistics, for
an arbitrary particle-number-conserving device Hamiltonian coupled to
noninteracting leads. Superconducting leads are the planned extension after
energy and heat, and they lift the number-conservation qualifier; see "What is
open", step 2.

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
  `Hubbard` graph among many, not the subject. A Hamiltonian that pairs
  electrons, conserving only the parity, is solved at first order in parity
  sectors;
- second-order generators and the three closures — secular/Davies,
  Bloch–Redfield, and the universal Lindblad equation — kept distinct rather
  than conflated;
- RTD kernels at order 1 and 2. Order 3 is enumerated but its integrals are
  deferred indefinitely: nothing depends on them;
- counting statistics for charge and spin. Energy and heat currents are
  there at first and second order; their counting statistics are open, and the
  checks they unlock — energy
  conservation, the second law, Onsager reciprocity, the fluctuation theorem
  under a thermal bias — are the reason, not the heat cumulants;
- the reductions: population-only, partial (slow/fast), and full retention of
  coherences;
- unequal lead temperatures;
- observables including coherence-sensitive ones, which are the observables
  that actually discriminate between methods;
- the exact solution of a non-interacting system, `"NEGF"`, as a method beside
  the expansions, so that a device can be solved perturbatively with its
  interaction and exactly without it;
- superconducting (BCS) leads, as data in both layers, and solved exactly by
  `"NEGF"` in Nambu form for a non-interacting device.

Next, not yet built but designed for now:

- superconducting leads in the kernel methods, for an interacting device. They
  replace charge sectors by parity sectors and add anomalous lead lines, so
  they touch the block structure the design rests on. That is why new code
  should not close the door on them; see the rule "Design for leads with
  internal structure".

Out of scope, and not by accident:

- strong coupling: no RG, no NRG, no Kondo regime;
- time-dependent driving and Floquet, beyond leaving the door open;
- electron--phonon coupling and 2vN, which are scope rather than difficulty;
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
| real amplitudes, current only | 0.15 s | `pyRTD` 0.23 s | `RTD` **0.01 s** |
| real amplitudes, with counting | 0.99 s | `pyRTDnoise` 18.7 s | `RTDnoise` 15.5 s |
| flux, current only | 0.51 s | `pyRTD` 4.9 s | `RTD` 1.6 s |
| flux, with counting | 1.09 s | `pyRTDnoise` 19.5 s | `RTDnoise` 15.5 s |

One run, one process; the absolute numbers drift several tens of per cent with
machine state, which is why the ratios are the claim and the script prints
them. Against pure Python the bar is beaten by 1.5x to 19x. Against Cython
there is **one** hole and three wins: the cheap quadrant is ~24x slower (on
~10 ms, so read that loosely), and the other three are 3.1x to 16x faster than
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
| QmeQ Cython | 0.01 s | 15.5 s | ~1500x |
| qmeq-ng, real amplitudes | 0.15 s | 0.99 s | 6.6x |
| qmeq-ng, with a flux | 0.51 s | 1.09 s | 2.1x |

**Where the time goes now, and what the floor is.** Regenerate with
`scripts/benchmark.py --stages`; the wall below carries the profiler's own
overhead and only the shares are comparable with a plain timing run:

| quadrant | wall (profiled) | second order | reduction | first order |
|---|---|---|---|---|
| real, current only | 0.23 s | 64% | 27% | 7% |
| flux, current only | 0.76 s | 88% | 9% | 2% |
| real, with counting | 1.48 s | 93% | 5% | 1% |
| flux, with counting | 1.99 s | 92% | 6% | 1% |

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
building and 27% `reduce_kernel`, and that is where the remaining work is.

The one convergence parameter in that path, the ladder length
`RESIDUE_TERMS`, is now nearly free up to ~128 terms because the head's
transcendental work no longer scales with it; the cost and accuracy curve is
recorded next to the constant. It is still a real convergence parameter -- the
unequal-temperature work recorded it as buying "almost nothing in a kernel",
measured on one model, and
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

**The first-order methods, on number-conserving systems.**
`scripts/benchmark.py --first-order` times them on this package alone. There
is nothing to divide by in the process, so a change is judged by running the
script at both commits on one machine, alternately, and comparing tables.
Superconducting leads (step 2 under "What is open") must leave every row where
it is. Best of one run each, on a quiet machine:

| | reference point, 70 pairs | with counting | three-site ring, 924 pairs | with counting |
|---|---|---|---|---|
| `RTD1` | 0.02 s | 0.02 s | 0.45 s | 0.46 s |
| `RTD1`, coherences kept | 0.03 s | 0.05 s | 1.0 s | 2.7 s |
| `Redfield` | 0.02 s | 0.03 s | 1.3 s | 3.0 s |
| `Davies` | 0.09 s | 0.09 s | 100 s | 110 s |
| `ULE` | 0.23 s | 0.02 s | 20 s | 21 s |
| `RTD1` sweep, 5 scales | | 0.16 s | | 2.3 s |

The first `ULE` call carries a one-time setup, which is why its current-only
entry on the reference point exceeds its counting one. At six modes the two
GKLS generators are the cost: `Davies` is about forty times the kernel with
every coherence kept, and `ULE` about eight. That has not been profiled.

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

**Design for leads with internal structure.** Superconducting leads come
next [explainer:sec:superconducting], and a lead with a pseudospin (Nambu,
or a valley or sublattice index) is the general case they belong to. Nothing
here has to be built for it yet; what new code must not do is make it a
rewrite:

- *Sectors, not charges.* Group states through the sector abstraction
  (`System.charge_sectors`, `PairBasis`), not by comparing charges inline, so
  that parity can replace charge [explainer:eq:paritysectors] and the
  `Delta N = 2` coherences can be kept rather than discarded.
- *A line knows what it is.* Lead physics enters where a line is evaluated,
  from a description of that line, as `second_order.line_integrals` now takes
  each line's `eta`, opening branch, `mu` and `T`. Do not bake "a line joins
  opposite `eta` in one channel", or a scalar Fermi occupation, into the
  enumeration or the assembly. An anomalous line, and more generally a lead
  correlator that is a matrix over channel and pseudospin, should arrive as a
  new kind of line.
- *Closed forms stay behind that boundary.* A finite gap voids the flat band
  and with it the digamma closed forms, so the assembly must not depend on
  which integral produced a value.
- *Name the continuum identities used as shortcuts.* The four-partner
  insertion relies on a line's bare `1` integrating to zero, which is a
  flat-band statement (`docs/derivations.md` §4.6). A gapped density of
  states does not have it.
- *Amplitudes stay complex and counting stays a weight.* The superconducting
  phase lives in the tunnel amplitudes, and an Andreev process is a transfer
  of two carried by the same transfer-vector machinery.

**The API describes more than the methods solve.** A model that is physically
well defined must be expressible in the high- and low-level layers even when no
method here can solve it -- an interacting device with superconducting leads,
a lead structure no kernel reads yet, a problem with no stationary state. The
description layer refuses only what is ill posed or meaningless; each method
refuses what it cannot do, with a message naming the missing capability
(`methods.refuse_pairing` is the pattern). This is what lets a new method, or a
new combination of methods, be tried on problems that are already written down.
Before narrowing a data model to what the first solver needs, check it against
the extensions that are plausible next.

**Define, then solve.** A definition allocates nothing that grows with the
problem's Fock space: `Hubbard.wire` returns a `Problem`, the Hamiltonian as
one-body and two-body terms plus the channels, at any size. A representation a
method needs -- the many-body eigensystem (`Problem.system()`), a Gaussian
state's density matrix -- is built when that method runs or when the result is
read, and a size limit is met there, with a message, never at definition. New
description types follow the same rule: store terms, not matrices over the
Fock space, and let the solver choose the representation.

**Blocks are physics; elimination is linear algebra.** Keep them in separate
modules. Schur complements compose, so one block assembly must serve every
reduction. A reduction is never allowed to be the only way to obtain a block.

**Every physics claim carries a check, and the checks live in the test suite**,
not in comments. The ones that have already caught real errors here:

- every kernel column sums to zero, at every Laplace argument;
- the generator preserves Hermiticity, pairing `(a,b)` against `(b,a)`;
- a *degenerate* subspace may be rotated freely, since that only relabels modes
  and cannot move a current — a symmetry rather than an identity the kernel is
  built to satisfy, and the sharpest check on the coherence-indexed blocks;
- the first-order population block reproduces the golden rule;
- the coherence diagonal equals half the sum of the two states' outflow rates
  — exactly in the degenerate limit, and to `O(dE_coh / T)` away from it, which
  is the difference between the two weight placements and not an error;
- the coherence-indexed blocks and their Laplace derivatives read the weight at
  the *cut*, not at the acting vertex: `test_rtd_first_order.py` grades both
  against an interacting fixture with coherences in adjacent sectors, which is
  the only shape that can tell the two apart;
- different reductions of the same block set agree;
- the unequal-temperature path reproduces the equal-temperature *kernel*, both
  as `ΔT → 0` at a measured rate and outright when forced onto an unbiased
  system, and still converges at `Γ³` against the exact reference at a bias;
- enlarging the retained coherence set changes nothing at the retained order;
- the first- and second-order kernels, evaluated on a lead of finitely many
  modes, equal the Nakajima--Zwanzig self-energy built from matrices with no
  diagram in it, block by block and to roundoff (`validation/bruteforce/`).
  That is the only check that grades an interacting kernel's signs, branch
  ordering and transfer vectors directly, and it is what showed that the
  four-partner insertion is a continuum identity.

**Never adjust a reference value to make a test pass.** If arrays must change,
say which physical or convention change requires it. A characterisation fixture
records what the code does; it is not evidence that the code is right.

**Document conventions where they are used.** The amplitude normalisation
`t = M/sqrt(2 pi)`, the eigenbasis phase convention, the sign and orientation of
the Laplace derivative, and the cut-energy rule are the documented failure modes
of this subject — all four have now produced silent errors in this lineage,
the cut-energy rule twice: once in `Sigma_dn`, and once in `Sigma_nn` and every
Laplace derivative, which kept the operator form's placement while the kernel
itself had moved to the cut's. A convention that is not written next to the
code that depends on it will be violated.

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
    pytest validation/ -q              # author-side; qmeq_crosscheck needs QmeQ

The QmeQ cross-checks, in `tests/test_qmeq_crosscheck.py` and under
`validation/`, compare against QmeQ 1.2.0.dev10 or later. That version has the
corrected ULE Lamb-shift families and the `off_diag_corrections` option, and an
older build fails four of them. It is not on PyPI, so install it from the
checkout, compiled, and confirm the backend:

    pip install --no-deps /path/to/qmeq
    python -c "import qmeq; print(qmeq.__version__, qmeq.get_backend_status())"

Second-order points cost seconds each, so a full suite is minutes, not
seconds. Mark genuinely slow tests rather than deleting coverage. Run the
structural invariants above on every change to a kernel block — they are cheap
and they are what catches transcription errors.

## What is open

The verification programme is closed: the core library, the QmeQ cross-check,
the RTD2 validation, the noise, unequal temperatures, second order without the
non-degeneracy assumption, the performance pass, the exact finite-mode
comparison of both kernel orders, and the exact non-interacting solution as a
method (`ng.solve(system, "NEGF")`) all landed, and what they
established lives in `docs/derivations.md`, in the test docstrings, and in the
numbers above rather than in a plan. What follows is what is left, ordered by
what unblocks what. "Done" means an executable check passed.

### 1. Energy and heat — currents landed at both orders, counting statistics open

**First order is done, in both placements.** `solve(..., energy=True)` gives
`result.energy_current` and `result.heat_current` for `RTD1`, `Redfield`,
`Davies` and `ULE`. At one line the line energy is fixed rather than
integrated, and *where* it is fixed is what the closure decides. The cut
placement has the flanking resolvents pin it at the pair-energy difference
[explainer:eq:heatfirstweight]. The vertex placement has no such pair
available, and its weight is the first moment of the same integral that gives
its rate: by polynomial division that is the vertex's own transition energy
times the same weight [explainer:eq:mom1], plus a bandwidth constant that is
branch-odd and cancels between a term's two factors — so it is cutoff free
too. The transfer then enters *signed*, where the cut's enters unsigned,
because a charge-raising transition energy does not reverse with the line and
`eps_i - eps_j` does. Nothing in either derivation asks the tunnel amplitudes
to be real, so a device with a flux gets a heat current here and `NaN` from
QmeQ.

It is graded three ways. The exact non-interacting scattering result,
`"NEGF"`, fixes the *order* for both placements — the error against it
falls as `Gamma^2` beside a current that falls as `Gamma`, for charge, energy
and heat, with and without a flux. QmeQ fixes the transcription at `1e-9`,
including on interacting models the exact reference cannot reach: `pyPauli` and
`pyLindblad` against the cut placement, and `pyRedfield` against the vertex one
— which is the only external check on that weight, since the two placements
agree wherever no same-charge pair is split and the cut's oracles therefore
cannot see it. `tests/test_energy_transport.py` carries the rest: the single
level where `E = eps I` exactly, the second law, and the two features that are
not equally forced — conservation forces the unsigned transfer and is blind to
the coherence symmetrisation, which is instead shown to be immaterial. It also
carries what the vertex placement costs: conservation. The cut's weight is
pinned by the resolvents flanking the cut, which is the statement that the
energy leaving one side arrives at the other, so it conserves identically; the
vertex placement has no such identity and breaks it at `O(Gamma^2)`, one order
beyond its claim, and only once the dot is interacting. Conservation and
agreement with the cut turn out to be independent: the non-interacting
two-level dot conserves in both placements while the two weights disagree by a
few per cent.

**Second order is done for the stationary currents.** `RTD2` takes the
definition `J_alpha = -d<H_alpha>/dt` through the exact identity
[explainer:eq:energyward]: the lead-resolved kernel contracted with `H_D`, plus
a contact term `i sum_beta <[H_T,alpha, H_T,beta]>` derived from its definition
[explainer:eq:contactcomplex]. No energy moment of a diagram is needed and
`ln D` cancels pair by pair. The contact term's imaginary part carries the
occupation ratio `P_u / (P_l + P_u)` of the transition; a tunnel phase makes it
matter, and dropping it costs the order. The error against the exact Landauer
energy current falls as `Gamma^3.0` with a flux, a shared level, a thermal bias
and an exact degeneracy, and `sum_alpha J_alpha = 0` holds to `1e-12`
(`tests/test_energy_transport.py`).

**First-order energy and heat noise is done.** With `energy=True` and
`counting=True`, `RTD1`, `Davies`, `ULE` and `NEGF` return every covariance of
charge, energy and heat, from the analytic moment formula with the moments of
the tilt [explainer:eq:pinnedmoments]. At one line the tilt pins the line energy
at the pair-energy difference [explainer:eq:heatfirsttilt], so no bandwidth
enters. A Cauchy contour on the tilted generator's leading eigenvalue
[explainer:eq:eigencumulants] is used only for the higher cumulants; near a
blockade a fixed radius can cross another eigenvalue, which is why no
covariance uses it. All six covariances converge to the exact ones as
`Gamma^2.0`, and the fluctuation--dissipation theorem holds exactly for `RTD1`
and `Davies`, with a flux, while ULE breaks it at `O(Gamma)` relative, beyond
its order (`tests/test_energy_noise.py`).

**Second-order energy and heat noise is done.** The lead energy splits as
`-dH_alpha = dD_alpha + dC_alpha` plus a bounded term
[explainer:eq:energysplit]. The device energy `D_alpha` is counted by tilting each
channel-`alpha` vertex with half the eigenenergy change of the index it moves
[explainer:eq:deviceenergytilt]: no integration variable and no bandwidth, at any
order, with the phases composing through the coherence elimination as the
transfers do. Its first moment equals `Tr(H_D W_alpha rho)` to `1e-15`. The
contact term `C_alpha`, nonzero only with a shared level, is counted as a
classical source (`src/qmeqng/rtd/contact.py`): its vertex touches no device
operator, so summed over the contour its two lead lines form one composite line
at a single frequency [explainer:eq:compositeline], and the leading contact
superoperator is a two-vertex diagram on that line, whose wide-band spikes are
weighted by their support [explainer:eq:spikefractions]. Its trace is the
contact current of [explainer:eq:contactcomplex] to `1e-15`, and `ln D`
cancels between the vertex orderings. All six `RTD2` covariances converge to
the exact ones as `Gamma^3.0` with and without a shared level, with a flux, a
thermal bias and at a degeneracy, and the FDT holds for heat to `O(Gamma^2)`
relative at `U = 0` and `U = 3` (`tests/test_energy_noise.py`). Higher energy
cumulants at second order, and the fluctuation theorem below, remain open.

Heat counting needs energy moments of the same diagrams. It was once bundled
with order 3 as one item, which made it look like a bet on measuring a heat
distribution. It is not. The first moment is the heat current — thermal
conductance and thermoelectric response, ordinary measured physics — and a
capability gap besides: QmeQ's RTD returns `NaN` for `energy_current` and
`heat_current` the moment any matrix element is complex, so a device with a
flux or a transverse field gets no heat current from that kernel at all. The
second moments are thermoelectric and `dT`-driven noise and the charge--energy
cross-correlation, which is the regime unequal temperatures opened and nothing
yet uses. The
high-order heat cumulants come along free and are not the reason to build any
of it.

**What it unlocks is checks**, which is the actual argument. Five of the six
have passed; the sixth is the one that waits on the counting field. Four need
no oracle at all:

1. **Energy conservation.** `sum_alpha J_E^alpha = 0` in a stationary state
   with no driving, at `1e-13` for `RTD1`, `Davies` and `ULE`. Orienting the
   energy blocks the way the charge selector is oriented breaks it, which is
   what forces the unsigned transfer.
2. **The second law.** Entropy production `sigma = -sum_alpha J_Q^alpha /
   T_alpha` is non-negative at a voltage bias and at a thermal bias. It is the
   only check that constrains the charge and energy currents jointly, so a
   wrong `mu` in the heat subtraction survives every other check here and fails
   this one.
3. **Onsager reciprocity.** `L_ij(B) = L_ji(-B)` for the four-by-four response
   matrix of a three-lead system about equilibrium, with the affinities
   `A_N^r = mu_r/T_r - mu_ref/T_ref` and `A_E^r = 1/T_ref - 1/T_r` and the last
   lead as the reference, whose pair conservation removes. `RTD1` and `Davies`
   satisfy it exactly: what remains is the difference quotient's own `O(h^2)`,
   and it falls as `h^2`. ULE does not, at `O(Gamma^2)` — beyond the order a
   first-order kernel claims, and the same shape as the Lamb shift against
   conservation. It is what grades the charge--energy *cross* coefficients
   against each other, which no sum rule and no single-level identity reaches.

   The `-B` half of it is written but not yet independent, and the reason is
   sharper than a truncation. On a non-degenerate spectrum the first-order
   stationary state comes back exactly diagonal, so it is fixed by `|M|^2`
   rates and conjugating every amplitude leaves it alone: `L(-B) = L(B)`
   *exactly*, and the Casimir form collapses onto the symmetric Onsager one.
   Not because the kernel is covariant — the first-order generator does move
   under the reversal, in its `dn` and `nd` blocks — but because the state is
   not. What is missing is real: with three leads the exact current has a
   flux-odd part one power of `Gamma` down on itself, which `RTD2` recovers to
   a few per cent and first order returns none of. That makes the `-B` form an
   argument for second order rather than something first order settles. What
   first order does hold over QmeQ here is narrower and still real: the
   complex-amplitude case runs at all, where QmeQ's kernel returns `NaN`.

   Graded on the charge block, where `Redfield` and second order come in on
   equal terms, every closure violates exactly one order beyond what it claims:
   roundoff for `RTD1` and `Davies`, `O(Gamma)` for `Redfield` and ULE,
   `O(Gamma^2)` for `RTD2`. `Redfield`'s row recovers `Seja2016` at reversed
   flux rather than at zero field — though not its cause, which is the
   principal-value terms, and the ULE generator graded here has none. ULE's
   failure is the geometric-mean closure populating coherences that carry the
   loop phase, and the residual is entirely that flux-odd part failing to be
   antisymmetric.

   How much it matters is one number: a first-order kernel's own error against
   the exact current is about **five times the whole flux-odd part**, at every
   coupling. Nothing at first order resolves that sector, so `RTD1` returning
   none of it and ULE returning half again too much are both inside the same
   bar, and neither is an accuracy statement. `RTD2` lands within a per cent.
   What survives is the symmetry, which an error bar does not soften. This also
   retires the memory-dressing question of `NathanRudner2024`: its correction is
   `O(Gamma tau)`, the size of that same bar, so it cannot change the
   conclusion either way. `docs/derivations.md` §4.4 carries the numbers and
   what an implementation of `V^{-1}` would still have to derive.
4. **Tight coupling.** On a single non-degenerate level every electron carries
   `epsilon`, so `J_E = epsilon J_N` exactly — to `1e-10` — and hence
   `J_Q^alpha = (epsilon - mu_alpha) J_N^alpha`. An analytic identity rather
   than a sum rule, so it is what fixes the overall normalisation of the
   weight, which no conservation law can.

And two use an oracle:

5. **QmeQ, for real amplitudes.** Its `energy_current` agrees with this
   package's at `1e-9` against `pyPauli` and `pyLindblad`, which is both a
   cross-package and a cross-kernel check. The flux case has an oracle as well:
   `qmeqng.negf.current_analytic` takes an `energy_power` and a
   `mu_shift`, so the same Landauer integral returns the energy and heat
   currents and grades the `Gamma^2` error order with a flux as without.
6. **The fluctuation theorem** of step 3 below, which under a thermal bias
   cannot be *stated* without the energy counting field: the symmetry carries
   two affinities, `A_N = mu_L/T_L - mu_R/T_R` and `A_E = 1/T_R - 1/T_L`, and
   the second vanishes only at equal temperatures. Charge counting alone
   certifies nothing once `T_L != T_R`, which is exactly where the certificate
   is wanted. This is the one still open, and it is behind the second-order
   wall above rather than behind effort.

*Ends when*: an energy counting field exists at second order, cutoff free on
the stationary state and reproducing the contact term at first derivative, and
6 closes on top of it. Checks 1-5 pass today and become regression tests for that
work rather than being redone; what second order adds to 3 is a flux-odd part,
which is what would make its `-B` half independent of its `+B` half.

### 2. Superconducting leads — the next physics after energy and heat

The plan of record is [explainer:sec:superconducting], whose last subsection
gives the dependency order: parity sectors and a layout that keeps the
`Delta N = 2` coherences; the large-gap limit [explainer:eq:largegap], which
eliminates the lead exactly and leaves only normal leads for the existing
kernels; complex amplitudes throughout; counting weights that tell anomalous
lines apart; and only then a finite gap, which needs new lead integrals.

Nothing is fixed beyond that order. What each step must satisfy is the
standard the normal kernels were held to. At `U = 0` the problem is quadratic
in Nambu space, so an exact Andreev-scattering reference exists and the
convergence order can be measured against it. That reference is the `"NEGF"`
method extended to Nambu space.
The Fano factor approaching twice its single-electron value where Andreev
processes dominate is the acceptance check for the counting. The finite-mode
bridge of `validation/bruteforce/` extends too: a BCS lead of finitely many
modes is still a Fock space `validation/bruteforce/nz.py` can build.

**The lead data model landed.** `Lead(..., delta, zeeman)` builds a
`SuperconductingChannel`: one BCS reservoir with a finite gap, whose two
components the kernels see as consecutive channels. `System.pairing` holds the
gap, antisymmetric, and `System.band_offset` holds the splitting. Both are
`None` for a normal system, so the normal paths test one attribute and change
in nothing else. A field off the z axis is taken into the couplings by an SU(2)
frame, which keeps the singlet's phase. `System` refuses only what is ill posed;
several partners per channel and superconductors at different `mu` (the AC
Josephson effect) are described. Every kernel method refuses a paired system
(`methods.refuse_pairing`, also in the coupling sweep) until it reads the
pairing, and every method says separately when the reservoirs' `mu` differ,
which no stationary method can solve.

**The exact Nambu reference landed.** `"NEGF"` on a paired system runs
`qmeqng.nambu`: the BCS functions in closed form, a Matsubara sum for the
equilibrium part and a real-axis integral for the departure from it, counting
on the normal channels at any bias, with the superconductors' quasiparticle
channels in the scattering matrix [explainer:eq:nambufcs], and the Gaussian state
with its pair amplitudes. `tests/test_nambu.py` grades it against the normal
solver at zero gap and, as `1/|Delta|`, against the static pairing model, the
Andreev current, its binomial counting statistics and the large-gap Josephson
current, and its counting above the gap against the normal solver as the gap
closes, the current, and Johnson--Nyquist with quasiparticles. It refuses
energy currents, counting per superconducting component, a channel with
several partners, and a Josephson
junction out of equilibrium, which only a normal lead would make unique.
Tutorials 11 and 12 run on it. `ng.greens_function` and `ng.scattering_matrix`
expose the energy-resolved exact quantities behind it, with the conductance
matrix resolved into cotunnelling and crossed Andreev reflection;
`tests/test_problem.py` grades the zero-temperature conductance against the
derivative of the NEGF current. Tutorials 13 and 14 use them to reproduce the
two- and three-site Kitaev-chain results of `LeijnseFlensberg2012`,
`Dvir2023`, `Bordin2025` and `tenHaaf2025`, and to build the spinful devices
with spin--orbit coupling in the high-level layer. The large-gap limit in the
kernels is the next step, and this is the reference it is graded against.

**Parity sectors landed.** `System.amplitudes` holds the creation matrix
`C^c_{ba} = <b| D_c^dag |a>`. Whether a vertex creates or annihilates is set by
the operator it carries, never by a charge difference. `System.sectors`
declares what the pair basis keeps:
- charge sectors for a number-conserving device with normal channels;
- parity sectors once anything pairs electrons.

`System.from_hamiltonian` accepts a Hamiltonian that conserves only the
parity, diagonalises it by parity and gives the system no charges. The
first-order methods solve it. `tests/test_parity_sectors.py` grades all five
against the exact Nambu solution of a paired single orbital at `U = 0`, with a
Zeeman splitting, a complex pairing and complex couplings. They converge as
`Gamma^2` in the current and in the noise. Relabelling a number-conserving
system by parity changes nothing.

Second-order `RTD` and `NEGF` refuse such a system. Its two conservation
screens are `None`, because the charge a pairing term removes appears only
through coherences that the population and secular closures drop.

A number-conserving system runs the code it ran before. Its results are
bitwise identical. It makes about a hundred more trivial calls (`Sectors.above`
in place of `s + 1`), and its timings are unchanged within noise.

**A pairing term in the problem landed.** `Problem(..., device_pairing=Delta)`
holds an induced pairing, static in the frame of a superconductor at `mu = 0`.
The Hamiltonian comes back in three pieces:
- `single_particle_hamiltonian()`, the Bogoliubov--de Gennes matrix on the
  doubled `SingleParticleBasis`;
- `interaction_hamiltonian()` and `hamiltonian()`, on the `FockSpace` built on
  that basis.

`"NEGF"` reads the pairing from a problem, or off the Fock basis of a system,
and solves it exactly without an interaction. It refuses a superconducting
channel at `mu != 0` beside it, which winds against it.
`tests/test_device_pairing.py` checks:
- the Bogoliubov--de Gennes identity on the Fock space;
- `NEGF` from terms, from a system and from arrays: one answer;
- `Redfield` converging to it as `Gamma^2`;
- a large-gap superconducting lead converging to the pairing term it leaves,
  as `1/|Delta|`, through `solve` [explainer:eq:largegapderived].

*Ends when*: a proximitised dot with normal leads is graded against the exact
Nambu reference at `U = 0` and against the finite-mode kernel at finite `U`.

### 3. Make the trust argument strong enough to stand alone

The three oracles stay in the authoring pipeline regardless — they cost nothing
when they are not generating, and they are the only thing that has ever caught
a silent error here. What would let them be *relied on less*:

0. **Published closed forms, landed.** A scan of the literature for analytic
   results that reach where the three oracles do not — interacting, above first
   order, coherent — produced four of them and two bounds, and they are now
   `tests/test_analytic_oracles.py`,
   `tests/test_fluctuation_relations.py`,
   `tests/test_uncertainty_relations.py` and
   `validation/negf/test_uncertainty_bounds.py`. `docs/references.md` carries
   the equations and `docs/derivations.md` §5 what they settled. Three of those
   are worth knowing from here: the spin-valve exchange field of
   [KonigMartinek2003] is an external witness for the amplitude-conjugation
   convention and for the principal-value sector, in the interacting degenerate
   corner nothing else reaches; the Saito--Utsumi relations grade the flux-odd
   part of a *cumulant*, which is the wall §4.4 of `derivations.md` describes;
   and the uncertainty bounds are the only checks here whose expected verdict
   differs between the methods being compared.

1. **The fluctuation theorem.** The one exact constraint on the counting
   statistics that no structural identity implies, and the only candidate
   certificate for points nothing external can grade. Its third-order
   consequences at finite flux are now graded
   ([SaitoUtsumi2008, Eqs. (24)-(26)], exact at first order, violated at
   `Gamma^3` by `RTD2`); what is still open is the same list as before — the
   affinity convention for counting at one lead of a multi-channel device,
   whether a *truncated* kernel obeys the full symmetry exactly or only to its
   own order, and a spectrum comparison that survives near-degenerate
   eigenvalues — plus [SaitoUtsumi2008, Eq. (27)], which needs the equilibrium
   **third cumulant** that `observables.cumulants` does not compute.
2. **Keep the corner-coverage test green** as blocks are added
   (`test_the_ungradeable_corner_runs_nothing_new`). It is what converts
   "we believe the interacting degenerate corner" into "it runs nothing the
   graded corners do not".

### 4. Regenerate the benchmark points

Unequal temperatures landed, so thermal-bias points are available alongside
the degenerate ones. The `"NEGF"` method certifies the non-interacting points,
and step 3 is what could certify interacting ones.
Nothing else here depends on it; it is ordered by that, and moves up if the
benchmark has a date.

1. **Choose the point set.** Existing points, plus degenerate ones — and those
   should be **non-interacting and weakly coupled**. Non-interacting because
   the exact reference can then certify them at any degeneracy; weakly coupled
   because the discrimination is asymptotic: measured at `Gamma/T = 0.67` a
   population-only kernel looks *better* than a correct one, and only at
   `Gamma/T = 0.17` is it the six times worse it should be.
2. **Generate with `qmeqng`.** A benchmark-sized point (16 states, coherences
   retained) solves in about two seconds, so the pipeline is not the problem.
3. **Certify per point, and record which oracle did it.** The `"NEGF"`
   method for `U = 0` at any degeneracy; QmeQ for `U != 0` away from
   degeneracy. Any point with no independent certification is marked as such
   in the manifest, the way the present bundle marks `RTD2`'s `N_D`.
4. **Write the spec change without writing the solution.** Delete the
   non-degeneracy promise; do not replace it with a requirement phrased in the
   answer's vocabulary — no coherences, no elimination, no secular
   approximation. State it physically ("devices may have exactly degenerate
   levels"), which is information a solver gets anyway by diagonalising, and
   let the numeric grading carry the requirement. Remove the generator's
   minimum-gap and coherence-ratio screens, which exist to exclude exactly
   these points.

*Ends when*: every shipped point is either certified by an independent
implementation or explicitly marked as not, and the spec names no mechanism.

### 5. Building and drawing larger models

A Kwant-style layer for describing a device, and for drawing it, above
`Hubbard`, which today takes named sites, a hopping map and the `chain` and
`ring` shortcuts. What it should add is the vocabulary: lattices and site
families, hoppings by lattice vector, shapes cut out of a lattice, several
orbitals per site, and leads attached to a set of sites. The picture should
show the sites, the bonds with their phases, and which sites each lead
couples to, with what strength.

Two constraints decide the design. The builder produces a `Problem`, terms
and channels, and no method ever sees a lattice; a `Hubbard` hopping already
takes a matrix over the spins, which is where more orbitals per site would go.
And the size a problem can be solved at depends on the method, not on the
description: the kernel methods need the many-body Fock space, exponential in
the modes (`BasisTooLargeError` is where that shows), while `"NEGF"` and the
exact scattering tools solve a non-interacting problem of hundreds of modes.
So the builder's value is saying a ring with a flux, a proximitised double
dot or a graphene flake without transcription errors, at any size, and each
method says what it can do with it. Plotting stays an optional dependency. A
per-site orbital structure is also where a lead pseudospin would first
appear, so this and step 2 should agree on it.

### 6. A counting-statistics page in `docs/` — any time

The one documentation gap the survey found, and nothing has closed it.

### 7. The kernel at finite Laplace variable

`relaxation_spectrum` gives the poles of `[z - K(z)]^{-1}` with the memory
linearized, `K(z) = K(0) + z K_z`, which is consistent through `O(Gamma^2)`.
Finite-frequency noise, transients and the nonlinear pole problem need `K(z)`
itself. First order is a digamma of complex argument; second order needs the
closed forms `D` and `X` rewritten as analytic functions of their cut
arguments, which is a derivation for the explainer before it is code. The
plan is `frequency_dependent_kernel_devplan.md`.

*Would end when*: `K^(2)(z)` at finite complex `z` is graded against the
finite-mode brute-force kernel at the same `z`, and the finite-frequency noise
against `"NEGF"` at `U = 0`.

### Deferred indefinitely: order 3

Deferred indefinitely, and not because it is hard: nothing else depends on it.
The enumeration is already order generic — 640 families at order 3 are
enumerated and counted, and `test_rtd_diagrams.py::test_family_counts` pins
that number — so the missing piece is the order-3 integrals alone, and the work
can be picked up whenever it is wanted without anything having gone stale in
the meantime.

*Would end when*: the order-3 integrals are graded against a brute-force
numerical evaluation of the same diagrams, the way the four-partner insertion
was.
