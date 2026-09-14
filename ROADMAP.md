# Work packages

Ordered by how much everything else depends on them. Each names its own
acceptance test, because "done" for a physics kernel means an executable check
passed, not that code was written.

Status: **done** · **partial** · **open**.

---

## WP1 — The core library and its verification · **done**

The layers below the front door, and the evidence that each is right.

| piece | acceptance |
|---|---|
| generic Fock space, eigensystem, scalar functions | anticommutators exact; one documented state order and phase |
| first-order kernel on the full `(d, n)` basis | golden rule, trace preservation, Hermiticity, coherence-diagonal rule; `W_nn` exists |
| RTD diagram enumeration from the rules | reproduces all 16 order-2 blocks and their row labels; counts 16 / 640 / 37888 |
| four-vertex closed forms + pole expansion | five limits reached continuously; contour reach a convergence parameter |
| three reductions (eliminate / auto / keep) | quotient property; threshold a convergence parameter; the three agree away from degeneracy |
| Davies and ULE closures | GKLS form, shared golden-rule rates, three Lamb shifts agreeing on the diagonal |
| cumulants from transfer-resolved blocks | moments *are* the tilted kernel's derivatives; Johnson–Nyquist to 5e-10 |
| grading against exact non-interacting reference | RTD1 order 2.00, RTD2 order 2.96–2.99 |

219 tests, `ruff` clean. Three conventions were settled by the exact reference
and by nothing else; see `docs/derivations.md`.

## WP2 — Align the note with what was found · **done**

Five corrections and four additions landed upstream, each with a verification
script: `check_lamb_shift_weights.py`, `check_degenerate_limits.py` and
`check_first_order_generator.py` are new, and
`check_two_temperature_master.py` was repaired: its degenerate branch had never
run, because it called `scipy.special.polygamma` at a complex argument, which
scipy does not support and never has. All nine scripts pass; the note builds at
67 pages with no undefined references; `docs/derivations.md` is the ledger from
this side.

## WP3 — Port QmeQ's examples to the new API · **done**

Four examples in `examples/`. Two are QmeQ's own, and they run QmeQ alongside:
`RTD1` against `pyPauli` and `Redfield` against `py1vN` agree to 2e-15 and
7e-15. The other two are a chain and a ring (QmeQ has no chain example) and the
case that discriminates between the five methods.

They also found a real bug: RTD2 returned `nan` for a spinful dot at zero field,
because the degenerate spin pair cannot be eliminated. `coherences="auto"` is
now the default and the bare resolvent raises instead of clamping.

## WP4 — Wire the live QmeQ cross-check into the suite · **done**

`qmeqng/compat.py` reads QmeQ's model vocabulary -- `nsingle`, `hsingle`,
`coulomb`, `nleads`, `tleads`, `mulst`, `tlst` -- and returns a `System`. One
direction: the *input* side is where compatibility is cheap, the output side is
where it would re-import the friction `docs/api.md` catalogues. Arguments with no
counterpart (`dband`, `itype`, `indexing`, `kerntype`, ...) are refused by name
with the reason, not accepted and ignored.

`tests/test_qmeq_crosscheck.py` runs under `-m qmeq` and keeps three claims
apart: identical approximations agree to ~1e-16 (`pyPauli`/`RTD1` on every model,
`pyRedfield`/`Redfield` on real ones); nonsecular closures may differ by a
bounded amount that shrinks with the coupling; and `py1vN` pairs with neither.

It found two convention errors. The amplitude conversion is `g = sqrt(2 pi) t`
with **no** conjugation -- the inherited NEGF adapter conjugated, which is
invisible unless a lead reaches two modes with complex amplitudes, and its own
round-trip helper inverted the same mistake so the gauge test could not see
either. And `py1vN` is not `Redfield`; it only looked that way on a model with
no coherences.

## WP4b — Audit, screens, and documentation that is executed · **done**

The features that exist, checked rather than assumed. `qmeqng.diagnostics`
screens a solved point against the domain its method was derived in, separating
identities (a violation is a defect) from domain conditions (nothing is wrong
with the code and the answer is still wrong); `tests/test_invariants.py` asserts
nine structural identities across *every* method rather than one;
`tests/test_docs_sync.py` executes every example in the docs and in the package
docstring.

That last one found three defects in the documentation on its first run: two
result accessors that had been removed, a headline example whose model was past
the basis size wall, and an operating point at four times the coupling the
methods are valid at. `docs/from-qmeq/` is gone: the two bibliography entries
worth keeping moved into `docs/references.md`, which also records why each of
the fourteen inherited pages went -- including the RTD-kernel conventions, whose
derivation reaches the resolvent orientation `docs/derivations.md` §1.4 had to
correct.

One known gap: counting statistics has no page. The mechanism -- a
transfer-resolved decomposition rather than a numerical derivative -- is
documented in `qmeqng.observables` and `qmeqng.kernel` and in the note, but not
for a reader.

## WP4c — RTD2 validated against two independent implementations · **done**

`Sigma_dn` carried the wrong relative sign between its two principal values for
this package's entire life, and every structural check passed throughout. The
benchmark's second-order currents were out by 3.6%, its occupations by 1e-4 and
its noise by 11%; they are now reproduced to 1e-11, 2e-13 and 2e-6. Against
QmeQ's own `pyRTD` the agreement is machine precision at every interaction
strength with real amplitudes. See `docs/derivations.md` §1.2.

What made it findable was an *interacting* cross-check.
`tests/test_negf_orders.py` grades against an exact solution that exists only at
`U = 0`, and the defect is invisible there — it enters observables through
`Re{-i Sigma_dn G Sigma_nd}` and at zero interaction lands in the null direction
of the stationary problem [explainer:sec:orderleak]. Every convergence order in
this repository had been measured on non-interacting models.

## WP5 — The RTD2 noise · **done**

Closed by the `Sigma_dn` fix, and it was never a defect in the second cumulant.
The noise now converges at relative order 1.99–2.01 — third-order accurate —
on every model and every reduction mode, and differs from QmeQ's `pyRTDnoise`
only at `Gamma^3`.

The whole investigation had chased the cumulant formulas because the symptom
was "current order 3, noise order 2". [explainer:eq:matchedorders] says a
complete kernel gives both cumulants the same order, so a mismatch is a
diagnosis that the kernel is incomplete — and the kernel was. See
`docs/derivations.md` §4.1 and §1.2.

## WP6 — Unequal temperatures above first order · **done**

`RTD2` and `RTDnoise` accept a thermal bias. `rtd/unequal_integrals.py` is the
integral path a biased system takes, and it replaces *both* equal-temperature
modules at once: `rtd/integrals.py`, whose closed forms rest on a Bose identity
that needs one exponential scale, and `rtd/pole_integrals.py`, whose Ozaki
expansion is used as quadrature for the imaginary part. Nothing else about the
assembly changes — the enumeration, the cut energies, the insertion and the
bandwidth cancellation are all blind to the bias [explainer:sec:dTsafe].

**The map.** [explainer:eq:specialisation] and [explainer:eq:imagpart] say which
master integral a diagram is: `a_k = s E_k - i0` for all three cut constants,
each line's chemical potential carrying its own electron--hole sign, and

    J'  =  s Im M^-        J'' = - Re M^-

It was derived rather than guessed, for the reason recorded below, and checked
where both sides are known — at one temperature, against the quoted closed forms
and against the pole expansion, for both topologies and both branches at
`mu != 0` and `T != 1`, with the residual falling linearly in the infinitesimal.
The branch placement is the part no obvious test can see: the nested family
admits four of the eight sign assignments and the crossed family admits one, so
the topology with no closed form of its own is what fixes it
([explainer:sec:branchplace], `check_unequalT_specialisation.py` upstream).

**What it removed.** `J''` had no cutoff-free closed form and was the dominant
cost of a second-order point; [explainer:eq:imagpart] is one, and it holds at
equal temperatures too. And the rational temperature snap turns out not to be a
cost of a kernel at all: the only piece of [explainer:eq:MQPL] that needs a
common period is `P`, `P` is exactly the branch difference
[explainer:eq:branchjump], and the branch a diagram calls for is the one without
it [explainer:eq:Mminusclosed]. `commensurate_temperatures` therefore serves
`M` itself and nothing in the kernel path reaches it —
`tests/test_rtd_unequal.py` asserts that by patching it to raise.

A second economy came out of the same structure. The leading truncation error of
`Q` is asymptotically independent of the cut constants, so it enters a diagram as
`s x constant` — branch-odd, and cancelled by the branch partner exactly as the
bandwidth logarithm is. A kernel built with 8 ladder terms agrees with one built
with 4096 to 2e-15. The shipped 256 buys accuracy in a *diagram*, which is what
the map tests compare, and almost nothing in a kernel.

**Cost.** Not a penalty. On a benchmark-sized point with complex hopping the
thermal-bias path is about three times *faster* than the equal-temperature one —
14s against 43s for a current, 40s against 87s with counting — because the Ozaki
expansion evaluates three contour scales per row and the ladder sum one. The
exception is real amplitudes with no counting, where the equal-temperature path
skips the imaginary part entirely and the closed form cannot, since it supplies
both halves at once. See `docs/derivations.md` §4.2 for what that implies for
the equal-temperature path.

**A second oracle, and the stronger one.** QmeQ evaluates the same
unequal-temperature integrals by the other route — the finite-cutoff Ozaki
construction, with `dband` kept as a numerical regulator — so it is an
independent implementation of the same physics and not a second copy of this
derivation. On a fluxed two-level model at `T2/T1 = 1.6` and at `sqrt 2`, over
four couplings and a thousandfold range of that regulator, the two currents
agree to **1e-15**, cutoff-independently. Two unrelated algorithms cannot agree
on a wrong map, so this grades the specialisation rule rather than either
quadrature — and unlike `validation/negf` it keeps working for interacting
systems. `tests/test_qmeq_crosscheck.py`.

**Acceptance, as stated.** The `dT -> 0` limit reproduces the equal-temperature
kernel — asserted as a *rate*, since a wrong term that happens to be small would
pass a tolerance — and, more strongly, forcing the biased path onto an unbiased
system reproduces its current to 1e-9 and its noise to the accuracy of the
expansion it replaces. Graded against `validation/negf`, which is exact at
unequal lead temperatures: the current converges at fitted order 2.99 (single
level), 3.005 (two levels with a flux), 3.005 (`T2/T1 = sqrt 2`) and 2.98 (a
purely thermal bias at zero voltage), and the noise at 3.00.

## WP-degeneracy — second order without the non-degeneracy assumption · **done**

`RTD2` used to require that no two same-charge levels be degenerate. The
reduction could retain a slow coherence, but the second-order kernel had
nothing to feed it: only `Sigma^(2)_dd` was assembled, so a retained coherence
evolved under a first-order generator inside a second-order calculation.

Measured on two exactly degenerate levels against the exact non-interacting
reference, as relative-error order over six couplings, where 2.00 is
third-order accurate:

| | before | after |
|---|---|---|
| current | 1.44 | **2.01** |
| noise | 1.56 | **2.00** |

The enumeration was the thing to change, not the integrals — as
[explainer:sec:partial] says. A diagram is four tunnelling events, each moving
one index of the density matrix; the bookkeeping started both indices on one
label and required the last event to bring them back together, and those two
assumptions are exactly what made it the `dd` block. `_build_family` now takes
`coherent_column` and `coherent_row`, each relaxing one end at the cost of one
extra state to sum over.

Three things worth recording about how it was done.

*The bookkeeping is checked by an invariant nothing imposes.* Both members of a
row pair always land in the same charge sector, and likewise a column pair —
which must hold, since a coherence exists only between same-charge states, and
which falls out of the charge rule rather than being enforced.

*The four-partner insertion was bypassed, not re-derived.*
[explainer:eq:fourpartners] is stated only for population outer labels, and
[explainer:sec:partial] says so. Rather than guess its extension — the failure
mode that produced this lineage's three silent errors — the coherence families
enumerate all four outer-branch words explicitly, and a test assembles the
population block both ways to prove the shortcut and the long way agree.

*No entry is written twice.* A relaxed end sums a fresh label over its whole
sector, which includes the state the other side stands on; when they coincide
the diagram is one the population block already built. The coinciding case is
dropped at both ends, so the four blocks partition the kernel, and a test
asserts the population sub-block is left at exactly zero.

The blocks are built only when the reduction actually keeps a coherence: they
cost four times the diagram families, so the kernel is built to match the
reduction rather than the other way round.

## WP7 — Performance, re-measured · **done**

Both halves of the acceptance: the `Im J` closed form was **found and
adopted**, and all three implementations are timed in one process again by
`scripts/benchmark.py`, which converts one QmeQ argument dict through
`qmeqng.compat` so both solvers see the same eigensystem and refuses to print a
timing unless their currents agree.

**The dispatch.** [explainer:eq:imagpart] is a cutoff-free closed form for the
half of a diagram that the Ozaki expansion used to supply, and it holds at one
temperature as well as at a bias. `rtd/second_order.py::_evaluate` now routes on
whether that half is wanted at all rather than on the temperatures: `Im J` is
multiplied by `Im A` and differentiated only when counting, so real amplitudes
with no counting never form it, and everything else takes the closed form.
`rtd/pole_integrals.py` left the production path and stays as the independent
evaluation that grades [explainer:eq:imagpart] up to [explainer:eq:polecutoff]
— the same role `rtd/integrals.py` keeps for the real half under a bias. Both
equal-temperature modules are oracles now, and that is the reason neither was
deleted.

**The bar, on the reference point** (16 states, 4 channels, 22 016 diagram
rows, one process), against *both* of QmeQ's backends — the pure-Python one is
like for like, the Cython one is what a QmeQ user runs:

| | qmeq-ng | QmeQ pure Python | QmeQ Cython |
|---|---|---|---|
| real amplitudes, current only | 0.18 s | `pyRTD` 0.28 s | `RTD` **0.01 s** |
| real amplitudes, with counting | 2.66 s | `pyRTDnoise` 24.3 s | `RTDnoise` 19.3 s |
| flux, current only | 1.02 s | `pyRTD` 5.6 s | `RTD` 1.8 s |
| flux, with counting | 2.54 s | `pyRTDnoise` 20.7 s | `RTDnoise` 16.6 s |

Against pure Python, `AGENTS.md`'s previous record of 1.8x *above* the bar on
noise becomes 9x below it. Against Cython there is one hole — the cheap quadrant
— and three wins of 1.7–7.3x. Where the two differ by language the compiler
wins; where they differ by algorithm it does not, by more than the compiler is
worth. The marginal cost of counting moved from 1.03x to 2.5–15x, which is the
fix and not a regression: the current-only path used to compute the counting
integrals and throw them away.

**And the floor moved.** The old profile — Ozaki sums ~80%, and 83% of a
pole-sum call being Python overhead — describes code that no longer exists. The
ladder sum is now 77–86% of a point that wants `Im J`, and it is *throughput*
bound: 7.80 M complex `psi` evaluations at the 7.22 M/s scipy sustains is 1.08 s
of arithmetic inside a 1.07 s wall. Nothing is left to batch.

**A stale share, and the file that told the next reader not to look.** The cheap
quadrant turned out to be spending a third of itself in the *first-order*
assembly: a scalar Python loop in `coherence_source`, called twice. Vectorising
it took that stage from 0.090 s to 0.009 s and the quadrant from 0.22 s to
0.18 s, checked against the scalar implementation to 7e-16 on seven models
including a flux, a thermal bias and a quasi-degenerate pair. It had been left
alone on the authority of `ARCHITECTURE.md` E3, which measured it at 1.3% of a
29 s point; the stage never moved and the denominator fell by a hundredfold. E3
is now struck through with that lesson attached, which is the more useful
artefact than the speedup.

What is left in that quadrant is 64% second-order row building and 29%
`reduce_kernel`, and the reduction is the next thing to look at if it matters.

**The algorithmic pass that followed.** The floor was `psi` throughput, so the
lever was fewer evaluations, and there were two, both pure NumPy:
`polygamma_complex` now shifts on a gathered subset (only ~5% of a kernel's
arguments need it, and masking in place still paid a full pass per iteration)
and evaluates its series by Horner in `1/z^2` rather than as seven complex
powers; and the ladder head uses `psi(z+1) = psi(z) + 1/z`, whose sites are
spaced by `T_1/T_2` and so by exactly 1 whenever the two lines share a
temperature -- which the dispatch above made the common case. `psi` calls fell
from 7.80 M to 2.19 M and `polygamma` from 7.85 M to 2.24 M, the three
expensive quadrants got 2.1-2.2x faster, and against compiled QmeQ they now win
by 3.1-14x rather than 1.7-7.3x. The first change leaves the answer unchanged
to 1e-17; the second moves a current by 7.6e-13, which is the size of the
truncation already present at 256 terms and comes from 13-ulp differences
between two independently rounded `psi` evaluations, not from the walk --
blocking it does not reduce it.

A compiled backend is the next factor and a smaller one: ~3x on the expensive
quadrants and nothing on the cheap one. `AGENTS.md` carries the measured
comparison of `scipy`, JAX and numba, and why numba is the shape that fits if
it is ever taken.

**One claim above is corrected.** WP6 recorded that the shipped 256 ladder terms
"buy accuracy in a diagram and almost nothing in a kernel", measured on a
two-level thermally biased model where a thirty-two-fold cut moved the kernel by
1e-15. On the reference point a cut to 8 terms moves the current by 1.4e-6, and
the error falls as roughly `terms^-3.5` to a floor of 3e-13 at 256. The
branch-odd cancellation is real and partial; how much survives is model
dependent. `AGENTS.md` carries the curve, and the sum length is a convergence
parameter to be chosen by measurement rather than assumed generous.

## WP8 — Order 3, and energy and heat counting · **open**

The enumeration is already order generic (640 families at order 3 are
enumerated and counted); what is missing is the order-3 integrals. Heat counting
needs energy moments of the same diagrams. Both are stated goals in `AGENTS.md`,
not claims.

---

# The plan from here

Ordered by what unblocks what. Each step names the check that ends it, because
"done" for a kernel means an executable check passed.

## 1. Regenerate the benchmark points

Nothing blocks this now: WP6 landed, so thermal-bias points are available
alongside the degenerate ones.

1. **Choose the point set.** Existing points, plus degenerate ones — and those
   should be **non-interacting and weakly coupled**. Non-interacting because
   the exact reference can then certify them at any degeneracy; weakly coupled
   because the discrimination is asymptotic: measured at `Gamma/T = 0.67` a
   population-only kernel looks *better* than a correct one, and only at
   `Gamma/T = 0.17` is it the six times worse it should be.
2. **Generate with `qmeqng`.** A benchmark-sized point (16 states, coherences
   retained) solves in about two seconds, so the pipeline is not the problem.
3. **Certify per point, and record which oracle did it.** Exact NEGF for
   `U = 0` at any degeneracy; QmeQ for `U != 0` away from degeneracy. Any point
   with no independent certification is marked as such in the manifest, the way
   the present bundle marks `RTD2`'s `N_D`.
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

## 2. Make the trust argument strong enough to stand alone

The three oracles stay in the authoring pipeline regardless — they cost nothing
when they are not generating, and they are the only thing that has ever caught
a silent error here. What would let them be *relied on less*:

1. **The fluctuation theorem.** The one exact constraint on the counting
   statistics that no structural identity implies, and the only candidate
   certificate for points nothing external can grade. Attempted and not
   settled: the affinity convention for counting at one lead of a multi-channel
   device, whether a *truncated* kernel obeys it exactly or only to its own
   order, and a spectrum comparison that survives near-degenerate eigenvalues.
2. **Keep the corner-coverage test green** as blocks are added
   (`test_the_ungradeable_corner_runs_nothing_new`). It is what converts
   "we believe the interacting degenerate corner" into "it runs nothing the
   graded corners do not".

## 3. Then the remaining scope

* **WP8**, order 3 and energy/heat counting. The enumeration is already order
  generic and the note has both sections; what is missing is the order-3
  integrals and the energy moments of the same diagrams.
* A **counting-statistics page** in `docs/`, the one documentation gap the
  survey found and nothing has closed.

## Deliberately not doing

Superconducting leads, strong coupling (RG/NRG/Kondo), time-dependent driving,
electron–phonon, 2vN, and QmeQ API compatibility. The first two break the
charge-sector block structure the whole design rests on; the rest are scope, not
difficulty. See `AGENTS.md`.
