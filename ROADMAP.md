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

## WP6 — Unequal temperatures above first order · **partial**

**Done: the mathematics.** `rtd/unequal_temperature.py` evaluates the
two-temperature master integral [explainer:eq:master] in the wide-band limit,
with no bandwidth parameter and no two-dimensional quadrature — `L` cutoff-free,
`P` as a finite sum of `p + q` digamma pairs, `Q` as an absolutely convergent
residue sum, plus the derivatives and the one removable singularity. Every piece
is checked against the integral it replaces, as a *law* rather than a tolerance:
the residual falls as `1/D`, because the closed form is the infinite-band limit
and a quadrature has to stop somewhere.

Temperatures are snapped onto one grid for the whole device, because a closed
form of finitely many digammas exists only for rational ratios
[explainer:eq:commensurate] and an `N`-terminal device has `N^2` line pairs that
must all be commensurate *simultaneously*. The caller passes a tolerance; the
result is exact for the snapped temperatures rather than approximate for the
requested ones, and the snapped values are reported.

**Not done: the wiring, and it is blocked on a gap in the note.**
[explainer:sec:masterint] asserts that every second-order diagram is a
specialisation of the master integral and never carries it out — there is no
unequal-temperature analogue of [explainer:eq:diagramvalue]. Four things are
needed and none are stated: which line is 1 and which is 2; whether each line
carries `f` or `1 - f`; the infinitesimal imaginary parts as a function of the
middle branch; and the overall constant, whose `1/T` has no obvious meaning when
the two lines disagree about `T`. Measuring `M / D` at equal temperatures over
random cut energies gives no constant, so the map is not a proportionality and
cannot be recovered from an example.

It is deliberately **not** guessed. Both silent errors this lineage has produced
were of exactly that shape — a connecting rule asserted rather than written,
supplied by guesswork, with the guess passing every structural check. Recorded
upstream as an open item; the route is the one that fixed `Sigma_dn`: write the
rule in components and check it against the equal-temperature forms in the
`dT -> 0` limit, where both sides are known.

Acceptance, unchanged: the `dT -> 0` limit reproduces the equal-temperature
kernel, and a thermal-bias point matches the exact reference — which
`validation/negf` can supply, since it is exact at unequal lead temperatures.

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

## WP7 — Performance, re-measured · **partial**

The table in `AGENTS.md` predates the rewrite and is now wrong in both
directions: the second-order assembly got much faster (the table architecture),
and the pole expansion was reinstated (it is needed for complex amplitudes).
Acceptance: all three implementations timed in one process again, and the
`Im J` closed form -- which would delete the dominant cost -- either found or
recorded as out of reach.

## WP8 — Order 3, and energy and heat counting · **open**

The enumeration is already order generic (640 families at order 3 are
enumerated and counted); what is missing is the order-3 integrals. Heat counting
needs energy moments of the same diagrams. Both are stated goals in `AGENTS.md`,
not claims.

---

# The plan from here

Ordered by what unblocks what. Each step names the check that ends it, because
"done" for a kernel means an executable check passed.

## 1. Finish WP6 — the specialisation rule · *blocks the stated objective*

Everything else about unequal temperatures is built and verified. What is
missing is one derivation: the map from a diagram to the master integral's cut
constants, which [explainer:sec:masterint] asserts and never carries out.

1. **Derive it in components.** For each topology and branch word, put the
   diagram's double integral into the form of [explainer:eq:master] and read
   off the four unknowns: which line is 1 and which is 2, whether each carries
   `f` or `1 - f`, the imaginary parts as a function of the middle branch, and
   the overall constant.
2. **Check it where both sides are known.** At `dT = 0` the answer must
   reproduce the equal-temperature closed forms for every family and every
   argument. That is a closed comparison, which is what makes this derivation
   safe to do and the reason not to guess it — the same route that settled
   `Sigma_dn`.
3. **Wire it in,** with the bandwidth term's coefficient asserted to cancel
   between branch partners rather than assumed to.
4. **Grade it.** `validation/negf` is exact at unequal lead temperatures, so a
   thermal-bias point has a real oracle.

*Ends when*: `dT -> 0` reproduces the equal-temperature kernel to 1e-14, and a
thermal-bias current converges at relative order 2 against the exact reference.

## 2. Regenerate the benchmark points

Depends on nothing but step 1 if thermal-bias points are wanted; the degenerate
points can go first.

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

## 3. Make the trust argument strong enough to stand alone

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

## 4. Then the remaining scope

* **WP7**, performance, re-measured now that the second-order assembly has
  changed twice and the coherence blocks cost four times the families.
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
