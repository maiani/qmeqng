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

## WP5 — The RTD2 noise is one order short · **open**

Measured as a relative error, so the two quantities are comparable; relative
order 2 means an absolute error of `Gamma^3`.

| model | current | noise |
|---|---|---|
| single level | **2.00** | **1.99** |
| two levels, real | **2.00** | 1.05 |
| two levels, phased | **2.00** | ~1 |

So the **current is trustworthy** — third order on every model and every
reduction mode — and the noise is second order whenever coherences exist.

That the two can differ is now understood, and written up as
[explainer:sec:orderleak]: a truncation error preserving the trace contributes
*exactly zero* to the current and `O(Gamma^2)` to the noise, because the current
sees the kernel only through the row-sum combination that trace preservation
annihilates. The corollary is that every structural identity in the suite is
blind to this class of error by construction.

One structural gap is certain and must be closed regardless: `second_order.py`
assembles only `Sigma^(2)_dd`. That is correct under *full* elimination and
wrong under the **partial** elimination this package defaults to, where the
retained coherences are defined by `|E_a - E_b| <~ Gamma` and the resolvent is
`O(1/Gamma)` in the `ss` block too — so `Sigma^(2)_ds`, `Sigma^(2)_sd` and
`Sigma^(2)_ss` are needed at `Gamma^2`. The note has said so from the start
([explainer:sec:partial]); the module's docstring generalised the population-only
argument and is corrected.

It is not established that this gap is the *cause* of the measured deficit: the
deficit appears at `dE/Gamma ~ 400`, where coherences are fast and eliminated,
and the slow-block argument's own prediction — that the current degrades when
coherences are retained — is not observed. Possibly two defects.

Acceptance: noise relative order in `(1.7, 2.3)` on the same gate that grades
the current, on a model with coherences. Ruled out so far: the cumulant
formulas, the reduction mode, the Laplace derivative's sign and scale, and the
level splitting. See `docs/derivations.md` §4.1.

## WP6 — Unequal temperatures above first order · **open**

Order 1 handles a thermal bias exactly and cheaply. Order 2 refuses it, because
the closed forms rest on the Bose identity, which needs a shared exponential
scale. The replacement is derived in the note (`sec:unequalT`) and verified
there but not implemented. Acceptance: the `dT -> 0` limit reproduces the
equal-temperature kernel, and a thermal-bias point matches the exact reference
to the usual order.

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

## Deliberately not doing

Superconducting leads, strong coupling (RG/NRG/Kondo), time-dependent driving,
electron–phonon, 2vN, and QmeQ API compatibility. The first two break the
charge-sector block structure the whole design rests on; the rest are scope, not
difficulty. See `AGENTS.md`.
