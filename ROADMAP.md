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

## WP2 — Align the note with what was found · **open** · *next*

Five corrections and four additions to `qmeq-explainer`, each already verified
numerically here. Nothing in the code changes; the note is what is wrong.

Acceptance: every correction lands with the check that establishes it, the
`verification/` scripts cover the four numerical ones, and
`tests/test_citations.py` still resolves every label.

## WP3 — Port QmeQ's examples to the new API · **open**

QmeQ ships worked examples; running the same physics through this API is the
only honest test of whether it is pleasant. Acceptance: each ported example
runs, and its numbers agree with QmeQ's where the approaches coincide.

## WP4 — Wire the live QmeQ cross-check into the suite · **partial**

`validation/qmeq_crosscheck/` exists but nothing runs it. Acceptance: a
`-m qmeq` test comparing kernels and observables against a live QmeQ, with the
regimes where they must and must not agree stated separately.

## WP5 — The missing `Gamma^2` term in the RTD2 noise · **open**

Measured: the RTD2 *current* converges as `Gamma^2.96` against the exact
reference, the *noise* only as `Gamma^2.2` — 30x better than first order but one
order short. Something in the second cumulant is incomplete; the first is not.
Acceptance: noise order in `(2.7, 3.3)` on the same gate that already grades the
current.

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
