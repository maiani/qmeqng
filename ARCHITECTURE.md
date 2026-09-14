# Architecture

A proposal, written to be argued with before anything is built. Every design
decision below carries the evidence that motivated it; where the evidence is a
measurement, the number is quoted so it can be re-checked, and where it is an
error, the error is named. Objective and scope are in [AGENTS.md](AGENTS.md).

## 1. The evidence base

Everything here was measured on the reference second-order point of the
vendored packet: 16 many-body states, 4 channels, 22 016 retained diagrams,
54 same-charge coherences against 16 populations.

**E1 — the cost is call structure, not mathematics.** One `lpm_direct` call
takes 365 us, of which the 197 `psi` evaluations are 62 us. The remaining
303 us — **83%** — is Python-side per-call overhead.

**E2 — `psi` throughput is flat in batch size.** ~3.2 M evaluations/s whether
called on 197 elements or 12 million. Batching therefore buys nothing on the
special functions themselves; it buys E1.

**E3 — stage shares.** ~~Ozaki pole sums ~80% of a point, closed-form integrals
~20%, and the *entire* first-order assembly 0.23 s = 1.3%. Optimising the
first-order code is pointless; writing it for clarity is free.~~

**Superseded, and worth keeping as the failure mode.** Every number here was
true, and the conclusion drawn from the last one stopped being true without any
of them changing. The first-order assembly stayed at ~0.09 s while the point it
was a share *of* went from 29 s to 0.2 s, so 1.3% became 31% — and `E3` sat in
this file telling the next reader not to look there. It was a scalar Python loop
over coherence columns, evaluating `fermi` and `phi` one element at a time,
exactly the pattern `D1` removes from the second-order path; `coherence_source`
was also being called twice. Vectorised, it is 0.009 s and 4%.

A share is a property of a ratio, not of the code in the numerator. Record
shares with the denominator that produced them, and re-measure before citing
one. Current stage shares are in `AGENTS.md`, which `scripts/benchmark.py`
regenerates.

**E4 — the bar.** QmeQ pure Python on the same point, one process:
`pyRTD` 8.8 s (current only), `pyRTDnoise` 16.4 s (with counting), against
29.0 s here. 1.8x above the bar on noise.

**E5 — the marginal cost of counting.** QmeQ 1.9x, here 1.03x, because the
counting integrals are computed unconditionally and discarded. A third of the
current-only work is thrown away.

**E6 — enumeration size.** 16 diagram families at order 2 (12 blocks x 2
topologies, counted from the irreducibility predicate), 640 at order 3, 37 888
at order 4. The order-2 count was verified against the independently derived
block table.

**E7 — the error record.** Three convention errors have produced silent wrong
answers in this lineage, all in the same class: the Laplace orientation
(`-i d/dz` versus `d/dz`), the four-entry insertion's row labels (which are
*not* always `{i, nu_3}`), and the same-side cut energy (three plausible
candidates, two of which reproduce two of the three known blocks). None was
caught by inspection; each was caught by an executable check.

**E8 — Schur complements compose.** Eliminating the fast coherences and then
the slow ones equals eliminating all of them at once (the quotient property).
The exact reduction is therefore independent of the partition, and the retained
block set — not the elimination — is the physical content.

## 2. Layers

Dependencies point downward only. Nothing in a lower layer imports anything
from a higher one, and nothing in `src/` imports `validation/`.

    7  observables      currents, noise, occupations, coherence-weighted
    6  counting         tilted tables, pole expansion, cumulants
    5  reduce           Schur: population-only | partial | full retention
    4  assemble         scatter diagram values into blocks
    3  integrals        vectorised D, X, moments; limits as masks
    2  enumerate        diagram tables (data, not control flow)
    1  specfunc         f, b, phi, digamma PV, I_T at complex pole, poles
    0  model, basis     Fock space, eigensystem, channels

Layer 0 takes a Hamiltonian and returns an eigensystem; nothing above it knows
what a double dot is. `models/` holds concrete Hamiltonians and is a *consumer*
of layer 0, not part of it.

## 3. Data contracts

Two types carry everything between layers.

    @dataclass(frozen=True)
    class System:
        energies:  np.ndarray      # (n_states,)
        charges:   np.ndarray      # (n_states,) int
        amplitudes: np.ndarray     # (n_channels, n_states, n_states), = M/sqrt(2 pi)
        mu:        np.ndarray      # (n_channels,)
        temperature: np.ndarray    # (n_channels,)

    @dataclass(frozen=True)
    class DiagramTable:
        """One row per diagram; every field an array of the same length."""
        n_vertices: int                 # 2, 4, 6 -- the order lives here
        channel:    np.ndarray          # (n_rows, n_lines) int
        eta:        np.ndarray          # (n_rows, n_lines) +-1
        branch:     np.ndarray          # (n_rows, n_vertices-2) +-1
        topology:   np.ndarray          # (n_rows,) index into the matching list
        cut_energy: np.ndarray          # (n_rows, n_vertices-1)
        amplitude:  np.ndarray          # (n_rows,) complex product of vertices
        row:        np.ndarray          # (n_rows, n_inserts) kernel row indices
        col:        np.ndarray          # (n_rows, n_inserts) kernel column indices
        sign:       np.ndarray          # (n_rows, n_inserts) +-1
        transfer:   np.ndarray          # (n_rows, n_lines) counting weight per line

`DiagramTable` is the pivot of the whole design: it is *data*, so it can be
printed, diffed, asserted against the block table, and evaluated in bulk.

## 4. Decisions, with evidence

**D1. The diagram set is a table, and integrals are evaluated over columns.**
*Evidence: E1, E2, E7.* Batching is the only way to recover the 83%, and it is
possible only if the enumeration is data rather than a control-flow trace. The
same property is what makes the enumeration checkable: E7's insertion-label
error was found by instrumenting the loops to emit exactly the table this type
holds. Readability and speed are the same requirement here, not a trade.

**D2. Blocks are physics; reduction is linear algebra; they live in different
modules.** *Evidence: E8.* One assembly must serve the population-only,
partial and full-retention reductions. A block must never be obtainable only as
a by-product of eliminating something.

**D3. Assembling the physical kernel and assembling the counting derivatives
are separate entry points.** *Evidence: E5.* The present coupling costs a third
of the current-only runtime for nothing. Two functions over the same table,
not one function that always does both.

**D4. Degenerate limits are masks, not branches.** *Evidence: E1, and the
five-way `if/elif` cascade in the present `direct_integral`.* `np.where` on a
named mask per limit is vectorisable *and* shorter than the cascade; each limit
becomes one line whose condition has a name.

**D5. Derivatives are analytic, never finite differences.** *Evidence: E5 and
the closed forms in the explainer, Sec. 12.8.* Removes two thirds of the
integral calls, removes a step-size parameter, and removes the amplification of
roundoff by the `1/dE^2` coherence term.

**D6. Conventions are declared once, in one module, and asserted in tests.**
*Evidence: E7.* Amplitude normalisation, eigenbasis phase, Laplace orientation
and the cut-energy rule each get a named constant or helper and a test that
fails if it changes. Three silent errors is enough evidence that comments do
not work.

**D7. No compiled backend until the structural factor is paid.** *Evidence: E1,
E4, E5.* Compiling the current call structure would lock in the 83% and make
the rewrite harder. Cython, or Mojo, after the table architecture lands and the
target in E4 is met.

**D8. The core takes an eigensystem, not a model.** *Evidence: the objective.*
`canonical_basis` presently reaches into `models.dqd` for a mode count; that
dependency inverts and disappears.

## 5. Invariants — the test contract

Each is cheap, executable, and has caught something:

| invariant | catches |
|---|---|
| every kernel column sums to zero, at every z | missing diagrams, sign errors |
| generator preserves Hermiticity, `(a,b)` vs `(b,a)` | conjugation slips |
| first-order population block = golden rule | amplitude normalisation |
| coherence diagonal = half the summed outflow rates | the `nn` block |
| reductions of one block set agree | Schur bookkeeping |
| `dT -> 0` reproduces the equal-temperature forms | the unequal-T integrals |
| enlarging the retained coherence set changes nothing | partition handling |
| table charge patterns match the block table | enumeration errors (E7) |

## 6. Migration, each step with an acceptance test

Nothing is rewritten without a check that reference values are unchanged.

1. **Lift benchmark I/O out of the core.** `rtd.py` needs one constant from
   `contracts`. *Accept:* the test suite passes with `contracts` outside
   `src/qmeqng/`.
2. **Split physical from counting assembly.** *Accept:* identical kernel, and
   current-only runtime drops by ~3x.
3. **First order as one enumeration**, per-diagram-class functions.
   *Accept:* reproduces the existing `dd`, `dn`, `nd` blocks to machine
   precision — and then `nn` exists, which is what partial elimination needs.
4. **Second order as a table**, integrals vectorised over it. *Accept:*
   kernel unchanged elementwise; runtime past the E4 bar.
5. **Reductions as a separate module.** *Accept:* all three agree where they
   should, and the near-degenerate regime stops diverging.
6. **Generalise off the double dot.** *Accept:* a second model runs.

## 7. Settled

**D9. Pruning happens at evaluation, not in the enumeration.** *Decided.*
`DiagramTable` is then a pure function of the `System` — it does not depend on
the operating point, so it can be built once, cached, printed and diffed. The
evaluation layer takes the amplitude threshold and masks rows. Consequences
worth stating: the amplitude column is always complete; the threshold is a
**convergence parameter, not a convention**, so it gets the same treatment as
the slow/fast partition — raise it until the answer stops moving, and test that
it does. The present temperature-scaled `_cutoff_pair` / `_cutoff_quad`
constants become an argument to evaluation with that test attached.

**D10. Standard naming.** *Decided.* `W`, `K`, `Sigma`, `Lambda`, `rho_d`,
`rho_n` as in the literature and in the note. A reader with the note open
should find the same symbols in the code; a reader without it is served by
docstrings, not by renaming.

## 8. Proposed defaults, pending a decision

Recommendations with their reasoning, so there is something concrete to
disagree with. None is settled.

**Q2. Coherence storage: complex ordered pairs** `(a,b)`, as now — *not*
Hermitian-packed.

The arithmetic first: 16 populations plus 54 ordered coherences is 70 slots,
and a packed representation is 16 + 27 real + 27 imaginary = also 70 real
degrees of freedom. Packing does not reduce the problem; it removes a 2x
redundancy in *storage* (54 complex numbers carrying 54 real degrees of
freedom) and makes the reality of the state manifest. Against that it
introduces a stored-orientation convention — which of `(a,b)`, `(b,a)` is kept
— and forces every block formula through real/imaginary bookkeeping. Given E7,
conventions in block formulas are the single most expensive class of bug here,
and given E3 the linear algebra is not a cost centre at all: the solve on a
70x70 is microseconds against 16 s of integrals. So spend the redundancy where
it is free, and turn it into a check: assert `rho[b,a] == conj(rho[a,b])`
on every state the reduction returns. That assertion is only available in the
unpacked representation.

**Q3. Complex through layers 3–4; real where the physics is real.** The
integrals are complex by nature — `psi` at complex argument, branch-odd and
branch-even parts — and splitting them would double the formulas that are
hardest to read. But note the assembled *physical* kernel is real (it is twice
the real part of the diagram value) while the counting blocks are genuinely
complex. So: complex in evaluation, real storage for the physical kernel with
an assertion that the imaginary part vanishes, complex storage for the counting
blocks. A compiled backend can split internally later without the Python layer
adopting its storage.

**Q4. One table with a `transfer` column, two assembly functions.** This
sharpens D3 rather than conflicting with it. The enumeration is the
expensive-to-verify artefact — E6 counts it, E7 is an error in it — so it must
exist exactly once; duplicating it into a parallel counting table invites the
two copies to drift, which is the same class of bug again. What D3 actually
requires is that the counting *integrals* are not evaluated when nobody wants
them, and that is a property of the assembly entry point, not of the data
layout.

**Q5. The schema generalises, and one change now makes it generalise
cleanly.** At order `X` there are `X` lines, `2X` vertices, `2X-1` cuts,
`2X-2` free branch indices and `X-1` free electron-hole indices — all of which
are shapes, not new fields. The insertion count stays 4 at every order, because
the four-partner rule flips the two *outer* vertices and that is 2x2 regardless
of `X`. The one thing to change now: **let `row` and `col` index the full
`(d,n)` space from the start**, not the population space. The population-only
kernel is then a slice, and both order 3 (which needs `Sigma_ds`,
`Sigma_sd`, `Sigma_ss`) and partial elimination (which needs the same) require
no schema change at all. Indexing into populations first would force exactly
the migration we are trying to avoid.
## 9. Still open

Nothing blocking. Q2-Q5 above have proposed defaults and are waiting on a
decision; building can start on step 1 of the migration, which none of them
touches.
