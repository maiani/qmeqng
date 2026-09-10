# The public API

This is the contract the rest of the code is built to satisfy. It is written
against QmeQ's API as a list of things to do differently; each numbered item
under [What QmeQ does that we do not](#what-qmeq-does-that-we-do-not) names a
concrete friction point in QmeQ and the decision that removes it.

## The whole API in one example

```python
import numpy as np
import qmeqng as ng

# 1. A Fock space over named single-particle modes.
dot = ng.FockSpace(["1up", "1dn", "2up", "2dn"])

# 2. A Hamiltonian, as an operator expression on that space.
H = (
    -1.2 * (dot.n("1up") + dot.n("1dn"))
    - 1.0 * (dot.n("2up") + dot.n("2dn"))
    + 0.08 * (dot.hop("1up", "2up") + dot.hop("1dn", "2dn"))
    + 4.0 * dot.n("1up") * dot.n("1dn")
    + 4.2 * dot.n("2up") * dot.n("2dn")
    + 2.5 * (dot.n("1up") + dot.n("1dn")) * (dot.n("2up") + dot.n("2dn"))
)

# 3. Channels: one independent reservoir species each, named.
channels = [
    ng.Channel("L.up", mu=+0.15, temperature=0.05, coupling={"1up": 0.10, "2up": 0.07}),
    ng.Channel("L.dn", mu=+0.15, temperature=0.05, coupling={"1dn": 0.10, "2dn": 0.07}),
    ng.Channel("R.up", mu=-0.15, temperature=0.05, coupling={"1up": 0.08, "2up": 0.09}),
    ng.Channel("R.dn", mu=-0.15, temperature=0.05, coupling={"1dn": 0.08, "2dn": 0.09}),
]

# 4. The system: diagonalises H by charge sector and rotates the amplitudes.
system = ng.System.from_hamiltonian(dot, H, channels)

# 5. Solve. The method is an object; a string is sugar for the common case.
result = ng.solve(system, ng.RTD(order=2))

# 6. Read named results.
result.current["L.up"]              # particle current, one channel
result.current_of({"L.up": 1, "L.dn": 1})          # total charge current at L
result.current_of({"L.up": 0.5, "L.dn": -0.5})     # spin current at L
result.noise_of({"L.up": 1, "L.dn": 1})            # zero-frequency noise at L
result.expectation(dot.n("1up"))    # any operator, traced against the density matrix
result.density                      # the full (n, n) complex density matrix
```

Nothing above is mutated by step 5. `solve` is a function of `(System, Method)`
and returns a `Result`; running a second method on the same system is another
call, not a state change.

## The five public types

**`FockSpace(modes)`** — the operator algebra. `modes` are names, not indices,
because every index convention in this subject has produced a silent error at
some point. Provides `c(mode)`, `cdag(mode)`, `n(mode)`, `hop(a, b)` (which is
`c†_a c_b + c†_b c_a`), `number` (total `N`), `identity`, and `zero`. Operators
support `+ - *` and scalar multiplication, and `*` between two operators is the
matrix product. `dim == 2 ** len(modes)`, and the Jordan–Wigner convention is
fixed once, in one place, with a test that anticommutators are exact.

**`Channel(name, mu, temperature, coupling)`** — one independent reservoir
species. `coupling` maps mode name to complex amplitude `g_p`; the many-body
tunnelling amplitude is then

    M^c_{ba} = sum_p conj(g_{c,p}) <b| d†_p |a>,     N_b = N_a + 1

A spinful two-lead device has four channels, not two, because spin-up and
spin-down electrons in the same lead are separate reservoirs and are counted
separately. Nothing in the core knows the word "spin"; `models/` supplies the
convenience that builds these four from two leads.

**`System`** — what every kernel consumes, and the only thing they consume:

```python
System(energies, charges, amplitudes, mu, temperature, channels)
```

with `amplitudes[c, b, a] = M^c_{ba}` in the many-body eigenbasis. Two
constructors, because the core must be testable without any model:

- `System(...)` directly from arrays — used by every kernel test;
- `System.from_hamiltonian(space, H, channels)` — diagonalises `H` inside each
  charge sector, fixes the eigenvector phase, and rotates the amplitudes.

Frozen. `system.eigenvectors` is kept so an operator given in the Fock basis can
be rotated for `Result.expectation`.

**`Method`** — one class per approach, carrying only its own options, so no
argument can be silently irrelevant:

```python
ng.RTD(order=2, coherences="auto", degeneracy_threshold=5.0)
ng.Davies(lamb_shift=True)
ng.ULE(lamb_shift=True)
```

Strings accepted where they are unambiguous: `"RTD1"`, `"RTD2"`, `"Davies"`,
`"ULE"`. An unknown name raises; it does not fall back to something else.

**`Result`** — frozen, named, and complete:

| member | meaning |
|---|---|
| `density` | `(n, n)` complex density matrix in the eigenbasis |
| `populations` | its real diagonal |
| `current` | `dict[channel, float]`, particle current into the dot |
| `current_array` | the same as an `(n_channels,)` array |
| `noise` | `(n_channels, n_channels)` zero-frequency covariance, or `None` |
| `current_of(w)` | current of a weighted channel combination |
| `noise_of(w, v=None)` | `w · S · v`, defaulting `v = w` |
| `expectation(op)` | `Re tr(op rho)`, accepting a Fock-basis operator |
| `method`, `system` | what produced it |

`current_of` and `noise_of` take a `dict[channel_name, weight]`, so charge, spin
and energy currents are the same call with different weights and there is no
privileged set of built-in observables.

## Method semantics

**`RTD(order, coherences, degeneracy_threshold)`.** `order` is `X` in
`RTD`*X*: keep every diagram with at most `X` contracted lead lines. Orders 1
and 2 are implemented; the enumeration is written for general `X` and order 3 is
a stated goal, not a claim.

`coherences` selects which same-charge coherences survive into the population
kernel:

| value | meaning |
|---|---|
| `"eliminate"` | eliminate all of them (Schur complement onto populations) |
| `"auto"` | retain the quasi-degenerate ones, eliminate the rest |
| `"keep"` | retain all same-charge coherences |

All three are the *same* block set reduced differently — Schur complements
compose, so the exact reduction does not depend on the partition. `"auto"`
retains the pair `(a, b)` when

    |E_a - E_b| < degeneracy_threshold * (Gamma_a + Gamma_b) / 2

with `Gamma_a` the total first-order escape rate of state `a`. The threshold is
a **convergence parameter, not a convention**: results must stop moving as it is
raised, and a test asserts that they do. At `degeneracy_threshold = 0` nothing
is retained and `"auto"` reduces to `"eliminate"` exactly.

**`Davies(lamb_shift)`** — the secular (rotating-wave) GKLS generator. Jump
operators are the eigenoperators of `H_dot`; the Lamb shift is diagonal.

**`ULE(lamb_shift)`** — the universal Lindblad equation of Nathan & Rudner,
PRB 102, 115109 (2020). Jump operators are built from the square root of the
bath spectral function, so the generator is GKLS *without* the secular
approximation; the Lamb shift carries their two-argument weight, which is a
different object from the Davies one off the diagonal.

Bloch–Redfield is deliberately **not** a separate method: the non-secular
second-order generator with coherences retained is `RTD(order=1,
coherences="keep")`, and having it twice would mean two things to keep in
agreement for no physical gain.

## What QmeQ does that we do not

1. **No attribute routing.** QmeQ's `Builder.__getattr__` dispatches result and
   configuration names through a module-level `attribute_map` to whichever of
   four sub-objects owns them, so a mistyped name fails with a bare
   `AttributeError` and some mapped names exist only for some approaches. Here
   every result is a field of a frozen `Result` dataclass.

2. **No approach-dependent dead arguments.** QmeQ accepts
   `off_diag_corrections` for every `kerntype` but reads it only in RTD, and
   `principal_part='quad'` is the default for one approach and a `ValueError`
   for another. Options live on the method object that uses them.

3. **No silent fallback on an unknown method.** QmeQ warns and substitutes
   `'Pauli'` for an unrecognised `kerntype`. An unknown method name raises.

4. **No packed density-matrix vector.** QmeQ's `phi0` is a real vector of length
   `npauli + 2*(ndm0-npauli)` in which one of each Hermitian pair is stored, the
   imaginary parts live at a separate offset, and reconstructing `rho[b, bp]`
   needs a conjugation sign — a layout documented only in a module a user has no
   reason to open. `Result.density` is the density matrix.

5. **No implicit state ordering.** QmeQ's `indexing` argument resolves to a
   different value depending on the approach and the spin symmetry, and its
   property setter warns instead of setting. There is one ordering here: by
   charge, then by energy within a charge sector, with a fixed eigenvector
   phase. It is a documented invariant with a test.

6. **No integer lead indices in results.** `mulst`, `tlst` and `tleads` are
   parallel containers keyed by an integer whose meaning lives in the user's
   head. Channels are named, and results are keyed by those names.

7. **No `success` flag.** A solve that does not converge, or a system whose
   stationary state is not unique, raises. There is no truthy return value whose
   Python type depends on the backend.

8. **No mutable model editing.** QmeQ's `change()`/`add()` mutate a builder in
   place and invalidate previously read results. Build another `System`; the
   diagonalisation is the cheap part.

## Citing the derivations

The derivations of record are in the `qmeq-explainer` note. Code cites it by
**LaTeX label**, never by number:

```python
# [explainer:eq:Wfinal] assembles the four-vertex block; the four-partner
# insertion is [explainer:eq:fourpartners].
```

Numbers drift when a section is added; labels do not. `tests/test_citations.py`
extracts every `[explainer:<label>]` from the source tree and fails if the label
is not defined in the note, so a citation cannot rot silently. `docs/references.md`
maps the label prefixes to the note's parts and lists the external literature
keys.
