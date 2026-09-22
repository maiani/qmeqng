# The public API

There are **two layers**, and choosing between them is a real decision rather
than a matter of taste.

The **high-level layer** says what the *model* is: a Hubbard model on a graph of
sites, with leads attached wherever you like. It is four names, it covers dots,
chains and rings, and it builds nothing the lower layer cannot.

The **low-level layer** says what the *operators* are: a Fock space, a
Hamiltonian written as an operator expression, and one channel per reservoir. It
is the contract every kernel consumes, and the high-level layer is a way of
producing one — never in the path of the physics.

Use the high-level layer until it cannot say what you mean; then drop a level
and lose nothing. Every example in this file runs: `tests/test_docs_sync.py`
executes the Python blocks of each page in order, so a block that stops working
fails the suite.

---

## The high-level layer

```python
import qmeqng as ng

# A three-site chain: spinful, so six modes. Four sites would be eight
# modes and 12870 same-charge pairs, which is the wall documented in
# qmeqng.kernel -- make the chain spinless (spins=None) to go longer.
chain = ng.Hubbard.chain(3, hopping=0.3, energy=-0.5, charging=2.0)

# Leads on the two ends. One Lead becomes one channel per spin.
leads = ng.biased([
    ng.Lead("L", mu=0.0, temperature=0.05, coupling={"s1": 0.1}),
    ng.Lead("R", mu=0.0, temperature=0.05, coupling={"s3": 0.1}),
], bias=0.4)

result = ng.solve(chain.wire(leads), "RTD1", counters=ng.counters_of(leads))
result.current["I_L"]       # charge current at the left lead
result.current["I_L_spin"]  # spin current at the left lead
```

**`Hubbard(sites, energy, hopping, zeeman, charging, interaction, spins)`** — one
class for every model this package is for, because they are the same model on
different graphs. `sites` are names; `hopping` is `{(a, b): t}`; `charging` is
the on-site `U n_up n_dn`; `interaction` is the inter-site `V n_a n_b`, either
one scalar for every bond or a mapping; `zeeman` is a scalar (meaning `B_z`) or
three components, per site or shared. `spins=None` makes the model spinless.

Every per-site argument takes a scalar to broadcast or a mapping to vary.

| constructor or method | what it gives |
|---|---|
| `Hubbard.chain(n, hopping=..., ...)` | sites `s1..sn` in a line |
| `Hubbard.ring(n, hopping=..., ...)` | the same, with the closing bond |
| `Hubbard(sites=[...], hopping={...})` | any graph at all |
| `model.gated(gate)` | the same model with every level lowered by `gate` |
| `model.space()`, `model.hamiltonian(space)` | the pieces, if you want them |
| `model.wire(leads)` | the `System`: diagonalise, attach the channels |

**`Lead(name, mu, temperature, coupling, spins)`** — one *physical* reservoir.
It expands to one `Channel` per spin, because spin-up and spin-down electrons in
the same lead are separate reservoirs and are counted separately: `Lead("L", …)`
with the default spins produces channels `L.up` and `L.dn`. `coupling` maps
*site* name to amplitude; the spin index is added for you.

| function | what it does |
|---|---|
| `biased(leads, bias, thermal_bias=0.0)` | shift two leads to `±bias/2`, and their temperatures likewise |
| `channels_of(leads)` | the `Channel` list, if you are building a `System` yourself |
| `counters_of(leads, spin=True)` | counter weights: one charge counter per lead, and one spin counter if the leads are spinful |
| `dark_mode_number(space, coupling, spins=None)` | the number operator of the combination a coupling vector does *not* reach |

`counters_of` is why `result.current["I_L"]` above is a lead current rather than a
channel current: counters are weighted combinations of channels, passed to
`solve`, and the kernel never knows the difference.

---

## The low-level layer

```python
import qmeqng as ng

# 1. A Fock space over named single-particle modes.
dot = ng.FockSpace(["1up", "1dn", "2up", "2dn"])

# 2. A Hamiltonian, as an operator expression on that space.
H = (
    -0.05 * (dot.n("1up") + dot.n("1dn"))
    + 0.10 * (dot.n("2up") + dot.n("2dn"))
    + 0.08 * (dot.hop("1up", "2up") + dot.hop("1dn", "2dn"))
    + 0.60 * dot.n("1up") * dot.n("1dn")
    + 0.62 * dot.n("2up") * dot.n("2dn")
    + 0.30 * (dot.n("1up") + dot.n("1dn")) * (dot.n("2up") + dot.n("2dn"))
    # A small Zeeman field, different on the two orbitals. Without it the spin
    # doublets are exactly degenerate and nothing in the model connects the two
    # states, so the stationary state is not unique and every method here says
    # so rather than picking one. See "Solving".
    + 0.020 * (dot.n("1up") - dot.n("1dn"))
    + 0.035 * (dot.n("2up") - dot.n("2dn"))
)

# 3. Channels: one independent reservoir species each, named. The amplitudes
#    are small against the temperature -- Gamma/T here is about 0.15, and
#    result.diagnostics complains above 0.2, because that is where a
#    second-order kernel stops being one.
channels = [
    ng.Channel("L.up", mu=+0.15, temperature=0.05,
               coupling={"1up": 0.035, "2up": 0.025}),
    ng.Channel("L.dn", mu=+0.15, temperature=0.05,
               coupling={"1dn": 0.035, "2dn": 0.025}),
    ng.Channel("R.up", mu=-0.15, temperature=0.05,
               coupling={"1up": 0.028, "2up": 0.032}),
    ng.Channel("R.dn", mu=-0.15, temperature=0.05,
               coupling={"1dn": 0.028, "2dn": 0.032}),
]

# 4. The system: diagonalises H by charge sector and rotates the amplitudes.
system = ng.System.from_hamiltonian(dot, H, channels)

# 5. Solve, with a charge counter and a spin counter at the left lead.
result = ng.solve(system, ng.RTD(order=1), counters={
    "L": {"L.up": 1.0, "L.dn": 1.0},
    "L.spin": {"L.up": 0.5, "L.dn": -0.5},
})
result.diagnostics.check()   # nothing to report on this point
```

**`FockSpace(modes)`** — the operator algebra. `modes` are names, not indices,
because every index convention in this subject has produced a silent error at
some point. Provides `c(mode)`, `cdag(mode)`, `n(mode)`, `transfer(a, b)`
(which is `c†_a c_b`), `hop(a, b)` (its Hermitian sum, `c†_a c_b + c†_b c_a`),
`number` (total `N`), `identity`, and `zero`, plus `quadratic` and
`density_density` for building from matrices. Operators support `+ - *` and
scalar multiplication, and `*` between two operators is the matrix product. The
Jordan–Wigner convention is fixed once, in one place, with a test that
anticommutators are exact.

The space is `2 ** len(modes)` dimensional and the pair basis grows as
`binom(2n, n)`, which is the wall: seven modes is 3432 pairs and eight is 12870.
`kernel.MAX_BASIS_SIZE` refuses past that with a message saying so rather than
allocating 2.6 GB.

**`Channel(name, mu, temperature, coupling)`** — one independent reservoir
species. `coupling` maps mode name to complex amplitude `g_p`; the many-body
tunnelling amplitude is then

    M^c_{ba} = sum_p g_{c,p} <b| d†_p |a>,     N_b = N_a + 1

Temperatures are per channel and may differ freely: a thermal bias costs
nothing at first order and a second integral path at second order, with no
restriction on the ratio.
Nothing in the core knows the word "spin": `Lead` supplies that.

**`System`** — what every kernel consumes, and the only thing they consume. Two
constructors, because the core must be testable without any model:

```python
import numpy as np
bare = ng.System(
    energies=np.array([0.0, 0.4]),
    charges=np.array([0, 1]),
    amplitudes=np.array([[[0.0, 0.2], [0.2, 0.0]]]),
    mu=np.array([0.1]),
    temperature=np.array([0.05]),
    channel_names=("c",),
)
```

with `amplitudes[c, b, a] = M^c_{ba}`. `System.from_hamiltonian(space, H,
channels)` is the other: it diagonalises `H` inside each charge sector, fixes the
eigenvector phase, and rotates the amplitudes. Frozen; `system.eigenvectors` is
kept so an operator given in the Fock basis can be rotated for
`Result.expectation`.

---

## Solving

`solve(system, method="RTD2", *, counters=None, counting=True)` is a function of
its arguments. It mutates nothing and returns a frozen `Result`; running a
second method on the same system is another call, not a state change. `counters`
defaults to one per channel. `counting=False` skips the second cumulant, which
avoids the counting integrals and the pseudo-inverse.

**`Method`** — one class per approach, carrying only its own options, so no
argument can be silently irrelevant:

```python
ng.RTD(order=2, coherences="auto", degeneracy_threshold=5.0)
ng.Davies(lamb_shift="secular")
ng.ULE(lamb_shift="ule")
ng.Redfield()
ng.NEGF()
```

Strings are sugar where they are unambiguous: `"RTD1"`, `"RTD2"`, `"Davies"`,
`"ULE"`, `"Redfield"`, `"NEGF"`. An unknown name raises; it does not fall back
to something else. `NEGF` is not an expansion: it is the exact solution of a
non-interacting system, and it raises `MethodError` on an interacting one. What each one is derived for, and where it stops being right, is
[a page of its own](methods.md).

**`Result`** — frozen, named, and complete:

| member | meaning |
|---|---|
| `density` | `(n, n)` complex density matrix in the eigenbasis |
| `populations` | its real diagonal |
| `current` | `dict[counter, float]`, particle current into the dot |
| `noise` | `dict[(counter, counter), float]` zero-frequency covariance, or `None` |
| `energy_current` | `dict[counter, float]` energy into the dot, or `None` unless `energy=True` |
| `heat_current` | `dict[counter, float]`, `Q = E - mu I`, same condition |
| `energy_noise`, `heat_noise` | `dict[(counter, counter), float]` zero-frequency covariances of `E` and `Q`, with `energy=True` and `counting=True`, for `RTD1`, `Davies`, `ULE` and `NEGF` |
| `charge_energy_noise`, `charge_heat_noise` | the cross-covariances `S_NE` and `S_NQ`, same condition |
| `cumulants` | `dict[counter, array]` of `C_1 .. C_n`, with `cumulant_order=n` |
| `current_array`, `noise_array`, `energy_array`, `heat_array` | the same, as arrays over `counters` |
| `expectation(op)` | `Re tr(op rho)`, accepting a Fock-basis operator |
| `diagnostics` | the domain screens; see below |
| `counters`, `method`, `system` | what produced it |
| `retained_coherences`, `eliminated_coherences`, `escape_rates` | what the reduction did |
| `weak_coupling` | whether the method is an expansion in `Gamma`; `False` for `NEGF` |

There is no privileged set of built-in observables: charge, spin and any other
linear combination are the same call with different `counters`, and anything
that is not a channel combination is an `expectation` of an operator.

**`result.diagnostics`** — whether this point is inside the domain its method was
derived in. `problems()` returns one sentence per failed screen and `check()`
raises. Two kinds, kept apart: *identities* (trace, Hermiticity, positivity,
current conservation, a symmetric positive-semidefinite covariance with
zero row sums), whose violation is a defect; and *domain conditions*
(`Gamma_max/T`, and the smallest same-charge splitting over the broadening),
whose violation means nothing is wrong with the code and the answer is still
wrong. The coupling screen is skipped for `NEGF`, which is exact at any
coupling; its `coupling_ratio` is still reported. The limits are arguments, because caching a reference value deserves a
stricter bound than plotting a sweep.

```python
result.diagnostics.check()                       # raises on anything that failed
print(result.diagnostics.coupling_ratio)         # Gamma_max / T
result.diagnostics.problems(max_negativity=1e-9) # a stricter positivity bound
```

---

## Sweeping the coupling

`solve_coupling_sweep(system, scales, method="RTD2", *, counters=None,
counting=True)` solves the same dot at several level-width multipliers and
returns one `Result` per scale, in the order asked for. `system.with_coupling_scale(s)`
is the single-point version of the same rescaling: amplitudes pick up `sqrt(s)`,
so rates pick up `s`, and nothing else about the system moves.

```python
scales = [0.08, 0.04, 0.02, 0.01]
results = ng.solve_coupling_sweep(system, scales, "RTD2")
currents = [r.current["L.up"] for r in results]
```

It is worth a separate call because a kernel of one order in the coupling is
homogeneous in it:

    K(s) = L_0 + s K^(1) + s^2 K^(2)

so the order-2 kernel — which is the whole cost of a second-order solve to
within a per cent — is built once and rescaled, rather than rebuilt per point.
On a 16-state, 4-channel dot a six-point sweep takes about a seventh of the
time. Nothing is expanded in `Gamma`: `K(s) p(s) = 0` is solved afresh at every
point, and the reduction, the Schur complement and the cumulants are all redone.

What is *not* reused is the retained coherence set, because `"auto"` compares a
splitting against a broadening and the broadening is proportional to `s`. A
sweep that crosses that boundary builds more than once, and the results are the
same as solving each point on its own — to the conditioning of the stationary
solve, which on an ill-conditioned dot shows up in the eleventh digit.

The Markovian closures are swept point by point, because they have no expensive
build to amortise.

---

## Reading a QmeQ model

`qmeqng.compat.system_from_qmeq` takes QmeQ's constructor arguments —
`nsingle`, `hsingle`, `coulomb`, `nleads`, `tleads`, `mulst`, `tlst` — in
QmeQ's positional order, and returns a `System`. One direction, no QmeQ import.

```python
from qmeqng.compat import system_from_qmeq

migrated = system_from_qmeq(
    nsingle=2,
    hsingle={(0, 0): 0.0, (1, 1): 0.0},
    coulomb={(0, 1, 1, 0): 20.0},
    nleads=4,
    tleads={(0, 0): 0.28, (1, 0): 0.28, (2, 1): 0.28, (3, 1): 0.28},
    mulst={0: 0.25, 1: -0.25, 2: 0.25, 3: -0.25},
    tlst={index: 1.0 for index in range(4)},
)
```

Compatibility is offered on the **input** side only. The output side is where
adopting QmeQ's interface would re-import every friction point listed below.
Arguments QmeQ has and this package does not — `dband`, `itype`, `indexing`,
`kerntype`, `symq`, `norm_row`, `mfreeq` — are refused **by name, with the
reason**, rather than accepted and ignored.

---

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

9. **No cutoff.** These kernels are cutoff-free: the bandwidth logarithm is
   dropped analytically because it is proportional to the identity in each
   charge sector [explainer:eq:identitycollapse]. There is no `dband` to set and
   no band-edge case to handle, and the numerical parameters that remain — the
   contour reach of the pole expansion, the coherence threshold — are
   *convergence* parameters, with tests asserting the answer stops moving.

---

## Citing the derivations

The derivations of record are in the `qmeq-explainer` note. Code cites it by
**LaTeX label**, never by number:

```
# [explainer:eq:Wfinal] assembles the four-vertex block; the four-partner
# insertion is [explainer:eq:fourpartners].
```

Numbers drift when the note is edited; labels do not. `tests/test_citations.py`
checks that every cited label still exists in the note, so a citation cannot rot
silently. See [references.md](references.md) for the convention and
[derivations.md](derivations.md) for what building the kernels corrected in the
note, and what is still open.
