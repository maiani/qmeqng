# Which method, and where it stops being right

Every method here but `NEGF` is a weak-coupling expansion, so each has a domain
and a failure mode, and none of them announce when you leave it. This page is the
domain and the failure mode. The formulas are the `qmeq-explainer` note's
business, cited by label; what is still open is
[AGENTS.md](../AGENTS.md) and [derivations.md](derivations.md), linked rather
than restated so there is one place to update.

There is no default worth trusting blindly, and no ordering by quality: a
Lindblad generator is worse than second-order RTD at getting the current right
and better at never returning a negative population, and which of those you need
depends on what you are doing with the answer.

## At a glance

| method | order in `Gamma` | coherences | positivity | unequal `T` | measured convergence |
|---|---|---|---|---|---|
| `RTD1` | 1 | quasi-degenerate retained | not guaranteed | **yes**, exactly | current `Gamma^2`, noise `Gamma^2` |
| `Redfield` | 1 | all retained | not guaranteed | **yes**, exactly | same order as `RTD1` |
| `RTD2` | 2 | retained or eliminated, selectable | not guaranteed | **yes**, by a second integral path | current `Gamma^3`, noise `Gamma^3` |
| `Davies` | 1 | secular only | **guaranteed** | yes | not graded against the exact reference |
| `ULE` | 1 | all retained | **guaranteed** | yes | not graded against the exact reference |
| `NEGF` | exact | the exact state | **guaranteed** | yes | exact, at `U = 0` only |

**`RTD`*X* is a statement about the kernel**, not about an answer: it expands
the memory kernel to order *X* in the coupling. What that buys you in a number
you actually read takes one more step, and the step is worth knowing.

For a kernel genuinely complete through `Gamma^X`, *every* stationary cumulant
inherits an error `O(Gamma^(X+1))` [explainer:eq:matchedorders] — the current
through the stationary state, the noise directly. So the last column above
should read `Gamma^(X+1)` throughout, and where it does not, the kernel is not
complete. That is the case for the `RTD2` noise, and it is discussed under
`RTD2` below.

The conversion is not automatic, because the cumulants project the kernel
differently and the projections have different null spaces. A kernel error that
preserves the trace contributes **exactly zero** to the current at every order,
and `O(Gamma^n)` to the noise [explainer:sec:orderleak]. The practical upshot:
a method that reproduces an exact current to high order has certified one
row-sum of its kernel and nothing else.

Those numbers come from `tests/test_negf_orders.py`, which grades against an
exact non-interacting solution at `U = 0` — a genuine fitted convergence order,
not a tolerance someone chose.

## `RTD1` — the golden rule with a Lamb shift

Sequential tunnelling. Each lead line is contracted on its own, so nothing
couples two channels and **a thermal bias costs nothing**: each vertex reads its
own reservoir's Fermi function. A coherence between split states is dropped:
the truncation populates it only at `O(Gamma / dE)` [explainer:eq:K2], and
retaining every one would make it `Redfield`, a different approximation
available by asking for it. A quasi-degenerate pair is retained, by the same
rule and the same first-order scales as in `RTD2`: dropping a driven,
degenerate pair is wrong by order one, and makes the answer depend on the basis
chosen inside the degenerate subspace [derivations.md §4.12]. This is the
first-order spin-valve physics of a degenerate doublet between non-collinear
contacts [KonigMartinek2003, BraunKonigMartinek2004].

*Valid* when `Gamma` is small against both temperature and every level spacing.
*Fails* inside a Coulomb-blockade valley, where the sequential current is
exponentially suppressed and the leading contribution is the cotunnelling that
only `RTD2` has. In such a valley `RTD1` is not inaccurate, it is absent: the
answer can be wrong by orders of magnitude while every structural check passes.

## `Redfield` — the same order, with coherences

`RTD(order=1, coherences="keep")`, and it is a configuration rather than a
second implementation, so there is nothing to keep in agreement. Use it when an
observable is not diagonal in the energy eigenbasis, which is the case that
discriminates between methods at all.

*Fails* the same way `RTD1` does, and adds one of its own: a Bloch–Redfield
generator is not of GKLS form, so nothing prevents a negative population. In
practice that happens when the retained coherences oscillate at a frequency
comparable to their decay rate — which is exactly the regime you kept them for.
Check `result.diagnostics`.

## `RTD2` — cotunnelling, and everything four vertices can do

Two contracted lead lines: cotunnelling, pair tunnelling, and the level
renormalisation that comes with them. This is the method with something to say
inside a blockade valley.

Three things to know before using it.

**Coherences.** `coherences="auto"` (the default) retains the same-charge
coherences whose elimination would be invalid and eliminates the rest, where
"invalid" means the bare resolvent `1/(E_a - E_b)` that elimination divides by
is not large against the broadening:

    |E_a - E_b| < degeneracy_threshold * max[(Gamma_a + Gamma_b) / 2, C_ab]

`Gamma_a` is the escape rate of state `a`, first plus second order, and `C_ab`
the largest entry in the coherence's row and column of the first-order kernel.
In a Coulomb valley the first-order rates are exponentially small, but the
principal-value field (in `C_ab`) and cotunneling (in the second-order rates)
are not, and the bare resolvent drops both [derivations.md §4.11]. The
second-order rates exist only after the order-2 build, so a solve that they
enlarge the retained set for builds that kernel twice.

`"eliminate"` and `"keep"` force either extreme. Retaining a coherence also
switches on three second-order kernel blocks that feed it — without them a
retained coherence would evolve under a first-order generator inside a
second-order calculation, which costs half a power of `Gamma` on a degenerate
spectrum [explainer:sec:partial]. They cost four times the diagram families, so
they are built only when the reduction keeps something.

`"eliminate"` and `"keep"` are the *same* block set reduced differently — Schur complements compose — so the exact reduction does
not depend on the partition, and `degeneracy_threshold` is a **convergence
parameter, not a convention**: results must stop moving as it is raised, and a
test asserts they do. At `0` it reduces to `"eliminate"` exactly. `"eliminate"`
on a near-degenerate spectrum is the documented way to get a wrong answer, and
`result.diagnostics` reports it.

**Unequal temperatures take a different integral path.** The equal-temperature
closed forms rest on a Bose identity that needs the two occupations to share an
exponential scale, so a thermal bias is evaluated through
`qmeqng.rtd.unequal_integrals` instead — a single closed form supplying both
halves of a diagram, in place of the `phi` functions *and* the pole expansion.
Nothing else about the assembly changes, and the temperature ratio may be
anything: a common period is needed only for the branch a kernel does not use.
The bias costs about what one temperature costs, and the accuracy is the same:
the current and the noise both still converge as `Gamma^3` against the exact
non-interacting reference, which is itself exact at unequal lead temperatures.

**Counting statistics are third order too.** The current and the second
cumulant both converge as `Gamma^3` against an exact non-interacting solution,
and the noise differs from QmeQ's independent implementation only at that
order. For most of this package's life the noise was a power short, and the
cause turned out to be a sign in the first-order coherence-source block rather
than anything in the cumulant formulas — a trace-preserving kernel error
contributes exactly zero to the current and `O(Gamma^2)` to the noise
[explainer:sec:orderleak], so it presented as a broken second cumulant beside a
perfect first one. Recorded in [derivations.md](derivations.md) §4.1 because the
diagnostic reasoning is reusable: if two cumulants of one kernel converge at
different orders, the kernel is incomplete [explainer:eq:matchedorders].

## `Davies` — the secular GKLS generator

The weak-coupling limit resolved by Bohr frequency: one jump operator per
`(channel, direction, transition energy)`. Its generator is of GKLS form by
construction, so the density matrix stays positive and trace-preserving whatever
you do to it — the reason to choose it.

*Valid* when distinct Bohr frequencies are **resolvable**, meaning every level
splitting is large against `Gamma`. The limit is not uniform in the level
spacing, which is why `lindblad.bohr_groups` takes an explicit tolerance instead
of hiding one.

*Fails* by construction on near-degenerate levels, and it fails silently: a
secular generator simply cannot produce a coherence between two states whose
transitions to a common third state have different energies, so the coherence is
not wrong, it is zero. Any observable that reads it gets a confident answer with
no warning attached. This is the case `ULE` and `Redfield` exist for.

## `ULE` — the universal Lindblad equation

Nathan & Rudner, PRB 102, 115109 (2020). Reaches GKLS form *without* the secular
approximation, by replacing the arithmetic mean of two Fermi factors with the
geometric mean [explainer:eq:geom] — a coefficient that factorises can be
absorbed into one operator acting from the left and its adjoint from the right.
That gives one jump operator per channel and direction rather than one per
transition, which is what keeps the nonsecular terms.

So: positivity guaranteed, *and* coherences retained. The price is that the
geometric mean is not the arithmetic one off the diagonal, so `ULE` and
`Redfield` differ at relative order `Gamma tau`. They agree on every population
and every golden-rule rate, because the two means coincide whenever the two
transition energies do.

## `NEGF` — exact, and only without interactions

The Landauer--Büttiker currents, the Levitov--Lesovik--Klich cumulants and the
stationary state of a non-interacting system, at all orders in `Gamma`
(`qmeqng.negf`). The state is exact because a quadratic device relaxes to a
Gaussian state, fixed by its one-body correlation matrix. It is the reference
the other methods are graded against, and it lets one device be compared with
itself. Everything linear in the Fermi functions -- the state and the currents
of charge, energy and heat -- is in closed form, a matrix digamma function and
one Sylvester equation per channel; the covariances are one quadrature over the
transport window; higher cumulants (`cumulant_order`) come from the determinant
by a contour integral:

```python
import qmeqng as ng

model = ng.Hubbard(sites=("1",), spinful=True, energy=0.2, charging=0.0)
leads = [ng.Lead("L", mu=0.3, temperature=1.0, coupling={"1": 0.2}, spinful=True),
         ng.Lead("R", mu=-0.3, temperature=1.0, coupling={"1": 0.2}, spinful=True)]
exact = ng.solve(model.wire(leads), "NEGF")
second_order = ng.solve(model.wire(leads), "RTD2")
```

It needs no Fock space: a `Problem` is solved from its one-body matrix and its
channel couplings, at any size, and the result's many-body density matrix is
formed from the correlations only when it is read.

*Fails* by refusing: an interacting problem raises `MethodError`. For a
`Problem` that is any two-body term. For a `System` built from an operator it is
decided on the operators -- the Hamiltonian and the tunnelling amplitudes are
compared against their quadratic parts -- so it catches an interaction written
directly as an operator expression, and a one-body shift written as
`U (n - 1)^2`. With the charging energy above, `NEGF` raises and
`RTD2` answers. A mode coupled to no lead raises `StationaryStateError`: the
leads do not fix its occupation, so there is no unique stationary state.

**With superconducting leads** it solves the doubled, Nambu problem instead
(`qmeqng.nambu`), exact at any gap, Zeeman splitting and phase, with the BCS
functions of the leads in closed form [explainer:sec:negfnambu]. The part of the
lesser function that an equilibrium at the superconductors' temperature would
give is analytic in the upper half plane and is summed over Matsubara
frequencies; what the reservoirs' departure from it adds lives within a few
temperatures of the chemical potentials and is integrated on the real axis. So a
Josephson junction in equilibrium needs no normal lead, and one out of
equilibrium does, because only a normal lead damps the Andreev bound states. At
zero gap it is the normal solver again, and at large gap the static pairing
model [explainer:eq:largegapderived], both to the precision of the quadrature:

```python
import numpy as np

leads = [ng.Lead("N", mu=0.3, temperature=0.05, coupling={"1": 0.4}, spinful=True),
         ng.Lead("S", mu=0.0, temperature=0.05, coupling={"1": 1.0}, spinful=True, delta=20.0)]
andreev = ng.solve(model.wire(leads), "NEGF", counters=ng.counters_of(leads, spin=False))
andreev.noise[("I_N", "I_N")] / andreev.current["I_N"]   # Fano factor, charge 2 per event
```

The counting statistics are those of the normal channels, halved for the
doubling [explainer:eq:nambufcs], at any bias. The scattering matrix they are
read from includes each superconductor's quasiparticle channels, uncounted,
through the square root of its spectral function, so it is unitary above the
gap as well as inside it. The superconductor's statistics are read from the
normal channels' by charge conservation. Telling the superconducting channels
apart raises `MethodError`, since a quasiparticle carries no charge of its
own component, and so do energy currents.

## The Lamb shift

All three closures give a shift of the form "weight times two amplitudes, summed
over the intermediate state", and differ only in the weight
[explainer:sec:threelamb]. They **agree on the diagonal**, where the level shift
is ordinary second-order perturbation theory and not a matter of choice. Off the
diagonal the shift is not determined at this order: the closures differ there by
`O(Gamma tau)`, which is the error bar of any second-order Markovian generator.

`Davies(lamb_shift=...)` and `ULE(lamb_shift=...)` take `"none"`, `"secular"`,
`"arithmetic"` (Bloch–Redfield) or `"ule"`. Their defaults are the weight each
method's own derivation produces. Setting one method to another's weight is
legitimate and occasionally informative — the spread between them *is* the error
bar — but it is not a better answer.