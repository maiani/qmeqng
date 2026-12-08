# Choosing a transport method

The master-equation methods expand in the tunnel broadening `Gamma`.
Choose the order according to the leading transport process and the coherence
treatment according to the level splittings. For a quadratic device, `NEGF`
provides an exact reference at the same parameters.

The domain checks in `result.diagnostics` flag weak-coupling and coherence
criteria. Their thresholds are screening parameters rather than error estimates.

## At a glance

| method | order in `Gamma` | coherences | positivity | unequal `T` | measured convergence |
| --- | --- | --- | --- | --- | --- |
| `RTD1` | 1 | quasi-degenerate retained | not guaranteed | yes | current `Gamma^2`, noise `Gamma^2` |
| `Redfield` | 1 | all retained | not guaranteed | yes | current `Gamma^2` |
| `RTD2` | 2 | retained or eliminated, selectable | not guaranteed | yes, separate integral formula | current `Gamma^3`, noise `Gamma^3` |
| `Davies` | 1 | secular only | **guaranteed** | yes | current `Gamma^2` |
| `ULE` | 1 | all retained | **guaranteed** | yes | current `Gamma^2` |
| `NEGF` | exact | the exact state | **guaranteed** | yes | exact, at `U = 0` only |

The convergence column gives **absolute errors** in weak-coupling tests
against NEGF at zero interaction. For example, an RTD2 current of order
`Gamma` with an absolute error of order `Gamma^3` has a relative error of
order `Gamma^2`. Current and noise are checked separately because they sample
different parts of the kernel. The models and fits are in the
[convergence tests](https://github.com/maiani/qmeqng/blob/main/tests/test_negf_orders.py).

## `RTD1` — the golden rule with a Lamb shift

Use RTD1 when sequential tunnelling dominates and the tunnel broadening is
small relative to the reservoir temperatures. Each contraction uses its own
lead's Fermi function, including at a thermal bias. The default
`coherences="auto"` retains a driven pair when its splitting is small relative
to the first-order rates or coherent coupling. In a degenerate spin doublet,
this allows the Lamb-shift field to rotate the accumulated spin.
[Coherence selection](derivations.md#412-order-1-dropped-every-coherence-degenerate-ones-included)

`ng.RTD(order=1, coherences="eliminate")` selects the population-only closure.
It can miss spin precession or coherent trapping near degeneracy.
`coherences="keep"` retains every same-sector coherence. All three choices
omit cotunnelling, which can dominate the exponentially small sequential
current in a Coulomb-blockade valley.

## `Redfield` — Bloch–Redfield with all coherences

Redfield evaluates each tunnelling amplitude's reservoir weight at its own
transition energy. Fully retained RTD1 evaluates the weight at the energy
crossing the diagram cut. The two kernels agree for populations and can differ
for coherences between split levels. Both describe first-order transport.
Redfield can give an unphysical stationary density matrix outside its range
of validity. Use Davies or ULE when complete positivity is required.

## `RTD2` — sequential tunnelling and cotunnelling

Two contracted lead lines add cotunnelling, pair tunnelling and level
renormalisation. Cotunnelling can give the leading current inside a
Coulomb-blockade valley.

**Coherences.** The default `coherences="auto"` retains a same-charge pair
when its splitting satisfies

```text
|E_a - E_b| < degeneracy_threshold * max[(Gamma_a + Gamma_b) / 2, C_ab]
```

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

`degeneracy_threshold` controls the partition. Raising it retains more
coherences. Check the stability of observables with respect to this threshold
near a level crossing. At zero, the automatic selection reduces to
`"eliminate"`. A bare resolvent for an eliminated coherence becomes unreliable
when its splitting is comparable to the broadening [explainer:eq:K2].

**Thermal bias.** For unequal lead temperatures, the four-vertex integrals use
the unequal-temperature formulas in `qmeqng.rtd.unequal_integrals`. The
diagram assembly and coherence criteria are the same as at equal temperatures.

**Counting statistics.** On the non-interacting reference models, the errors in
both current and noise scale as `Gamma^3`. RTD2 includes the memory correction
in the second cumulant. See the [counting guide](counting-statistics.md) for
the noise convention and the [derivation notes](derivations.md) for the tests
that diagnosed earlier errors.

## `Davies` — the secular GKLS generator

The weak-coupling limit resolved by Bohr frequency: one jump operator per
`(channel, direction, transition energy)`. Its generator is of GKLS form by
construction. The resulting evolution preserves trace and positivity.

*Valid* when distinct Bohr frequencies are **resolvable**, meaning their
separation is large compared with the relevant tunnel broadening. The limit is
not uniform in the level spacing, which is why `lindblad.bohr_groups` takes an
explicit tolerance instead of hiding one.

*Fails* near a degeneracy if the secular approximation separates two
transitions that the reservoirs cannot resolve. Davies retains coherences
within an exactly degenerate subspace. Between distinct transition frequencies
it discards terms that can carry current or spin. The dropped-coherence
diagnostic estimates their importance on the solved model.

## `ULE` — the universal Lindblad equation

Nathan & Rudner, PRB 102, 115109 (2020). Reaches GKLS form *without* the secular
approximation, by replacing the arithmetic mean of two Fermi factors with the
geometric mean [explainer:eq:geom] — a coefficient that factorises can be
absorbed into one operator acting from the left and its adjoint from the right.
That gives one jump operator per channel and direction rather than one per
transition, which is what keeps the nonsecular terms.

So: positivity guaranteed, *and* coherences retained. The price is that the
geometric mean is not the arithmetic one off the diagonal, so `ULE` and
`Redfield` differ at relative order `Gamma tau`. Their golden-rule transition
rates agree. The stationary populations can still differ through coupling to
coherences.

## `NEGF` — exact transport for a quadratic device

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
leads = [
    ng.Lead("L", mu=0.3, temperature=1.0, coupling={"1": 0.2}, spinful=True),
    ng.Lead("R", mu=-0.3, temperature=1.0, coupling={"1": 0.2}, spinful=True),
]
exact = ng.solve(model.wire(leads), "NEGF")
second_order = ng.solve(model.wire(leads), "RTD2")
```

It needs no Fock space: a `Problem` is solved from its one-body matrix and its
channel couplings, without a many-body basis, and the result's many-body density
matrix is formed from the correlations only when it is read.

*Fails* by refusing: an interacting problem raises `MethodError`. For a
`Problem` that is any two-body term. For a `System` built from an operator it is
decided on the operators -- the Hamiltonian and the tunnelling amplitudes are
compared against their quadratic parts -- so it catches an interaction written
directly as an operator expression, and a one-body shift written as
`U (n - 1)^2`. Setting a nonzero on-site charging energy in the example
above selects an interacting device for which `RTD2` is available. A device
eigenmode decoupled from all leads has an undetermined occupation and raises
`StationaryStateError`.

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

leads = [
    ng.Lead("N", mu=0.3, temperature=0.05, coupling={"1": 0.4}, spinful=True),
    ng.Lead(
        "S", mu=0.0, temperature=0.05, coupling={"1": 1.0}, spinful=True, delta=20.0
    ),
]
andreev = ng.solve(
    model.wire(leads), "NEGF", counters=ng.counters_of(leads, spin=False)
)
andreev.noise[("I_N", "I_N")] / andreev.current["I_N"]  # Normal-lead Fano factor
```

The counting statistics are those of the normal channels, halved for the
doubling [explainer:eq:nambufcs], at any bias. The scattering matrix they are
read from includes each superconductor's quasiparticle channels, uncounted,
through the square root of its spectral function, so it is unitary above the gap
as well as inside it. The superconductor's statistics are read from the normal
channels' by charge conservation when the device conserves particle number. With
static device pairing, only the normal channels support counting. Telling the
superconducting channels apart raises `MethodError`, since a quasiparticle
carries no charge of its own component, and so do energy currents.

## The Lamb shift

All three closures give a shift of the form "weight times two amplitudes, summed
over the intermediate state", and differ only in the weight
[explainer:sec:threelamb]. They **agree on the diagonal**, where the level shift
is ordinary second-order perturbation theory and not a matter of choice. Off the
diagonal the shift is not determined at this order: the closures differ there by
`O(Gamma tau)`, which is the error bar of any second-order Markovian generator.

`Davies(lamb_shift=...)` and `ULE(lamb_shift=...)` take `"none"`, `"secular"`,
`"arithmetic"` (Bloch–Redfield) or `"ule"`. Their defaults are the weight each
method's own derivation produces. Comparing weights on the same
model measures sensitivity to the off-diagonal shift.
