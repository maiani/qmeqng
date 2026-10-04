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

Both layers **define** a problem; neither solves it. What either produces is a
`Problem`: the Hamiltonian as one-body and two-body terms over named modes, and
the channels. Defining one allocates nothing that grows with the Fock space, so a
problem of any size can be written down and inspected. Each method builds what
it needs when it solves it, and a size limit is met there: the kernel methods
build the many-body eigensystem and refuse, before allocating, when it would
not fit; the exact solver reads the single-particle terms and never builds a
Fock space.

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
# qmeqng.kernel -- make the chain spinless (spinful=False) to go longer.
chain = ng.Hubbard.chain(3, spinful=True, hopping=0.3, energy=-0.5, charging=2.0)

# Leads on the two ends. One Lead becomes one channel per spin.
leads = ng.biased([
    ng.Lead("L", mu=0.0, temperature=0.05, coupling={1: 0.1}, spinful=True),
    ng.Lead("R", mu=0.0, temperature=0.05, coupling={3: 0.1}, spinful=True),
], bias=0.4)

result = ng.solve(chain.wire(leads), "RTD1", counters=ng.counters_of(leads))
result.current["I_L"]       # charge current at the left lead
result.current["I_L_spin"]  # spin current at the left lead
```

**`Hubbard(sites, *, spinful, energy, hopping, zeeman, charging, interaction)`** —
one class for every model this package is for, because they are the same model
on different graphs. `sites` are labels -- names, integers, lattice
coordinates, anything hashable, spelled with `str` in the mode names; `hopping`
is `{(a, b): t}`; `charging`
is the on-site `U n_up n_dn`; `interaction` is the inter-site `V n_a n_b`,
either one scalar for every bond or a mapping; `zeeman` is a scalar (meaning
`B_z`) or three components, per site or shared.

Every site is one orbital, and the required `spinful` fixes its local Fock
space:

| `spinful` | modes of site `a` | local basis | dimension |
|---|---|---|---|
| `True` | `a.up`, `a.dn` | `\|0⟩, \|↑⟩, \|↓⟩, \|↑↓⟩` | 4 |
| `False` | `a` | `\|0⟩, \|1⟩` | 2 |

A spinless model takes no `charging` and no `zeeman`, since it has no second
spin to repel or to split. Several orbitals on one dot are several sites with
no bond between them, and `interaction` for the repulsion between them. A local
space with other labels, or more modes per orbital, belongs to the low-level
layer: name the modes on a `Problem`, with `spin_orbital_names` to spell them.

Every per-site argument takes a scalar to broadcast or a mapping to vary.

A hopping is a scalar, which conserves spin, or, when spinful, a `2 x 2` matrix
over `(up, dn)`, `sum_{ss'} T[s, s'] d†_{as} d_{bs'} + h.c.`, which is how spin–orbit
coupling enters: as a spin rotation of the tunnel amplitude.

```python
import numpy as np

sigma_y = np.array([[0.0, -1.0j], [1.0j, 0.0]])
# Spin-conserving amplitude w and spin-flip amplitude w_so, the rotation a
# Rashba field gives a bond.
rashba = 0.2 * np.eye(2) + 0.05j * sigma_y
wire = ng.Hubbard(sites=("L", "R"), spinful=True, hopping={("L", "R"): rashba}, zeeman=0.4)
```

| constructor or method | what it gives |
|---|---|
| `Hubbard.chain(n, spinful=..., hopping=..., ...)` | sites `1..n` in a line |
| `Hubbard.chain(n, ..., closed=True, flux=phi)` | the same closed into a ring, threaded by `phi` |
| `Hubbard(sites=[...], spinful=..., hopping={...})` | any graph at all |
| `model.gated(gate)` | the same model with every level lowered by `gate` |
| `model.one_body()`, `model.two_body()` | the Hamiltonian as terms |
| `model.space()`, `model.hamiltonian(space)` | the Fock space and the operator, if you want them |
| `model.wire(leads)` | the `Problem`: the terms and the leads' channels, nothing diagonalised |

A wire's sites are the integers `1..n`, with bonds `(k, k + 1)`, and
`closed=True` adds `(n, 1)`. A lead attaches by index, and any number of them
may. `flux` threads a closed wire, in radians, `2π` per flux quantum `h/|e|`:
every bond carries `t e^{i flux/n}`, so the product of the hoppings round
`1 → 2 → … → n → 1` is `t^n e^{i flux}`. For an electron that is
`2π Φ_B/(h/|e|)`, with `Φ_B` counted along the normal for which that order
runs counterclockwise. A flux through an open wire encloses nothing, and is
refused.

```python
ring = ng.Hubbard.chain(6, spinful=False, hopping=0.3, energy=-0.2,
                        closed=True, flux=np.pi / 3)
probes = [
    ng.Lead(name, mu=mu, temperature=0.05, coupling={site: 0.1}, spinful=False)
    for name, mu, site in (("A", 0.2, 1), ("B", 0.0, 3), ("C", -0.2, 5))
]
exact = ng.solve(ring.wire(probes), "NEGF", counters=ng.counters_of(probes))
sum(exact.current[f"I_{name}"] for name in "ABC")   # 0: charge is conserved
```

**`Lead(name, mu, temperature, coupling, *, spinful, delta, zeeman)`** — one
*physical* reservoir. `spinful` must match the model's. A spinful lead expands
to one `Channel` per spin, because spin-up and spin-down electrons in the same
lead are separate reservoirs and are counted separately: `Lead("L", …,
spinful=True)` produces channels `L.up` and `L.dn`, and `spinful=False` the one
channel `L`. `coupling` maps *site* name to amplitude; the spin index is added
for you. A lead that reaches one spin only is a `Channel` keyed by `"a.up"`.

A nonzero `delta` makes the lead a BCS superconductor with the singlet gap
`Δ₀ e^{iφ₀}`. Its spin labels are then no longer independent — the gap ties
spin-up electrons to spin-down holes — so they become the two components of one
`SuperconductingChannel`, still named and counted `L.up` and `L.dn`. `zeeman`
is the field inside that superconductor, a scalar (`B_z`) or three components
as for `Hubbard`. It needs a gap, because a flat band shifted rigidly has no
edge to move. A field off the z axis is taken into the couplings by choosing
the lead's spin frame along it, which is exact for a spin-isotropic band and a
singlet gap. The components are then the spin projections along the field, and
the spin counter counts along it too.

```python
import numpy as np

leads = [
    ng.Lead("S", mu=0.0, temperature=0.05, coupling={"d": 0.1}, spinful=True,
            delta=0.5 * np.exp(0.3j), zeeman=(0.04, 0.0, 0.0)),
    ng.Lead("N", mu=0.2, temperature=0.05, coupling={"d": 0.1}, spinful=True),
]
proximitised = ng.Hubbard(sites=["d"], spinful=True, energy=0.1, zeeman=0.02).wire(leads)
proximitised.channel_names   # ('S.up', 'S.dn', 'N.up', 'N.dn')
proximitised.pairing[0, 1]   # the gap, between the components of S
```

`"NEGF"` is the one method that reads the pairing, for a non-interacting
device. It solves the Nambu problem at any gap, field and phase: Andreev and
quasiparticle currents, the Josephson current between superconductors at one
chemical potential, and the stationary state, whose pair amplitudes are
elements between charges that differ by two.

```python
result = ng.solve(proximitised, "NEGF",
                  counters=ng.counters_of(leads, spin=False), counting=False)
result.current["I_N"] + result.current["I_S"]   # 0: charge is conserved
```

What it refuses, it refuses by name. The superconductors' charge is counted
through conservation, so a noise counter may weight the paired channels only
all alike, as `counters_of(leads, spin=False)` does; and counting needs every
energy where the reservoirs' occupations differ to lie inside the gap, since
the quasiparticles above it would need channels of their own. Here the gap is
ten temperatures, so `counting=False`. Energy currents are not implemented.
Without a normal lead only equilibrium fixes the Andreev bound states, so a
Josephson junction is solved in equilibrium and refused out of it. Every other
method raises on a paired system rather than treating its components as normal
channels, which would give a wrong answer with nothing to flag it.

| function | what it does |
|---|---|
| `biased(leads, bias, thermal_bias=0.0)` | shift two leads to `±bias/2`, and their temperatures likewise |
| `channels_of(leads)` | the `Channel` list, if you are building a `System` yourself |
| `counters_of(leads, spin=True)` | counter weights: one charge counter per lead, and one spin counter if the leads are spinful |
| `dark_mode_number(space, coupling, *, spinful)` | the number operator of the combination a coupling vector does *not* reach |

`counters_of` is why `result.current["I_L"]` above is a lead current rather than a
channel current: counters are weighted combinations of channels, passed to
`solve`, and the kernel never knows the difference.

---

## The low-level layer

```python
import qmeqng as ng

# 1. A Fock space over named single-particle modes.
space = ng.FockSpace(["1up", "1dn", "2up", "2dn"])

# 2. A Hamiltonian, as an operator expression on that space.
H = (
    -0.05 * (space.n("1up") + space.n("1dn"))
    + 0.10 * (space.n("2up") + space.n("2dn"))
    + 0.08 * (space.hop("1up", "2up") + space.hop("1dn", "2dn"))
    + 0.60 * space.n("1up") * space.n("1dn")
    + 0.62 * space.n("2up") * space.n("2dn")
    + 0.30 * (space.n("1up") + space.n("1dn")) * (space.n("2up") + space.n("2dn"))
    # A small Zeeman field, different on the two orbitals. Without it the spin
    # doublets are exactly degenerate and nothing in the model connects the two
    # states, so the stationary state is not unique and every method here says
    # so rather than picking one. See "Solving".
    + 0.020 * (space.n("1up") - space.n("1dn"))
    + 0.035 * (space.n("2up") - space.n("2dn"))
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
system = ng.System.from_hamiltonian(space, H, channels)

# 5. Solve, with a charge counter and a spin counter at the left lead.
result = ng.solve(system, ng.RTD(order=1), counters={
    "L": {"L.up": 1.0, "L.dn": 1.0},
    "L.spin": {"L.up": 0.5, "L.dn": -0.5},
})
result.diagnostics.check()   # nothing to report on this point
```

**Three bases.** A device is described on three, each built from the one before:

| basis | what it indexes | where |
|---|---|---|
| `SingleParticleBasis(modes)` | the named modes, in one order: the rows of `h`, of the pairing `Delta` and of every coupling vector, and, doubled as `(d_1 .. d_n, d†_1 .. d†_n)`, of the Bogoliubov–de Gennes matrix | `problem.basis` |
| `FockSpace(basis)` | the `2^n` occupation states, in the Jordan–Wigner order of the basis | `problem.space()` |
| `PairBasis` | the pairs `(a, b)` of eigenstates a density matrix is stored on, within one charge or one parity sector | built by each kernel method |

`SingleParticleBasis.matrix({(p, q): value})` writes a single-particle matrix by
mode name, and `SingleParticleBasis.position(mode)` gives a mode's index.

**`FockSpace(modes)`** — the operator algebra, on a `SingleParticleBasis` or on
the mode names to build one from. `modes` are names, not indices,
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
creation amplitude is then

    C^c_{ba} = <b| D†_c |a> = sum_p g_{c,p} <b| d†_p |a>,     N_b = N_a + 1

and the annihilation amplitude is its adjoint.

Temperatures are per channel and may differ freely: a thermal bias costs
nothing at first order and a second integral path at second order, with no
restriction on the ratio.
Nothing in the core knows the word "spin": `Lead` supplies that.

**`SuperconductingChannel(names, mu, temperature, coupling, delta, zeeman)`** —
one BCS reservoir. It is a channel in the same sense, a set of lead modes
independent of every other channel, but it has two components, because the gap
correlates them. In the frame rotating at `mu`, with a flat normal band,

    H_S = sum_{k,c} (omega_k + epsilon_c) c†_{ck} c_{ck}
          - sum_k (Delta c†_{1,k} c†_{2,-k} + h.c.),   epsilon = (+h/2, -h/2)

the BCS mean field, whose sign makes a large gap leave `-(Gamma/2) e^{i phi}
d†_1 d†_2 + h.c.` on the device.

`coupling` is one mode-to-amplitude map per component, as for `Channel`.
`System.from_hamiltonian` accepts it in the channel list, adds its two
components as consecutive channels, and records the gap as
`system.pairing[a, b] = Delta = -system.pairing[b, a]` and the splitting as
`system.band_offset`. Both are `None` for a system with no gap, so a normal
system carries nothing new. The device Hamiltonian is still number conserving;
the gap belongs to the reservoir. The arrays accept more than one
`SuperconductingChannel` builds: any antisymmetric pairing among the channels
of one reservoir, and superconductors at different `mu`. The second is the AC
Josephson effect, whose gap phases wind in time; it is described, and every
stationary method refuses it. The same holds throughout the package: a
`System` states the problem, and a method that cannot solve it says so.

**`Problem(modes, one_body, channels, two_body={}, offset=0.0, device_pairing=None)`**
— a problem as terms. `one_body[p, q]` multiplies `d†_p d_q` over `modes`;
`two_body` maps `(p, q, r, s)` to `V` for `V d†_p d†_q d_r d_s`, so a
density–density term `V n_p n_q` is `(p, q, q, p): V`, and the sum is checked to
be Hermitian; `device_pairing` is an antisymmetric `Delta` with
`(1/2) sum_pq (Delta[p, q] d†_p d†_q + h.c.)`; `channels` are `Channel` and
`SuperconductingChannel` entries. The pairing is the induced term a
superconductor leaves on the device: exactly what a large gap leaves
[explainer:eq:largegapderived], and never a mean-field decoupling of the
problem's own `V`, which would count the interaction twice. It is static in the
frame the Hamiltonian is written in, that of a superconductor at `mu = 0`, and
every chemical potential is measured from there.

The Hamiltonian comes back in three pieces:

| | basis | |
|---|---|---|
| `problem.single_particle_hamiltonian()` | single-particle | the quadratic part, `[[h, Delta], [Delta†, -h^T]]` on the doubled basis, with `H_1 + H_Delta = (1/2) Psi† H Psi + (1/2) tr h` |
| `problem.interaction_hamiltonian()` | Fock | the two-body terms |
| `problem.hamiltonian()` | Fock | the whole: offset, quadratic part and interaction | It carries what a
method reads off it — `channel_names`, `mu`, `temperature`, `couplings`,
`pairing`, `band_offset` — and `problem.system()`, the many-body eigensystem,
which is built once, on request, and refused with `BasisTooLargeError` before
anything is allocated when its dense matrices would not fit
(`problem.fock_bytes()`). `Hubbard.wire` returns one, and one can be written
directly at any size:

```python
# One spinful orbital with an induced pairing between its two spins.
orbital = ng.SingleParticleBasis(["up", "dn"])
proximitised_orbital = ng.Problem(
    modes=orbital.modes,
    one_body=orbital.matrix({("up", "up"): 0.35, ("dn", "dn"): 0.25}),
    device_pairing=orbital.matrix({("up", "dn"): -0.1, ("dn", "up"): 0.1}),
    two_body={("up", "dn", "dn", "up"): 1.0},
    channels=[
        ng.Channel(f"{lead}.{spin}", mu=mu, temperature=0.1, coupling={spin: 0.05})
        for lead, mu in (("L", 0.4), ("R", -0.4)) for spin in ("up", "dn")
    ],
)
proximitised_orbital.single_particle_hamiltonian().shape   # (4, 4)
proximitised_orbital.hamiltonian().matrix.shape             # (4, 4): the Fock space
ng.solve(proximitised_orbital, "Redfield").current          # parity sectors
```

```python
# Sixty modes: a Fock space of dimension 2^60, which is never built.
chain = ng.Problem(
    modes=tuple(f"s{i}" for i in range(60)),
    one_body=np.diag(np.full(59, 0.5), 1) + np.diag(np.full(59, 0.5), -1),
    channels=[
        ng.Channel("L", mu=+0.1, temperature=0.05, coupling={"s0": 0.3}),
        ng.Channel("R", mu=-0.1, temperature=0.05, coupling={"s59": 0.3}),
    ],
)
ng.solve(chain, "NEGF", counting=False).current["L"]   # exact
```

**`System`** — what every kernel consumes, and the only thing they consume: the
many-body eigensystem. Three ways to get one: `problem.system()`, and two
constructors, because the core must be testable without any model:

```python
import numpy as np
bare = ng.System(
    energies=np.array([0.0, 0.4]),
    charges=np.array([0, 1]),
    amplitudes=np.array([[[0.0, 0.0], [0.2, 0.0]]]),
    mu=np.array([0.1]),
    temperature=np.array([0.05]),
    channel_names=("c",),
)
```

with `amplitudes[c, b, a] = C^c_{ba}`, the creation part only: an entry that
lowers the charge is refused, because the kernels form the adjoint
themselves. `System.from_hamiltonian(space, H,
channels)` is the other: it diagonalises `H` inside each charge sector, fixes the
eigenvector phase, and rotates the amplitudes. Frozen; `system.eigenvectors` is
kept so an operator given in the Fock basis can be rotated for
`Result.expectation`.

A Hamiltonian written on a `FockSpace` may also pair electrons, for example
`D * space.cdag("up") * space.cdag("dn") + h.c.`. It must conserve the parity
`(-1)^N`, and `c^dag + c` is refused. When it does not conserve `N`,
`from_hamiltonian` diagonalises it by parity instead, and the system has
`charges = None`, its `parities`, and `sectors.symmetry == "parity"`, so the
pair basis keeps the coherences between `N` and `N + 2`. The first-order
methods (`RTD1`, `Redfield`, `Davies`, `ULE`) solve it, and `NEGF` reads the
pairing off the Fock basis and solves it exactly when it has no interaction.
Second-order `RTD` refuses it. A number-conserving system keeps its charge
sectors and runs exactly as before.

```python
from qmeqng.fockspace import FockSpace

space = FockSpace(["up", "dn"])
pairing = 0.1 * space.cdag("up") * space.cdag("dn")
proximitised = ng.System.from_hamiltonian(
    space,
    0.3 * (space.n("up") + space.n("dn")) + 0.1 * space.n("up")
    + pairing + pairing.dag(),
    [ng.Channel(f"{lead}.{spin}", mu=mu, temperature=0.1, coupling={spin: 0.05})
     for lead, mu in (("L", 0.4), ("R", -0.4)) for spin in ("up", "dn")],
)
proximitised.sectors.symmetry                   # "parity"
ng.solve(proximitised, "Redfield").current      # I_L + I_R != 0: the pairing takes charge
```

---

## Solving

`solve(problem, method="RTD2", *, counters=None, counting=True)` is a function
of its arguments. It takes a `Problem` or a `System`, mutates nothing and returns
a frozen `Result`; running a second method on the same problem is another call,
not a state change. A kernel method builds the problem's eigensystem here, and a
problem too large for it raises `BasisTooLargeError` here; `"NEGF"` solves the
single-particle terms. `counters` defaults to one per channel. `counting=False`
skips the second cumulant, which avoids the counting integrals and the
pseudo-inverse.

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
non-interacting system, superconducting leads included, and it raises
`MethodError` on an interacting one. What each one is derived for, and where it
stops being right, is [a page of its own](methods.md).

**`Result`** — frozen, named, and complete:

| member | meaning |
|---|---|
| `density` | `(n, n)` complex density matrix in the eigenbasis; for `NEGF`, the Gaussian state formed when first read |
| `correlation`, `anomalous_correlation` | `NEGF` only: `<d_k† d_j>` and `<d_k d_j>` over the problem's modes, which fix its Gaussian state at any size |
| `state`, `problem` | the stationary state, and the problem solved (`None` for a `System`) |
| `populations` | its real diagonal |
| `current` | `dict[counter, float]`, particle current into the device |
| `noise` | `dict[(counter, counter), float]` zero-frequency covariance, or `None` |
| `energy_current` | `dict[counter, float]` energy into the device, or `None` unless `energy=True` |
| `heat_current` | `dict[counter, float]`, `Q = E - mu I`, same condition |
| `energy_noise`, `heat_noise` | `dict[(counter, counter), float]` zero-frequency covariances of `E` and `Q`, with `energy=True` and `counting=True`, for `RTD1`, `RTD2`, `Davies`, `ULE` and `NEGF` |
| `charge_energy_noise`, `charge_heat_noise` | the cross-covariances `S_NE` and `S_NQ`, same condition |
| `cumulants` | `dict[counter, array]` of `C_1 .. C_n`, with `cumulant_order=n` |
| `current_array`, `noise_array`, `energy_array`, `heat_array` | the same, as arrays over `counters` |
| `expectation(op)` | `Re tr(op rho)`, accepting a Fock-basis operator |
| `diagnostics` | the domain screens; see below |
| `counters`, `method`, `system` | what produced it |
| `retained_coherences`, `eliminated_coherences`, `escape_rates` | what the reduction did; `escape_rates` is `None` for `NEGF` on a paired system |
| `weak_coupling` | whether the method is an expansion in `Gamma`; `False` for `NEGF` |

There is no privileged set of built-in observables: charge, spin and any other
linear combination are the same call with different `counters`, and anything
that is not a channel combination is an `expectation` of an operator.

**`result.diagnostics`** — whether this point is inside the domain its method was
derived in. `problems()` returns one sentence per failed screen and `check()`
raises. Two kinds, kept apart: *identities* (trace, Hermiticity, positivity,
current conservation, a symmetric positive-semidefinite covariance with
zero row sums), whose violation is a defect; and *domain conditions*
(`Gamma_max/T`; the smallest same-sector splitting over the broadening, where
coherences were eliminated; and, where a closure dropped coherences, how large
they would have been had they been kept), whose violation means nothing is
wrong with the code and the answer is still wrong. The coupling screen is skipped for `NEGF`, which is exact at any
coupling; its `coupling_ratio` is still reported. The two conservation screens
are `None` for a Hamiltonian that pairs electrons, which takes charge out of
the channels with no counter to record it. The limits are arguments, because caching a reference value deserves a
stricter bound than plotting a sweep.

```python
result.diagnostics.check()                       # raises on anything that failed
print(result.diagnostics.coupling_ratio)         # Gamma_max / T
result.diagnostics.problems(max_negativity=1e-9) # a stricter positivity bound
```

---

## Exact single-particle quantities

For a non-interacting problem, `"NEGF"` gives what the stationary state gives.
Behind it are the energy-resolved quantities a spectroscopy reads, in the
doubled form that makes a superconducting lead nothing special:

- `greens_function(problem, energies)` — the retarded `G^r(E)`, `(K, 2n, 2n)` in
  the basis `(d_1 .. d_n, d_1† .. d_n†)`; `-Im G[:, j, j] / pi` is the local
  density of states of mode `j`.
- `scattering_matrix(problem, energies)` — a `ScatteringMatrix` over the normal
  channels, particles first, then holes. `block(to, from_, kind)` and
  `probability(to, from_, kind)` resolve it, with `kind` naming the outgoing
  component and then the incoming one (`"he"`: an electron that leaves as a
  hole, Andreev reflection within a lead and crossed Andreev reflection
  between two); `conductance(to, from_)` is `dI_to/dV_from` at zero
  temperature, `N delta - T^ee + T^he` in units of `e^2/h`; `absorption(from_)`
  is what enters a superconductor as quasiparticles, zero inside every gap.

A channel set is a channel name, a list of them, or a `Lead`. Energies are
measured from the superconductors' chemical potential. Both take a `Problem`
of any size, or a `System` built from a Hamiltonian.

```python
# Two spin-polarised dots, coupled by hopping and by a superconductor whose
# two components reach one dot each, which pairs them with pair^2 / 2.
pair = np.sqrt(2 * 0.1)
kitaev = ng.Problem(
    modes=("1", "2"),
    one_body=np.array([[0.0, 0.1], [0.1, 0.0]]),
    channels=[
        ng.Channel("L", mu=0.0, temperature=0.01, coupling={"1": 0.1}),
        ng.Channel("R", mu=0.0, temperature=0.01, coupling={"2": 0.1}),
        ng.SuperconductingChannel(("S.1", "S.2"), mu=0.0, temperature=0.01,
                                  coupling=({"1": pair}, {"2": pair}), delta=1e3),
    ],
)
s = ng.scattering_matrix(kitaev, [0.0])
s.conductance("L", "L")   # ~2: the zero-bias peak of a Majorana pair
s.conductance("L", "R")   # ~0: t = Delta, no charge crosses
```

## Sweeping the coupling

`solve_coupling_sweep(system, scales, method="RTD2", *, counters=None,
counting=True)` solves the same system at several level-width multipliers and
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
On the 16-state, 4-channel reference system a six-point sweep takes about a seventh of the
time. Nothing is expanded in `Gamma`: `K(s) p(s) = 0` is solved afresh at every
point, and the reduction, the Schur complement and the cumulants are all redone.

What is *not* reused is the retained coherence set, because `"auto"` compares a
splitting against a broadening and the broadening is proportional to `s`. A
sweep that crosses that boundary builds more than once, and the results are the
same as solving each point on its own — to the conditioning of the stationary
solve, which on an ill-conditioned system shows up in the eleventh digit.

The Markovian closures are swept point by point, because they have no expensive
build to amortise.

---

## Relaxation spectrum

`relaxation_spectrum(system, method="RTD2", *, memory=None)` returns the poles
of the reduced propagator `[z - K(z)]^{-1}`: the rates and frequencies at which
a perturbed state relaxes, as a frozen `RelaxationSpectrum` with the
eigenvalues sorted by decay rate (the stationary `0` first), their right
eigenvectors, and the `K(0)` and `dK/dz` they come from.

```python
spectrum = ng.relaxation_spectrum(system, "RTD2")
slowest = spectrum.eigenvalues[1]   # decays as exp(slowest * t)
```

`solve` needs only `K(0)`, and the stationary state it finds is exact at the
kernel's order. The poles are not: `K` depends on the Laplace variable, and
linearising that dependence they solve

    K(0) v = lambda (1 - K_z) v,

where `lambda K_z` is one order higher than the kernel it differentiates. At
`RTD2` it is the same order as the second-order kernel, so the eigenvalues of
`K(0)` alone, a time-local generator, miss a term of their own order; at
`RTD1` it is beyond the truncation. `memory=None` therefore means on from order
2 and off at order 1. Only `RTD` carries the derivative; other methods raise
`MethodError`.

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

Compatibility is offered on the **input** side only. Arguments with no local
counterpart — `dband`, `itype`, `indexing`, `kerntype`, `symq`, `norm_row`,
`mfreeq` — are refused **by name, with the reason**, rather than accepted and
ignored.

---

## Interface guarantees

1. **Results are explicit fields.** Every result is a field of the frozen
   `Result` dataclass, or a property reading one; there is no attribute-routing
   layer.

2. **Options belong to the method that uses them.** There are no accepted but
   inactive arguments.

3. **Unknown methods raise.** A misspelled method never selects a fallback.

4. **The density matrix is a matrix.** `Result.density` is complex and square,
   not a packed real vector with a separate layout convention.

5. **State ordering is fixed.** States are ordered by charge, then by energy
   within a charge sector, with a deterministic eigenvector phase. A
   Hamiltonian that pairs electrons has no charge, and its states are ordered
   by parity, then by energy. This is a documented invariant with a test.

6. **Channels are named.** Inputs and results use the same names; their meaning
   does not depend on a parallel integer-indexed container.

7. **Failures raise.** A failed solve or a non-unique stationary state cannot
   be mistaken for a successful result carrying a flag.

8. **Models and results are immutable.** Changing a parameter constructs a new
   `Problem`; it cannot invalidate an earlier `Result`.

9. **The flat-band kernels are cutoff-free.** The bandwidth logarithm is
   dropped analytically because it is proportional to the identity
   [explainer:eq:identitycollapse]. There is no `dband` to set and
   no band-edge case to handle, and the numerical parameters that remain — the
   contour reach of the pole expansion, the coherence threshold — are
   *convergence* parameters, with tests asserting the answer stops moving.

10. **Defining is not solving.** A `Problem` of any size can be defined, and
    nothing that grows with its Fock space is allocated until a method needs it:
    the many-body eigensystem when a kernel method solves, a Gaussian state's
    density matrix when a result is read. A size limit raises there, with the
    size it would have needed, never at definition.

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
