# First-order kernels with superconducting leads: plan

A temporary coordination document for step 2 of `AGENTS.md` ("What is open"),
restricted to the first-order methods: `RTD1`, `Redfield`, `Davies`, `ULE`.
The order of work follows [explainer:sec:superconducting], "What an
implementation needs". Delete this file once the phases below have landed and
what they settled is recorded in the code, the tests, `docs/derivations.md`
and the explainer.

Grades, as in `superconducting_literature_devplan.md`: **[source]** = read in
the arXiv LaTeX; **[derived]** = derived here and checked numerically against
direct quadrature, but still to be re-derived in the explainer before code
cites it; **[inferred]** = neither.

## Constraints

1. **Normal systems do not get slower.** A number-conserving system with no
   paired channel keeps the charge-sector layout and runs exactly the code path
   it runs today. Parity sectors are selected by the system, never by default.
   Phase 0 records the timings, and every later phase quotes before/after
   ratios in its commit message.
2. **Analytic integrals wherever they exist.** Every first-order lead integral
   has a closed form at `T = 0`. At finite `T` they reduce to one function,
   evaluated by series whose cost per energy is bounded uniformly in `T`
   ([explainer:app:bcstoolbox]). No quadrature is planned.
3. **Every step is graded against something it does not share code with**:
   the Nambu `"NEGF"` at `U = 0`, closed forms from the literature, or the
   finite-mode kernel of `validation/bruteforce/`.

## Cost of the parity layout

Retained pairs for `M` modes: charge layout `sum_N C(M,N)^2 = C(2M,M)`; parity
layout `2 (2^(M-1))^2 = 2^(2M-1)`. Dense memory scales as the square of the
pair count and a dense solve as its cube.

| modes | charge pairs | parity pairs | pairs x | memory x | solve x |
|---|---|---|---|---|---|
| 2 | 6 | 8 | 1.33 | 1.8 | 2.4 |
| 4 | 70 | 128 | 1.83 | 3.3 | 6.1 |
| 6 | 924 | 2048 | 2.22 | 4.9 | 10.9 |
| 7 | 3432 | 8192 | 2.39 | 5.7 | 13.6 |
| 8 | 12870 | 32768 | 2.55 | 6.5 | 16.5 |

`MAX_BASIS_SIZE = 6000` (`kernel.py`), so a paired system reaches the wall at
7 modes rather than 8.

## Phase 0 — Baseline, before any code changes

**Done.** `scripts/benchmark.py --first-order`, and its table in `AGENTS.md`.
The dump script is a scratch file, not a fixture. It covers every model in
`tests/systems.py` plus a fluxed spinful ring, under every method, and records
refusals, warnings and diagnostics text as well.

- Extend `scripts/benchmark.py`, which times only the second-order path today,
  with the first-order methods on normal systems:
  - `RTD1` (coherences eliminated and kept), `Redfield`, `Davies`, `ULE`, each
    with and without counting, and `solve_coupling_sweep`;
  - on the 16-state reference point (4 modes, 70 pairs) and on a 6-mode chain
    (924 pairs).
- Record the table in `AGENTS.md` next to the second-order one.
- Write a scratch script, not a fixture, that dumps currents, noise and
  populations for every model in `tests/systems.py` at the baseline commit.
  Phases 1 and 2 must reproduce them to rounding.

## Phase 1 — Store the creation amplitude, not its Hermitian sum

**Done.** All 756 numeric arrays of the Phase 0 dump are bitwise identical
before and after, and the first-order timings are unchanged within noise.
`System.creation_support` is now the one statement of which pairs a creation
connects: the constructor checks against it, and the jump operators are laid
out on it. Phase 2 generalises that property, and the charge-sector loops that
remain as sparsity structure:
- `coherence_block`: sandwich terms over sectors `N`, `N+1`; same-side terms
  over `N +- 1`;
- `lindblad.lamb_shift`;
- `observables._contact_energy_currents`;
- `rtd/second_order.py`, through `label_charge`.

A `"NEGF"` result on a paired system has `escape_rates = None`, because reading
the paired channel as a normal lead gave a rate the gap forbids. The
diagnostics never read that field for a Gaussian state. Phase 5 can supply the
true rate, `Gamma rho_N(E) f(E)`.

The defect this removes is silent. `System.amplitudes` holds `M = C + C^dag`
per channel, with `C_ba = sum_p g_cp <b|d_p^dag|a>`, and every consumer gets
`C` back as the part of `M` with `N_b = N_a + 1` (the `raising` mask). With
parity eigenstates `C` is nonzero in both directions, even to odd and odd to
even, so that mask keeps half the rates and the trace is still preserved.
Relabelling parity as charge would therefore pass every existing check and be
wrong.

- Store `C`. The electron line reads `C`, the hole line `C^dag`, and whether a
  vertex creates or annihilates is decided by the operator, not by a charge
  difference.
- Consumers:
  - `rtd/first_order.py`: `coherence_source`, `coherence_block`,
    `first_order_kernel`, `dropped_coherence_weight`;
  - `lindblad.py`: `jump_operators`, `lamb_shift`;
  - `rtd/second_order.py`, `rtd/contact.py`;
  - `noninteracting.py`, `compat.py`.
- The array constructor takes `C`. On a charge-labelled system it refuses a
  lowering entry and names the fix, so an old Hermitian `M` cannot be read
  silently.
- For a normal system `C` is exactly the old raising block. The Phase 0 dump
  must agree to rounding, and timings must not regress, since the masks go.
- Check separately what `noninteracting.py:413-421` computes: it builds
  first-order escape rates for a `"NEGF"` result and reads the paired channels
  as normal ones.

## Phase 2 — Sectors as a symmetry the system declares

**Done.** `System.sectors` (a `Sectors`: symmetry and labels) is what the pair
basis, the coherence-block loops, the Lamb shift and the splitting screen
read. `PairBasis.from_sectors` is the one builder, and `from_charges` calls
it. `charges` is `None` for a Hamiltonian that conserves only the parity. The
first-order methods solve such a system. `tests/test_parity_sectors.py`
grades all five against the exact Nambu solution at `U = 0` (order 2.0 in the
current and the noise).

Second-order `RTD` and `NEGF` refuse it. The two conservation screens are
`None` there. The balance `sum_c I_c = -Tr(rho i[H, N])` holds to 1e-14 for
`RTD1` with coherences kept and for `Redfield`, and fails at first order for
`RTD1` (populations), `Davies` and `ULE`. Those closures drop or reweight the
coherences that carry the pairing's charge removal, while their currents
stay correct to `Gamma^2`.

Two choices that used to be one:

| | number-conserving `H_D`, no pairing anywhere | number-conserving `H_D`, finite-gap lead | `H_D` with a pairing term |
|---|---|---|---|
| diagonalisation blocks | charge | charge | parity |
| pair basis | same charge | same parity | same parity |

Keeping the charge blocks at finite gap matters. A parity block of a
number-conserving `H` has accidental `N`/`N+2` degeneracies, for example `|0>`
and `|updn>` at `eps = -U/2`, and `eigh` would mix them arbitrarily.

- `fockspace`: a parity operator, and `sectors(symmetry)`.
- `System.from_hamiltonian`: refuse `[H, P] != 0`, which is ill posed (for
  example `c^dag + c`). Accept `[H, N] != 0` with `[H, P] = 0`, and diagonalise
  per parity block. Split `test_system.py:116-125`, which refuses `cdag + c` for
  the wrong reason.
- `PairBasis`: build from whichever sector label the system declares.
  `from_charges` is already label-agnostic.
- Sector loops over `N +- 1` in `first_order.py`, `lindblad.py`,
  `diagnostics.py` and `methods.py` become loops over "the sectors one operator
  reaches", precomputed per system: `{N-1, N+1}` in the charge layout, the
  opposite parity in the parity layout. The charge layout visits exactly what it
  visits today.
- Size wall: count the retained pairs of the declared layout, and make the
  message generic.
- Diagnostics:
  - the degeneracy screen runs per diagonalisation block;
  - `splitting_over_broadening` runs over the pairs of the pair basis;
  - the current-conservation screens (`diagnostics.py:304-329`) add the charge
    removed by a device pairing term, `-i<[H_D, N_D]>` (explainer, after
    [explainer:eq:nambucurrent]).
- Structural test at no physical cost: a normal system solved in a forced
  parity layout reproduces the charge layout, and its stationary `DeltaN = 2`
  elements vanish.

## Phase 3 — A device pairing term in the public API

**Done.** `Problem(..., device_pairing=Delta)`, with the Hamiltonian in three
pieces:
- `single_particle_hamiltonian()`, the Bogoliubov--de Gennes matrix;
- `interaction_hamiltonian()` and `hamiltonian()`, as Fock operators.

The three bases are `SingleParticleBasis` (new; `FockSpace` is built on it),
`FockSpace` and `PairBasis`. The Bogoliubov--de Gennes matrix is written once,
in `fockspace.bdg_hamiltonian`, which `nambu` also calls. `"NEGF"` reads the
pairing from a problem and off a system's Fock basis. It refuses a paired
channel at `mu != 0` beside a paired device. Energy currents with pairing stay
refused, as for a superconducting lead. The large-gap equivalence through
`solve` is in `tests/test_device_pairing.py`.

- `Problem` gains an antisymmetric one-body anomalous term `Delta_d`
  (coefficient of `d_i^dag d_j^dag`), and `terms_operator` builds it.
  `Hubbard` can follow later.
- `"NEGF"` reads it: `noninteracting.nambu_model` sets `device_pairing`, so
  `ng.solve(problem, "NEGF")` reaches the exact `U = 0`, `Delta = inf` solution
  that `tests/test_nambu.py:239` already grades at array level.
- Tests: the parity eigen-decomposition against a dense diagonalisation, and
  `test_large_gap_is_the_static_pairing_model` repeated through `solve`.

## Phase 4 — First order at large gap (explainer steps 1–4)

The superconductor is eliminated exactly [explainer:eq:largegapderived]:

    H_D -> H_D - (1/2) (e^{i phi} D_up^dag D_dn^dag + h.c.),
    D_s^dag = sum_i g_{S s, i} d_i^dag   (amplitudes unconjugated)

This is rank one for one contact, and carries the factor
`(2/pi) arctan(W / |Delta|)` at a finite bandwidth `W` [MengFlorensSimon2009,
source]. The normal leads are treated by the existing first-order kernels.
After Phases 1–3 this needs no new kernel code.

- A device pairing term is already solved at first order (Phase 2). What
  this phase adds is the elimination of the superconductor and the oracles
  below. `refuse_pairing` keeps refusing a paired channel until Phase 5.
- Counting stays on the normal leads [BraggioGovernalePalaKoenig2011, Eqs. 8–9,
  source]. The `2e` weight emerges from two normal tunnellings through the
  `|0>-|D>` coherence, so the transfer machinery is unchanged. The
  superconductor's current follows from conservation.
- A domain screen reports `max(|omega|) / |Delta|` over the transition
  energies, the bias and `T`; the corrections are `O(omega / |Delta|)`.
- A kernel method with no normal lead at large gap has no unique stationary
  state (undamped Andreev bound states). It is refused and named, as `"NEGF"`
  already does for the equilibrium Josephson case.

Oracles, in the order worth building:

1. `U = 0`: `"NEGF"` with `Delta_d` (Phase 3). Measure the convergence order in
   `Gamma_N` at fixed `Gamma_S`. Closed form:
   `R_A = (Gamma_N^2 Gamma_S^2 / 4) / |(w + i Gamma_N / 2)^2 - eps^2 - Gamma_S^2 / 4|^2`
   [survey, derived twice; Beenakker1992 at `U = 0`]. At infinite bias the
   current is odd in `Gamma_N`, so its `O(Gamma_N^2)` term is exactly zero.
2. Interacting, first order in `Gamma_N`, exact in `Gamma_S`: the high-bias
   cumulant generating function
   `S = t Gamma_N [sqrt((delta^2 + Gamma_S^2 e^{-2i chi}) / (delta^2 + Gamma_S^2)) - 1]`,
   `delta = 2 eps + U` [BraggioGovernalePalaKoenig2011, Eq. 10, source]. Its
   validity conditions are printed with it. This is the counting acceptance
   check: the Fano factor crosses from 1 on resonance to 2 off it.
3. Structural:
   - with one superconductor nothing depends on its phase;
   - `I(V, xi) = -I(-V, -xi)`;
   - two symmetric superconductors at phase difference `phi` act as one of
     strength `Gamma_S cos(phi/2)`;
   - the atomic-limit singlets are `E_pm = xi pm sqrt(xi^2 + Gamma_phi^2)`.
4. The zeroth-order isospin field `B^(0) = (2 Gamma_S cos(Phi/2), 0, -(2 eps + U))`
   [GovernalePalaKoenig2008, Eqs. 27–30, source], as a cross-check of the
   `|0>-|D>` dynamics.
5. Finite `U`: the finite-mode kernel, with a BCS lead of finitely many modes
   in `validation/bruteforce/nz.py`. This is the "Ends when" of step 2 in
   `AGENTS.md`.

## Phase 5 — First order at finite gap (explainer step 5), `RTD1` first

### Lead lines [GovernalePalaKoenig2008, Sec. II B rule 3, source]

A normal line carries `(1/2 pi) Gamma rho_N(w) f^pm(w)`. An anomalous line
carries `(1/2 pi) Gamma rho_A(w) f^pm(w)`, with an upper sign for lines going
backward on the contour. The phase is `e^{-i Phi}` for an outgoing line and
`e^{+i Phi}` for an incoming one. Fermion signs follow rules 4c–4d.

    rho_N(w) = |w| / sqrt(w^2 - Delta^2),
    rho_A(w) = Delta sgn(w) / sqrt(w^2 - Delta^2),   both on |w| > Delta.

The `sgn(w)` belongs to the anomalous line [derived by contraction; Siegl
Eq. 67, source]. In this package's terms, an anomalous line joins a creation
vertex of one component of a `SuperconductingChannel` to a creation vertex of
its partner. Map it onto the explainer's Nambu index ([explainer:eq:bcslocal],
[explainer:eq:bcsself]) before writing code, so that the kernel and
`qmeqng.nambu` share one convention.

### Integrals: derived in the explainer, appendix E

The derivation of record is [explainer:app:bcstoolbox], with
`verification/check_bcs_first_order_integrals.py` (63 checks against quadrature
and closed forms). What the implementation needs from it:

- **One non-elementary function.** The normal line reduces exactly to the
  anomalous one at every `T`: `I_N = (E / Delta) I_A - l`, because
  `nu_N = (w / Delta) nu_A` [explainer:eq:bcsreduction]. The constant `l` is the
  finite-`T` gap-equation integral. It drops out of the assembled kernel as
  `ln D` does for a normal lead [explainer:eq:bcsgconst].
- **`T = 0`:** a closed arccos/arccosh form [explainer:eq:bcsFzero].
- **Finite `T`: no closed form for `I_A`.** Its even part is closed at every `T`
  [explainer:eq:bcsparity]. For the rest there are two representations, each
  with bounded cost per energy:
  - a hybrid: at most 13 explicit Matsubara terms at `mu = 0`, then a `Delta^2`
    series in digamma and Hurwitz zeta [explainer:eq:bcshybrid];
  - a low-`T` form, the `T = 0` function plus thermal edge terms plus a
    remainder bounded by `(Delta/T) e^{-(Delta - abs mu)/T}`
    [explainer:eq:bcslowT]. That bound is measured, not proven.

  Switch between them at `(Delta - abs mu)/T = 40`. The plain Matsubara
  series [explainer:eq:bcsmatsubara] is the reference, and `Delta -> 0` is the
  normal lead's digamma [explainer:eq:bcssmallgap].
- **Derivatives** in `E`, for the noise: [explainer:eq:bcsderivative].
- **Spin-split lead.** Each Nambu block shifts the Fermi function's chemical
  potential as well as the argument [explainer:eq:bcsspinsplit].
- **Energy currents are cutoff-free.** The bandwidth constants cancel from the
  first-order energy current [explainer:eq:bcsenergyconstant].

Do not transcribe:
- **KampSothmann2019 Eq. B1.** It is minus Eq. 17 for `U/2 > Delta`, needs
  `(2n+1)^2` under the root, and lacks the subgap pole for `Delta > U/2`.
- **KampSothmann2021 Eq. 16.** It carries the normal DOS, which diverges as
  printed.
- **PicoCortes2024.** Its subgap branch (Eqs. E12–E14) did not match, and its
  phase `exp[-ip(arg Delta + 2 arg t)]` is probably a sign slip.

### Layout, coherences and counting

- **Layout.** Charge eigenbasis, parity pairs (Phase 2). The proximity effect
  at finite gap lives in the `DeltaN = 2` coherences. `RTD1`'s `"auto"`
  currently eliminates every coherence, so on a paired system it must apply the
  splitting-over-broadening rule to those pairs, and retain them near the
  Andreev resonance `E_{N+2} - E_N ~ 0`.
- **Counting.** Each term carries `k = (DeltaN_ket + DeltaN_bra) / 2`
  [explainer:eq:bcslinetransfer]. This reproduces the per-line weights of
  GovernalePalaKoenig2008, rule 6b, and FuttererSwiebodzinskiGovernaleKoenig2013,
  rule 8b [source]. It still has to be checked against oracle 2 of Phase 4
  through the `Delta -> inf` limit, and against [explainer:eq:nambufcs] below
  the gap at `U = 0`. Transfers are not bounded by 2.
- **Domain.** The weights diverge as `abs(E -+ Delta)^{-1/2}`, and their
  derivatives as `abs(E -+ Delta)^{-3/2}`. First order fails where
  `abs(E -+ Delta) < (Gamma_S^2 Delta / 8)^{1/3}` [explainer:eq:bcsedge], and
  the screen reports that ratio over the transition energies. Broadening
  there, whether Lorentzian as in PfallerDonariniGrifoni2013 (Eq. B17) or
  Dynes, is a model change, not a fix, and is not planned.

### Oracles

1. `Delta -> inf`: the finite-gap kernel reproduces Phase 4 expanded to first
   order in `Gamma_S`. The superconducting lines "exactly cancel" the pairing
   term [FuttererSwiebodzinskiGovernaleKoenig2013, after Eq. 4, source].
   GovernalePalaKoenig2008 Eq. 21 with `A(0) = 1/2` gives
   `P^0_D = Gamma_S cos(Phi/2) (P_0 - P_D) / (2 eps + U)` [derived]. Measure the
   `1/Delta` rate.
2. `Delta -> 0`: the normal kernel (`rho_N -> 1`, `rho_A -> 0`).
3. `U = 0`: Nambu `"NEGF"` at finite gap, with convergence orders in `Gamma_N`
   and `Gamma_S` measured away from the coherence peaks.
4. The pair amplitude at finite gap [GovernalePalaKoenig2008, Eqs. 20–22,
   source]. Its conditions are superconducting leads only, `|Delta| >> T`,
   levels inside the gap, and Boltzmann populations.
5. KampSothmann2019 Eqs. 12, 13 and 17 at `delta = 0`, as a
   cross-implementation check. Map their convention first:
   `phi_KS = -Phi_GPK` [inferred], and their `I_y` sign is opposite.
6. Finite `U`: the finite-mode kernel with a discrete BCS lead.
7. Structural: trace preservation, Hermiticity, gauge invariance under a common
   phase, and reduction to the normal kernel at zero gap.

### Deferred within Phase 5

- **Energy and heat at finite gap.** Previously deferred because the
  energy-weighted anomalous constant depends on the bandwidth. The explainer
  now shows that it cancels [explainer:eq:bcsenergyconstant], so that reason
  is gone. Whether they join Phase 5 is decision 3 below.
- **Counting above the gap.** `"NEGF"` refuses it too, so no oracle exists.

## Phase 6 — The closures at finite gap

`Redfield` follows `RTD1` with the same integrals. `Davies` and `ULE` need the
lead spectral function as a `2 x 2` Nambu matrix at the Bohr frequencies, and
`ULE` needs its matrix square root. That is a separate derivation, and it
should start only after Phase 5 is graded.

## References to add before they are cited

Add each key to `docs/references.md` with its DOI checked, then import it into
`bibliography/references.bib` with `pynakes`:
- GovernalePalaKoenig2008
- FuttererSwiebodzinskiGovernaleKoenig2013
- BraggioGovernalePalaKoenig2011
- MengFlorensSimon2009
- SieglPicoCortesGrifoni2023
- KampSothmann2019
- Beenakker1992
- KirsanskasGoldsteinFlensbergGlazmanPaaske2015

Source quirks worth knowing:
- The GovernalePalaKoenig2008 erratum (PRB 78, 069902) is not on disk and
  unread. KampSothmann2019 cites it for the diagram rules.
- PalaGovernaleKoenig2007 prints the opposite current sign to
  GovernalePalaKoenig2008, and a transposed `P` definition.

## Decisions

1. **How the large-gap limit is asked for.** Agreed: (b).
   - (a) `Lead(..., delta=inf)` / `SuperconductingChannel(delta=inf)`: an
     idealised lead that every method solves.
   - (b) An approximation declared at the solve, applied to a finite-gap
     lead, with the `omega / |Delta|` screen.
   - (c) A transformation that returns a `Problem` with `Delta_d`.

   Proposed: (b), with Phase 3's `Delta_d` as the representation it produces.
   The system stays the physical description, and Phase 5 later solves the
   same lead without the approximation.
2. **The array constructor's amplitude argument changes meaning** (Phase 1),
   from `M` to `C`. Done: it accepts `C` only, and refuses an `M` by its
   lowering entries.
3. **Phase 5 scope.** Agreed: `RTD1` only, with energy currents refused.
   The bandwidth question behind that refusal is now settled, so energy
   currents could join Phase 5 at the cost of the energy-weighted integrals.
   Phase 6 is a separate decision.
