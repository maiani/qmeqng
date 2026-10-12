# First-order kernels with superconducting leads: plan

A temporary coordination document for step 2 of `AGENTS.md` ("What is open"),
restricted to the first-order methods: `RTD1`, `Redfield`, `Davies`, `ULE`.
The order of work follows [explainer:sec:superconducting], "What an
implementation needs". Delete this file once the phases below have landed and
what they settled is recorded in the code, the tests, `docs/derivations.md`
and the explainer.

Grades, as in `superconducting_literature_devplan.md`: **[source]** = read in
the arXiv LaTeX; **[derived]** = derived here and checked numerically; and
**[inferred]** = neither.

## Constraints

1. **Normal systems do not get slower.** A number-conserving system with no
   paired channel keeps the charge-sector layout and runs the code path it ran
   before. Parity sectors are selected by the system, never by default. Every
   phase re-runs the dump of every model in `tests/systems.py` (bitwise
   identity) and `scripts/benchmark.py --first-order` at both commits, and
   quotes both in its commit message.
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

## Landed

- **Baseline.** `scripts/benchmark.py --first-order` and its table in
  `AGENTS.md`. The dump is a scratch script, not a fixture. It covers every
  model in `tests/systems.py` plus a fluxed spinful ring, under every method,
  with refusals, warnings and diagnostics text.
- **The creation amplitude.** `System.amplitudes` holds
  `C^c_{ba} = <b| D_c^dag |a>`. Whether a vertex creates or annihilates is set
  by the operator, never by a charge difference. `System.creation_support`
  states which pairs a creation connects.
- **Sectors.** `System.sectors` (a `Sectors`: symmetry and labels) is what the
  pair basis reads, through `PairBasis.from_sectors`. So do the coherence-block
  loops, the Lamb shift and the splitting screen. A Hamiltonian that conserves
  only the parity has `charges = None`. The first-order methods solve it, and
  `tests/test_parity_sectors.py` grades all five against the exact Nambu
  solution at `U = 0` (order 2.0 in the current and the noise). The balance
  `sum_c I_c = -Tr(rho i[H, N])` is exact only for the closures that keep every
  coherence, so the two conservation screens are `None` on such a system.

  | | number-conserving `H_D`, normal channels | number-conserving `H_D`, paired channel | `H_D` with a pairing term |
  |---|---|---|---|
  | diagonalisation blocks | charge | charge | parity |
  | pair basis | same charge | same parity | same parity |

  A number-conserving `H` keeps its charge blocks at finite gap, because a
  parity block would have accidental `N`/`N+2` degeneracies (`|0>` and
  `|updn>` at `eps = -U/2`) that `eigh` mixes arbitrarily.
- **A pairing term in the problem.** `Problem(..., device_pairing=Delta)`, an
  induced term, static in the frame of a superconductor at `mu = 0`. The three
  bases are `SingleParticleBasis`, `FockSpace` built on it, and `PairBasis`.
  The Hamiltonian comes back as `single_particle_hamiltonian()` (the
  Bogoliubov--de Gennes matrix), `interaction_hamiltonian()` and
  `hamiltonian()`. `"NEGF"` reads the pairing from a problem and off a system's
  Fock basis. A large-gap lead converges to the term it leaves as
  `1/|Delta|`, through `solve` (`tests/test_device_pairing.py`).
- **Counting at any bias in `"NEGF"`.** The scattering matrix runs over every
  lead component, `S = 1 - i Lambda^dag W^dag G^r W Lambda` with
  `Lambda Lambda^dag = i(g^r - g^a)`, so the superconductors' quasiparticle
  channels enter uncounted and `S` is unitary above the gap
  [explainer:eq:nambufullS]. `tests/test_nambu.py` grades the count above the
  gap in three ways: against the Green's-function current, against the normal
  solver of `qmeqng.negf` as the gap closes, and by Johnson--Nyquist with
  quasiparticles present. Only a count that tells a superconductor's components
  apart stays refused: a quasiparticle carries no charge of one component.

Still refused by `"NEGF"` with any pairing: energy and heat currents (Phase 5
builds them). A `"NEGF"` result on a system with a paired channel has
`escape_rates = None` until Phase 5 supplies the rate `Gamma rho_N(E) f(E)`.

## Phase 4 — First order at large gap (explainer steps 1–4)

The superconductor is eliminated exactly [explainer:eq:largegapderived]:

    H_D -> H_D - (1/2) (e^{i phi} D_up^dag D_dn^dag + h.c.),
    D_s^dag = sum_i g_{S s, i} d_i^dag   (amplitudes unconjugated)

This is rank one for one contact, and carries the factor
`(2/pi) arctan(W / |Delta|)` at a finite bandwidth `W` [MengFlorensSimon2009,
source]. The normal leads are treated by the first-order kernels, which
already solve a device pairing term (Landed). What this phase adds is the
elimination itself, declared at the solve (decision 1), and the oracles below.
`refuse_pairing` keeps refusing a paired channel in the kernels until Phase 5.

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

1. `U = 0`: `"NEGF"` on the folded problem. Measure the convergence order in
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

Scope: `RTD1` with a paired channel at finite gap, with currents, energy and
heat currents, and counting statistics at any bias. That includes a device
that also carries a pairing term.

### Lead lines [GovernalePalaKoenig2008, Sec. II B rule 3, source]

A normal line carries `(1/2 pi) Gamma rho_N(w) f^pm(w)`. An anomalous line
carries `(1/2 pi) Gamma rho_A(w) f^pm(w)`, with an upper sign for lines going
backward on the contour. The phase is `e^{-i Phi}` for an outgoing line and
`e^{+i Phi}` for an incoming one. Fermion signs follow rules 4c–4d.

    rho_N(w) = |w| / sqrt(w^2 - Delta^2),
    rho_A(w) = Delta sgn(w) / sqrt(w^2 - Delta^2),   both on |w| > Delta.

The generator is [explainer:eq:bcsfirstoperator], written on the Nambu
components of `D` with weights at the cut energy [explainer:eq:bcsweights].
It holds in any eigenbasis, the parity one included, so a pairing term on the
device changes nothing in it. An anomalous line joins a creation vertex of one
component of a `SuperconductingChannel` to a creation vertex of its partner;
the kernel and `qmeqng.nambu` share the Nambu convention of
[explainer:eq:bcslocal].

### Integrals: derived in the explainer, appendix E

The derivation of record is [explainer:app:bcstoolbox], with
`verification/check_bcs_first_order_integrals.py` (63 checks against quadrature
and closed forms); the first-order generator they enter is
[explainer:sec:bcsgenerator]. What the implementation needs from it:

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

Do not transcribe:
- **KampSothmann2019 Eq. B1.** It is minus Eq. 17 for `U/2 > Delta`, needs
  `(2n+1)^2` under the root, and lacks the subgap pole for `Delta > U/2`.
- **KampSothmann2021 Eq. 16.** It carries the normal DOS, which diverges as
  printed.
- **PicoCortes2024.** Its subgap branch (Eqs. E12–E14) did not match, and its
  phase `exp[-ip(arg Delta + 2 arg t)]` is probably a sign slip.

### Layout, coherences, counting, energy

- **Layout.** A charge eigenbasis with parity pairs for a number-conserving
  device; a parity eigenbasis when the device also pairs (Landed). The
  proximity effect at finite gap lives in the `DeltaN = 2` coherences. `RTD1`'s
  `"auto"` eliminates every coherence today, so on a paired system it must
  apply the splitting-over-broadening rule to those pairs, and retain them near
  the Andreev resonance `E_{N+2} - E_N ~ 0`.
- **Counting.** Each line's transfer is fixed by the operators at its two
  vertices: a normal line moves one electron as a sandwich and none on one
  side; an anomalous line none as a sandwich and one on one side.
  [explainer:eq:bcslinetransfer] states this as
  `k = (DeltaN_ket + DeltaN_bra) / 2`, which needs charge labels. The kernel
  takes the per-line form, which holds in a parity eigenbasis too, and the
  explainer should make that form the definition. It reproduces GPK2008
  rule 6b and FSGK2013 rule 8b [source]. Transfers are not bounded by 2.
- **Energy and heat.** The energy-weighted integrals of appendix E, whose
  bandwidth constants cancel from the first-order energy current
  [explainer:eq:bcsenergyconstant]. The energy current into a superconductor
  at `mu = 0` is its heat current. The exact reference is still missing:
  `"NEGF"` refuses energy currents with pairing. So this step starts by
  building them, as the `omega`-weighted form of [explainer:eq:nambucurrent],
  graded on its own by energy conservation, by the zero-gap limit against
  `qmeqng.negf`, and by the energy counterpart of Johnson--Nyquist.
- **Escape rates.** The first-order rate into a paired channel,
  `Gamma rho_N(E) f(E)`, replaces the `None` a `"NEGF"` result carries today.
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
   and `Gamma_S` measured away from the coherence peaks. Graded quantities:
   - the current;
   - the counting statistics at any bias, against the full scattering matrix;
   - the energy and heat currents, once `"NEGF"` has them;
   - with a pairing term on the device as well as a paired channel.
4. The pair amplitude at finite gap [GovernalePalaKoenig2008, Eqs. 20–22,
   source]. Its conditions are superconducting leads only, `|Delta| >> T`,
   levels inside the gap, and Boltzmann populations.
5. KampSothmann2019 Eqs. 12, 13 and 17 at `delta = 0`, as a
   cross-implementation check. Map their convention first:
   `phi_KS = -Phi_GPK` [inferred], and their `I_y` sign is opposite.
   KampSothmann2019 also gives the phase-dependent heat current, a check of
   the energy step.
6. Finite `U`: the finite-mode kernel with a discrete BCS lead.
7. Structural:
   - trace preservation and Hermiticity;
   - gauge invariance under a common phase;
   - reduction to the normal kernel at zero gap;
   - energy conservation, with the superconductor at `mu = 0` as the reference.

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

1. **The large-gap limit is an approximation declared at the solve.** It
   applies to a finite-gap lead, folds it into the device pairing term, and
   carries the `omega / |Delta|` screen. The system stays the physical
   description, and Phase 5 solves the same lead without the approximation.
2. **The array constructor takes the creation amplitude `C`** and refuses a
   Hermitian `M` by its lowering entries. Done.
3. **Phase 5 scope** covers `RTD1` with currents, energy and heat currents,
   and counting at any bias, including a paired device beside a paired
   channel. The `"NEGF"` energy currents with pairing, which grade it, are
   built first. Phase 6 is a separate decision.
