# Derivations, corrections, and open items

The derivations of record are the `qmeq-explainer` note, which the source cites
by LaTeX label. This file is the other half of the ledger: what building the
kernels established that the note did not say, what it said wrongly, and what is
still not right. Every entry names the executable check that settles it, because
in this subject a formula is not checked until it has been evaluated.

---

## 1. Three conventions fixed by the exact reference, and by nothing else

The `"NEGF"` method (`qmeqng.negf`) solves the non-interacting problem exactly,
to all orders in the coupling, on plain arrays read off the same `System` the
kernels see, and shares none of their convention layers. So at `U = 0` there is
a true answer, and a method correct through `Gamma^X` must have a residual
vanishing as `Gamma^(X+1)`. Three conventions were decided that way, each after
a structural check had failed to see anything wrong.

### 1.1 Which vertex of a sandwich term the row index belongs to

The note gives `W_dn` explicitly [explainer:eq:Wdn_e] and then says `W_nd` is
obtained "by the same rules with the roles of the row and column labels
exchanged". That is not a specification: it leaves free which of the two vertices
carries the row index, i.e. whether the row factor is dressed with the ket-side
weight `pi f + i phi` or the bra-side weight `pi f - i phi`.

The wrong choice passes **every** structural invariant — trace preservation to
1e-17, Hermiticity to 3e-18, the golden rule, the coherence-diagonal half rule,
current conservation to 1e-17 — and is visible only as the RTD2 current
converging as `Gamma^2.01` instead of `Gamma^2.96`. It also leaves `keep` and
`eliminate` consistent with *each other* to `Gamma^3`, so the internal
consistency check cannot see it either: both are consistently wrong.

The correct assignment: **the row factor carries the bra-side weight.** Each
sandwich term is then paired with the anticommutator half built from its own two
factors, `M = R L`. Note that trace preservation constrains only the *sum*
`M + N`, which is why a mismatched pairing still conserves probability exactly.

Settled by `tests/test_negf_orders.py`; written up as
[explainer:sec:firstoperator], which replaces the four block formulas with one
operator expression so the ambiguity cannot recur.

### 1.2 `Sigma_dn` and `Sigma_nn` need the cut's energy, not the vertex's

A two-vertex cut stands as `|m><n|` with one index moved by the vertex that
acted and one untouched, so the weight's argument takes one index from each
[explainer:eq:cutdiag]. Dressing each amplitude elementwise at *its own*
transition energy — the `A (.) w` form the kernel used to be built from — can
only see the moving one. The two agree wherever the untouched index is a
population label, which is `W_dd` and `W_nd` exactly, and differ on the two
blocks with a coherent column: on `Sigma_dn` the bracket comes out conjugated,
and on `Sigma_nn` the argument itself is misplaced.

Both are single superoperators on the full `(d, n)` space and neither is a
corrupted form of the other: the cut placement is real-time diagrammatics
[LeijnseWegewijs2008] and QmeQ's `RTD`, the vertex placement is Born-Markov and
QmeQ's `Redfield`. They differ by the splitting of the untouched pair, so the
gap is `O(dE_coh / T)` and vanishes at degeneracy
[explainer:sec:cutplacement]. What is not defensible is *mixing* them, which
this package did: `Sigma_dn` was built at the cut while `Sigma_nn` and every
Laplace derivative came from the operator expression. `rtd/first_order.py` now
builds all four blocks and their derivatives at the cut, and the operator
expression supplies only the columns whose source pair is a population, where
the two placements coincide.

**This one was wrong in this package for its entire life, and every check
passed.** The conjugated block is trace preserving and Hermiticity preserving
and its real part is untouched, so every golden-rule rate, the whole population
block, the coherence-diagonal rule and `Sigma_nd` itself were exactly right. It
reaches an observable only through the coherence elimination, as
`Re{-i Sigma_dn G Sigma_nd}`: with `Sigma_dn = A + iB` and `Sigma_nd = C + iD`
the correct combination is `(AD + BC)/dE` and the conjugated one gives
`(AD - BC)/dE`.

At `U = 0` that error lies in the null direction of the stationary problem, so
**the exact non-interacting reference could not see it in any current**. Which
means §1.1 above settled the row-index convention on evidence that could only
ever constrain `W_dd` — the conclusion there is still right, and the argument
was never sufficient for the mixed blocks. The measured cost:

| | before | after |
|---|---|---|
| benchmark RTD2 currents | 3.6e-2 | **1.1e-11** |
| benchmark RTD2 `N`, `N_D` | 1.0e-4 | **2.4e-13** |
| benchmark RTD2 noise | 1.1e-1 | **6.3e-6** |
| QmeQ `pyRTD`, real amplitudes, any `U` | `Gamma^2` error | **machine precision** |

It was found by comparing against QmeQ and against the implementation this
package was rewritten from at an **interacting** operating point, where those
two agree with each other to 1e-9. Four suspects were eliminated first, each by
measurement: the four-partner insertion (brute-force enumeration reproduces it
to 1.6e-19), the degenerate-limit branches (continuous to 1e-9), the closed-form
integrals (match the oracle to 1e-14), and the bandwidth logarithm (flat across
`dband` from 1e2 to 1e8).

The methodological lesson is the one [explainer:sec:orderleak] states: a
kernel carrying two legitimate weight placements at once passes every
structural check — trace, Hermiticity, the golden rule, the coherence-diagonal
rule and every degenerate limit — because the blocks that disagree are exactly
the ones no sum rule constrains. Only an external reference at an interacting,
split operating point sees it.
`test_negf_orders.py` grades against an exact solution that exists **only at
`U = 0`**, so the interacting case had no external check above first order.
`tests/test_qmeq_crosscheck.py` is now that check.

### 1.3 A four-vertex diagram needs `Im J`

The note presents the closed forms `D` and `X` as the diagram value. They are
its **real part**. Since a diagram enters the *population* kernel as
`2 Re{s A J}` -- the general rule, which the coherence-indexed blocks need, is
[explainer:eq:inversionpartner] --

    v = 2 s [ Re(A) Re(J) - Im(A) Im(J) ]

and `Im J` drops out only when the four-amplitude product is real — a real
Hamiltonian with real couplings. For a flux, a non-collinear field, or any
physical tunnel phase it is a genuine `O(Gamma^2)` term: dropping it takes the
RTD2 current from `Gamma^2.85` to `Gamma^2.00`.

There is no known cutoff-free closed form for `Im J`. It is evaluated by an
Ozaki pole expansion used as quadrature, Richardson-extrapolated in the contour
reach (`rtd/pole_integrals.py`). Each individual `Im J` still carries the
bandwidth logarithm, which cancels only in the assembled kernel, so contour
independence is a statement about the kernel and cannot be tested on one
integral.

Verified against the inherited implementation's scalar version to 3e-16.
Written up as [explainer:eq:diagramimag].

### 1.4 The orientation of `dK/dz`

The kernels store the Laplace derivative in the convention where each vertex
carries its shift as `u -> u + p z / T`. That composes to **`-i` times** the true
derivative, because the physical shift of a cut energy is `-i z`. The true `K_z`
is therefore `i` times what `Kernel.derivatives` holds, and the memory term of
the noise formula carries that factor (`observables.LAPLACE_ORIENTATION`).

This is invisible in every current — trace preservation at every `z` makes
`<1| K_z = 0` [explainer:eq:leftnull] — and invisible in the zero-bias noise,
because the memory term is proportional to the current. Getting it wrong costs a
factor of ten in the RTD2 noise residual and nothing else.

---

## 2. Six errors found in the note

All six are now corrected upstream, with a verification script each. Listed
here because the code still has to be read alongside a printed copy of the note,
and because the *class* of error matters more than the instances.

| where | what | what caught it |
|---|---|---|
| `eq:Wdn_sameside` | both same-side terms printed with the same `i phi` sign; they are conjugate halves of one anticommutator | Hermiticity of the generator fails outright |
| `eq:Ddeg3` | `f(x) phi'(x)` printed with a minus; sending `g -> 0` in `eq:Ddeg1` gives a plus | continuity: the generic form at `x-y = g = 1e-4` gives −0.184790655, the plus sign −0.184790655, the minus sign −0.004241219 |
| `eq:cutenergies` | `E_k = E_nu_k - E_i` boxed as general; it holds only while the bra index has not moved, and 8 of the 12 order-2 blocks violate it | regenerating the block table from the rules |
| `eq:lambule`, `eq:lamuleclosed` | both intermediate-charge spectra and the original D8 indices were misidentified; diagonal agreement did not fix the off-diagonal weight | direct geometric principal values for both families using corrected D8, NR erratum Eq. (6) |
| appendix B | the triple limit of `X` (`g = 0` and `y = -x` together) was missing, and is reached whenever a resonance meets zero bias | continuity again |
| `eq:labelset` | "the omitted half is recovered by taking twice the real part" stated as general. Index inversion transposes the outer pairs, so it collapses to `2 Re v` only when both are diagonal; the coherence-indexed blocks of `sec:partial` need `K_(ba)(dc) += conj(v)` as it stands, now [explainer:eq:inversionpartner] | Hermiticity of the generator fails outright. Independently: at a *degenerate* spectrum with a tunnel phase the non-interacting exponent falls from 3.0 to 2.5, and the current stops being invariant under a rotation of the degenerate subspace |

A further one, in the note's own verification suite rather than in the note: one
script's degenerate branch had never executed. It called
`scipy.special.polygamma` at a complex argument, which scipy does not support
and never has — `polygamma(n, x)` is evaluated as
`(-1)^(n+1) gamma(n+1) zeta(n+1, x)`, so `x` lands in the *offset* slot of the
Hurwitz zeta, whose ufunc loops are `['ff->f', 'Ff->F', 'dd->d', 'Dd->D']`:
complex is available for the exponent only. The call had been there since the
file's first commit. Worth recording because the failure mode looks exactly like
a scipy regression and is not one; the three private copies of a complex
polygamma in that suite are now one shared module.

Three of these are more than typographical: `eq:cutenergies` sends an
implementer to the wrong cut energy in most blocks, and `eq:Wdn_sameside` and
`eq:labelset` each break a property everything downstream assumes. The last is
the one this package actually shipped: the collapsed form is correct on
`Sigma^(2)_dd`, which is the only block the note writes out, so it reads as a
statement about diagrams when it is a statement about entries.

## 3. Four things the note gained from being implemented

* **The two-vertex kernel is one object**, and `W_nn` — which the block formulas
  never state and which partial elimination needs — is a submatrix of it at no
  extra cost.
* **The order-2 row labels and charge sectors are consequences**, not data: the
  single product `p_k eta_k` and [explainer:eq:rowlabels] reproduce the whole
  twelve-row table, which is therefore a test.
* **The ULE shift uses one Fermi correction in two orientations**:
  lower intermediate `mean(S)+delta_f(-x1,-x2)`, upper intermediate
  `mean(S)+delta_f(y1,y2)`, with x=(E_b-E_a-mu)/T and y=(E_c-E_b-mu)/T.
  This follows from D7 and corrected D8 in the
  [Nathan--Rudner erratum, Eq. (6)](https://doi.org/10.1103/PhysRevB.104.119901).
  Empty versus occupied lead spectra fix the signs. Equal-argument and
  Hermiticity checks alone cannot do so. Direct-integral regressions cover
  both the scalar correction and its assembly [explainer:eq:lamuleclosed].
* **`L_0` is not optional** once coherences are retained. Omitting it gives a
  stationary state *independent of* `Gamma`, because the self-energy is
  homogeneous of degree one and its null space does not move — rather than an
  obviously wrong answer.

---

## 4. Items that were open, and what closed them

### 4.1 The RTD2 noise — closed, and it was never the noise

For most of this package's life the current converged as `Gamma^3` against the
exact reference and the second cumulant only as `Gamma^2`, and this section
recorded that as a missing `Gamma^2` contribution to the noise. Considerable
effort went into the cumulant formulas, the reduction, the memory term's
prefactor and the transfer resolution, and all of it was wasted: **the defect
was `Sigma_dn` (§1.2), and it was not in the second cumulant at all.**

That is [explainer:sec:orderleak] working exactly as stated. A kernel error
that preserves the trace, leaves the stationary state unchanged and leaves the
trace row of the first counting derivative unchanged contributes *exactly zero*
to the current and `O(Gamma^2)` to the noise, so it presents as a broken second
cumulant beside a perfect first one; the `Sigma_dn` error behaved as one.
The symptom pointed at the wrong half of the calculation, and the note's own
`eq:matchedorders` — that a complete kernel gives both cumulants the same order
— is what should have redirected it: an order mismatch is a diagnosis that the
*kernel* is incomplete, not that the cumulant formula is.

Measured after the fix, as relative errors so the two are comparable; relative
order 2 means an absolute error of `Gamma^3`:

| model | current | noise |
|---|---|---|
| single level | 2.00 | 1.99 |
| two levels, real amplitudes | 2.00 | 2.01 |
| two levels, with a tunnel phase | 2.00 | 2.00 |

identical under all three `coherences` settings. Against QmeQ's `pyRTDnoise` the
noise agrees to `1e-13` with real amplitudes and to `1e-9` with a flux, the
accuracy of QmeQ's pole expansion for `Im J`. A relative difference with exponent
2 is not an ambiguity two second-order implementations are entitled to: the
truncated kernel's pole defines the memory term exactly, and §4.9 records the two
errors that produced one.

`tests/test_negf_orders.py` now asserts the two cumulants converge at the *same*
order, over all three reduction modes and with and without a tunnel phase. That
is the cheapest guard against this class of bug returning, because a kernel
error of that class separates them [explainer:sec:orderleak].

### 4.2 A closed form for `Im J` · *found and adopted*

Historically ~80% of a second-order point, and the only convergence parameter
left in the equal-temperature kernel. [explainer:eq:imagpart] is a cutoff-free
closed form for it, derived for the thermal-bias path and valid at one
temperature as well.

It is now what a kernel uses, at either temperature. The dispatch in
`rtd/second_order.py::_evaluate` is on whether `Im J` is *wanted*, not on
whether the leads are biased, because that is what the measurement says the
question is. `Im J` is multiplied by `Im A` and enters the Laplace derivative
only when counting, so one quadrant --- real amplitudes, current only --- never
forms it, and the equal-temperature closed forms serve that quadrant alone. The
other three take `M^-`, which supplies both halves of a diagram from one
evaluation.

Measured on the reference point (16 states, 4 channels, 22 016 diagram rows,
`scripts/benchmark.py`), the quadrant that skips `Im J` runs about eight times
faster than routing it through `M^-` would, and the three that want it run
1.2--1.4 times faster through `M^-` than through the pole expansion. Both ways
round, the dispatch is the right shape; a straight replacement in either
direction would have cost a factor somewhere.

`rtd/pole_integrals.py` is therefore off the production path. It is kept, and
`tests/test_rtd_second_order.py::test_the_pole_expansion_is_off_the_production_path`
asserts that nothing reaches it while assembling a kernel, because it is the
*independent* evaluation of `Im J` that grades [explainer:eq:imagpart] up to the
regularisation constant of [explainer:eq:polecutoff] --- the same role
`rtd/integrals.py` keeps for the real half once the leads are biased. Deleting
either would leave the specialisation rule graded only against itself.

What this did not remove is the ladder sum, which is now most of any point that
wants `Im J`. It was throughput bound on `psi` rather than overhead bound, so
the lever was fewer evaluations: its head sites are spaced by `T_1/T_2`, which
is exactly 1 whenever the two lines share a temperature, and the digamma
recurrence then gives 256 sites from one evaluation. See `AGENTS.md` for the
profile, and `rtd/unequal_integrals.py` for what that did to the cost of the
one knob.

### 4.3 Unequal temperatures above first order

Order 1 handles a thermal bias exactly and for free, because each vertex reads
its own lead's Fermi function and nothing couples two channels. Order 2 cannot:
its closed forms rest on the Bose identity, which needs the two occupations to
share an exponential scale. `rtd/unequal_integrals.py` is what replaces them,
and three things about it are worth recording because none was obvious.

**The map was the whole difficulty, and it is not a proportionality.** Which
master integral a diagram *is* [explainer:eq:specialisation] resisted being
guessed: the equal-temperature forms are the **real part** of a diagram while
the three resolvents contribute `(-i)^3 = +i`, so the real part rides on the
**imaginary** part of the master integral, and every attempt to match them
compared the wrong halves. Measuring `M / D` over random cut energies returns no
constant, which is what says the rule had to be derived rather than fitted.

**The branch placement is invisible to the obvious test.** All three cut
constants sit at `0^-` [explainer:eq:branchplace]. Of the eight sign
assignments the nested family admits four — it cannot see `Im a_2` at all, and
reversing all three conjugates the integral, which `Im` absorbs — while the
crossed family admits exactly one. So the topology that has no closed form of
its own until [explainer:eq:crossedreduction] supplies one is the topology that
fixes the branch.

**The rational temperature snap is not a cost of a kernel.** `P`, the
two-ladder sum, is the only piece needing a common period, and it is exactly the
branch difference [explainer:eq:branchjump], so the branch a diagram calls for
does not contain it [explainer:eq:Mminusclosed]. An irrational ratio costs what a
rational one costs; `commensurate_temperatures` serves `M` itself, and a test
patches it to raise so that nothing in the kernel path can start using it.

**The truncation error cancels from the kernel the way the bandwidth does.** The
tail of the ladder sum is asymptotically independent of the cut constants, so
truncating it adds the same number to every diagram, which the map turns into
`s x constant` — branch-odd, and removed by the branch partner. Measured: a
kernel with 8 terms and one with 4096 agree to 2e-15. It does not cancel from a
counted moment (§4.8), so the sum length is sized by those. A kernel-level
comparison cannot certify the ladder sum, which is why `tests/test_rtd_unequal.py`
compares diagrams against the equal-temperature closed forms directly and
counted moments against a converged reference.

**And QmeQ is a second oracle at a thermal bias.** Its RTD takes the
finite-cutoff Ozaki route where this takes the wide-band closed form, and the two
agree to 1e-15 independently of QmeQ's cutoff. Unlike `qmeqng.negf` it keeps
working when `U != 0`, which is the only independent check available there.

A by-product: [explainer:eq:imagpart] is a cutoff-free closed form for the half
of a diagram that §4.2 records as having none, and it holds at equal
temperatures too. The equal-temperature path still uses the pole expansion,
because switching it is a performance question and not a correctness one, and
the two agree on observables to the expansion's own accuracy.

### 4.4 What a first-order kernel cannot see about a flux

Onsager--Casimir reciprocity, `L_ij(B) = L_ji(-B)` for the response matrix of
the affinities `A_N^r = mu_r/T_r - mu_ref/T_ref` and `A_E^r = 1/T_ref - 1/T_r`,
is the only available check that grades the charge--energy *cross* coefficients
against each other rather than each current against itself. `RTD1` and `Davies`
satisfy it exactly; what `tests/test_energy_transport.py` measures as a
residual is the difference quotient's own `O(h^2)`, and it falls as `h^2`.

**The `-B` in it is not yet independent of `+B`, and the reason is the state
rather than the kernel.** On a non-degenerate spectrum the first-order
stationary density matrix comes back exactly diagonal: the coherences are not
sourced at this order, so the state is fixed by `|M|^2` rates, and conjugating
every amplitude leaves those alone. Every current is then exactly even in the
flux, `L(-B) = L(B)`, and the Casimir relation collapses onto the symmetric
Onsager one. It is worth being precise about what is *not* true here: the
first-order generator is **not** covariant under the reversal — its `dn` and
`nd` blocks move, by half their own size — so the evenness is a property of the
stationary solution and not an identity of the kernel elements. The naive
argument that a real Fermi factor at a real transition energy makes
`W(-B) = conj(W(B))` fails on the Hamiltonian term alone, whose `-i(E_a - E_b)`
is unchanged by the reversal.

**What the evenness costs is a real effect, and it is measurable.** Two
terminals with one channel each cannot show it: a two-by-two unitary `S` has
`|S_LR| = |S_RL|`, so with `S(B)^T = S(-B)` the transmission is even in the flux
at every coupling and the exact current has no flux-odd part to miss. With
three leads it does, one power of `Gamma` down on the current — at leading
order the device propagator is Hermitian and `|G_ab| = |G_ba|`, and it is the
`i Gamma / 2` correction that separates them. `RTD2` recovers that part to a few
per cent; every first-order kernel but ULE returns exactly none of it.
`validation/negf/test_flux_parity.py` grades all of this against the scattering
result, and it is also what says that the flux-odd difference
`tests/test_qmeq_crosscheck.py` uses to detect a conjugated amplitude
convention is, in its two-terminal model, the truncation's own.

**The pathology is not new, and the prior art names a different cause.**
`Seja2016` grades the same pair of coefficients — `T dI/dDeltaT` against
`dE_dot/dV` — on a two-lead double dot, and finds the Pauli equation exact,
Redfield and 1vN violating by 22% and 40% with `Delta/L` of order `Gamma`, and
2vN exact at `U = 0`. It also finds the energy current more fragile than the
particle current, which is reproduced here: ULE's flux-odd energy current is
about a thousand times its flux-odd charge current in relative terms.

Its mechanism, though, is the **principal-value** content: dropping the
`-i Gamma / 2` terms takes the violation from 22-40% to 3%, and the paper
states it "does not occur if the terms `-i Gamma / 2` are neglected". That is
not what fails here. `lamb_shift("none")` returns an exactly zero matrix and
the ULE dissipator's weights are real square roots of Fermi factors, so the
generator graded in `test_the_universal_lindblad_closure_breaks_reciprocity_at
_its_own_order` has no principal-value content at all — and both Lamb-shift
weights give the same exponent. The violation here is the geometric-mean
closure populating coherences, not a principal value. `TupkaryEtAl2022` is the
general statement behind both: GKLS form forces either broken thermalisation or
inaccurate energy-eigenbasis coherences, and the inaccurate coherences break
conservation laws in the steady state. Neither paper has a magnetic field,
a flux, or a Casimir form in it.

**How much of this matters is settled by one number.** A first-order kernel's
own disagreement with the exact current is about **five times the whole
flux-odd part**, at every coupling, with a ratio that does not drift — both are
`O(Gamma^2)`, so the ordering is structural. Nothing at first order resolves
the flux-odd sector at all. `RTD1` returning exactly zero for it and ULE
returning half again too much sit inside the same bar, and neither is an
accuracy statement about its closure. `RTD2`, which does claim that order,
lands within a per cent of the exact value.

The overshoot is also the *method's* and not this transcription's, which is
worth separating because they would look identical from inside one package:
QmeQ's `pyLindblad` is the same square-root construction written independently
in a different convention, and it reproduces the flux-odd current to `5e-15`,
ratio 1.4747 against exact on both sides, at every coupling. Its own Casimir
residual scales at `O(Gamma)` too. So the closure is implemented faithfully and
the closure is what overshoots.

So there is no ULE pathology here beyond the generic one, and the earlier
reading of the 47% overshoot as an uncontrolled sector was wrong: it is an
`O(Gamma^2)` error in a kernel accurate to `O(Gamma)`, which is the order
everything here is allowed to be wrong at. What does survive is the
*symmetry* statement, which error bars do not soften — an exact relation is
respected or it is not — and that is graded per closure in the charge block,
where every kernel including `Redfield` and second order can be compared on
equal terms:

| closure | relative reciprocity residual |
|---|---|
| `RTD1`, `Davies` | roundoff, at any coupling |
| `Redfield` | `O(Gamma)` |
| ULE | `O(Gamma)` |
| `RTD2` | `O(Gamma^2)` |

Each violates exactly one order beyond what it claims, and `Redfield`'s row is
`Seja2016`'s published result recovered at reversed flux rather than at zero
field. `RTD1` and `Davies` do not violate it at any order, because a diagonal
stationary state cannot.

**The memory-dressing question is therefore no longer decisive.**
`NathanRudner2024` prescribes reading observables in the dressed frame,
`O' = V^{-1 dagger}[O]`, and this package reads the bare ones — but the
correction that makes is `O(Gamma tau)` relative, which is the size of the
first-order error bar itself, and the quantity it would repair is five times
smaller than that bar. Whether the dressing removes the flux-odd part or not,
the conclusion above is unchanged, because no first-order kernel claims that
quantity either way. Implementing `V^{-1}` is recorded in
`docs/references.md` as a formula rather than pursued here, and two things
would have to be settled before it could be: the paper develops the dressing
for bosonic baths and system observables, while what is wanted here is the
fermionic multi-lead case and a *lead* current, which is a superoperator trace
rather than `Tr[rho O]`. Neither gap is filled by the paper, so an
implementation would be a derivation of its own and would need an oracle of its
own.

**ULE is the exception among first-order kernels, and the failure is located.**
Its geometric-mean closure [explainer:eq:geom] keeps one jump operator per
channel rather than one per transition, which is exactly what populates
coherences at first order; a coherence between states reached through different
leads carries the loop phase, so its response matrix acquires a flux-odd part.
Having one is not a defect — the exact current has one at the same order, and
the size it gets is inside its own error bar (it overshoots by about half at
three leads, stably across couplings and lead temperatures, and is nonzero at
two terminals where the exact value is identically zero). The defect is the
*shape*: Casimir requires that part to be antisymmetric and it is not.
Splitting the reciprocity residual puts essentially all of it in
`L_odd + L_odd^T`, with the even sector symmetric one further power of `Gamma`
down. That violation lives at `O(Gamma^2)`, one power beyond the order a
first-order kernel asserts — the same relationship the Lamb shift has to energy
conservation, and the reason both are recorded as fitted exponents rather than
as tolerances.

### 4.5 The vertex placement's energy weight

`Redfield` used to refuse an energy current, on the grounds that the pinned
pair-energy weight of [explainer:eq:heatfirstweight] belongs to the cut and its
own weight "rides inside the same integral that produces its rate". That is
true and is also the derivation, once written out.

The energy counting field inserts the line energy `omega` into the integrand,
so what the vertex placement needs is the **first moment** of the same integral
that gives its rate. Polynomial division does it in one step
[explainer:eq:mom1]:

    int dw  w f(w) / (w - u)  =  int dw f(w)  +  u int dw f(w) / (w - u)

The second term is `u` times the weight already there, with `u` the acting
vertex's own transition energy — which is what the elementwise dressing
evaluates it at. The first is a constant: `int f` over the band, carrying `D`.
It is branch-odd, so it cancels between a term's ket and bra factors, and the
result is cutoff free — as it must be, since QmeQ's `pyRedfield` energy current
is identical across three decades of `dband`.

**The transfer enters signed here, where the cut's enters unsigned.** That is
not a second convention. The cut's weight `eps_i - eps_j` already reverses when
the transfer does, so signing the blocks as well would count the direction
twice; the vertex's transition energy is defined charge-raising whichever way
the line runs, so the direction has to come from `q`. The single level fixes
it: there no same-charge pair is split, both placements must give `E = eps I`
exactly, and only the signed reading does.

**What it costs is conservation.** The cut's weight is pinned by the two
resolvents flanking the cut, which is exactly the statement that the energy
leaving one side is the energy arriving at the other, so `sum_r E^r = 0`
identically. The vertex placement has no such identity available and gives it
up at `O(Gamma^2)` — one order beyond what a first-order kernel claims, the
same relationship the Lamb shift has to the same law. It is the interaction
that costs it rather than the split pair: the non-interacting two-level dot
conserves in both placements while the two weights disagree by a few per cent,
so conservation and agreement are independent and neither implies the other.

**It is graded from outside.** QmeQ's `pyRedfield` reads its Fermi factor at
each amplitude too, so its energy and heat currents are the same quantity from
an independent derivation, and the two agree to `2e-14` — with a flux as well
as without, which QmeQ's own second order cannot do. That is the only external
check available on this weight, because the cut's oracles agree with it exactly
wherever no same-charge pair is split and so cannot see it at all.

### 4.6 The second-order kernel on a finite lead

`validation/bruteforce/test_discrete_second_order.py` compares the whole
order-4 kernel against `nz.py`'s `Sigma^(4)` on three modes per channel, block
by block, to roundoff (`1e-14` measured, `1e-12` asserted): with `U`, a flux, a thermal bias, a counting field and
the Laplace derivative. Only `second_order.line_integrals` is replaced, by

    J = p_0 sum_{k_0,k_1} (T_0 w_k0)(T_1 w_k1) F_0 F_1
        prod_c [ z + i (E_c - sum_l S[c,l] omega_l) ]^-1,
    F_l = f   if p eta = +1 at line l's opening vertex,   1 - f   otherwise.

Tracing the vertex factors `-i p`, the Jordan--Wigner parities and the Wick
ordering of the lead operators through every order-2 family, the 16
population families and the 192 coherence ones, gives the
diagram's sign as `(-1)^crossings p_last p_0`. The package applies the first
two. In the continuum `p_0` drops out, because `p_0 F_0` is `f` or `-(1 - f)`
and the bare `1` integrates to zero: line 0 enters every cut it crosses with
the same sign, so all its poles lie in one half-plane. Two consequences follow:

* **`signed_mu` is not enough to evaluate a diagram off the continuum.** The
  integral also needs each line's `eta` and the branch of its opening vertex,
  so `line_integrals` takes them. Choosing `F` by `eta` alone and dropping
  `p_0`, which is what the continuum's reflection of `omega` does, moves the
  finite-mode kernel by tens of per cent while every structural invariant
  still holds.
* **The four-partner insertion is a continuum identity.** `population_block`
  fills its `p_0 = -1` entries from the `p_0 = +1` value. On a finite lead that
  is off by `O(1)`, so the validation enumerates the `dd` block explicitly, as
  the coherence blocks already do. `test_the_four_partner_insertion_is_a_continuum_identity`
  asserts the disagreement, so the enumerated block keeps testing something
  the shipped one does not. The continuum agreement of the two stays graded in
  `tests/test_rtd_second_order.py`.

### 4.7 The second-order energy current, and the imaginary part of its contact term

`RTD2` computes the stationary energy current from the definition
`J_alpha = -d<H_alpha>/dt`, through the exact identity
[explainer:eq:energyward]

    J_alpha = Tr(H_D W_alpha rho) + i sum_{beta != alpha} <[H_T,alpha, H_T,beta]>,

with `W_alpha` the kernel whose last vertex is in `alpha`. The first term needs
no new integral; contracted with `N` instead of `H_D`, `W_alpha` reproduces the
transfer-vector charge current to `1e-16`, flux included. The second is a
lead--lead correlation, `2 Im sum_beta <X>` with
`X = sum v_am conj(v_bm) a_b^dag a_a`, and Langreth's rules with the isolated
device's Lehmann Green's functions give it per transition and pair of leads
[explainer:eq:contactcomplex]:

    J^C_ab = -(P_l + P_u)/(2 pi) Re w [phi(x_a) - phi(x_b) + ln(T_b/T_a)]
             - (1/2) Im w [(P_l + P_u)(f_a + f_b) - P_u],
    w = s_ab conj(M^a_ul) M^b_ul,   s_ab = sum_m conj(g_bm) g_am.

**The imaginary part was the error.** The first line is QmeQ's contact kernel,
which assumes the tunnel products real. Extending it to a phase by writing the
second bracket as a boundary value, `tanh(x_a/2) + tanh(x_b/2)`, puts `1` where
the occupation ratio `P_u / (P_l + P_u)` belongs: right only when the transition
starts empty. Every real-amplitude check passes with it, because `Im w = 0`
there. Against the exact Landauer energy current it converged as `Gamma^2.34`
on a fluxed two-level dot and `Gamma^1.78` on a fluxed chain with a level
shared by both leads, while the charge current converged at `Gamma^3`. The
derived form gives `Gamma^3.0` on both, under a thermal bias, and at an exact
degeneracy, where `O(1)` coherences of `rho` enter through the same Lehmann
terms. It was located by layer, as the smallest one that failed: `W_alpha`
passed against the charge current, and a chain with no shared level, where the
contact term vanishes identically, converged at `Gamma^3` with a flux.

Checked in `tests/test_energy_transport.py` (the orders, conservation, and the
vanishing without a shared level) and
`qmeq-explainer/verification/check_contact_energy_kernel.py` (the operator
identity with exact matrices; the closed form and its independence of `D` in
sympy).

### 4.8 The ladder truncation survives in counted moments

The branch-partner cancellation of §4.3 is a statement about `K`. A counted
moment weights each diagram by its transfer and its device-energy phase, and a
diagram and its branch partner do not carry the same weights, so the truncation
constant `kappa(N)` of [explainer:eq:Qsum] enters every second moment as
`Gamma^2 kappa / T` times a weight sum. It is independent of the dot state, the
gate and the bias, because `kappa` is.

At one temperature the counting path takes `J'` from `M^-` as well as `J''`
(`second_order._evaluate`), so this reaches the unbiased fluxed points. On the
dqd-transport hidden point q111p7 with 256 terms and the midpoint tail alone,
the charge second moment of each lead carried a constant `1.07e-13` on its
diagonal, `1.5e-10 Gamma_L Gamma_R / T`. Charge noise saw it at `2e-8`. Heat
noise saw it at `1.1e-6`, because it is a small difference of large moments.
The kernel agreed with the closed-form oracle to `2e-15` throughout.

It was located by layer. The populations and first moments agreed. With the
memory term removed from both codes the charge noise agreed and the heat noise
did not. The second moments differed only on their diagonals, by the same
constant for every state. Of the four-vertex block, the first-order block and the
elimination fold, only the four-vertex block differed. Raising `RESIDUE_TERMS`
closed the gap with an error falling as `N^-3`, the midpoint Euler--Maclaurin
signature. No floor, cutoff or contour parameter moved it.

The tail now carries the edge term, [explainer:eq:Qtail]:

    sum_{n >= N} f(n) = int_{N-1/2}^inf f + f'(N - 1/2)/24 + O(f'''),

with `f'(N - 1/2) = f(N) - f(N-1)`. The error falls as `N^-5`: 8e-14 per diagram
at 256 terms, and fourfold more terms move a counted moment by less than `1e-12`
of its scale. `tests/test_rtd_unequal.py::test_counted_moments_see_the_truncation_and_the_defaults_resolve_it`
asserts that the kernel is blind to an 8-term sum, the counted moments are not,
and the defaults match a converged reference.

### 4.9 The RTD2 memory term: two errors in `dK/dz`

The memory term `I_A B_B + I_B B_A`, with `B_X = <1| M'_X - M_X R D |rho>`,
reads the Laplace derivatives `D = dK/dz` and `M'_X`. Both enter the noise at
`Gamma^3` from the four-vertex block and from the elimination fold, so an
error there is invisible to every order test against the exact reference, and
it is defined exactly all the same: the cumulants follow from the pole of the
truncated kernel with nothing further expanded.

**The fold's resolvent derivative was in the true orientation.** The vertex
blocks store `dK/dz / LAPLACE_ORIENTATION`; `reduce_kernel` stored
`dR/dz = -R^2` unrotated, so the term `K_dn R' K_nd` carried a factor `i`
against the other two terms of the fold. The fold's derivative then has a real
part on the populations, where every stored derivative is imaginary. It is
`dR/dz = 1j * R^2` in the stored orientation, the same correction as QmeQ's
`propagator_dz` [explainer:eq:cohdzimpl].

**The crossed family's coincidence limit carried twice the derivative.** At
`a_1 = a_2 - a_3` the crossed diagram sits on the removable singularity of `L`,
and `_resolvent_pair` returned `I'(a_1)`. The Laplace shift moves `a_1` and not
`a_2 - a_3`, so the smooth function moves by `I''/2` per unit shift, and the dual
number reported `I''`. The limit is now taken at the midpoint, `I'((a_1+a_3)/2)`,
whose tangent is right for any seed [explainer:eq:dTdegenderiv]. In a double dot the coincidence is
structural, `E(one) + E(three) = E(initial) + E(two)`, so it is reached on a
quarter of the exchange rows.

Both were located by layer against the dqd-transport oracle on hidden point
q111p7. With the memory term removed both codes agreed; with it they differed by
`1.5e-5` in the charge noise, scaling as `Gamma^3`. The first-order derivative
blocks agreed to `2e-16`; the fold's differed by a phase of `i`; the four-vertex
block's differed only in its exchange diagrams, and each of those sat on the
coincidence. After both corrections every graded RTD2 noise value matches the
oracle to `4e-10` relative.

`tests/test_reduce.py::test_the_reduced_laplace_derivative_is_imaginary_on_the_populations`
and
`tests/test_rtd_unequal.py::test_the_crossed_coincidence_carries_the_derivative_of_the_smooth_function`
fail on the uncorrected code, and
`tests/test_qmeq_crosscheck.py::test_the_second_order_noise_matches_qmeq` holds the
agreement with QmeQ.

---

### 4.10 Contact memory in unexpanded energy cumulants

The traced contact derivative is nonzero at `Gamma^2` in the kernel.
For one shared level it is
`-Gamma_L Gamma_R (f'_L(epsilon) - f'_R(epsilon)) / 2` in the real Laplace
orientation [explainer:eq:contactmemorysingle]. Its contribution to noise
starts at `Gamma^3`, but retaining a kernel through `Gamma^2` at fixed Laplace
variable and extracting its cumulants without re-expansion requires that
derivative. A convergence-exponent test alone cannot detect its omission.

`contact_moments` supplies the traced row in `contact_dz_trace`, in the same
stored orientation as `first_dz`. The covariance consumes the row directly;
it is not treated as a complete derivative superoperator. Both the two
energies of a coherent input and the complex coupling products are retained
[explainer:eq:contactmemory]. Restriction drops eliminated input columns:
feeding this second-order row through an eliminated coherence is third order
in the kernel. Higher energy cumulants still require additional objects.

`tests/test_contact_memory.py` checks the single-level coefficient, finite-z
Fermi integrals for an interacting model, degenerate basis covariance, and the
memory sign in charge-heat noise after assembly and reduction. The explainer's
`verification/check_contact_memory.py` derives its two-resolvent denominators
symbolically from fermionic matrices. The stationary means and charge noise
are unaffected.

---

### 4.11 The retention broadening is not the escape rate in a Coulomb valley

`"auto"` eliminated a coherence when its splitting exceeded five times the mean
first-order escape rate of its two states. That rate is the right scale only
where real tunneling dominates. Deep in a Coulomb valley it is exponentially
small, while two other scales the bare resolvent `i / (E_a - E_b)` also drops
stay finite:

* the principal-value part of the first-order kernel. On a singly occupied
  doublet it is a Lamb-shift field of order `Gamma`, which rotates the
  coherence into the populations when the two leads' polarizations are
  non-collinear;
* the second-order escape rates (cotunneling), the only scale left at the
  particle--hole point, where that field vanishes.

With a splitting below either scale, the pair was eliminated as if isolated.
On `tests/systems.valley_doublet` the current at the particle--hole point and
splitting `1e-5` came out at 2.1 times its value with the pair retained; at
`level = -1/4` and splitting `1e-5`, elimination even reverses the current's
sign. The result also stopped depending on the splitting, because the bare
resolvent's contribution is what carries it.

The retention broadening is now the larger of the escape rate, first and
second order, and the coherence's coupling scale `C_ab`: the largest entry in
its row and column of the first-order kernel (`reduce.coupling_scale`).
`C_ab` needs the first-order coherence blocks, which are cheap; the
second-order rates need the order-2 population block, which exists only after
the build the partition decides. So the layout is settled at first order, the
kernel is built, and the layout is redone once with the second-order rates
added (`methods._rtd_refine`); if the retained set grew, the order-2 kernel is
rebuilt. The population block does not depend on the retained set, so one pass
is final.

`tests/test_reduce.py::test_auto_reads_every_scale_the_bare_resolvent_drops`
covers both scales and `tests/test_sweep.py::
test_a_sweep_that_cotunneling_refines_matches_solving_directly` the sweep. Both
fail on the uncorrected code. Away from these regimes the retained set, and
every number, are unchanged.

---

### 4.12 Order 1 dropped every coherence, degenerate ones included

`"auto"` at order 1 was hard-wired to `"eliminate"`, on the grounds that the
first-order truncation does not populate the coherences. That holds for a
split pair, whose coherence is `O(Gamma / dE)`, and for one nothing drives.
It fails for a driven, degenerate pair, which first order populates at order
one: the doublet of a spin-degenerate dot between non-collinear contacts, the
quantum-dot spin valve [KonigMartinek2003, BraunKonigMartinek2004]. Dropping it there leaves a
population-only rate equation in whatever basis spans the doublet, so the
current depends on that choice, which only relabels the states. On
`tests/systems.valley_doublet` at `splitting = 0` the dropped-coherence current
was 40% high at resonance and 85% high at the particle--hole point, and moved
with the basis.

Order 1 now retains the same pairs as order 2, by the same first-order scales
(§4.11): escape rates and the coupling scale `C_ab`. It still drops the
others. `tests/test_reduce.py::test_order_one_auto_keeps_a_driven_degenerate_pair`
checks the basis invariance and the agreement with `"keep"`; it fails on the
uncorrected code. `result.dropped_coherence_weight` keeps reporting what is
dropped.

Three consequences. The population-only closure is still available, as
`RTD(order=1, coherences="eliminate")`, and the tests and tutorials whose
subject *is* that closure -- the dropped-coherence diagnostics, the comparison
with the secular jump process, the energy-noise lead symmetry and the
notebooks contrasting it with the coherent methods -- now ask for it by name.
The external benchmark's first-order rows are that closure too, and its
double dot has a driven quasi-degenerate pair: retaining it moves the
coherence-weighted occupation `N_D` by 0.29 of its scale. And at order 1 a
retained pair that is *split* has its line energy pinned at the cut, so the
lead symmetry of the energy covariances, exact for the population block, holds
only to `O(dE)` once such a pair is retained (4e-5 relative on the
spin-blockade fixture). Retaining partially also exposed a shape error: the
first-order energy current read the unreduced kernel against the reduced state,
which no layout reached before; it now reads the reduced kernel, the
restriction of the full one at this order.

## 5. What published closed forms settled that nothing here could

`qmeqng.negf` is exact and stops at `U = 0`; QmeQ is interacting and is a
second computation of the same approximation. The gap between them --
interacting, above first order, and coherent -- is where the convention errors
of §1 are invisible to both. Four analytic oracles and two bounds reach into it:
`tests/test_analytic_oracles.py`, `tests/test_fluctuation_relations.py`,
`tests/test_uncertainty_relations.py` and
`validation/negf/test_uncertainty_bounds.py` test them, and
`docs/references.md` carries the equations. What follows is what they fix that
neither reference does.

### 5.1 The amplitude-conjugation convention now has an external witness

`system.py` states that writing `g` on the lead operator instead of on `d^dag`
maps the model to its **time reverse** -- same spectrum, same `|M|^2`, same
golden-rule rates, opposite flux -- and that the choice is therefore invisible
to every rate and to every gauge-invariance check. Until now nothing external
fixed it: the exact reference pins the orientation only through a convergence
order at `U = 0`, which is an argument about a limit rather than a measurement
of a sign.

[KonigMartinek2003] fixes it directly. Its spin valve is an Aharonov--Bohm
interferometer whose flux is the magnetisation angle `theta`, and the spin it
accumulates,

    S_y = (eV / 4 k_B T) P_1 cos^2 alpha sin(theta / 2),

is **odd** in `theta` while the precession angle `alpha` is **even**.
Conjugating every amplitude is exactly `theta -> -theta`, so the sign of `S_y`
separates the two conventions and the sign of `alpha` does not. This package
reproduces both, magnitude and sign, to eight digits.

Two corollaries worth keeping. The magnitude carries `P_1`, the equilibrium
probability of single occupation, so the whole prefactor is graded and not just
a ratio. And the check exists only because the spectrum is **degenerate**: on a
non-degenerate spectrum the first-order stationary state is exactly diagonal
and cannot move under the reversal at all, which is the same wall §4.4
describes for the Casimir form.

### 5.2 The principal-value sector, and the interacting degenerate corner

The same formula is the first external grading of the **imaginary** part of the
first-order kernel. `A` is a difference of two digammas and nothing else --
those are this package's `phi`; the rates enter only through the denominator
`1 - f(eps) + f(eps + U)`. §1.2 records that a wrong sign there passes trace
preservation, Hermiticity, the golden rule, the coherence-diagonal rule and
every degenerate limit, and reaches an observable only through the coherence
elimination. Here it is the observable.

It is also the first positive statement about the corner
`test_the_ungradeable_corner_runs_nothing_new` could previously only describe
negatively. The dot is a spin doublet, so it is exactly degenerate; the effect
exists only because `f(eps)` differs from `f(eps + U)`, so it is interacting;
and the accumulated spin lives in the coherence between the two degenerate
states, so a first-order kernel that drops its coherences returns **zero**
spin, which the test asserts separately.

### 5.3 A Coulomb valley has no first-order stationary state

Not "a small first-order current". With both sequential thresholds closed by
`Delta >> k_B T`, nothing leaves the singly-occupied doublet at first order, so
that subspace is dynamically isolated and every state in it is stationary:
`solve` raises rather than returning one, and a Zeeman splitting does not help,
because it splits the doublet without letting anything out of it. Cotunnelling
is what connects the two spin states, algebraically rather than exponentially
in `Delta / k_B T`.

That is what makes [SukhorukovBurkardLoss2001]'s theorem
`S = e coth(dmu / 2 k_B T) I` a statement about the four-vertex block and its
counting derivatives alone. The residual falls linearly in `Gamma`, which is
the order the theorem itself claims.

### 5.4 The current--occupation relation departs as `Gamma / |mu_R|`

[AgarwallaSegal2017]'s `<I_R> = e Gamma <n_d>` is empty at first order -- with
the drain empty, the golden-rule outflow *is* `Gamma` times the occupation,
term by term. At second order it binds the `Gamma^2` correction to the current
to the `Gamma^2` correction to the state, and the measured departure from the
`mu_R -> -infinity` limit is `Gamma^1.00 |mu_R|^-1.00` over a decade and a half
of each.

The `1/|mu_R|` is worth naming: the drain's Fermi function is exponentially
small long before it matters, so the algebraic tail is a property of the
**cotunnelling integrals**, not of the occupation factor. A test that asserted
a tolerance at one bias would have recorded neither exponent.

### 5.5 A first-order TUR violation is not a bug

`[explainer:sec:thermo]` used to argue that at first order the kernel *is* a
classical Markov jump process, so the thermodynamic uncertainty relation must
hold exactly for `RTD1` and a violation there is a bug. It is not, and the note
now says so: the corrected passage is the one this section produced.

`RTD1` and the secular GKLS generator share **every current to machine
precision** -- the first-order population block is the golden rule and the
secular dissipator is built from the same rates -- and share no second
cumulant. The first-order kernel depends on the Laplace argument, so its noise
carries the non-Markovian memory term that a jump process has no room for, and
the gap grows linearly in the coupling: 1.2% at `Gamma / k_B T = 0.05`, 56% at
1.5. Once it is large enough, both bounds break.

The secular generator is the object the theorems are about, and it does
something sharper than not breaking them: its two coefficients are **exactly
independent of the coupling**,
because rescaling every rate rescales `I`, `S`, `sigma` and `K` alike. That
invariance is the signature of a jump process, and it is the assertion that
separates the two objects. So the bounds are checks on `RTD1`'s *second
cumulant's* domain of validity, which is narrower than its current's -- and
they are the only checks here whose expected verdict differs between the
methods being compared.

Both bounds are also tight somewhere, which is what fixes their normalisations
rather than only their direction: the thermodynamic one saturates at linear
response (where `I = GV`, `sigma = GV^2/T` and `S = 2TG` make it an identity),
and the kinetic one at a symmetric large-bias resonant level (where
`K = 2 I` exactly and the Fano factor is `1/2`).

### 5.6 The flux-odd sector has a certificate at last

§4.4 ends by saying that the `-B` half of Onsager--Casimir is not independent
of the `+B` half at first order, because the stationary state comes back
diagonal, and that making it independent is an argument for second order.
[SaitoUtsumi2008, Eq. (26)] is the relation that does not collapse:

    L^{20}_{01,-} = L^{01}_{20,-} + 2 L^{10}_{11,-}

tying the flux-**odd** linear response of the noise to the flux-odd nonlinear
conductance. It follows from microreversibility alone, so it holds at any
interaction strength, and it reaches the flux-odd sector through the
*cumulants* rather than through the state.

Measured: at first order the whole antisymmetric family is zero to `1e-8` of
the coefficients' own scale, so the relation is `0 = 0` -- which is the same
wall, stated in a way that is now an assertion rather than a remark. At second
order the antisymmetric coefficients are four orders larger, and the relation
is violated at `Gamma^3`: one order beyond the `Gamma^2` `RTD2` claims, which
is the pattern every other closure follows in §4.4.

The two symmetric relations [SaitoUtsumi2008, Eqs. (24) and (25)] behave the
same way and are cheaper to interpret, since they tie the linear response of
the second cumulant to the second-order response of the first -- a pairing no
sum rule in this package constrains. First order satisfies all of them exactly,
with only the difference quotient's own `O(h^2)` left, which falls as `h^2`.

One residual converges faster than the rest and that is recorded rather than
absorbed: the second half of Eq. (25) falls as `Gamma^2.8` relative rather than
`Gamma^2`, so part of the `Gamma^3` violation cancels between `2 L^{01}_{11}`
and `L^{02}_{10}`.

**Still open:** [SaitoUtsumi2008, Eq. (27)] needs the equilibrium *third*
cumulant, and `observables.cumulants` stops at the second. Nothing structural
blocks it -- the pole expansion is written for general order and the
derivatives are analytic -- so what is missing is the third derivative of the
tilted kernel. `tests/test_fluctuation_relations.py` carries the test already
written against a helper that refuses.

### 5.7 The coherent-transport bound is not yet independent here

[BrandnerSaito2025, Eq. (2)] replaces the classical bound for fermionic
coherent conductors, and since `sinh(x) >= x` it is the **weaker** of the two:
`Q_qu >= Q_cl` identically. It therefore says something new only where
`Q_cl < 1`, and no such point was found in this repository -- the smallest
classical coefficient over a single-level and a serial-pair sweep of the exact
solver is `1.04`. The paper reaches violations with a chain of dots tuned to a
boxcar transmission.

So the green tests in `validation/negf/test_uncertainty_bounds.py` currently
check the exact solver's cumulants and entropy production against each other,
and *not* the quantum bound, which is implied by the classical one wherever the
classical one holds. That is recorded as a strict expected failure rather than
as a footnote, because a green test that is implied by another green test is
the kind of thing a reader credits twice.

### 5.8 A DOI that resolves is not a reference that is right

Recorded because `pynakes verify --online` passed on it. The first DOI used for
[AgarwallaSegal2017] was taken from a search result, resolved cleanly, and
belonged to an unrelated paper on diffraction gratings; the verification step
confirmed that the DOI's metadata was internally consistent, which it was. What
catches this is comparing the *title* the DOI returns against the title being
cited, which is now done for every entry added here.

---

## 6. What the Nambu solver settled

### 6.1 The sign of the supercurrent

The particle current into the device from a superconducting lead `alpha` is
`I_alpha = -2 dF/dphi_alpha`. At large gap the lead leaves
`-(Gamma_alpha/2) e^{i phi_alpha} d_up^dag d_dn^dag + h.c.` on the device
[explainer:eq:largegap]. Its contribution to `dN_D/dt`, `i[H_alpha, N_D]`, is
`-2 dH/dphi_alpha` as an operator, and Hellmann--Feynman turns its expectation
into the derivative of the free energy. For two leads at `+-phi/2` this is
`I_L = -(Gamma^2 sin phi / 2 E_A) tanh(E_A / 2T)`: particles leave the dot into
the lead whose phase is ahead. Tutorial 12 was drafted before the solver
existed, quoted `+2 dF/dphi`, and compared magnitudes only, so the sign went
unchecked until the solver gave the opposite one. Settled by
`tests/test_nambu.py::test_large_gap_josephson_current`, which compares signed
values.

### 6.2 Only the splitting of a paired band enters

With band offsets `eps_a` and `eps_b`, the block `(psi_a, psi_b^dag)` of the
lead's doubled Hamiltonian is `(xi + (eps_a + eps_b)/2) tau_z + (eps_a - eps_b)/2`.
The first part is absorbed into the momentum integral of a flat band, so the
BCS function [explainer:eq:bcslocal] takes `z - (eps_a - eps_b)/2`, and a
common shift of both components changes nothing. `band_offset` therefore need
not be antisymmetric for the solver. Settled by
`test_the_bcs_function_is_the_band_integral_it_replaces`, at offsets
`(0.25, -0.05)` against the momentum integral itself.

### 6.3 How large a large gap is

At `|Delta| = 50 Gamma` the supercurrent through a resonant level is 2--6 %
below its large-gap value, for two reasons. The bound-state energies are
rescaled by `1 / (1 + sum_alpha Gamma_alpha / 2|Delta|)`, from the `-Gamma omega / 2|Delta|`
that each lead's self-energy has below the gap: `0.98046` computed against
`0.98039` predicted at `Gamma = 1` per lead. And the continuum above the gap
carries a current of the opposite sign, `+0.009` at `phi = 0.6 pi`, the same at
`eps = 0` and `eps = 2`. Both are `O(Gamma / |Delta|)`, and tutorial 12 asserts
that the distance to the large-gap curve shrinks tenfold at `|Delta| = 500 Gamma`.
