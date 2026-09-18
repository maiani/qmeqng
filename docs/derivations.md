# Derivations, corrections, and open items

The derivations of record are the `qmeq-explainer` note, which the source cites
by LaTeX label. This file is the other half of the ledger: what building the
kernels established that the note did not say, what it said wrongly, and what is
still not right. Every entry names the executable check that settles it, because
in this subject a formula is not checked until it has been evaluated.

---

## 1. Three conventions fixed by the exact reference, and by nothing else

`validation/negf/` solves the non-interacting problem exactly, to all orders in
the coupling, sharing no code with anything under `src/`. So at `U = 0` there is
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

### 1.2 `Sigma_dn` is not a slice of the operator form

The first-order kernel is built as one superoperator expression
[explainer:eq:firstoperator], which assigns the bra-side weight to whichever
factor multiplies `rho` from the right. That fixes the relative sign of the two
principal values in every block at once, and **the two mixed blocks need
opposite relative signs**. Reading the sandwich pair for `Sigma_nd` gives the
right answer; reading it for `Sigma_dn` gives that block's complex conjugate.
Swapping which weight rides on which factor repairs `Sigma_dn` and breaks
`Sigma_nd` by the same amount. One superoperator cannot carry both, and
`rtd/first_order.py` now builds `Sigma_dn` from the component formulas
[explainer:eq:Wdn_e], [explainer:eq:Wdn_h], [explainer:eq:Wdn_sameside]
instead.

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
| benchmark RTD2 noise | 1.1e-1 | **1.8e-6** |
| QmeQ `pyRTD`, real amplitudes, any `U` | `Gamma^2` error | **machine precision** |

It was found by comparing against QmeQ and against the implementation this
package was rewritten from at an **interacting** operating point, where those
two agree with each other to 1e-9. Four suspects were eliminated first, each by
measurement: the four-partner insertion (brute-force enumeration reproduces it
to 1.6e-19), the degenerate-limit branches (continuous to 1e-9), the closed-form
integrals (match the oracle to 1e-14), and the bandwidth logarithm (flat across
`dband` from 1e2 to 1e8).

The methodological lesson is the one [explainer:sec:orderleak] states: an
operator identity that reproduces three blocks out of four passes every
structural check, and the fourth is the one that needs an external reference.
`test_negf_orders.py` grades against an exact solution that exists **only at
`U = 0`**, so the interacting case had no external check above first order.
`tests/test_qmeq_crosscheck.py` is now that check.

### 1.3 A four-vertex diagram needs `Im J`

The note presents the closed forms `D` and `X` as the diagram value. They are
its **real part**. Since a diagram enters the kernel as `2 Re{s A J}`,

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

## 2. Five errors found in the note

All five are now corrected upstream, with a verification script each. Listed
here because the code still has to be read alongside a printed copy of the note,
and because the *class* of error matters more than the instances.

| where | what | what caught it |
|---|---|---|
| `eq:Wdn_sameside` | both same-side terms printed with the same `i phi` sign; they are conjugate halves of one anticommutator | Hermiticity of the generator fails outright |
| `eq:Ddeg3` | `f(x) phi'(x)` printed with a minus; sending `g -> 0` in `eq:Ddeg1` gives a plus | continuity: the generic form at `x-y = g = 1e-4` gives −0.184790655, the plus sign −0.184790655, the minus sign −0.004241219 |
| `eq:cutenergies` | `E_k = E_nu_k - E_i` boxed as general; it holds only while the bra index has not moved, and 8 of the 12 order-2 blocks violate it | regenerating the block table from the rules |
| `eq:lambule`, `eq:lamuleclosed` | both intermediate-charge spectra and the original D8 indices were misidentified; diagonal agreement did not fix the off-diagonal weight | direct geometric principal values for both families using corrected D8, NR erratum Eq. (6) |
| appendix B | the triple limit of `X` (`g = 0` and `y = -x` together) was missing, and is reached whenever a resonance meets zero bias | continuity again |

A sixth, in the note's own verification suite rather than in the note: one
script's degenerate branch had never executed. It called
`scipy.special.polygamma` at a complex argument, which scipy does not support
and never has — `polygamma(n, x)` is evaluated as
`(-1)^(n+1) gamma(n+1) zeta(n+1, x)`, so `x` lands in the *offset* slot of the
Hurwitz zeta, whose ufunc loops are `['ff->f', 'Ff->F', 'dd->d', 'Dd->D']`:
complex is available for the exponent only. The call had been there since the
file's first commit. Worth recording because the failure mode looks exactly like
a scipy regression and is not one; the three private copies of a complex
polygamma in that suite are now one shared module.

Two of these are more than typographical: `eq:cutenergies` sends an implementer
to the wrong cut energy in most blocks, and `eq:Wdn_sameside` breaks a property
everything downstream assumes.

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

## 4. Open items

### 4.1 The RTD2 noise — closed, and it was never the noise

For most of this package's life the current converged as `Gamma^3` against the
exact reference and the second cumulant only as `Gamma^2`, and this section
recorded that as a missing `Gamma^2` contribution to the noise. Considerable
effort went into the cumulant formulas, the reduction, the memory term's
prefactor and the transfer resolution, and all of it was wasted: **the defect
was `Sigma_dn` (§1.2), and it was not in the second cumulant at all.**

That is [explainer:sec:orderleak] working exactly as stated. A trace-preserving
kernel error contributes *exactly zero* to the current and `O(Gamma^2)` to the
noise, so it presents as a broken second cumulant beside a perfect first one.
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
relative difference carries exponent 2.02 at both `U = 0` and `U = 2`, which is
the `Gamma^3` ambiguity two valid second-order noise implementations are
entitled to, and against the benchmark fixture the noise columns agree to 2e-6
at `Gamma/T = 0.4`, consistent with the same.

`tests/test_negf_orders.py` now asserts the two cumulants converge at the *same*
order, over all three reduction modes and with and without a tunnel phase. That
is the cheapest guard against this class of bug returning, because a
trace-preserving kernel error is the only thing that separates them.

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

**The truncation error cancels the way the bandwidth does.** The tail of the
ladder sum is asymptotically independent of the cut constants, so truncating it
adds the same number to every diagram, which the map turns into `s x constant` —
branch-odd, and removed by the branch partner. Measured: a kernel with 8 terms
and one with 4096 agree to 2e-15. This is worth knowing in both directions. It
means the sum length is cheap; it also means a kernel-level comparison cannot
certify the ladder sum, which is why `tests/test_rtd_unequal.py` compares
diagrams against the equal-temperature closed forms directly.

**And QmeQ is a second oracle at a thermal bias.** Its RTD takes the
finite-cutoff Ozaki route where this takes the wide-band closed form, and the two
agree to 1e-15 independently of QmeQ's cutoff. Unlike `validation/negf` it keeps
working when `U != 0`, which is the only independent check available there.

A by-product: [explainer:eq:imagpart] is a cutoff-free closed form for the half
of a diagram that §4.2 records as having none, and it holds at equal
temperatures too. The equal-temperature path still uses the pole expansion,
because switching it is a performance question and not a correctness one, and
the two agree on observables to the expansion's own accuracy.
