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
| `eq:lambule` | argument signs that do not reproduce `S(omega)` on the diagonal — the property the next paragraph requires | evaluating the diagonal: 7% off at `omega = -2`, 12% at `omega = 3` |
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
* **The ULE Lamb-shift correction has a closed form**, the arithmetic mean plus
  half the principal value of a squared difference — cutoff free, zero on the
  diagonal, manifestly second order in the mismatch
  [explainer:eq:lamuleclosed].
* **`L_0` is not optional** once coherences are retained. Omitting it gives a
  stationary state *independent of* `Gamma`, because the self-energy is
  homogeneous of degree one and its null space does not move — rather than an
  obviously wrong answer.

---

## 4. Open items

### 4.1 The RTD2 noise is one order short, and the current is not

Measured against the exact reference, as a *relative* error so the two
quantities are comparable. Relative order 2 means the absolute error is
`Gamma^3`, which is what a second-order kernel should deliver.

| model | current | noise |
|---|---|---|
| single level | **2.00** | **1.99** |
| two levels, real amplitudes | **2.00** | 1.05 |
| two levels, with a tunnel phase | **2.00** | ~1 |

Identical under all three `coherences` settings. So the **current is correct to
third order** on every model tried, and the noise is correct to second order
whenever coherences exist — thirty times better than `RTD1`, and one power short
of the current.

**Why those two numbers can differ at all** is the first thing to understand,
and it is now written up as [explainer:sec:orderleak]. A truncation error that
preserves the trace has `<1| dK_chi = 0`, so its contribution to the current
`<1| K_chi |rho>` is *exactly* zero at every order — the same identity that
removes the `z`-derivative [explainer:eq:leftnull]. The noise contains
`<1| K_chi R dK_chi |rho>`, which that identity does not touch, and with
`R = O(1/Gamma)` a `Gamma^2` defect invisible to the current costs the noise
`Gamma^2` [explainer:eq:errorleakorders]. That is exactly the measured
signature, and it has a sharp consequence: **every structural identity in the
suite is blind to this class of error by construction** — column sums, trace,
Hermiticity, current conservation, the coherence-diagonal rule are all
statements about `<1| K` or about symmetry.

What has been ruled out, each by measurement:

* **the cumulant formulas** — checked line by line against
  [explainer:eq:noise], [explainer:eq:rho1] and [explainer:eq:crossnoise],
  including the factor relating the stored `dK/dz` to the true Laplace
  derivative (§1.4), and previously against a numerically solved pole condition
  to 1e-10;
* **the reduction** — `auto`, `keep` and `eliminate` agree to two decimals;
* **the Laplace derivative's sign or scale** — scanning its prefactor over
  `{0, ±1, ±2, ±1/2, ±i}` recovers nothing, and the tail error barely moves;
* **the level splitting** — sweeping `dE/Gamma` from 43 down to 1 leaves the
  noise at order 3 when the hopping is zero.

The discriminator is the **hopping**: zero hopping gives order 3, hopping on
gives order 2. A single level — no coherences, and also no two-electron
transfer — is clean.

**The one structural gap that is certain**, independent of the measurement:
`rtd/second_order.py` assembles only `Sigma^(2)_dd`. Under *full* elimination
that is correct, because `Sigma^(2)_dn`, `Sigma^(2)_nd` and `Sigma^(2)_nn` then
enter through a coherence resolvent of scale `1/|E_a - E_b| = O(1)` and cost an
extra power. Under the **partial** elimination that is this package's default
they do not: the retention criterion *defines* the retained coherences by
`|E_a - E_b| <~ Gamma`, so the resolvent is `O(1/Gamma)` there too and
`Sigma^(2)_ds`, `Sigma^(2)_sd`, `Sigma^(2)_ss` are needed at `Gamma^2`. The note
has said so all along [explainer:sec:partial]; the module's docstring stated the
population-only counting as though it were general, and is corrected.

That gap is real and must be closed. It is **not** established that it is the
cause of the measured deficit: the deficit is visible at `dE/Gamma ~ 400`, where
the coherences are fast and eliminated, and the predicted consequence of the
slow-block argument — that the *current* should degrade when coherences are
retained — is not observed. There may be two defects.

Recorded in `tests/test_negf_orders.py` as a bound that is measured rather than
aspirational, and in the note as [explainer:sec:status].

### 4.2 A closed form for `Im J`

Would remove the dominant cost of a second-order point — historically ~80% of it
— and the only convergence parameter left in the equal-temperature kernel.

### 4.3 Unequal temperatures above first order

Order 1 handles a thermal bias exactly and for free, because each vertex reads
its own lead's Fermi function and nothing couples two channels. Order 2 refuses
it, because the closed forms rest on the Bose identity, which needs the two
occupations to share an exponential scale. The replacement is derived and
verified in the note ([explainer:sec:unequalT]) and not implemented here.
