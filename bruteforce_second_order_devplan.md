# Grading RTD2 against the finite-mode kernel

A decision document, not a plan of record. It exists because the remaining step
has a choice in it that changes what the resulting test is worth, and the choice
is not mine to make. Everything below is either measured or quoted; where it is
inferred, it says so.

## Where this stands

`validation/bruteforce/` now holds two things.

`nz.py` is the Nakajima--Zwanzig self-energy of a dot coupled to finitely many
lead modes, built by putting the dot and the modes in one Fock space, writing
`P`, `Q`, `L_0` and `L_T(chi)` down as matrices and inverting the resolvent. No
diagram appears in it. It is exact at any `U`; what it gives up is the continuum,
and with it the wide-band limit and the ability to take `z` to zero. Its own
correctness rests on two constructions that share no line of code — the operator
expansion vertex by vertex, and the exact generator from inverting the full
dot-and-lead Liouvillian — agreeing in the `lambda` expansion, with residual
slope 2.0 and Richardson extrapolation landing to `3e-5`.

`discrete.py` makes the package's *own* first-order kernel answer the same
question, and `test_discrete.py` compares them exactly: same modes, same `z`, no
continuum limit and no convergence study, agreement at `1e-15`.

Second order is not graded this way. That is the gap.

## Why the first-order bridge was cheap and this one is not

A first-order diagram keeps its entire lead structure and its entire `z`
dependence in one scalar, `first_order.vertex_weight(branch, electron_hole,
scaled)`. Substituting that one function leaves the state labelling, the
amplitudes, the branch signs, the transfer vectors and the placement of the
weight at the cut exactly as `src/` wrote them. The test is then about the
assembly and nothing else, which is the whole point.

Second order has no such single scalar. The integral enters through

```
unequal_integrals.diagram_integrals(
    exchange, branch, energy1, energy2, energy3, mu1, t1, mu2, t2
) -> (J', J'')
```

and through `diagram_integrals_with_shift`, which adds the two Laplace
derivatives. `second_order._evaluate` calls one of them, or the
equal-temperature closed forms, and then forms

```
amplitude = signs * (real + 1j * imaginary)
value     = amplitude * (first + 1j * second)
```

## The physics, which is the easy half

At finite `z` the diagram value is a product of three cut resolvents, each

```
[ z + i ( E_cut + sum_l eta_l omega_l ) ]^-1
```

by rule (R3), and the lead integrals become sums over the modes:

```
J_row = sum_{k1,k2} w_k1 w_k2 F_1(u_k1) F_2(u_k2)
        * prod_{cuts c} [ z + i ( E_c + sum_l S[c,l] u_kl ) ]^-1
```

Three things make this simpler than the continuum route:

- **`M^-` does not arise.** The branch of the middle line's half-line integral
  [explainer:eq:Mminus] is an artefact of taking `z -> 0` in the continuum. At
  finite `z` every resolvent is unambiguous and there is no branch to select,
  so none of [explainer:eq:specialisation], [explainer:eq:branchplace] or the
  `Q`/`P`/`L` decomposition of [explainer:eq:MQPL] is needed.
- **The geometry is already computed.** `DiagramFamily.cut_mu_signs(n_lines)`
  returns the `(n_cuts, n_lines)` matrix `S` of `eta_l` where line `l` crosses
  cut `c` and zero where it does not, from `lines_at_cut` and
  `electron_hole[matching[line][0]]`. That is exactly the matrix the sum above
  needs, and it is derived for **any order**, not just two. Nothing about the
  nested-versus-crossed distinction has to be written down again.
- **The occupations are stated.** [explainer:sec:specialisation] item 2: each
  line carries `f_j` for `eta_j = -1` and `1 - f_j` for `eta_j = +1`, at its own
  `(mu_j, T_j)`.

So the evaluator itself is perhaps forty lines and rests on rule (R3) alone,
independent of every closed form in `rtd/integrals.py`,
`rtd/unequal_integrals.py` and `rtd/unequal_temperature.py`. That independence
is what would make the comparison worth having: those three modules currently
grade each other.

## The hard half: where to substitute

`eta` per line is **not recoverable** from what `diagram_integrals` receives. Its
`mu1`/`mu2` are `signed_mu`, which is `eta_j * mu_{alpha_j}`: the sign is lost
when a channel sits at `mu = 0`, and inverted when `mu < 0`. `DiagramRows`
carries `family`, so `S` is available there — but that is one level above the
integral call.

This matters more than it looks, because the analogous folding is exactly what
went wrong at first order. The continuum weight writes `f(eta * x)`, folding the
hole line into the electron one by reflecting the integration variable. That is
legitimate only for a symmetric infinite measure. A finite mode set is neither,
so the reflection invents modes that are not there. The symptom was a single
level agreeing to `1e-16` and any dot with more than one state per charge sector
failing by tens of per cent. The same trap is waiting at second order, twice.

Three places to cut, in decreasing strength of the resulting test.

### A. Substitute `unequal_integrals.diagram_integrals`, after teaching it `eta`

Finest boundary: only `(J', J'')` changes, and `_evaluate`'s dispatch, its
amplitude product, its four-quadrant logic and `_add_with_inverse` all stay
under test. It is also the only option under which the *equal-temperature*
closed-form path is exercised, since that path is chosen inside `_evaluate`.

Cost: `src/` changes for a validation-only need. The signature would have to
carry the per-line `eta`, or the `(n_cuts, n_lines)` sign matrix, down from
`DiagramRows`. It is arguably information the integral should have anyway —
`signed_mu` is a lossy encoding of `(eta, mu)` and the loss is silent — so this
could be defended as a fix rather than a concession. It touches four call sites
and two modules.

### B. Substitute `second_order._evaluate`

No production change. The rows still come from `_rows_for`, so the state
labelling, the amplitudes, the cut energies, the transfer vectors, the index
inversion and the coherence-block scatter are all still the package's. What
moves into the validation module is the integral *and* the
`amplitude * (first + 1j * second)` assembly, including the `signs` factor of
`(-1)^crossings` and the real/imaginary split.

That last point is the real cost, and it is not negligible: the fermionic sign
and the pairing of a diagram with its index-inverted partner are among the
things most worth grading, and under B the sign would be applied by my code
rather than checked against it. `_add_with_inverse` would still be the package's,
so the *partner* logic stays under test; `signs` itself would not.

### C. Do not substitute; compare in the continuum

Push the mode set toward a quadrature and compare against the closed forms at
`z -> 0`. Needs no substitution at all and grades the closed forms too. But the
poles pinch as `z` falls, the convergence is in two variables at once (mode
spacing and `z`), and what comes out is a convergence study with a tolerance
rather than an identity. Weakest, and the one I would not spend the time on.

## Risks, from having just done the first-order version

- The `eta` folding above, twice over. Expect the first attempt to pass on a
  single level and fail on anything with a charge sector of dimension two.
- **Normalisation.** The first-order bridge fixed `g_k = sqrt(w_k T / 2 pi) *
  g_channel` on a single level with one channel. A fourth-order diagram carries
  four amplitudes, so the same constant should appear squared — but that is
  inferred, not measured, and the two-frequency measure may carry a further `T`.
  Pin it the same way: on the smallest system where nothing else is present.
- **Which frequency is which.** [explainer:sec:specialisation] item 1 says
  `omega_1` crosses cuts 1 and 3 and `omega_2` only the middle one for the
  nested family. Under the `S` matrix this is automatic, but the *order* of the
  lines in `matching` has to agree with the order `signed_mu` and
  `line_temperature` are stacked in. That is a transcription question with a
  fifty per cent chance of being wrong first try.
- **Cost.** `nz.py` is exponential in the mode count. Two dot modes and two
  modes per channel on two channels is `2^6 = 64`; three per channel is `2^8 =
  256` and `exact_generator` factorises a `65536`-square sparse matrix. The
  comparison needs only `self_energy(4, z)`, which is dense `(dim, dim)` work
  per column and much cheaper, so three modes per channel is reachable. Enough
  modes that the sum is not accidentally symmetric is what matters, not many.

## What would count as done

1. `Sigma^(4)` from `nz.py` equals the package's second-order kernel, in the
   pair basis, to roundoff, on: a single level; two modes without interaction;
   two modes with `U`; two modes with `U` and real hopping; and the same with a
   flux, which is the case that found the conjugation error at first order.
2. A deliberate-failure test, as `test_discrete.py` has: something that leaves
   every structural invariant intact and moves this comparison.
3. Both topologies exercised, asserted by counting the families that
   contributed rather than assumed.
4. At two temperatures and two Laplace arguments, so neither is absorbed
   anywhere.

## The recommendation, for what it is worth

**A**, if the `signed_mu` lossiness is accepted as worth fixing on its own
terms; **B** otherwise. B still grades far more than anything else in the suite
reaches — nothing else compares an interacting fourth-order kernel block by
block against an independent construction — and its weakness is confined to one
factor of `(-1)^crossings` and the real/imaginary split.

What I would not do is C.
