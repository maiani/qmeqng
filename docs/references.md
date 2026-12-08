# References

This is a **stable-key list**: each heading below is a key that source
comments, docstrings and tests cite, and that must not be renumbered or reused
for a different work once it appears in the tree. A test is a citing site like
any other; the equation a test grades a number against belongs here for the
same reason the equation a kernel transcribes does.

The sections are **roles, not topics**, because the role is what a reader needs
to know before trusting an entry. A source the code transcribes and a formula
the code is measured against carry opposite burdens of proof, and filing them
together is how the second quietly becomes the first.

- [Built into the kernels](#built-into-the-kernels) — the derivations `src/`
  transcribes or adapts.
- [Special functions and quadrature](#special-functions-and-quadrature) — how a
  function is evaluated, and the convergence parameter that introduces.
- [Oracles](#oracles-closed-forms-a-test-grades-a-number-against) — published
  closed forms a test must reproduce, each with its regime.
- [Exact constraints and bounds](#exact-constraints-and-bounds) — symmetries
  and inequalities that constrain a result without predicting it.
- [Validity, and what each approximation costs](#validity-and-what-each-approximation-costs)
  — what bounds a closure, rather than what checks it.

Some entries are cited by no code at all. They are kept, and say so, because
they are the literature for work that is open rather than absent — a gap named
in `docs/derivations.md` is easier to close with its reference already fixed.

Two sections are not roles. [The `qmeq-explainer`
note](#the-qmeq-explainer-note) maps the LaTeX labels the code cites to where
they live in that note, and [Inherited from QmeQ](#inherited-from-qmeq) records
the one thing this package must not take from the predecessor, and the one
convention of its that must not be re-derived.

**Adding one.** Import it into the `pynakes` stash under the same key, and
check that the DOI returns the *title you meant* — `verify --online` confirms
that a DOI's metadata is self-consistent, not that it is the right work, and a
DOI taken from a search result has already been wrong here once
(`derivations.md` §5.8). Give the equation or section number from a rendered
copy rather than by counting environments in the LaTeX source; `eqnarray`
numbers lines, not environments.

## Built into the kernels

The derivations this package transcribes or adapts. A citation from `src/`
points here, and the entry says which equation and what was changed on the way
in -- a local sign, a normalisation, an index mapping. Nothing in this group is
a check; these are the sources of the code.

### `LeijnseWegewijs2008`

M. Leijnse and M. R. Wegewijs, "Kinetic Equations for Transport Through
Single-Molecule Transistors," *Physical Review B* **78**, 235424 (2008).
[DOI](https://doi.org/10.1103/PhysRevB.78.235424) ·
[arXiv](https://arxiv.org/abs/0807.4027)

Used for the real-time diagrammatic notation and rules and the stationary
fourth-order kernel; see especially Eqs. (33)-(34) and (49). Equation (49)
fixes the free molecular resolvent used when eliminating non-diagonal
density-matrix elements. Cited in `src/qmeqng/rtd/first_order.py`, which
carries the cut rule and the weight placement, and in
`src/qmeqng/rtd/pole_integrals.py`.

### `Emary2009`

C. Emary, "Counting Statistics of Cotunneling Electrons," *Physical Review B*
**80**, 235306 (2009).
[DOI](https://doi.org/10.1103/PhysRevB.80.235306) ·
[arXiv](https://arxiv.org/abs/0902.3544)

Used for zero-frequency current cumulants from the counting-field kernel; see
especially Eqs. (40)-(41). The cumulants are implemented in
`src/qmeqng/observables.py`, which takes its formulas from the note's own
pole-expansion section rather than restating this one.

### `NathanRudner2020` and `NathanRudner2021Erratum`

F. Nathan and M. S. Rudner, *Physical Review B* **102**, 115109 (2020),
[DOI](https://doi.org/10.1103/PhysRevB.102.115109), and erratum,
*Physical Review B* **104**, 119901 (2021),
[DOI](https://doi.org/10.1103/PhysRevB.104.119901).

For the ULE shift use D7 with corrected D8, erratum Eq. (6):
`p=E_k-E_b, q=E_b'-E_k`. Both original restatements are misprinted.
`lindblad.py` contracts the empty lead spectrum for a lower intermediate
and the occupied spectrum for an upper one; direct-integral tests fix
this mapping independently of equal-argument and Hermiticity checks.

### `GergsEtAl2018`

N. M. Gergs, S. A. Bender, R. A. Duine, and D. Schuricht, "Spin Switching via
Quantum Dot Spin Valves," *Physical Review Letters* **120**, 017701 (2018).
[DOI](https://doi.org/10.1103/PhysRevLett.120.017701)

Not used by any kernel here, and kept because it is the literature for the
unequal-temperature work. Its Supplemental Material, Sec. I.B, gives a
contour-integration treatment of the fourth-order RTD energy integrals that does
*not* require equal temperatures: a flat band with a hard cutoff, one integral
closed by residues, and the remaining tanh-pole sum done numerically rather than
by an Ozaki approximation. It builds on the second-order expressions in the
Supplemental Material of N. M. Gergs, C. B. M. Horig, M. R. Wegewijs and
D. Schuricht, *Physical Review B* **91**, 201107(R) (2015), whose Sec. I B 3
states that its energy integrations are done analytically *for* `T_L = T_R`
while noting that this "presents no principal limitation of our method".

Neither paper is itself a closed-form unequal-temperature derivation -- the 2015
main text fixes `T_L = T_R`, and the 2018 setting is a spin valve with polarized
reservoirs. What they supply is the finite-cutoff contour route that survives
`T_L != T_R`, which is the route the note takes in
[explainer:sec:unequalT].

## Special functions and quadrature

Numerical methods rather than physics: how a function is evaluated, and what
convergence parameter that introduces. Both are cited from `specfunc.py` or the
integral modules, and both have a test that the parameter is a parameter.

### `Ozaki2007`

T. Ozaki, "Continued Fraction Representation of the Fermi-Dirac Function for
Large-Scale Electronic Structure Calculations," *Physical Review B* **75**,
035123 (2007).
[DOI](https://doi.org/10.1103/PhysRevB.75.035123)

Used for the continued-fraction pole expansion of the Fermi function, which
`rtd/pole_integrals.py` uses as **quadrature** rather than as a bandwidth: the
contour reach is a convergence parameter, and a test asserts that doubling it
does not move an observable.

### `KarraschMedenSchoenhammer2010`

C. Karrasch, V. Meden, and K. Schonhammer, "Finite-Temperature Linear
Conductance from the Matsubara Green's Function without Analytic Continuation to
the Real Axis," *Physical Review B* **82**, 125114 (2010).
[DOI](https://doi.org/10.1103/PhysRevB.82.125114) ·
[arXiv](https://arxiv.org/abs/1007.3403)

A simplified derivation of the Ozaki expansion and, more usefully here, its
convergence behaviour. The regulator construction is discussed where it is
compared against, in `tests/test_qmeq_crosscheck.py`; the Ozaki coefficients
themselves are in `src/qmeqng/specfunc.py`.

## Oracles: closed forms a test grades a number against

Published formulas this package must reproduce. Each entry names the equation,
the regime it holds in, and the test that evaluates it, because an oracle
quoted without its regime is a tolerance waiting to be widened. Between them
they cover the sector the two solvers do not: `qmeqng.negf` is exact and
stops at `U = 0`, QmeQ is interacting and is a second computation of the same
approximation.

### `MaianiEtAl2026`

A. Maiani, S. Wozny, J. C. Abadillo-Uriel, A. Cortijo, R. Aguado and
R. Seoane Souto, “Spin-selective tunneling in altermagnetic quantum dots.”
[arXiv:2611.41821v1](https://arxiv.org/abs/2611.41821v1)

`tests/test_altermagnetic_dot.py` checks three limits of the spin doublet:

- At equilibrium and zero bare splitting, Eqs. (S50)–(S54) give the transverse
  decay rate and precession frequency through second order in the contact
  width. The test extracts each quadratic coefficient from the RTD2 poles at
  two widths. The reference values come from the equations in the supplement.
- At zero interaction and zero splitting, Eq. (S57) gives the on-resonance
  transmission as a function of the angle between the contact polarizations.
- For the split doublet of Fig. 4, stationary charge balance gives four
  sequential current plateaus. The test resolves all four at conjugate gate
  voltages, including the zero-height step at a two-to-one rate ratio.

### `StoofNazarov1996` and `GurvitzPrager1996`

T. H. Stoof and Yu. V. Nazarov, *Physical Review B* **53**, 1050 (1996),
[DOI](https://doi.org/10.1103/PhysRevB.53.1050), and S. A. Gurvitz and
Ya. S. Prager, *Physical Review B* **53**, 15932 (1996),
[DOI](https://doi.org/10.1103/PhysRevB.53.15932).

Stoof--Nazarov Eq. (8) is the stationary current of a serial double dot at
large bias,
`I = T^2 Gamma_R / (T^2 (2 + Gamma_R/Gamma_L) + Gamma_R^2/4 + eps_0^2)`,
with `T` the interdot hopping and `eps_0` the detuning. `test_lindblad.py`
uses it as the one Lindblad oracle here that descends from neither this code
nor QmeQ, at asymmetric rates as well as symmetric ones — which is what fixes
the `2 + Gamma_R/Gamma_L` structure rather than the bare `3` of the symmetric
case. Gurvitz--Prager Eq. (46) is the spin-resolved counterpart and carries
`Gamma_R/(2 Gamma_L)` instead, a difference that paper attributes to the spin
sum; it does not apply to the spinless two-mode model used here.

The same tests show the ULE Lamb shift does not spoil that oracle: it
renormalises the one-electron block, and the same closed form is exact again
at the renormalised detuning and hopping.

### `SukhorukovBurkardLoss2001`

E. V. Sukhorukov, G. Burkard, and D. Loss, "Noise of a quantum dot system in
the cotunneling regime," *Physical Review B* **63**, 125315 (2001).
[DOI](https://doi.org/10.1103/PhysRevB.63.125315) ·
[arXiv](https://arxiv.org/abs/cond-mat/0010458)

Equation (12) is a non-equilibrium fluctuation--dissipation theorem for weak
cotunnelling,

    S(w, dmu) = (e / 2) sum_{+-} coth[(dmu +- w) / (2 k_B T)] I(dmu +- w),

which at zero frequency collapses to `S = e coth(dmu / 2 k_B T) I`. Its only
assumption is that the leads' particle numbers commute with everything but the
tunnelling, so it constrains the noise against the current at *any* dot
spectrum and *any* interaction strength, given that sequential tunnelling is
forbidden (`Delta_+- > 0`), that `k_B T << Delta_+-`, and that the tunnelling
is at its first non-vanishing order.

This package's noise is the second cumulant rate `d Var / dt`, which is the
paper's convention for `S`: both give `S = e I` in the Poissonian limit, where
the more common convention gives `2 e I`. Used in
`tests/test_analytic_oracles.py`, which measures the residual's *order* in the
coupling rather than tolerating it, because the theorem is itself a
leading-order statement.

### `KonigMartinek2003` and `BraunKonigMartinek2004`

J. König and J. Martinek, "Interaction-driven spin precession in quantum-dot
spin valves," *Physical Review Letters* **90**, 166602 (2003),
[DOI](https://doi.org/10.1103/PhysRevLett.90.166602) ·
[arXiv](https://arxiv.org/abs/cond-mat/0212253); and M. Braun, J. König, and
J. Martinek, "Theory of transport through quantum-dot spin valves in the
weak-coupling regime," *Physical Review B* **70**, 195345 (2004),
[DOI](https://doi.org/10.1103/PhysRevB.70.195345) ·
[arXiv](https://arxiv.org/abs/cond-mat/0404455).

Equation (7) of the Letter gives the precession angle of the spin accumulated
on a single interacting level between two ferromagnets,

    tan alpha(theta) = A cos(theta / 2) / [1 - f(eps) + f(eps + U)],
    A = (1 / pi) Re[psi(1/2 + i beta eps / 2 pi)
                    - psi(1/2 + i beta (eps + U) / 2 pi)],

with the tunnel Hamiltonian of its Eq. (1) and the conductance
`G ~ 1 - p^2 cos^2 alpha sin^2(theta / 2)` following it; the generalisation to
polarisation `p` is `tan alpha_p = p tan alpha_{p=1}`. The longer paper is the
same theory with the full first-order rate equations.

Three properties are why it is used here rather than any other first-order
closed form, and `tests/test_analytic_oracles.py` states each as its own
assertion. It is **interacting and degenerate at once** -- the effect exists
only because `f(eps)` and `f(eps + U)` differ, and its dot is a spin doublet --
which is the corner the exact reference (`U = 0`) and QmeQ (non-degenerate)
both miss. It is built from the **principal-value** part of the first-order
kernel and from nothing else: those digammas are this package's `phi`, and the
golden-rule rates enter only through the denominator. And the accumulated spin
`S_y = (eV / 4 k_B T) P_1 cos^2 alpha sin(theta / 2)` is **odd in the loop
phase** -- the four amplitudes enclose `theta` -- so its sign separates `g`
from `conj(g)` in a coupling entry, which is the one convention in
`qmeqng.system` that no rate, no sum rule and no gauge transformation can see.
`alpha` itself is even in `theta` and independent of `Gamma`, so it grades the
kernel free of the amplitude normalisation and of the bandwidth.

### `ElattariGurvitz2002`

B. Elattari and S. A. Gurvitz, "Shot noise in coupled dots and the 'fractional
charges'," *Physics Letters A* **292**, 289 (2002).
[DOI](https://doi.org/10.1016/S0375-9601(01)00802-7) ·
[arXiv](https://arxiv.org/abs/cond-mat/0103532)

Equations (13) and (14) are the stationary current and zero-frequency noise of
a serial double dot at large bias with the interdot Coulomb blockade, in closed
form in `Gamma_L`, `Gamma_R`, the interdot hopping and the detuning. The
current is the Stoof--Nazarov form of `StoofNazarov1996` written over a common
denominator -- multiplying that one's numerator and denominator by `4 Gamma_L`
gives this one exactly -- so this paper supplies the **second cumulant** of the
model whose first cumulant `tests/test_lindblad.py` already grades from
outside. Their `S(0) = 2 e I (1 - ...)` is the convention in which Poissonian
noise is `2 e I`, so this package's second cumulant is half of it.

That is worth a separate oracle because the noise is where this lineage's
silent errors live: an orientation invisible in every current was a factor of
ten in the noise (`derivations.md` §1.4).

### `AgarwallaSegal2017`

B. K. Agarwalla and D. Segal, "The Anderson impurity model out-of-equilibrium:
Assessing the accuracy of simulation techniques with an exact
current-occupation relation," *The Journal of Chemical Physics* **147**, 054104
(2017).
[DOI](https://doi.org/10.1063/1.4996562) ·
[arXiv](https://arxiv.org/abs/1704.00121)

Equation (19), `<I_L> = e Gamma <n_d>` as `mu_R -> -infinity`. It assumes
symmetric, energy-independent hybridisation and a unidirectional current, and
nothing whatever about the interaction -- not its strength, not its form, and
not that a perturbative expansion exists. So it is a constraint that needs no
oracle and survives exactly where this package has none.

At first order it is the golden rule and is empty; at second order it requires
the `Gamma^2` correction to the drain current to be `Gamma` times the `Gamma^2`
correction to the occupation, with none of its own.
`tests/test_analytic_oracles.py` measures the approach to the limit rather than
asserting a tolerance, and finds the residual falling as `Gamma / |mu_R|` --
one power of each. The `1/|mu_R|` is the algebraic tail of the cotunnelling
integrals, not the drain's Fermi function, which is exponentially small long
before it matters.

### `ThielmannEtAl2005`

A. Thielmann, M. H. Hettler, J. König, and G. Schön, "Cotunneling current and
shot noise in quantum dots," *Physical Review Letters* **95**, 146806 (2005).
[DOI](https://doi.org/10.1103/PhysRevLett.95.146806) ·
[arXiv](https://arxiv.org/abs/cond-mat/0501534)

Real-time diagrammatics at this package's own second order, with counting, on a
Zeeman-split Anderson dot. It is a second implementation rather than a closed
form, so it is QmeQ-class evidence in kind; it is used because the feature it
predicts is *qualitative* and therefore needs no tolerance to be wrong about.
Its Fig. 3 and the text around it: the Fano factor is super-Poissonian around
the spin-flip excitation energy `eps_co = eps_up - eps_dn`, where the blocked
level is populated by inelastic cotunnelling; it falls between `1/2` and `1`
once sequential tunnelling opens; the peak grows as `Gamma` falls; and second
order coincides with first only below `Gamma / k_B T ~ 5e-4`, because
second-order rates depend on energy algebraically where first-order ones are
exponentially suppressed. `tests/test_analytic_oracles.py` asserts each of
those four.

### `LeijnseFlensberg2012`

M. Leijnse and K. Flensberg, "Parity qubits and poor man's Majorana bound
states in double quantum dots," *Physical Review B* **86**, 134528 (2012).
[DOI](https://doi.org/10.1103/PhysRevB.86.134528) ·
[arXiv](https://arxiv.org/abs/1207.4299)

The two-site Kitaev chain, `H = eps_1 n_1 + eps_2 n_2 + t d_1^dag d_2 +
Delta d_1^dag d_2^dag + h.c.` (their Eq. 1). Eq. (4) gives the quasiparticle
energies; Eqs. (5) the sweet spot `t = Delta`, `eps = 0`, with two zero modes;
Eq. (7) the quadratic splitting `+-eps_1 eps_2 / 2 Delta` and Eq. (8) the linear
one `+-(|Delta| - |t|)`. Fig. 2 is the zero-temperature conductance of a single
normal lead on dot 1: a `2e^2/h` peak at the sweet spot that survives detuning
the probed dot and is cut by a dip when the far dot is detuned. Their `Delta`
multiplies `d_1^dag d_2^dag`, the opposite sign of `Dvir2023`'s, which is a
gauge choice. Tutorial 13 asserts the peak, the dip and both splittings.

### `Dvir2023`

T. Dvir, G. Wang, N. van Loo, C.-X. Liu, G. P. Mazur, A. Bordin, S. L. D. ten
Haaf, J.-Y. Wang, D. van Driel, F. Zatelli, X. Li, F. K. Malinowski, S.
Gazibegovic, G. Badawy, E. P. A. M. Bakkers, M. Wimmer, and L. P. Kouwenhoven,
"Realization of a minimal Kitaev chain in coupled quantum dots," *Nature*
**614**, 445 (2023).
[DOI](https://doi.org/10.1038/s41586-022-05585-1) ·
[arXiv](https://arxiv.org/abs/2206.08045)

The Methods state the model the theory panels use, and it is this package's
exact scattering matrix: `S = 1 - i W^dag (omega - H + i W W^dag / 2)^{-1} W`
with `W = diag(sqrt(Gamma), -sqrt(Gamma))`, `G_ab = delta_ab - |s_ee|^2 +
|s_he|^2`, thermally smeared by convolution with `-f'`, at `t = Delta = 12`,
`Gamma_L = Gamma_R = 4` ueV and 45 mK; the even-odd boundary is
`eps_L eps_R = t^2 - Delta^2`. Tutorial 13 reproduces Fig. 4a and the
zero-bias height at 45 mK, and checks the convolution against the derivative
of the finite-temperature NEGF current.

### `LiuWangDvirWimmer2022`

C.-X. Liu, G. Wang, T. Dvir, and M. Wimmer, "Tunable Superconducting Coupling
of Quantum Dots via Andreev Bound States in Semiconductor-Superconductor
Nanowires," *Physical Review Letters* **129**, 267701 (2022).
[DOI](https://doi.org/10.1103/PhysRevLett.129.267701) ·
[arXiv](https://arxiv.org/abs/2203.00107)

Cotunnelling and crossed Andreev reflection between two dots mediated by an
Andreev bound state, at second order (Eq. 4), and why pairing between equal
spins needs spin--orbit coupling (Eq. 7). Tutorial 13 grades the second-order
couplings `t = t_0^2 cos(theta) mu_A / E_A^2` and
`Delta = t_0^2 sin(theta) Delta_ind / E_A^2` of a spin rotation by `theta` per
bond against the ones read off the exact Green's function, and the sweet spot
`mu_A = Delta_ind tan(theta)`. In the arXiv source (v5), the main-text
expression for the equal-spin CAR factor with a Zeeman field prints
`(z^2 + 1 - delta^2)^2`; every other factor in it, and the supplement's version
of the same one, has the exponent `-2`, which the time-reversal limit requires.

### `Bordin2025`

A. Bordin, C.-X. Liu, T. Dvir, F. Zatelli, S. L. D. ten Haaf, D. van Driel, G.
Wang, N. van Loo, Y. Zhang, J. C. Wolff, T. Van Caekenberghe, G. Badawy, S.
Gazibegovic, E. P. A. M. Bakkers, M. Wimmer, L. P. Kouwenhoven, and G. P.
Mazur, "Enhanced Majorana stability in a three-site Kitaev chain," *Nature
Nanotechnology* **20**, 726 (2025).
[DOI](https://doi.org/10.1038/s41565-025-01894-4) ·
[arXiv](https://arxiv.org/abs/2402.19382)

The three-site chain, with a sweet spot on each bond (main text, Eq. 2), and
the splitting under a detuning of every level, `delta E_N = mu_N prod_{i<N}
mu_i / 2 t_i` (supplement, Eqs. 10-12): quadratic for two sites, cubic for
three. Tutorial 14 asserts both slopes and the three-site prefactor.

### `tenHaaf2025`

S. L. D. ten Haaf, Y. Zhang, Q. Wang, A. Bordin, C.-X. Liu, I. Kulesh, V. P. M.
Sietses, C. G. Prosko, D. Xiao, C. Thomas, M. J. Manfra, M. Wimmer, and S.
Goswami, "Observation of edge and bulk states in a three-site Kitaev chain,"
*Nature* **641**, 890 (2025).
[DOI](https://doi.org/10.1038/s41586-025-08892-5) ·
[arXiv](https://arxiv.org/abs/2410.00658)

A three-site chain with the phase difference between its two superconductors
controlled by a flux: zero modes on the end dots at `phi = 0`, and at
`phi = pi` four, among them one on the middle dot and one shared by the ends,
`chi_4 ~ t_2 gamma_1b - t_1 gamma_3b` (supplement, Eqs. S8-S13). Tutorial 14
uses their simulation parameters, `t_1 = Delta_1 = 20`, `t_2 = Delta_2 = 25`
ueV, and asserts the middle zero-bias peak at `pi` and the end peaks
`2 t_1^2 / (t_1^2 + t_2^2)` and `2 t_2^2 / (t_1^2 + t_2^2)` that the shared mode
leaves them.

## Exact constraints and bounds

Relations that constrain a result without predicting it: symmetries forced by
microreversibility, and inequalities that hold for a whole class of dynamics.
They need no reference implementation, they hold at arbitrary interaction
strength, and -- unlike everything above -- some of them expect a *different*
verdict from each method, which is what makes them tests of an order-by-order
construction rather than of one order twice.

### `DanonEtAl2020`

J. Danon, A. B. Hellenes, E. B. Hansen, L. Casparis, A. P. Higginbotham, and K.
Flensberg, "Nonlocal Conductance Spectroscopy of Andreev Bound States: Symmetry
Relations and BCS Charges," *Physical Review Letters* **124**, 036801 (2020).
[DOI](https://doi.org/10.1103/PhysRevLett.124.036801) ·
[arXiv](https://arxiv.org/abs/1905.05438)

Below the gap, with scattering amplitudes that do not depend on the bias, the
local and nonlocal conductances of one probe obey `G_LL(V) + G_LR(V) =
G_LL(-V) + G_LR(-V)` (their Eq. 7), `G_LR = dI_L / dV_R`. A non-interacting
device satisfies it exactly, so tutorial 13 checks it on the thermally smeared
conductance matrix, to `1e-8`.

### `Seja2016`

K. M. Seja, G. Kiršanskas, C. Timm, and A. Wacker, "Violation of Onsager's
Theorem in Approximate Master Equation Approaches," *Physical Review B* **94**,
165435 (2016).
[DOI](https://doi.org/10.1103/PhysRevB.94.165435) ·
[arXiv](https://arxiv.org/abs/1608.04094)

The prior art for the reciprocity checks, and it tests the same pair of
coefficients: `L_1 = T (dI/dDeltaT)` at `DeltaT = 0` against
`L_1' = (dE_dot/dV)` at `V = 0`, on a spin-polarized two-level dot between two
leads. The Pauli master equation satisfies the relation exactly; Redfield and
1vN violate it by 22% and 40% of `max L_1`, with `Delta/L` of order `Gamma`;
2vN is exact at `U = 0` and reaches 5% for `U > 0`.

Two things in it bear directly on `docs/derivations.md` §4.4. The violation is
traced to the **principal-value** terms — dropping the `-i Gamma / 2` pieces
takes Redfield and 1vN from 22-40% down to 3%, and the paper states the
violation "does not occur if the terms `-i Gamma / 2` are neglected". And it
finds the energy current more fragile than the particle current, which is what
this package measures too: ULE's flux-odd energy current is about a thousand
times its flux-odd charge current in relative terms.

There is no magnetic field, flux, or Casimir form anywhere in it: the relation
tested is the zero-field symmetric one. The reversed-flux form, and a violation
that survives with no principal-value content at all, are what
`tests/test_energy_transport.py` adds on top of it.

### `SaitoUtsumi2008`

K. Saito and Y. Utsumi, "Symmetry in full counting statistics, fluctuation
theorem, and relations among nonlinear transport coefficients in the presence
of a magnetic field," *Physical Review B* **78**, 115429 (2008).
[DOI](https://doi.org/10.1103/PhysRevB.78.115429) ·
[arXiv](https://arxiv.org/abs/0709.4128)

Equation (17) defines `L^{k1 k2}_{l1 l2}(B)` as the derivative of the current
cumulant `<<I_1^{k1} I_2^{k2}>>` with respect to the affinities
`A_j = beta (mu_j - mu)`, and `L_{...,+-} = L(B) +- L(-B)`. Microreversibility
then forces, at third order in the counting fields and affinities together,
Eqs. (24)-(27):

    L^{10}_{20,+} = L^{20}_{10,+}
    L^{11}_{01,+} = L^{10}_{02,+} = 2 L^{01}_{11,+} - L^{02}_{10,+}
    L^{20}_{01,-} = L^{01}_{20,-} + 2 L^{10}_{11,-}
    L^{10}_{20,-} = L^{20}_{10,-} / 3 = L^{30}_{00,-} / 6,   L^{30}_{00,+} = 0

They hold at arbitrary interaction strength and depend on nothing but
microreversibility. The first three need only the first and second cumulants
and are graded in `tests/test_fluctuation_relations.py`; the fourth needs the
equilibrium **third** cumulant, which `observables.cumulants` does not compute,
and is carried there as a declared gap rather than as an absence.

These are the continuation of the reciprocity work in
`tests/test_energy_transport.py` that does *not* collapse at first order. The
Onsager--Casimir check does collapse, because a non-degenerate first-order
stationary state comes back diagonal and cannot move under flux reversal;
Eq. (26) reaches the flux-odd sector through the *cumulants* instead, and
`RTD2` has flux-odd content where `RTD1` has none.

### `BaratoSeifert2015` and `DiTerlizziBaiesi2019`

A. C. Barato and U. Seifert, "Thermodynamic uncertainty relation for
biomolecular processes," *Physical Review Letters* **114**, 158101 (2015),
[DOI](https://doi.org/10.1103/PhysRevLett.114.158101) ·
[arXiv](https://arxiv.org/abs/1502.05944); and I. Di Terlizzi and M. Baiesi,
"Kinetic uncertainty relation," *Journal of Physics A* **52**, 02LT03 (2019),
[DOI](https://doi.org/10.1088/1751-8121/aaee34) ·
[arXiv](https://arxiv.org/abs/1809.06410).

The two bounds on the precision of a current in a Markov jump process,

    S / I^2 >= 2 / sigma        (thermodynamic, by the entropy production)
    S / I^2 >= 1 / K            (kinetic, by the dynamical activity)

with `sigma` the entropy production rate and `K = sum_n p_n Gamma_n` the mean
number of jumps per unit time. They are the only checks here whose *expected
verdict differs between the orders being compared*, which is what a test of an
order-by-order construction wants: a secular GKLS generator is a genuine Markov
jump process and must satisfy both identically, while `RTD1`'s second cumulant
carries a non-Markovian memory term and `RTD2` is not a jump process at all.
`tests/test_uncertainty_relations.py` separates those three cases and records
where each bound saturates -- the thermodynamic one at linear response, the
kinetic one at a symmetric large-bias resonant level.

At uniform temperature `sigma` needs no energy current at all:
`sigma = (1/T) sum_alpha mu_alpha I_alpha`, because `sum_alpha J_E^alpha = 0`
in a stationary state. Taking it that way keeps the bounds independent of the
energy machinery and turns the agreement between the two routes into its own
check, which the same file asserts at both orders.

### `BrandnerSaito2025`

K. Brandner and K. Saito, "Thermodynamic uncertainty relations for coherent
transport," *Physical Review Letters* **135**, 046302 (2025).
[DOI](https://doi.org/10.1103/6nww-8wcp) ·
[arXiv](https://arxiv.org/abs/2502.07917)

Equation (1) restates the classical bound as `Q_cl = sigma S / (2 k_B J^2) >= 1`
and Eq. (2) gives the coherent-transport replacement,

    Q_qu = (S_alpha / J_alpha) sinh[sigma / (2 k_B J_alpha)] >= 1,

for non-interacting fermionic coherent conductors with time-reversal-symmetric
microdynamics, at any geometry and any chemical or thermal bias. Since
`sinh(x) >= x`, `Q_qu >= Q_cl` identically: the quantum bound is the *weaker*
one, and it is the one that survives where fermionic energy filtering and Pauli
blocking suppress the fluctuations enough to break the classical relation.
Saturation needs a narrow boxcar transmission, which the paper reaches with a
long chain of dots.

Graded in `validation/negf/test_uncertainty_bounds.py`, against the exact
scattering solution rather than against a kernel, because that is the setting
the bound is derived for. `Q_cl < 1` has not been reached in the single-level
and serial-double-dot families searched there, so the quantum bound is not yet
independent of the classical one in this repository; that is recorded as an
expected failure rather than left to be rediscovered.

### `PrechPottsLandi2025`

K. Prech, P. P. Potts, and G. T. Landi, "Role of quantum coherence in kinetic
uncertainty relations," *Physical Review Letters* **134**, 020401 (2025).
[DOI](https://doi.org/10.1103/PhysRevLett.134.020401) ·
[arXiv](https://arxiv.org/abs/2407.14147)

Not used by any check here, and kept because it is the literature for the
kinetic bound's quantum side: the classical KUR can be violated by coherent
dynamics, and which violations appear depends on how the master equation is
unravelled -- quantum jumps versus continuous diffusive measurement. That
matters for what `tests/test_uncertainty_relations.py` may claim about `RTD2`,
whose rates are not jump rates and for which the dynamical activity is not
defined at all.

## Validity, and what each approximation costs

Works that bound what a closure can be right about. Nothing here is graded
against; each is the reason a caveat in `docs/derivations.md` is a property of
the approximation rather than of this implementation of it.

### `TupkaryEtAl2022`

D. Tupkary, A. Dhar, M. Kulkarni, and A. Purkayastha, "Fundamental Limitations
in Lindblad Descriptions of Systems Weakly Coupled to Baths," *Physical Review
A* **105**, 032208 (2022).
[DOI](https://doi.org/10.1103/PhysRevA.105.032208) ·
[arXiv](https://arxiv.org/abs/2105.12091)

Imposing GKLS form on the leading-order Redfield generator forces either broken
thermalisation or inaccurate coherences in the energy eigenbasis, and those
inaccurate coherences break local conservation laws in the steady state. This
is the general statement of which ULE's behaviour in `docs/derivations.md` §4.4
is one instance, and it is why that behaviour is a property of the closure
rather than of any one implementation of it — two independent ones agree on it
to `5e-15`.

### `NathanRudner2024`

F. Nathan and M. S. Rudner, "Quantifying the Accuracy of Steady States Obtained
from the Universal Lindblad Equation," *Physical Review B* **109**, 205140
(2024).
[DOI](https://doi.org/10.1103/PhysRevB.109.205140) ·
[arXiv](https://arxiv.org/abs/2206.02917)

ULE steady-state expectation values are accurate to corrections linear in
`Gamma`, but a nonequilibrium current is itself linear in `Gamma`, so its
*relative* deviation generically stays finite as the coupling goes to zero. The
remedy is to compute the observable in the memory-dressed frame,
`O' = V^{-1 dagger}[O]` with `V^{-1} = 1 - dV + O((Gamma tau)^2)`, which gives

    `| <O'>_ULE - <O>_exact | <= C_O Gamma tau | <O'>_ULE |`,

with `C_O` finite as `Gamma -> 0` including for currents that vanish with
`Gamma`. **This package computes the bare, undressed current**, which is the
standing caveat on every ULE number in `docs/derivations.md` §4.4.

It does not change the conclusion in §4.4, and that is worth stating here
rather than leaving to be rediscovered: the correction is `O(Gamma tau)`
relative, which is the size of a first-order kernel's own error bar, while the
quantity it would repair — the flux-odd current — is five times smaller than
that bar. The paper's appendix nevertheless gives the transformation in the
energy eigenbasis as
`dV[rho] = sum_{mnkl} [X_mn, rho X_kl^dagger] c_{mn;kl} + h.c.` with
`c_{mn;kl} = 2 pi gamma int dq g(q) [g(q) - g(q + w_mn - w_kl)] /
[(w_mn - w_kl)(q - w_mn - i0^+)]`, `X_mn = |m><m| X |n><n|` — a four-index sum
over eigenstates and one `q` integral per Bohr-frequency difference, which the
Fock spaces here are small enough to carry. Two gaps would have to be closed
first, and the paper closes neither: it develops the dressing for bosonic baths
and for *system* observables, whereas what is wanted here is the fermionic
multi-lead case and a **lead** current, which is a superoperator trace rather
than `Tr[rho O]`. An implementation would be a derivation in its own right and
would need its own oracle. There is no Onsager, Casimir, or magnetic-field
content in the paper.

## The `qmeq-explainer` note

The derivations of record for this package's kernels live in a separate note,
`qmeq-explainer` (a sibling checkout, `main.tex` compiled from
`sections/*.tex`), not reproduced here. Code cites it by **LaTeX label**, in
the form `[explainer:<label>]`, for example `[explainer:eq:Wfinal]` or
`[explainer:sec:rtdrules]`.

Citations use labels rather than equation or section numbers because numbers
drift: adding a section, equation, or figure anywhere earlier in the note
renumbers everything after it, silently turning a correct citation into a
wrong one, while a `\label{...}` is stable under exactly that kind of edit.
`tests/test_citations.py` extracts every `[explainer:<label>]` citation from
`src/` and `docs/` and fails the build if the label is not defined in the
note, so a citation cannot rot silently even though the note itself is not
built or checked here.

The table below has one row per section file in the note (`\input` order from
`main.tex`), naming the part it belongs to, its section title, and every
label the file defines. `eq:` labels are grouped onto one line per file rather
than given a row each, since some files define dozens of them.

| File | Part | Section (`\label`) | Labels defined |
| --- | --- | --- | --- |
| `01_model.tex` | Foundations | The model and its notation (`sec:model`) | `sec:model`, `sec:named`, `sec:audit`; eq: `eq:H`, `eq:Hleads`, `eq:continuum`, `eq:HT`, `eq:Dc`, `eq:channelresolved`, `eq:M`, `eq:Gamma`, `eq:L0`, `eq:phifuncs`, `eq:fbfuncs`, `eq:phiD`, `eq:Lambda`, `eq:goldencheck`, `eq:trescale` |
| `02_exact.tex` | Foundations | The exact starting point: Nakajima--Zwanzig (`sec:exact`) | `sec:exact`, `sec:exactelim`, `sec:partial`; eq: `eq:init`, `eq:proj`, `eq:propi`, `eq:propii`, `eq:propiii`, `eq:NZ`, `eq:Sigmaz`, `eq:stat`, `eq:tracepres`, `eq:rhon`, `eq:Kexact`, `eq:slowfast`, `eq:rhof`, `eq:Kpartial`, `eq:K2` |
| `03_keldysh.tex` | Foundations | The Keldysh contour and the two ways to organise it (`sec:keldysh`) | `sec:keldysh`, `sec:dictionary`, `sec:wick`, `sec:twoways`; eq: `eq:contourexp`, `eq:dictionary`, `eq:leadcontraction`, `eq:tunnelse`, `eq:transposed` |
| `04_observables.tex` | Foundations | Observables and counting statistics (`sec:obs`) | `sec:obs`, `sec:counted`, `sec:tilt`, `sec:genfunc`, `sec:poleexpansion`, `sec:orderleak`, `sec:largedev`; eq: `eq:XA`, `eq:Ndef`, `eq:noninvasive`, `eq:resolved`, `eq:resolvedprops`, `eq:blockchain`, `eq:tiltdef`, `eq:kweight`, `eq:tilt`, `eq:Zdef`, `eq:cumulants`, `eq:longtime`, `eq:cgfrate`, `eq:lamexp`, `eq:polecond`, `eq:leftnull`, `eq:current`, `eq:rho1`, `eq:noise`, `eq:crossnoise`, `eq:tracepreservingerror`, `eq:errorleak`, `eq:errorleakorders`, `eq:matchedorders`, `eq:Ialpha`, `eq:currentunfold`, `eq:currentrate`, `eq:Ispin`, `eq:Sdefs`, `eq:lambdas`, `eq:gc`, `eq:decoupled`, `eq:darkorbital` |
| `05_redfield.tex` | Second-order generators | The Born--Markov (Bloch--Redfield) generator (`sec:redfield`) | `sec:redfield`, `sec:rates`, `sec:HLScheck`, `sec:bandwidth`, `sec:redfieldsummary`; eq: `eq:born`, `eq:arith`, `eq:sandwichfull`, `eq:samesideX`, `eq:samesidesplit`, `eq:HLS`, `eq:tildeid`, `eq:pt2`, `eq:pt2result`, `eq:identitycollapse`, `eq:redfieldgen`, `eq:redfieldcross`, `eq:weights` |
| `06_closures.tex` | Second-order generators | Closing the generator: GKLS form, Davies, and the ULE (`sec:closures`) | `sec:closures`, `sec:gkls`, `sec:davies`, `sec:ule`, `sec:threelamb`, `sec:sidebyside`; eq: `eq:gklsform`, `eq:davies`, `eq:geom`, `eq:Jin`, `eq:Jout`, `eq:ule`, `eq:uleparams`, `eq:geomgap`, `eq:lambdavies`, `eq:lambredfield`, `eq:lambule`, `eq:lamuleclosed` |
| `07_lindblad.tex` | Second-order generators | The kernel implemented here (`sec:lindblad`) | `sec:lindblad`, `sec:lindbladcount`, `sec:whatthiskernelis`; eq: `eq:gksl`, `eq:lindbladstat`, `eq:tiltedgksl` |
| `08_rtd_rules.tex` | The real-time diagrammatic kernel | Real-time diagrammatics: the expansion and its rules (`sec:rtdrules`) | `sec:rtdrules`, `fig:contour`, `sec:rules`, `sec:outerflip`; eq: `eq:geoseries`, `eq:Sigseries`, `eq:resolvent`, `eq:cutsdirect`, `eq:cutsexchange`, `eq:fourpartners` |
| `09_rtd_first.tex` | The real-time diagrammatic kernel | First order: two vertices (`sec:rtdfirst`) | `sec:rtdfirst`, `sec:Wdnnd`, `sec:firstoperator`, `sec:cutplacement`, `sec:Wnn`, `sec:unification`; eq: `eq:blockone`, `eq:cutweight`, `eq:etasum`, `eq:W1`, `eq:uxy`, `eq:Wdn_e`, `eq:Wdn_h`, `eq:Wnd_e`, `eq:Wnd_h`, `eq:Wdn_sameside`, `eq:Wnd_sameside`, `eq:cutdiag`, `eq:firstoperator`, `eq:zetadef`, `eq:vertexz`, `eq:vertexdz`, `eq:dressedform`, `eq:dressedfails`, `eq:Wnn` |
| `10_rtd_second.tex` | The real-time diagrammatic kernel | Second order: four vertices (`sec:rtdsecond`) | `sec:rtdsecond`, `fig:topologies`, `sec:reduction`, `sec:W2def`, `sec:W2example`; eq: `eq:doubleint`, `eq:labelset`, `eq:inversionmap`, `eq:inversionaction`, `eq:inversionlaplace`, `eq:inversionpartner`, `eq:inversionderivative`, `eq:inversioncollapse`, `eq:cutenergies`, `eq:cutlabels`, `eq:Adir`, `eq:Aexc`, `eq:diagramvalue`, `eq:diagramimag`, `eq:W2insert`, `eq:rowlabels`, `eq:processID`, `eq:Wfinal`, `eq:examplelabels`, `eq:examplepath`, `eq:examplechannels`, `eq:examplecuts`, `eq:exampleamp`, `eq:exampleargs`, `eq:examplevalue` |
| `11_coherences.tex` | The real-time diagrammatic kernel | The coherence block (`sec:coherences`) | `sec:coherences`, `sec:cohdz`; eq: `eq:bareres`, `eq:rhonimpl`, `eq:cohterm`, `eq:gapcondition`, `eq:obs_rtd`, `eq:cohdz`, `eq:cohdzimpl` |
| `12_rtdcount.tex` | The real-time diagrammatic kernel | Counting fields in the diagrammatic kernel (`sec:rtdcount`) | `sec:rtdcount`; eq: `eq:linetransfer`, `eq:zorientation`, `eq:noiseimpl`, `eq:Icheck` |
| `13_unequalT.tex` | The real-time diagrammatic kernel | Unequal lead temperatures (`sec:unequalT`) | `sec:unequalT`, `sec:masterint`, `sec:dTsafe`, `sec:dTbreaks`, `sec:Icomplex`, `sec:periods`, `fig:poles`, `sec:Pclosed`, `sec:complete`, `sec:branchplace`, `sec:crossedmaster`, `sec:dTderiv`, `sec:specialisation`, `sec:unequalexample`; eq: `eq:master`, `eq:Icomplex`, `eq:commensurate`, `eq:Pdef`, `eq:Pclosed`, `eq:Sdef`, `eq:Sdeg`, `eq:MQPL`, `eq:Ldef`, `eq:Qdef`, `eq:Qsum`, `eq:Qtail`, `eq:Qtailshift`, `eq:Mminusclosed`, `eq:lowerline`, `eq:branchplace`, `eq:designchoice`, `eq:masterX`, `eq:crossedreduction`, `eq:crosseddivided`, `eq:crossedcutofffree`, `eq:dI`, `eq:dTdegen`, `eq:dTdegenderiv`, `eq:specialisation`, `eq:imagpart`, `eq:Mminus`, `eq:diagramcompact`, `eq:polecutoff`, `eq:branchjump`, `eq:unequaldiagram`, `eq:unequalexamplevalue` |
| `14_heat.tex` | The real-time diagrammatic kernel | Energy and heat transport (`sec:heat`) | `sec:heat`, `sec:heatmoments`, `sec:heatfirst`, `sec:heatfirstnoise`, `sec:heatsecond`, `sec:heatsecondnoise`, `sec:heatcontactnoise`; eq: `eq:heatweights`, `eq:momentinsert`, `eq:mom0`, `eq:mom1`, `eq:mom2`, `eq:heatfirstweight`, `eq:heatfirstcurrent`, `eq:heatvertexweight`, `eq:heatfirsttilt`, `eq:eigencumulants`, `eq:pinnedmoments`, `eq:fdtheat`, `eq:leadenergycurrent`, `eq:energycommutator`, `eq:energyward`, `eq:deviceenergykernel`, `eq:contactoperator`, `eq:contactlangreth`, `eq:contactphi`, `eq:contactphidifference`, `eq:contactcomplex`, `eq:energysplit`, `eq:deviceenergytilt`, `eq:contactcoefficients`, `eq:contactsource`, `eq:compositeline`, `eq:spikefractions`, `eq:contactmarkov`, `eq:contactmoments`, `eq:freecontactnoise`, `eq:contactmemoryresolvents`, `eq:contactmemoryintegral`, `eq:contactmemory`, `eq:contactmemorysingle` |
| `15_order3.tex` | The real-time diagrammatic kernel | Third order (`sec:order3`) | `sec:order3`, `fig:order3`; eq: `eq:K3`, `eq:rhon3` |
| `16_superconducting.tex` | Superconducting leads | Superconducting leads (`sec:superconducting`) | `sec:superconducting`, `sec:bcsgenerator`; eq: `eq:HBCS`, `eq:paritysectors`, `eq:bcsdos`, `eq:bcscontraction`, `eq:bcsfirstoperator`, `eq:bcsweights`, `eq:bcsspinsplit`, `eq:bcslinetransfer`, `eq:bcsenergyconstant`, `eq:largegap` |
| `17_limits.tex` | Validity, limits, and status | Exact limits and external checks (`sec:limits`) | `sec:limits`, `sec:measuredorders`, `sec:gapmeasured`, `sec:thermo`, `sec:beyond`, `sec:crosschecks`; eq: `eq:transmissionsumrule`, `eq:gapmeasured`, `eq:tur`, `eq:kur` |
| `18_assumptions.tex` | Validity, limits, and status | Assumptions (`sec:assumptions`) | `sec:assumptions` |
| `19_status.tex` | Validity, limits, and status | Status (`sec:status`) | `sec:status`, `sec:established` |
| `A_toolbox.tex` | Appendices | Lead correlators and the digamma principal value (`app:toolbox`) | `app:toolbox`, `sec:pvintegral`, `sec:fermicauchy`, `sec:bosetrick`; eq: `eq:Cplus`, `eq:Cminus`, `eq:halfline`, `eq:Phiplus`, `eq:Phiminus`, `eq:Phinorm`, `eq:Idef`, `eq:PVresult`, `eq:PVhole`, `eq:fermicauchy`, `eq:fermiresolvent`, `eq:bosetrick` |
| `B_secondorder.tex` | Appendices | Second-order closed forms and their degenerate limits (`app:secondorder`) | `app:secondorder`, `sec:closedforms`, `sec:degenerate`, `sec:degeneratenear`; eq: `eq:directclosed`, `eq:exchangeclosed`, `eq:Ddeg1`, `eq:Ddeg2`, `eq:Ddeg3`, `eq:Xdeg1`, `eq:Xdeg2`, `eq:Xdeg3`, `eq:dualsafe` |
| `C_negf.tex` | Appendices | Nonequilibrium Green's functions (`app:negf`) | `app:negf`, `sec:negfcontour`, `sec:negfself`, `sec:negfdyson`, `sec:negfcurrent`, `sec:negflehmann`, `sec:negfclosed`, `sec:negffcs`, `sec:negfnambu`; eq: `eq:negfwidth`, `eq:negfidentities`, `eq:correlationmatrix`, `eq:langreth`, `eq:leadlocal`, `eq:negfselfenergy`, `eq:negfdyson`, `eq:keldysh`, `eq:negfnoninteracting`, `eq:gaussianstate`, `eq:meirwingreen`, `eq:landauer`, `eq:fisherlee`, `eq:lehmann`, `eq:lehmannM`, `eq:lehmanncurrent`, `eq:sylvestercorrelation`, `eq:closedcurrents`, `eq:matrixdigamma`, `eq:llk`, `eq:buttikernoise`, `eq:bdg`, `eq:phsymmetry`, `eq:nambuamplitude`, `eq:fehfh`, `eq:nambunormal`, `eq:bcslocal`, `eq:bcsself`, `eq:largegapderived`, `eq:nambucurrent`, `eq:andreevcurrent`, `eq:nambufcs`, `eq:andreevfcs`, `eq:nambufullS` |
| `D_heatmoments.tex` | Appendices | Moments of energy-counted diagrams (`app:heatmoments`) | `app:heatmoments`, `sec:heatreduced`; eq: `eq:Mprime`, `eq:Mw1`, `eq:Mw2`, `eq:Mw1sq`, `eq:reduced`, `eq:Mprimeminus`, `eq:Qprimecutoff`, `eq:Mprimecutoff` |
| `E_bcstoolbox.tex` | Appendices | Lead integrals for a superconducting lead (`app:bcstoolbox`) | `app:bcstoolbox`, `sec:bcsreduction`, `sec:bcszeroT`, `sec:bcsfiniteT`, `sec:bcslimits`; eq: `eq:bcsG`, `eq:bcsphiK`, `eq:bcsreduction`, `eq:bcsgconst`, `eq:bcsparity`, `eq:bcsFzero`, `eq:bcsmatsubara`, `eq:bcshybrid`, `eq:bcslowT`, `eq:bcspoisson`, `eq:bcssmallgap`, `eq:bcsedge`, `eq:bcsderivative` |

`main.tex` itself defines the five part labels (`part:found`, `part:gen`,
`part:rtd`, `part:sc`, `part:valid`) used in the "Part" column above; it defines
no `eq:`/`sec:` labels of its own and is not cited by any `[explainer:...]` tag
in this codebase.

## Inherited from QmeQ

The master-equation kernels in qmeqng are separate implementations of the
transport equations. The normal-state NEGF reference originated in QmeQ's test
suite. The QmeQ comparison adapters and their dependency requirements are
described in the [validation guide][validation].

[validation]: https://github.com/maiani/qmeqng/blob/main/validation/NOTE.md

One page of QmeQ's is worth knowing about precisely because it is not here.
Its RTD conventions page derives the bare-resolvent orientation from the free
molecular line and reaches the sign that [derivations.md](derivations.md) §1.4
finds to be wrong -- invisible in every current, because trace preservation
protects it, and a factor of ten in the noise. A persuasive derivation of the
wrong convention is how that sign comes back, so re-deriving the orientation
from that page is the specific mistake to avoid.
