# References

This is a **stable-key list**: each heading below is a key that source
comments and docstrings cite and that must not be renumbered or reused for a
different work once it appears in the tree. It has two parts. [External
literature](#external-literature) carries the works the kernels are built from,
including two that no code cites yet and that are kept because they are the
literature for work that is open rather than absent.
[The `qmeq-explainer` note](#the-qmeq-explainer-note) maps the LaTeX labels the
code cites to where they live in that note, and
[Inherited from QmeQ](#inherited-from-qmeq) records what came across from the
predecessor and what became of it.

## External literature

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

## Special functions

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
|---|---|---|---|
| `01_model.tex` | Foundations | The model, and the notation that makes the rest mechanical (`sec:model`) | `sec:model`, `sec:named`, `sec:audit`; eq: `eq:H`, `eq:Hleads`, `eq:continuum`, `eq:HT`, `eq:Dc`, `eq:M`, `eq:Gamma`, `eq:L0`, `eq:phifuncs`, `eq:fbfuncs`, `eq:Lambda`, `eq:goldencheck`, `eq:trescale` |
| `02_exact.tex` | Foundations | The exact starting point: Nakajima--Zwanzig (`sec:exact`) | `sec:exact`, `sec:exactelim`, `sec:partial`; eq: `eq:init`, `eq:proj`, `eq:propi`, `eq:propii`, `eq:propiii`, `eq:NZ`, `eq:Sigmaz`, `eq:stat`, `eq:tracepres`, `eq:rhon`, `eq:Kexact`, `eq:slowfast`, `eq:rhof`, `eq:Kpartial`, `eq:K2` |
| `03_keldysh.tex` | Foundations | The Keldysh contour, and the two ways to organise it (`sec:keldysh`) | `sec:keldysh`, `sec:dictionary`, `sec:wick`, `sec:twoways`; eq: `eq:contourexp`, `eq:dictionary`, `eq:leadcontraction`, `eq:tunnelse`, `eq:transposed`, `eq:meirwingreen` |
| `04_observables.tex` | Foundations | Observables and counting statistics (`sec:obs`) | `sec:obs`, `sec:counted`, `sec:tilt`, `sec:genfunc`, `sec:poleexpansion`, `sec:orderleak`, `sec:largedev`; eq: `eq:XA`, `eq:Ndef`, `eq:noninvasive`, `eq:resolved`, `eq:resolvedprops`, `eq:blockchain`, `eq:tiltdef`, `eq:kweight`, `eq:tilt`, `eq:Zdef`, `eq:cumulants`, `eq:longtime`, `eq:cgfrate`, `eq:lamexp`, `eq:polecond`, `eq:leftnull`, `eq:current`, `eq:rho1`, `eq:noise`, `eq:crossnoise`, `eq:tracepreservingerror`, `eq:errorleak`, `eq:errorleakorders`, `eq:matchedorders`, `eq:Ialpha`, `eq:currentunfold`, `eq:currentrate`, `eq:Ispin`, `eq:Sdefs`, `eq:fdt`, `eq:ldp`, `eq:legendre`, `eq:gc`, `eq:decoupled`, `eq:darkorbital` |
| `05_redfield.tex` | Second-order generators | The Born--Markov (Bloch--Redfield) generator (`sec:redfield`) | `sec:redfield`, `sec:rates`, `sec:HLScheck`, `sec:bandwidth`, `sec:redfieldsummary`; eq: `eq:born`, `eq:arith`, `eq:HLS`, `eq:tildeid`, `eq:pt2`, `eq:pt2result`, `eq:identitycollapse`, `eq:redfieldgen`, `eq:weights` |
| `06_closures.tex` | Second-order generators | Closing the generator: GKLS form, Davies, and the ULE (`sec:closures`) | `sec:closures`, `sec:gkls`, `sec:davies`, `sec:redfieldclosure`, `sec:geo`, `sec:ule`, `sec:threelamb`, `sec:sidebyside`; eq: `eq:gklsform`, `eq:davies`, `eq:geom`, `eq:Jin`, `eq:Jout`, `eq:ule`, `eq:uleparams`, `eq:lambdavies`, `eq:lambredfield`, `eq:lambule`, `eq:lamuleclosed` |
| `07_lindblad.tex` | Second-order generators | The kernel implemented here (`sec:lindblad`) | `sec:lindblad`, `sec:hybrid`, `sec:lindbladcount`, `sec:whatthiskernelis`; eq: `eq:gksl`, `eq:lindbladstat`, `eq:tiltedgksl` |
| `08_rtd_rules.tex` | The real-time diagrammatic kernel | Real-time diagrammatics: the expansion and its rules (`sec:rtdrules`) | `sec:rtdrules`, `fig:contour`, `sec:rules`, `sec:outerflip`; eq: `eq:geoseries`, `eq:Sigseries`, `eq:resolvent`, `eq:cutsdirect`, `eq:cutsexchange`, `eq:fourpartners` |
| `09_rtd_first.tex` | The real-time diagrammatic kernel | First order: two vertices (`sec:rtdfirst`) | `sec:rtdfirst`, `sec:Wdnnd`, `sec:Wnn`, `sec:firstoperator`, `sec:cutplacement`, `sec:unification`; eq: `eq:blockone`, `eq:cutweight`, `eq:cutdiag`, `eq:uxy`, `eq:etasum`, `eq:W1`, `eq:Wdn_e`, `eq:Wdn_h`, `eq:Wdn_sameside`, `eq:Wnd_e`, `eq:Wnd_h`, `eq:Wnd_sameside`, `eq:Wnn`, `eq:firstoperator`, `eq:dressedform`, `eq:dressedfails`, `eq:vertexz`, `eq:vertexdz` |
| `10_rtd_second.tex` | The real-time diagrammatic kernel | Second order: four vertices (`sec:rtdsecond`) | `sec:rtdsecond`, `fig:topologies`, `sec:reduction`, `sec:W2def`; eq: `eq:doubleint`, `eq:labelset`, `eq:inversionmap`, `eq:inversionaction`, `eq:inversionlaplace`, `eq:inversionpartner`, `eq:inversionderivative`, `eq:inversioncollapse`, `eq:cutenergies`, `eq:cutlabels`, `eq:Adir`, `eq:Aexc`, `eq:diagramvalue`, `eq:diagramimag`, `eq:W2insert`, `eq:rowlabels`, `eq:processID`, `eq:Wfinal`, `eq:linetransfer2` |
| `11_coherences.tex` | The real-time diagrammatic kernel | The coherence block (`sec:coherences`) | `sec:coherences`, `sec:cohdz`; eq: `eq:bareres`, `eq:rhonimpl`, `eq:cohterm`, `eq:gapcondition`, `eq:obs_rtd`, `eq:cohdz`, `eq:blockdz` |
| `12_rtdcount.tex` | The real-time diagrammatic kernel | Counting fields in the diagrammatic kernel (`sec:rtdcount`) | `sec:rtdcount`; eq: `eq:linetransfer`, `eq:zorientation`, `eq:noiseimpl`, `eq:Icheck` |
| `13_unequalT.tex` | The real-time diagrammatic kernel | Unequal lead temperatures (`sec:unequalT`) | `sec:unequalT`, `sec:masterint`, `sec:dTsafe`, `sec:dTbreaks`, `sec:Icomplex`, `sec:periods`, `fig:poles`, `sec:Pclosed`, `sec:complete`, `sec:branchplace`, `sec:crossedmaster`, `sec:dTderiv`, `sec:specialisation`; eq: `eq:master`, `eq:Icomplex`, `eq:commensurate`, `eq:Pdef`, `eq:Pclosed`, `eq:Sdef`, `eq:Sdeg`, `eq:MQPL`, `eq:Ldef`, `eq:Qdef`, `eq:Qsum`, `eq:Mminus`, `eq:Mminusclosed`, `eq:lowerline`, `eq:branchplace`, `eq:masterX`, `eq:crossedreduction`, `eq:crosseddivided`, `eq:crossedcutofffree`, `eq:dI`, `eq:dS`, `eq:dTdegen`, `eq:specialisation`, `eq:imagpart`, `eq:diagramcompact`, `eq:branchjump`, `eq:polecutoff`, `eq:designchoice` |
| `14_heat.tex` | The real-time diagrammatic kernel | Energy and heat transport (`sec:heat`) | `sec:heat`, `sec:heatfirst`; eq: `eq:heatweights`, `eq:momentinsert`, `eq:heatfirstweight`, `eq:heatfirstcurrent`, `eq:mom0`, `eq:mom1`, `eq:mom2`, `eq:Mprime`, `eq:Mw1`, `eq:Mw2`, `eq:Mw1sq`, `eq:reduced` |
| `15_order3.tex` | The real-time diagrammatic kernel | Third order (`sec:order3`) | `sec:order3`, `fig:order3`; eq: `eq:K3`, `eq:rhon3` |
| `16_limits.tex` | Validity, limits, and what comes next | Exact limits, and what the kernels are measured against (`sec:limits`) | `sec:limits`, `sec:measuredorders`, `sec:gapmeasured`, `sec:thermo`, `sec:beyond`, `sec:crosschecks`; eq: `eq:landauer`, `eq:transmissionsumrule`, `eq:gapmeasured`, `eq:tur` |
| `17_assumptions.tex` | Validity, limits, and what comes next | The assumptions, and what each one costs (`sec:assumptions`) | `sec:assumptions` |
| `18_superconducting.tex` | Validity, limits, and what comes next | Superconducting leads: what breaks, and what survives (`sec:superconducting`) | `sec:superconducting`; eq: `eq:HBCS`, `eq:paritysectors`, `eq:largegap` |
| `19_status.tex` | Validity, limits, and what comes next | Status, and what an implementation needs (`sec:status`) | `sec:status`, `sec:corrections` |
| `A_toolbox.tex` | Appendices | Lead correlators and the digamma principal value (`app:toolbox`) | `app:toolbox`, `sec:pvintegral`, `sec:bosetrick`; eq: `eq:Cplus`, `eq:Cminus`, `eq:halfline`, `eq:Phiplus`, `eq:Phiminus`, `eq:Idef`, `eq:PVresult`, `eq:PVhole`, `eq:bosetrick` |
| `B_secondorder.tex` | Appendices | Second-order closed forms and their degenerate limits (`app:secondorder`) | `app:secondorder`, `sec:closedforms`, `sec:degenerate`; eq: `eq:directclosed`, `eq:exchangeclosed`, `eq:Ddeg1`, `eq:Ddeg2`, `eq:Ddeg3`, `eq:Xdeg1`, `eq:Xdeg2`, `eq:Xdeg3` |

`main.tex` itself defines the four part labels (`part:found`, `part:gen`,
`part:rtd`, `part:valid`) used in the "Part" column above; it defines no
`eq:`/`sec:` labels of its own and is not cited by any `[explainer:...]` tag
in this codebase.

## Inherited from QmeQ

This package is a successor to QmeQ in intent, not a fork. QmeQ's solver --
`qmeq/approach/`, `qmeq/specfunc/`, `qmeq/builder/` -- was never copied and
should not be: importing those kernels would entangle a rewrite with the code
whose conventions are the thing being reconsidered. QmeQ stays on the other
side of a comparison, in `validation/`. It is BSD-2-Clause, and the notice is
retained in [licences](../licenses/QMEQ-LICENSE.md).

Fourteen of QmeQ's documentation pages were copied across at the start, for the
conventions and pitfalls they record, and all fourteen are now gone -- absorbed,
or found to document something this package does not have. The two entries above
are what survived of its bibliography. The rest:

* **the density-matrix layout, state indexing, and typing conventions.** The
  packed real `phi0` vector, the four `indexing` modes, and the class hierarchy
  that made the type unions necessary. All three are decisions taken the other
  way here, and [api.md](api.md) says so under "What QmeQ does that we do not".
* **the RTD kernel conventions.** Dropped deliberately rather than for tidiness:
  that page derives the bare-resolvent orientation from the free molecular line,
  and reaches the sign that [derivations.md](derivations.md) §1.4 found to be
  wrong -- invisible in every current, because trace preservation protects it,
  and a factor of ten in the noise. A persuasive derivation of the wrong
  convention, filed beside the corrected one, is how it comes back.
* **the performance analysis.** QmeQ's profiling concluded that the loops were
  right and the answer was Cython. The architecture here concluded the opposite:
  assemble the diagram set as data and evaluate whole columns. `AGENTS.md`
  owns the topic with current numbers, and two contradictory performance
  doctrines in one repository is worse than one.
* **the approach catalogue and the theory pages.** The catalogue became
  [methods.md](methods.md), written for the five methods that exist here rather
  than the eight that exist there. The Lamb shift is derived in the note
  [explainer:sec:threelamb]. The transport-options page is entirely `dband`,
  `itype` and `principal_part`: these kernels are cutoff-free, so the topic does
  not exist.
* **QmeQ's own TODO and changelog.** What transfers is the *class* of bug, and
  that is recorded first-hand in [derivations.md](derivations.md) for this
  lineage, with the executable check that settles each one.
