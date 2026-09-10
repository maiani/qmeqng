# References

This is a **stable-key list**: each heading below is a key that source
comments and docstrings cite and that must not be renumbered or reused for a
different work once it appears in the tree. It has two parts. [External
literature](#external-literature) carries entries inherited from QmeQ's own
`REFERENCES.md`, pruned to the ones this project's code or docs actually cite
-- see [docs/from-qmeq/REFERENCES.md](from-qmeq/REFERENCES.md) for the full
inherited list, including entries not (yet) used here.
[The `qmeq-explainer` note](#the-qmeq-explainer-note) maps the LaTeX labels
the code cites to where they live in that note.

## External literature

### `LeijnseWegewijs2008`

M. Leijnse and M. R. Wegewijs, "Kinetic Equations for Transport Through
Single-Molecule Transistors," *Physical Review B* **78**, 235424 (2008).
[DOI](https://doi.org/10.1103/PhysRevB.78.235424) ·
[arXiv](https://arxiv.org/abs/0807.4027)

Used for the real-time diagrammatic notation and rules and the stationary
fourth-order kernel; see especially Eqs. (33)-(34) and (49). Equation (49)
fixes the free molecular resolvent used when eliminating non-diagonal
density-matrix elements. Cited in `src/qmeqng/rtd_legacy.py` and
`src/qmeqng/rtd/pole_integrals.py`.

### `Emary2009`

C. Emary, "Counting Statistics of Cotunneling Electrons," *Physical Review B*
**80**, 235306 (2009).
[DOI](https://doi.org/10.1103/PhysRevB.80.235306) ·
[arXiv](https://arxiv.org/abs/0902.3544)

Used for zero-frequency current cumulants from the counting-field kernel; see
especially Eqs. (40)-(41). Cited in `src/qmeqng/rtd_legacy.py`.

## Special functions

### `Ozaki2007`

T. Ozaki, "Continued Fraction Representation of the Fermi-Dirac Function for
Large-Scale Electronic Structure Calculations," *Physical Review B* **75**,
035123 (2007).
[DOI](https://doi.org/10.1103/PhysRevB.75.035123)

Used for the continued-fraction pole expansion of the Fermi function. Cited in
`src/qmeqng/specfunc.py` and `src/qmeqng/rtd_legacy.py`.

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
| `03_observables.tex` | Foundations | Observables and counting statistics (`sec:obs`) | `sec:obs`, `sec:counted`, `sec:tilt`, `sec:genfunc`, `sec:poleexpansion`, `sec:largedev`; eq: `eq:XA`, `eq:Ndef`, `eq:noninvasive`, `eq:resolved`, `eq:resolvedprops`, `eq:blockchain`, `eq:tiltdef`, `eq:kweight`, `eq:tilt`, `eq:Zdef`, `eq:cumulants`, `eq:longtime`, `eq:cgfrate`, `eq:lamexp`, `eq:polecond`, `eq:leftnull`, `eq:current`, `eq:rho1`, `eq:noise`, `eq:crossnoise`, `eq:Ialpha`, `eq:currentunfold`, `eq:currentrate`, `eq:Ispin`, `eq:Sdefs`, `eq:fdt`, `eq:ldp`, `eq:legendre`, `eq:gc`, `eq:decoupled`, `eq:darkorbital` |
| `04_redfield.tex` | Second-order generators | The Born--Markov (Bloch--Redfield) generator (`sec:redfield`) | `sec:redfield`, `sec:rates`, `sec:HLScheck`, `sec:bandwidth`, `sec:redfieldsummary`; eq: `eq:born`, `eq:arith`, `eq:HLS`, `eq:tildeid`, `eq:pt2`, `eq:pt2result`, `eq:identitycollapse`, `eq:redfieldgen`, `eq:weights` |
| `05_closures.tex` | Second-order generators | Closing the generator: GKLS form, Davies, and the ULE (`sec:closures`) | `sec:closures`, `sec:gkls`, `sec:davies`, `sec:redfieldclosure`, `sec:geo`, `sec:ule`, `sec:threelamb`, `sec:sidebyside`; eq: `eq:gklsform`, `eq:davies`, `eq:geom`, `eq:Jin`, `eq:Jout`, `eq:ule`, `eq:uleparams`, `eq:lambdavies`, `eq:lambredfield`, `eq:lambule` |
| `06_lindblad.tex` | Second-order generators | The kernel implemented here (`sec:lindblad`) | `sec:lindblad`, `sec:hybrid`, `sec:lindbladcount`, `sec:whatthiskernelis`; eq: `eq:gksl`, `eq:lindbladstat`, `eq:tiltedgksl` |
| `07_rtd_rules.tex` | The real-time diagrammatic kernel | Real-time diagrammatics: the expansion and its rules (`sec:rtdrules`) | `sec:rtdrules`, `sec:rules`, `sec:outerflip`, `fig:contour`; eq: `eq:geoseries`, `eq:Sigseries`, `eq:resolvent`, `eq:cutsdirect`, `eq:cutsexchange`, `eq:fourpartners` |
| `08_rtd_first.tex` | The real-time diagrammatic kernel | First order: two vertices (`sec:rtdfirst`) | `sec:rtdfirst`; eq: `eq:blockone`, `eq:etasum`, `eq:W1`, `eq:Wdn_e`, `eq:Wdn_h`, `eq:Wdn_sameside` |
| `09_rtd_second.tex` | The real-time diagrammatic kernel | Second order: four vertices (`sec:rtdsecond`) | `sec:rtdsecond`, `sec:reduction`, `sec:W2def`, `fig:topologies`; eq: `eq:doubleint`, `eq:labelset`, `eq:cutenergies`, `eq:Adir`, `eq:Aexc`, `eq:diagramvalue`, `eq:W2insert`, `eq:processID`, `eq:Wfinal` |
| `10_coherences.tex` | The real-time diagrammatic kernel | The coherence block (`sec:coherences`) | `sec:coherences`, `sec:cohdz`; eq: `eq:bareres`, `eq:rhonimpl`, `eq:cohterm`, `eq:gapcondition`, `eq:obs_rtd`, `eq:cohdz`, `eq:blockdz` |
| `11_rtdcount.tex` | The real-time diagrammatic kernel | Counting fields in the diagrammatic kernel (`sec:rtdcount`) | `sec:rtdcount`; eq: `eq:linetransfer`, `eq:zorientation`, `eq:noiseimpl`, `eq:Icheck` |
| `12_unequalT.tex` | The real-time diagrammatic kernel | Unequal lead temperatures (`sec:unequalT`) | `sec:unequalT`, `sec:masterint`, `sec:dTsafe`, `sec:dTbreaks`, `sec:Icomplex`, `sec:periods`, `sec:Pclosed`, `sec:complete`, `sec:dTderiv`, `fig:poles`; eq: `eq:master`, `eq:Icomplex`, `eq:commensurate`, `eq:Pdef`, `eq:Pclosed`, `eq:Sdef`, `eq:Sdeg`, `eq:MQPL`, `eq:Ldef`, `eq:Qdef`, `eq:Qsum`, `eq:dI`, `eq:dS`, `eq:dTdegen`, `eq:designchoice` |
| `13_heat.tex` | The real-time diagrammatic kernel | Energy and heat transport (`sec:heat`) | `sec:heat`; eq: `eq:heatweights`, `eq:momentinsert`, `eq:mom0`, `eq:mom1`, `eq:mom2`, `eq:Mprime`, `eq:Mw1`, `eq:Mw2`, `eq:Mw1sq`, `eq:reduced` |
| `14_order3.tex` | The real-time diagrammatic kernel | Third order (`sec:order3`) | `sec:order3`, `fig:order3`; eq: `eq:K3`, `eq:rhon3` |
| `15_assumptions.tex` | Validity and status | The assumptions, and what each one costs (`sec:assumptions`) | `sec:assumptions` |
| `16_status.tex` | Validity and status | Status, and what an implementation needs (`sec:status`) | `sec:status` |
| `A_toolbox.tex` | Appendices | Lead correlators and the digamma principal value (`app:toolbox`) | `app:toolbox`, `sec:pvintegral`, `sec:bosetrick`; eq: `eq:Cplus`, `eq:Cminus`, `eq:halfline`, `eq:Phiplus`, `eq:Phiminus`, `eq:Idef`, `eq:PVresult`, `eq:PVhole`, `eq:bosetrick` |
| `B_secondorder.tex` | Appendices | Second-order closed forms and their degenerate limits (`app:secondorder`) | `app:secondorder`, `sec:closedforms`, `sec:degenerate`; eq: `eq:directclosed`, `eq:exchangeclosed`, `eq:Ddeg1`, `eq:Ddeg2`, `eq:Ddeg3`, `eq:Xdeg1`, `eq:Xdeg2` |

`main.tex` itself defines the four part labels (`part:found`, `part:gen`,
`part:rtd`, `part:valid`) used in the "Part" column above; it defines no
`eq:`/`sec:` labels of its own and is not cited by any `[explainer:...]` tag
in this codebase.
