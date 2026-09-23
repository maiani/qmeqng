# Superconducting leads: literature survey

A temporary working document for step 3 of `AGENTS.md` ("What is open"). It
records a literature survey and is not a plan of record. Delete it once the
references the work depends on are in `docs/references.md` and what it settled
is in the code, the tests and `docs/derivations.md`.

The references are a pynakes library in `bibliography/superconducting/`
(gitignored, 116 entries, 105 with arXiv LaTeX sources under
`superconducting.files/`). The appendix below is generated from it, so its DOIs
and arXiv ids are the ones pynakes resolved. A ✓ after an arXiv id means the
source is on disk. None of these keys is cited from the tree; a reference the
work comes to depend on is added to `docs/references.md` first, then imported
into `bibliography/references.bib` under the same key.

## How much of this is checked

Three grades are used below, and they are not interchangeable:

- **[source]**: read in the arXiv LaTeX in `superconducting.files/`.
- **[derived]**: derived during the survey, not found in a paper. It is an
  oracle to be re-derived before use, not a citation.
- **[reported]**: stated by a survey agent from the paper; not yet read here.

## Conventions settled from the sources

**The large-gap pairing term.** Both conventions in the literature describe the
same physics; they differ only in how `Γ` is defined.

- Convention A, `Γ_η = 2πρ_η|V_η|²`, with pairing
  `−½ Σ_η Γ_η (e^{iΦ_η} d↑† d↓† + h.c.)`. [source]:
  GovernalePalaKoenig2008 (through the zeroth-order isospin field
  `B_x = 2Γ_S cos(Φ/2)` for two leads at `±Φ/2`), EldridgePalaGovernaleKoenig2010,
  BraggioGovernalePalaKoenig2011, MengFlorensSimon2009. This is the explainer's
  `[explainer:eq:largegap]`.
- Convention B, `Γ_η = πρ_η|V_η|²`, with pairing `Σ_η Γ_η e^{iΦ_η}` and no ½:
  RozhkovArovas2000, TanakaKawakamiOguri2007, OguriTanakaHewson2004,
  OguriTanakaBauer2013 [reported]. `Γ_B = Γ_A / 2`. The overall sign of the
  pairing term differs between papers and is a gauge choice, `Φ → Φ + π`.

**Finite bandwidth is physics, not convention.** In MengFlorensSimon2009
[source] the induced pairing is `Γ (2/π) arctan(D/Δ) cos(φ/2)`; the usual
atomic limit takes `D → ∞` before `Δ → ∞`. A lead with a finite `D` must carry
the factor.

**Pairing between orbitals.** [derived] With one contact point, a
superconductor couples to a single dot mode `D_σ = Σ_α V_α d_ασ`, so its
large-gap pairing is rank one, `−(Γ/2)(D↑† D↓† + h.c.)`. This gives the local
terms and a crossed term
`−(√(Γ_SL Γ_SR)/2)(d_{R↑}† d_{L↓}† − d_{R↓}† d_{L↑}† + h.c.)`.
EldridgePalaGovernaleKoenig2010 [source] prints the crossed term with `+`. Their
double dot has no interdot hopping, so `d_R → −d_R` makes that a gauge choice
there. It is not one for a generic dot with hopping, which should use the rank-one
form. The conjugation of `V_α` in `D_σ` must be audited against the package's
own amplitude convention, `t = M/√(2π)` on `d†`.

**Spin–orbit at large gap.** [derived] A spin-dependent tunnelling phase
`V_σ ∝ e^{±iθ}` cancels in the singlet pairing `∝ V↑V↓`. So the Andreev-spin-qubit
splitting cannot come from a single-orbital large-gap model. It needs finite `Δ`
or several orbitals, as in Bargerbos2023 and PadurariuNazarov2010 [reported].

## Oracles, in the order worth building them

1. **Exact `U = 0`, `Δ = ∞` Nambu Landauer current.** [derived, twice
   independently, and reduced to Beenakker1992's conductance and
   OguriTanakaBauer2013 at `U = 0`] In Convention A with `ξ = ε`,
   `R_A(ω) = (Γ_N² Γ_S² / 4) / |(ω + iΓ_N/2)² − ε² − Γ_S²/4|²`,
   `I = (2e/h) ∫ dω R_A(ω) [f(ω − eV) − f(ω + eV)]`. The phase drops out and
   `I(−V) = −I(V)`. Expanding in `Γ_N` gives first- and second-order targets.
   At infinite bias the current is odd in `Γ_N`, so its `O(Γ_N²)` term is
   exactly zero.
2. **Exact `U = 0`, `Δ = ∞`, infinite-bias CGF.** [derived; quadrature-checked]
   The `(1/2π) ∫ dω ln[1 + R_A(e^{2iλ} − 1)]` form: Muzykantskii–Khmelnitskii
   structure, odd in `Γ_N`. It reduces to item 3 as `Γ_N → 0`.
3. **Braggio high-bias CGF, interacting, first order in `Γ_N`.** [source]
   `S_hb = tΓ_N[√((δ² + Γ_S² e^{−2iχ}) / (δ² + Γ_S²)) − 1]`, with
   `δ = 2ε + U`, `2ε_A = √(δ² + Γ_S²)`, valid for `|δ| < √(U² − Γ_S²)`. The
   Fano factor crosses from 1 on resonance to 2 off it. The paper also has an
   intermediate-bias CGF and a regime with coherences.
4. **Structural identities.** [derived] With one superconducting lead nothing
   depends on its phase. The particle–hole map gives
   `I(V, ξ) = −I(−V, −ξ)`. With two leads at symmetric coupling, phase `φ` is one
   lead of strength `Γ_S cos(φ/2)`. In equilibrium the pseudo-spin fixes
   `(ρ_DD − ρ_00) / 2|⟨d↓d↑⟩| = ξ / |Δ_d|`; the `T = 0` form is
   OguriTanakaBauer2013 [reported].
5. **Atomic limit.** [derived, consistent with MengFlorensSimon2009 source]
   Singlets `E_± = ξ ± √(ξ² + Γ_φ²)`, doublet `ε`, doublet ground state iff
   `U/2 > √(ξ² + Γ_φ²)`; the Josephson current from `∂F/∂φ`.
6. **Walldorf Cooper-pair-splitter closed forms.** [reported]
   WalldorfBrangePadurariuFlindt2020: mean current and zero-frequency Fano
   matrix at `U → ∞` and infinite drain bias, with `γ_L ≠ γ_R` and an
   elastic-cotunnelling term.
7. **Hybrid TUR.** [reported] `(F/2) sinh(eV / k_B T) ≥ 1` in two-terminal
   large-gap N–S, never violated (MayoSobrinoFazioTaddeiGovernale2026,
   SobrinoTaddeiFazioGovernale2026). The normal quantum TUR *is* violated at
   `U = 0`; that is a regression-style control. ManzanoLopez2023 has a KUR
   violation.

Cross-implementation checks rather than oracles:
- FuttererSwiebodzinskiGovernaleKoenig2013, second order in `Γ_N` plus `1/Δ` at
  large gap, graded against NRG;
- PicoCortesPlateroDonariniGrifoni2024, second order at finite `Δ`;
- PfallerDonariniGrifoni2013, first order at finite `Δ` with the BCS density
  of states;
- KampSothmann2019, phase-dependent heat at finite `Δ`.

## Architecture points the literature settles

- **Counting in the large-gap limit needs no field on the superconductor**
  [source: BraggioGovernalePalaKoenig2011]. Counting sits on the normal leads,
  and the `2e` weight `e^{−2iχ}` emerges from two normal-lead tunnellings
  through the `|0⟩`–`|D⟩` coherence. The superconducting current follows from
  conservation. So the existing transfer-vector machinery covers step 4 of
  `[explainer:sec:superconducting]` at large gap unchanged.
- **At finite gap, anomalous lines need their own counting rule.** None was
  found in the literature. The survey's proposal [derived, unchecked]: a
  same-branch anomalous line transfers ±1 and an opposite-branch one 0, the
  reverse of a normal line, so an Andreev event totals `e^{±2iχ_S}`. It must
  reproduce item 3 counted on the normal side.
- **Transfers larger than two occur.** SollerKomnik2014EPL [reported] finds
  `4e` terms at order `Γ_N²` with `U ≠ 0`. Nothing may assume `|q| ≤ 2`.
- **Parity-sector layout has no general precedent.** The literature keeps U(1)
  broken with a mean-field phase and stores `P_0^D` coherences, or carries
  Cooper-pair-number labels (GovernalePalaKoenig2008 [source];
  SieglPicoCortesGrifoni2023). The rule that only elements with
  `Σn = 2(N_{χ2} − N_{χ1})` couple is the nearest general statement.
- **Heat into the superconductor vanishes at large gap**
  (HusseinGovernaleKohlerBelzigGiazottoBraggio2019 [reported]), so energy
  balance runs over the normal leads with `μ_S = 0` as reference.

## Andreev qubits

The quantum-dot Andreev spin qubit literature (Bargerbos2022, Bargerbos2023,
PitaVidal2023, IlicinZitko2026, PavesicZitko2024) is the natural application of
a finite-gap solver. The large-gap pair qubit, the even sector
`{|0⟩, |↑↓⟩}`, is available as soon as step 3's large-gap term is. Rate
equations for parity switching (Olivares2014, ZazunovBrunettiLevyYeyatiEgger2014,
Ackermann2023) are for non-interacting weak links; no master-equation benchmark
was found for poisoning of an interacting dot by a normal lead.

## Known defects in individual sources

- SollerKomnik2011EPJD [reported]: the printed sub-gap CGF may contain one
  Andreev direction only, and its determinant may omit the diagonal
  superconducting self-energy. Re-derive before use.

## Open questions the survey left

- **The counting rule for anomalous lines at finite gap.** No source found; the
  survey's proposal above is unchecked.
- **A general parity-sector kernel layout** for an arbitrary Fock space. No
  source found.
- **Second order in `Γ_N` at large gap, interacting.** No closed form found;
  FuttererSwiebodzinskiGovernaleKoenig2013 is a cross-implementation check,
  not an oracle. Whether the infinite-bias current stays odd in `Γ_N` at
  `U ≠ 0` is unchecked.
- **Second order at finite gap.** Nothing grades such a kernel against an exact
  solution. PicoCortesPlateroDonariniGrifoni2024 is the external comparison,
  and what it was itself checked against is unread.
- **The exchange fluctuation theorem with `μ_S` as reference.** Not stated for
  this model in any paper found. The affinity assignment (`β_α μ_α` per
  electron, `2β_α μ_α` per local Andreev pair, `β_L μ_L + β_R μ_R` for crossed
  Andreev reflection) is the survey's synthesis. ZhangQuan2021 treats a Kitaev
  chain; EspositoHarbolaMukamel2009 and SaitoUtsumi2008 are general.
- **No thermoelectric response with one normal lead at large gap.** Inferred
  by the survey, not sourced; ArracheaEtAl2025 is the likely place to confirm.
- **Poisoning of an interacting dot by a normal lead.** No master-equation
  benchmark found; the parity rate equations are for non-interacting weak
  links.
- **Finite-gap formulas** (the `U = 0` bound-state condition and the sub-gap
  self-energy) are the survey's derivations with signs still to fix.
- **Not read:** the normalisation in AffleckCauxZagoskin2000, the order in `Γ`
  of HiltscherGovernaleKoenig2012, the decoherence model in the supplement of
  Hays2021.

## Tooling found along the way

- pynakes 0.6.1: `ref import` by arXiv id fails with HTTP 406 for every id and
  spelling, while `curl` gets 200 from the same API. DOI imports work; the
  four preprints without a DOI were added with `ref add` from their arXiv API
  records.
- pynakes 0.6.1: the arXiv source of EspositoHarbolaMukamel2009 is reported as
  "not a readable tar archive", probably a single gzipped `.tex`.

## References

### Real-time diagrammatics and master equations, large gap

| key | reference | DOI | arXiv |
|---|---|---|---|
| `GovernalePalaKoenig2008` | Governale, Pala, König, *Real-time diagrammatic approach to transport through interacting quantum dots with normal and superconducting leads*, Physical Review B 77 (2008) | 10.1103/PhysRevB.77.134513 | 0802.1078 ✓ |
| `GovernalePalaKoenig2008Erratum` | Governale, Pala, König, *Erratum: Real-time diagrammatic approach to transport through interacting quantum dots with normal and superconducting leads [Phys. Rev. B<b>77</b>, 134513 (2008)]*, Physical Review B 78 (2008) | 10.1103/PhysRevB.78.069902 | — |
| `PalaGovernaleKoenig2007` | Pala, Governale, König, *Nonequilibrium Josephson and Andreev current through interacting quantum dots*, New Journal of Physics 9 (2007) | 10.1088/1367-2630/9/8/278 | 0704.0204 ✓ |
| `EldridgePalaGovernaleKoenig2010` | Eldridge, Pala, Governale, König, *Superconducting proximity effect in interacting double-dot systems*, Physical Review B 82 (2010) | 10.1103/PhysRevB.82.184507 | 1006.1790 ✓ |
| `BraggioGovernalePalaKoenig2011` | Braggio, Governale, Pala, König, *Superconducting proximity effect in interacting quantum dots revealed by shot noise*, Solid State Communications 151 (2011) | 10.1016/j.ssc.2010.10.043 | 1002.4629 ✓ |
| `FuttererSwiebodzinskiGovernaleKoenig2013` | Futterer, Swiebodzinski, Governale, König, *Renormalization effects in interacting quantum dots coupled to superconducting leads*, Physical Review B 87 (2013) | 10.1103/PhysRevB.87.014509 | 1210.2267 ✓ |
| `HiltscherGovernaleKoenig2012` | Hiltscher, Governale, König, *ac Josephson transport through interacting quantum dots*, Physical Review B 86 (2012) | 10.1103/PhysRevB.86.235427 | 1208.1843 ✓ |
| `SothmannFuttererGovernaleKoenig2010` | Sothmann, Futterer, Governale, König, *Probing the exchange field of a quantum-dot spin valve by a superconducting lead*, Physical Review B 82 (2010) | 10.1103/PhysRevB.82.094514 | 1006.1976 ✓ |
| `WeissKoenig2017` | Weiss, König, *Odd-triplet superconductivity in single-level quantum dots*, Physical Review B 96 (2017) | 10.1103/PhysRevB.96.064529 | 1707.01791 ✓ |
| `FuttererGovernalePalaKoenig2009` | Futterer, Governale, Pala, König, *Nonlocal Andreev transport through an interacting quantum dot*, Physical Review B 79 (2009) | 10.1103/PhysRevB.79.054505 | 0806.0237 ✓ |
| `FuttererGovernaleKoenig2010` | Futterer, Governale, König, *Generation of pure spin currents by superconducting proximity effect in quantum dots*, EPL (Europhysics Letters) 91 (2010) | 10.1209/0295-5075/91/47004 | 1005.5043 ✓ |
| `HusseinJaurigueGovernaleBraggio2016` | Hussein, Jaurigue, Governale, Braggio, *Double quantum dot Cooper-pair splitter at finite couplings*, Physical Review B 94 (2016) | 10.1103/PhysRevB.94.235134 | 1608.00504 ✓ |
| `HusseinBraggioGovernale2017` | Hussein, Braggio, Governale, *Entanglement‐symmetry control in a quantum‐dot Cooper‐pair splitter*, physica status solidi (b) 254 (2017) | 10.1002/pssb.201600603 | 1609.01902 ✓ |
| `DrosteSplettstoesserGovernale2015` | Droste, Splettstoesser, Governale, *Finite-frequency noise in a quantum dot with normal and superconducting leads*, Physical Review B 91 (2015) | 10.1103/PhysRevB.91.125401 | 1410.6694 ✓ |
| `RajabiPoeltlGovernale2013` | Rajabi, Pöltl, Governale, *Waiting Time Distributions for the Transport through a Quantum-Dot Tunnel Coupled to One Normal and One Superconducting Lead*, Physical Review Letters 111 (2013) | 10.1103/PhysRevLett.111.067002 | 1304.4301 ✓ |
| `HeckschenSothmann2022` | Heckschen, Sothmann, *Pair-amplitude dynamics in strongly coupled superconductor–quantum dot hybrids*, Physical Review B 105 (2022) | 10.1103/PhysRevB.105.045420 | 2110.10100 ✓ |
| `KampSothmann2021` | Kamp, Sothmann, *Higgs-like pair amplitude dynamics in superconductor–quantum-dot hybrids*, Physical Review B 103 (2021) | 10.1103/PhysRevB.103.045414 | 2010.00535 ✓ |
| `SobrinoTaddeiFazioGovernale2026` | Sobrino, Taddei, Fazio, Governale, *Current precision in interacting hybrid normal-superconducting systems*, Physical Review B 113 (2026) | 10.1103/g1z3-m73v | 2602.06781 ✓ |
| `OrtmannsWegewijsSplettstoesser2023` | Ortmanns, Wegewijs, Splettstoesser, *Solution of master equations by fermionic-duality: Time-dependent charge and heat currents through an interacting quantum dot proximized by a superconductor*, SciPost Physics 14 (2023) | 10.21468/SciPostPhys.14.5.095 | 2210.04973 ✓ |
| `OrtmannsSplettstoesserWegewijs2023` | Ortmanns, Splettstoesser, Wegewijs, *Transient transport spectroscopy of an interacting quantum dot proximized by a superconductor: Charge and heat currents after a switch*, Physical Review B 108 (2023) | 10.1103/PhysRevB.108.085426 | 2304.14893 ✓ |
| `SauretFeinbergMartin2004` | Sauret, Feinberg, Martin, *Quantum master equations for the superconductor–quantum dot entangler*, Physical Review B 70 (2004) | 10.1103/PhysRevB.70.245313 | cond-mat/0402416 ✓ |
| `WalldorfBrangePadurariuFlindt2020` | Walldorf, Brange, Padurariu, Flindt, *Noise and full counting statistics of a Cooper pair splitter*, Physical Review B 101 (2020) | 10.1103/PhysRevB.101.205422 | 2003.08710 ✓ |

### Finite gap, cotunnelling and other master equations

| key | reference | DOI | arXiv |
|---|---|---|---|
| `PicoCortesPlateroDonariniGrifoni2024` | Picó-Cortés, Platero, Donarini, Grifoni, *Nonequilibrium cotunneling in quantum dot Josephson junctions*, Physical Review B 110 (2024) | 10.1103/PhysRevB.110.125418 | 2406.06170 ✓ |
| `SieglPicoCortesGrifoni2023` | Siegl, Picó-Cortés, Grifoni, *Particle conserving approach to ac-dc driven interacting quantum dots with superconducting leads*, Physical Review B 107 (2023) | 10.1103/PhysRevB.107.115405 | 2205.13936 ✓ |
| `PfallerDonariniGrifoni2013` | Pfaller, Donarini, Grifoni, *Subgap features due to quasiparticle tunneling in quantum dots coupled to superconducting leads*, Physical Review B 87 (2013) | 10.1103/PhysRevB.87.155439 | 1208.6168 ✓ |
| `KosovProsenZunkovic2013` | Kosov, Prosen, Žunkovič, *A Markovian kinetic equation approach to electron transport through a quantum dot coupled to superconducting leads*, Journal of Physics: Condensed Matter 25 (2013) | 10.1088/0953-8984/25/7/075702 | 1206.3450 ✓ |
| `KampSothmann2019` | Kamp, Sothmann, *Phase-dependent heat and charge transport through superconductor–quantum dot hybrids*, Physical Review B 99 (2019) | 10.1103/PhysRevB.99.045428 | 1809.09428 ✓ |

### The large-gap and atomic limits, Andreev bound states, 0-pi

| key | reference | DOI | arXiv |
|---|---|---|---|
| `RozhkovArovas1999` | Rozhkov, Arovas, *Josephson Coupling through a Magnetic Impurity*, Physical Review Letters 82 (1999) | 10.1103/PhysRevLett.82.2788 | cond-mat/9812085 ✓ |
| `RozhkovArovas2000` | Rozhkov, Arovas, *Interacting-impurity Josephson junction: Variational wave functions and slave-boson mean-field theory*, Physical Review B 62 (2000) | 10.1103/PhysRevB.62.6687 | cond-mat/0001062 ✓ |
| `AffleckCauxZagoskin2000` | Affleck, Caux, Zagoskin, *Andreev scattering and Josephson current in a one-dimensional electron liquid*, Physical Review B 62 (2000) | 10.1103/PhysRevB.62.1433 | cond-mat/0001375 ✓ |
| `TanakaKawakamiOguri2007` | Tanaka, Kawakami, Oguri, *Numerical Renormalization Group Approach to a Quantum Dot Coupled to Normal and Superconducting Leads*, Journal of the Physical Society of Japan 76 (2007) | 10.1143/JPSJ.76.074701 | cond-mat/0701570 ✓ |
| `OguriTanakaHewson2004` | Oguri, Tanaka, C. Hewson, *Quantum Phase Transition in a Minimal Model for the Kondo Effect in a Josephson Junction*, Journal of the Physical Society of Japan 73 (2004) | 10.1143/JPSJ.73.2494 | cond-mat/0406298 ✓ |
| `OguriTanakaBauer2013` | Oguri, Tanaka, Bauer, *Interplay between Kondo and Andreev-Josephson effects in a quantum dot coupled to one normal and two superconducting leads*, Physical Review B 87 (2013) | 10.1103/PhysRevB.87.075432 | 1210.3260 ✓ |
| `OguriHashimotoTeratani2026` | Akira Oguri, Masashi Hashimoto, Yoshimichi Teratani, *Three-body Fermi-liquid corrections for Andreev transport through quantum dots*, Phys. Rev. B 113, 235416 (2026) (2026) | 10.1103/ll4l-hxsl | 2602.12578 ✓ |
| `MengFlorensSimon2009` | Meng, Florens, Simon, *Self-consistent description of Andreev bound states in Josephson quantum dot devices*, Physical Review B 79 (2009) | 10.1103/PhysRevB.79.224521 | 0902.1111 ✓ |
| `VecinoMartinRoderoLevyYeyati2003` | Vecino, Martín-Rodero, Yeyati, *Josephson current through a correlated quantum level: Andreev states and<mml:math xmlns:mml=“http://www.w3.org/1998/Math/MathML” display=“inline”><mml:mi>π</mml:mi></mml:math>junction behavior*, Physical Review B 68 (2003) | 10.1103/PhysRevB.68.035105 | cond-mat/0212375 ✓ |
| `BauerOguriHewson2007` | Bauer, Oguri, Hewson, *Spectral properties of locally correlated electrons in a Bardeen–Cooper–Schrieffer superconductor*, Journal of Physics: Condensed Matter 19 (2007) | 10.1088/0953-8984/19/48/486211 | 0707.4368 ✓ |
| `KarraschOguriMeden2008` | Karrasch, Oguri, Meden, *Josephson current through a single Anderson impurity coupled to BCS leads*, Physical Review B 77 (2008) | 10.1103/PhysRevB.77.024517 | 0711.0671 ✓ |
| `ZondaPokornyJanisNovotny2015` | Žonda, Pokorný, Janiš, Novotný, *Perturbation theory of a superconducting 0 − π impurity quantum phase transition*, Scientific Reports 5 (2015) | 10.1038/srep08821 | 1501.07488 ✓ |
| `PokornyZonda2023` | Pokorný, Žonda, *Effective low-energy models for superconducting impurity systems*, Physical Review B 107 (2023) | 10.1103/PhysRevB.107.155111 | 2209.11868 ✓ |
| `ZondaZalomNovotnyLoukerisBaetgePokorny2023` | Žonda et al., *Generalized atomic limit of a double quantum dot coupled to superconducting leads*, Physical Review B 107 (2023) | 10.1103/PhysRevB.107.115407 | 2211.10312 ✓ |
| `KadlecovaZondaPokornyNovotny2019` | Kadlecová, Žonda, Pokorný, Novotný, *Practical Guide to Quantum Phase Transitions in Quantum-Dot-Based Tunable Josephson Junctions*, Physical Review Applied 11 (2019) | 10.1103/PhysRevApplied.11.044094 | 1807.07017 ✓ |
| `MartinRoderoLevyYeyati2011` | Martín-Rodero, Levy Yeyati, *Josephson and Andreev transport through quantum dots*, Advances in Physics 60 (2011) | 10.1080/00018732.2011.624266 | 1111.4939 ✓ |
| `ZitkoLimLopezAguado2015` | Žitko, Lim, López, Aguado, *Shiba states and zero-bias anomalies in the hybrid normal-superconductor Anderson model*, Physical Review B 91 (2015) | 10.1103/PhysRevB.91.045441 | 1405.6084 ✓ |
| `KirsanskasGoldsteinFlensbergGlazmanPaaske2015` | Kiršanskas et al., *Yu-Shiba-Rusinov states in phase-biased superconductor–quantum dot–superconductor junctions*, Physical Review B 92 (2015) | 10.1103/PhysRevB.92.235422 | 1509.02770 ✓ |
| `GroveRasmussen2018` | Grove-Rasmussen et al., *Yu–Shiba–Rusinov screening of spins in double quantum dots*, Nature Communications 9 (2018) | 10.1038/s41467-018-04683-x | 1711.06081 ✓ |

### Exact U = 0 results: resonant Andreev reflection, Nambu scattering, Josephson current

| key | reference | DOI | arXiv |
|---|---|---|---|
| `Beenakker1992` | Beenakker, *Quantum transport in semiconductor-superconductor microjunctions*, Physical Review B 46 (1992) | 10.1103/PhysRevB.46.12841 | — |
| `Beenakker1995review` | C. W. J. Beenakker, *Quantum transport in semiconductor-superconductor microjunctions*, "Mesoscopic Quantum Physics", edited by E. Akkermans, G. Montambaux, J.-L. Pichard, and J. Zinn-Justin (North-Holland, Amsterdam, 1995) (1994) | — | cond-mat/9406083 ✓ |
| `SunWangLin1999` | Sun, Wang, Lin, *Resonant Andreev reflection in a normal-metal–quantum-dot–superconductor system*, Physical Review B 59 (1999) | 10.1103/PhysRevB.59.3831 | — |
| `CuevasMartinRoderoLevyYeyati1996` | Cuevas, Martín-Rodero, Yeyati, *Hamiltonian approach to the transport properties of superconducting quantum point contacts*, Physical Review B 54 (1996) | 10.1103/PhysRevB.54.7366 | cond-mat/9605023 ✓ |
| `LevyYeyatiCuevas1997` | Yeyati, Cuevas, López-Dávalos, Martín-Rodero, *Resonant tunneling through a small quantum dot coupled to superconducting leads*, Physical Review B 55 (1997) | 10.1103/PhysRevB.55.R6137 | cond-mat/9612193 ✓ |
| `ZhuSunLin2001` | Zhu, Sun, Lin, *Extraordinary temperature dependence of the resonant Andreev reflection*, Physical Review B 64 (2001) | 10.1103/PhysRevB.64.134521 | cond-mat/0104017 ✓ |
| `BlonderTinkhamKlapwijk1982` | Blonder, Tinkham, Klapwijk, *Transition from metallic to tunneling regimes in superconducting microconstrictions: Excess current, charge imbalance, and supercurrent conversion*, Physical Review B 25 (1982) | 10.1103/PhysRevB.25.4515 | — |
| `BeenakkervanHouten1991` | Beenakker, van Houten, *Josephson current through a superconducting quantum point contact shorter than the coherence length*, Physical Review Letters 66 (1991) | 10.1103/PhysRevLett.66.3056 | — |
| `BeenakkervanHouten1992resonant` | Beenakker, van Houten, *Resonant Josephson Current Through a Quantum Dot*, Single-Electron Tunneling and Mesoscopic Devices (1992) | 10.1007/978-3-642-77274-0_20 | cond-mat/0111505 ✓ |
| `FazioRaimondi1998` | Fazio, Raimondi, *Resonant Andreev Tunneling in Strongly Interacting Quantum Dots*, Physical Review Letters 80 (1998) | 10.1103/PhysRevLett.80.2913 | cond-mat/9711020 ✓ |
| `ClerkAmbegaokarHershfield2000` | Clerk, Ambegaokar, Hershfield, *Andreev scattering and the Kondo effect*, Physical Review B 61 (2000) | 10.1103/PhysRevB.61.3555 | cond-mat/9901205 ✓ |

### Shot noise and full counting statistics

| key | reference | DOI | arXiv |
|---|---|---|---|
| `deJongBeenakker1994` | de Jong, Beenakker, *Doubled shot noise in disordered normal-metal–superconductor junctions*, Physical Review B 49 (1994) | 10.1103/PhysRevB.49.16070 | cond-mat/9403050 ✓ |
| `MuzykantskiiKhmelnitskii1994` | Muzykantskii, Khmelnitskii, *Quantum shot noise in a normal-metal–superconductor point contact*, Physical Review B 50 (1994) | 10.1103/PhysRevB.50.3982 | — |
| `AnantramDatta1996` | Anantram, Datta, *Current fluctuations in mesoscopic systems with Andreev scattering*, Physical Review B 53 (1996) | 10.1103/PhysRevB.53.16390 | — |
| `BelzigNazarov2001a` | Belzig, Nazarov, *Full Current Statistics in Diffusive Normal-Superconductor Structures*, Physical Review Letters 87 (2001) | 10.1103/PhysRevLett.87.067006 | cond-mat/0103235 ✓ |
| `BelzigNazarov2001` | Belzig, Nazarov, *Full Counting Statistics of Electron Transfer between Superconductors*, Physical Review Letters 87 (2001) | 10.1103/PhysRevLett.87.197006 | cond-mat/0012112 ✓ |
| `Belzig2003review` | W. Belzig, *Full Counting Statistics of Superconductor--Normal-Metal Heterostructures*, preprint (2002) | — | cond-mat/0210125 ✓ |
| `CuevasBelzig2003` | Cuevas, Belzig, *Full Counting Statistics of Multiple Andreev Reflections*, Physical Review Letters 91 (2003) | 10.1103/PhysRevLett.91.187001 | cond-mat/0308049 ✓ |
| `CuevasBelzig2004` | Cuevas, Belzig, *dc transport in superconducting point contacts: A full-counting-statistics view*, Physical Review B 70 (2004) | 10.1103/PhysRevB.70.214512 | cond-mat/0406508 ✓ |
| `SollerKomnik2011EPJD` | Soller, Komnik, *Charge transfer statistics and entanglement in normal-quantum dot-superconductor hybrid structures*, The European Physical Journal D 63 (2010) | 10.1140/epjd/e2010-00256-7 | 1010.1137 ✓ |
| `SollerKomnik2011PhysicaE` | Soller, Komnik, *Hamiltonian approach to the charge transfer statistics of Kondo quantum dots contacted by a normal metal and a superconductor*, Physica E: Low-dimensional Systems and Nanostructures 44 (2011) | 10.1016/j.physe.2011.09.014 | 1109.4520 ✓ |
| `SollerKomnik2014EPL` | Soller, Komnik, *Full counting statistics of interacting quantum dots contacted by a normal metal and a superconductor*, EPL (Europhysics Letters) 106 (2014) | 10.1209/0295-5075/106/37009 | 1404.5654 ✓ |
| `DongDingLei2017` | Dong, Ding, Lei, *Full counting statistics of phonon-assisted Andreev tunneling through a quantum dot coupled to normal and superconducting leads*, Physical Review B 95 (2017) | 10.1103/PhysRevB.95.035409 | 1611.03194 ✓ |

### Fluctuation theorems, Onsager-Casimir, uncertainty relations

| key | reference | DOI | arXiv |
|---|---|---|---|
| `EspositoHarbolaMukamel2009` | Esposito, Harbola, Mukamel, *Nonequilibrium fluctuations, fluctuation theorems, and counting statistics in quantum systems*, Reviews of Modern Physics 81 (2009) | 10.1103/RevModPhys.81.1665 | 0811.3717 |
| `SaitoUtsumi2008` | Saito, Utsumi, *Symmetry in full counting statistics, fluctuation theorem, and relations among nonlinear transport coefficients in the presence of a magnetic field*, Physical Review B 78 (2008) | 10.1103/PhysRevB.78.115429 | 0709.4128 ✓ |
| `ZhangQuan2021` | Zhang, Quan, *Full counting statistics of the particle currents through a Kitaev chain and the exchange fluctuation theorem*, Physical Review E 103 (2021) | 10.1103/PhysRevE.103.032143 | 2011.05823 ✓ |
| `JacquodWhitneyMeairBuettiker2012` | Jacquod, Whitney, Meair, Büttiker, *Onsager relations in coupled electric, thermoelectric, and spin transport: The tenfold way*, Physical Review B 86 (2012) | 10.1103/PhysRevB.86.155118 | 1207.1629 ✓ |
| `ClaughtonLambert1996` | Claughton, Lambert, *Thermoelectric properties of mesoscopic superconductors*, Physical Review B 53 (1996) | 10.1103/PhysRevB.53.6605 | — |
| `MachonEschrigBelzig2013` | Machon, Eschrig, Belzig, *Nonlocal Thermoelectric Effects and Nonlocal Onsager relations in a Three-Terminal Proximity-Coupled Superconductor-Ferromagnet Device*, Physical Review Letters 110 (2013) | 10.1103/PhysRevLett.110.047002 | 1301.1840 ✓ |
| `TaddeiFazio2023` | Taddei, Fazio, *Thermodynamic uncertainty relations for systems with broken time reversal symmetry: The case of superconducting hybrid systems*, Physical Review B 108 (2023) | 10.1103/PhysRevB.108.115422 | 2305.19017 ✓ |
| `MayoSobrinoFazioTaddeiGovernale2026` | Mayo et al., *Quantum thermodynamic uncertainty relation and macroscopic superconducting coherence*, Physical Review Research 8 (2026) | 10.1103/tfsv-fjzd | 2506.02904 ✓ |
| `OhnmachtCuevasBelzigLopezLimKim2025` | Ohnmacht et al., *Thermodynamic uncertainty relations in superconducting junctions*, Physical Review Research 7 (2025) | 10.1103/PhysRevResearch.7.L012075 | 2408.01281 ✓ |
| `OhnmachtBelzigCuevas2026` | Ohnmacht, Belzig, Cuevas, *Role of charge in thermodynamic uncertainty relations*, Physical Review B 114 (2026) | 10.1103/hcg9-14zg | 2512.20558 ✓ |
| `VidalLopez2026` | Sergi Vidal, Rosa Lopez, *A thermodynamic uncertainty relation for (hybrid) N--S coherent conductors*, preprint (2026) | — | 2606.21555 ✓ |
| `TesserSplettstoesser2026` | Ludovico Tesser, Janine Splettstoesser, *Uncertainty relations for arbitrary currents in coherent transport*, preprint (2026) | — | 2607.06190 ✓ |
| `ManzanoLopez2023` | Manzano, López, *Quantum-enhanced performance in superconducting Andreev reflection engines*, Physical Review Research 5 (2023) | 10.1103/PhysRevResearch.5.043041 | 2302.09414 ✓ |

### Heat, thermoelectrics and Cooper-pair splitting

| key | reference | DOI | arXiv |
|---|---|---|---|
| `HusseinGovernaleKohlerBelzigGiazottoBraggio2019` | Hussein et al., *Nonlocal thermoelectricity in a Cooper-pair splitter*, Physical Review B 99 (2019) | 10.1103/PhysRevB.99.075429 | 1806.04569 ✓ |
| `SanchezBursetLevyYeyati2018` | Sánchez, Burset, Yeyati, *Cooling by Cooper pair splitting*, Physical Review B 98 (2018) | 10.1103/PhysRevB.98.241414 | 1806.04035 ✓ |
| `ArracheaEtAl2025` | Arrachea et al., *Thermoelectric Processes of Quantum Normal‐Superconductor Interfaces*, Annalen der Physik 537 (2025) | 10.1002/andp.202500197 | 2505.07426 ✓ |
| `AroraEtAl2025` | Arnav Arora et al., *Steady-state dynamics and non-local correlations in thermoelectric Cooper pair splitters*, preprint (2024) | — | 2406.06053 ✓ |
| `RecherSukhorukovLoss2001` | Recher, Sukhorukov, Loss, *Andreev tunneling, Coulomb blockade, and resonant transport of nonlocal spin-entangled electrons*, Physical Review B 63 (2001) | 10.1103/PhysRevB.63.165314 | cond-mat/0009452 ✓ |
| `ChevallierRechJonckheereMartin2011` | Chevallier, Rech, Jonckheere, Martin, *Current and noise correlations in a double-dot Cooper-pair beam splitter*, Physical Review B 83 (2011) | 10.1103/PhysRevB.83.125421 | 1011.3408 ✓ |
| `RechChevallierJonckheereMartin2012` | Rech, Chevallier, Jonckheere, Martin, *Current correlations in an interacting Cooper-pair beam splitter*, Physical Review B 85 (2012) | 10.1103/PhysRevB.85.035419 | 1109.2476 ✓ |
| `BursetHerreraLevyYeyati2011` | Burset, Herrera, Yeyati, *Microscopic theory of Cooper pair beam splitters based on carbon nanotubes*, Physical Review B 84 (2011) | 10.1103/PhysRevB.84.115448 | 1104.3130 ✓ |
| `WrzesniewskiWeymann2020` | Wrześniewski, Weymann, *Current cross-correlations and waiting time distributions in Andreev transport through Cooper pair splitters based on a triple quantum dot system*, Physical Review B 101 (2020) | 10.1103/PhysRevB.101.155409 | 2003.09165 ✓ |
| `BrangeMalkocSamuelsson2017` | Brange, Malkoc, Samuelsson, *Minimal Entanglement Witness from Electrical Current Correlations*, Physical Review Letters 118 (2017) | 10.1103/PhysRevLett.118.036804 | 1608.05547 ✓ |

### Andreev qubits and Andreev spin qubits

| key | reference | DOI | arXiv |
|---|---|---|---|
| `ChtchelkatchevNazarov2003` | Chtchelkatchev, Nazarov, *Andreev Quantum Dots for Spin Manipulation*, Physical Review Letters 90 (2003) | 10.1103/PhysRevLett.90.226806 | cond-mat/0207684 ✓ |
| `ZazunovShumeikoBratusLantzWendin2003` | Zazunov et al., *Andreev Level Qubit*, Physical Review Letters 90 (2003) | 10.1103/PhysRevLett.90.087003 | cond-mat/0206342 ✓ |
| `ZazunovShumeikoWendinBratus2005` | Zazunov, Shumeiko, Wendin, Bratus’, *Dynamics and phonon-induced decoherence of Andreev level qubit*, Physical Review B 71 (2005) | 10.1103/PhysRevB.71.214505 | cond-mat/0404656 ✓ |
| `PadurariuNazarov2010` | Padurariu, Nazarov, *Theoretical proposal for superconducting spin qubits*, Physical Review B 81 (2010) | 10.1103/PhysRevB.81.144519 | 0912.3910 ✓ |
| `ParkLevyYeyati2017` | Park, Yeyati, *Andreev spin qubits in multichannel Rashba nanowires*, Physical Review B 96 (2017) | 10.1103/PhysRevB.96.125416 | 1707.04273 ✓ |
| `Kurilovich2021` | Kurilovich et al., *Microwave response of an Andreev bound state*, Physical Review B 104 (2021) | 10.1103/PhysRevB.104.174517 | 2106.00028 ✓ |
| `Fatemi2022` | Fatemi et al., *Microwave Susceptibility Observation of Interacting Many-Body Andreev States*, Physical Review Letters 129 (2022) | 10.1103/PhysRevLett.129.227701 | 2112.05624 ✓ |
| `Hays2018` | Hays et al., *Direct Microwave Measurement of Andreev-Bound-State Dynamics in a Semiconductor-Nanowire Josephson Junction*, Physical Review Letters 121 (2018) | 10.1103/PhysRevLett.121.047001 | 1711.01645 ✓ |
| `Hays2020` | Hays et al., *Continuous monitoring of a trapped superconducting spin*, Nature Physics 16 (2020) | 10.1038/s41567-020-0952-3 | 1908.02800 ✓ |
| `Hays2021` | Hays et al., *Coherent manipulation of an Andreev spin qubit*, Science 373 (2021) | 10.1126/science.abf0345 | 2101.06701 ✓ |
| `IlicinZitko2026` | Iličin, Žitko, *Effects of electron-electron interaction and spin-orbit coupling on Andreev pair qubits in quantum dot Josephson junctions*, SciPost Physics 20 (2026) | 10.21468/SciPostPhys.20.5.147 | 2512.23015 ✓ |
| `PavesicZitko2024` | Pavešić, Žitko, *Generalized transmon Hamiltonian for Andreev spin qubits*, Physical Review B 109 (2024) | 10.1103/PhysRevB.109.155164 | 2402.02118 ✓ |
| `Bargerbos2022` | Bargerbos et al., *Singlet-Doublet Transitions of a Quantum Dot Josephson Junction Detected in a Transmon Circuit*, PRX Quantum 3 (2022) | 10.1103/PRXQuantum.3.030311 | 2202.12754 ✓ |
| `Bargerbos2023` | Bargerbos et al., *Spectroscopy of Spin-Split Andreev Levels in a Quantum Dot with Superconducting Leads*, Physical Review Letters 131 (2023) | 10.1103/PhysRevLett.131.097001 | 2208.09314 ✓ |
| `PitaVidal2023` | Pita-Vidal et al., *Direct manipulation of a superconducting spin qubit strongly coupled to a transmon qubit*, Nature Physics 19 (2023) | 10.1038/s41567-023-02071-x | 2208.10094 ✓ |
| `PitaVidal2024` | Pita-Vidal et al., *Strong tunable coupling between two distant superconducting spin qubits*, Nature Physics 20 (2024) | 10.1038/s41567-024-02497-x | 2307.15654 ✓ |

### Parity switching and relaxation of Andreev levels

| key | reference | DOI | arXiv |
|---|---|---|---|
| `Olivares2014` | Olivares et al., *Dynamics of quasiparticle trapping in Andreev levels*, Physical Review B 89 (2014) | 10.1103/PhysRevB.89.104504 | 1309.7283 ✓ |
| `ZazunovBrunettiLevyYeyatiEgger2014` | Zazunov, Brunetti, Yeyati, Egger, *Quasiparticle trapping, Andreev level population dynamics, and charge imbalance in superconducting weak links*, Physical Review B 90 (2014) | 10.1103/PhysRevB.90.104508 | 1407.7991 ✓ |
| `Janvier2015` | Janvier et al., *Coherent manipulation of Andreev states in superconducting atomic contacts*, Science 349 (2015) | 10.1126/science.aab2179 | 1509.03961 |
| `Ackermann2023` | Ackermann et al., *Dynamical parity selection in superconducting weak links*, Physical Review B 107 (2023) | 10.1103/PhysRevB.107.214515 | 2207.05782 ✓ |

### Transport spectroscopy of Andreev levels with a normal probe

| key | reference | DOI | arXiv |
|---|---|---|---|
| `Deacon2010` | Deacon et al., *Tunneling Spectroscopy of Andreev Energy Levels in a Quantum Dot Coupled to a Superconductor*, Physical Review Letters 104 (2010) | 10.1103/PhysRevLett.104.076805 | — |
| `Pillet2010` | Pillet et al., *Andreev bound states in supercurrent-carrying carbon nanotubes revealed*, Nature Physics 6 (2010) | 10.1038/nphys1811 | 1005.0443 ✓ |
| `Lee2014` | Lee et al., *Spin-resolved Andreev levels and parity crossings in hybrid superconductor–semiconductor nanostructures*, Nature Nanotechnology 9 (2013) | 10.1038/nnano.2013.267 | 1302.2611 ✓ |
| `GramichBaumgartnerSchoenenberger2015` | Gramich, Baumgartner, Schönenberger, *Resonant and Inelastic Andreev Tunneling Observed on a Carbon Nanotube Quantum Dot*, Physical Review Letters 115 (2015) | 10.1103/PhysRevLett.115.216801 | 1507.00526 ✓ |
