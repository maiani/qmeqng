# Changelog

All notable changes to qmeqng are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/).

## [Unreleased]

## [1.0.0] - 2026-12-08

The first stable release builds on 0.1.3 with the solver corrections below.
It requires Python 3.14 or later and lists Python 3.15 in the package metadata.
NumPy and SciPy are the runtime dependencies.

### Added

- Added a searchable Zensical site. Install the `docs` extra and run
  `python -m zensical serve` to read it locally.
- Added a [counting statistics guide](docs/counting-statistics.md) with runnable
  examples for current signs, noise normalisation, energy and heat covariances,
  and higher cumulants. It also documents which counters Nambu NEGF supports.
- Added 12 analytical test cases for a spin-selective quantum dot. They check
  the four sequential current plateaus, the angular dependence of resonant
  transmission, and the damping and frequency of the transverse spin mode
  through second order in the contact width.
  [Equations and source](docs/references.md#maianietal2026)
- Adopted `rumdl` for local Markdown formatting and CI linting.
- Enforced `ruff format` for Python sources and Markdown code blocks in CI.
- Added a Conda recipe and a release workflow. A version tag builds the
  `noarch` package and publishes it to the prefix.dev channel `andmai/science`,
  then attaches the wheel and sdist to a GitHub release.

### Changed

- Revised the installation instructions, quick start and method guide. The guide
  explains how RTD1 and RTD2 select coherences, when to use Redfield, Davies or
  ULE, and which methods support pairing. For finite-gap superconducting leads,
  v1.0 supports quadratic devices through Nambu NEGF. The finite-gap RTD1
  development plans moved to the separate `sc` branch.
- Updated the coherence, counting-statistics and spin-valve tutorials to show
  how retaining or eliminating a near-degenerate coherence affects the predicted
  current and noise. [Tutorial index](examples/README.md)
- Raised the optional `validation` dependency to `qmeq>=1.2.0` and documented
  how to run the comparisons with its compiled backend.
  [QmeQ cross-check guide](validation/qmeq_crosscheck/README.md)
- Removed the upper bound on Ruff in both the development environment and CI.

### Fixed

- Resolve narrow resonances in normal-state NEGF counting integrals and
  preserve transmission and stationary occupations across energy units and
  shifts of the energy origin.
- Account for charge exchange with a paired device condensate when checking
  superconducting lead counters. Individual mean lead currents remain available.
- Validate counting-field derivatives through fourth order and normalize the
  counter weights during extraction. Higher orders now raise an explicit error.
- Match the QmeQ comparison to its coherence approximation and check bandwidth
  convergence of the second-order noise. CI now runs on Python 3.14 and 3.15.

## [0.1.3] - 2026-10-26

### Fixed

- Fixed automatic coherence selection in RTD1. It now retains driven,
  quasi-degenerate coherences by the same criterion as RTD2. This restores
  basis-independent currents for a degenerate spin doublet. On the valley
  doublet used for validation, the old default overestimated the current by
  40% at resonance and 85% at particle–hole symmetry.
- Fixed the first-order energy current for a partially retained coherence set.
  The current now uses the same reduced kernel as the stationary state.

### Changed

- Updated the affected tutorials and benchmarks to request the population-only
  approximation explicitly with `RTD(order=1, coherences="eliminate")`.

## [0.1.2] - 2026-10-26

### Fixed

- Fixed automatic coherence selection in RTD2, including in
  `solve_coupling_sweep` and `relaxation_spectrum`. The selection now compares
  each splitting with its first-order Lamb-shift coupling and second-order
  cotunnelling rate as well as its escape rate. In a Coulomb-blockaded valley,
  this corrected errors of up to a factor of two in the current and removed
  spurious negative slopes in the validation case.

### Changed

- Documented the first-order coherence terms, contact contributions to energy
  noise, and the Laplace-derivative convention alongside their implementations.
- Raised the minimum Python version from 3.13 to 3.14 and removed the exact
  version pin on `ty` in the `dev` extra.

## [0.1.1] - 2026-10-16

### Fixed

- Fixed RTD2 energy and heat covariances when leads couple to a common device
  level. The covariance now includes the Laplace derivative of the contact
  current, including for interacting devices with complex tunnel amplitudes and
  retained coherences. This term contributes at third order in the broadening
  to the unexpanded noise.

### Added

- Added a single-level analytical regression, independent finite-Laplace tests
  and quadrature refinement checks for contact energy noise.
  [Contact energy checks](docs/contact-validation.md)

## [0.1.0] - 2026-10-12

The initial release introduced `ng.solve(system, method)` for stationary
transport and zero-frequency counting statistics in finite fermionic devices.

### Added

- **Solvers.** RTD1, Redfield, Davies and ULE describe first-order transport.
  RTD2 includes cotunnelling and supports unequal lead temperatures. NEGF gives
  the exact quadratic solution, including superconducting leads in Nambu form.
  The first-order methods support static device pairing through parity sectors.
- **Models.** The `Hubbard` interface builds dots, chains and rings with Zeeman
  fields and spin frames. `FockSpace`, `Channel` and `System` accept
  Hamiltonians written as operators. `compat.system_from_qmeq` converts QmeQ
  inputs.
- **Observables.** The solvers expose stationary states, charge, spin, energy
  and heat currents, current noise and cross-correlations according to each
  method's scope. Named counters support higher cumulants. The second-order
  counting calculation includes kernel memory.
- **Spectra and sweeps.** `relaxation_spectrum` computes relaxation and
  precession poles. `solve_coupling_sweep` reuses the RTD2 kernel across
  coupling strengths. `scattering_matrix` and `greens_function` expose the
  quadratic solution. `result.diagnostics` reports validity checks.
- **Examples and validation.** Fourteen notebooks cover transport from a single
  level to a Kitaev chain. Independent checks include published analytical
  limits and finite-mode calculations of both interacting kernel orders.
- **Requirements.** Python 3.13 or later, NumPy and SciPy.

[Unreleased]: https://github.com/maiani/qmeqng/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/maiani/qmeqng/compare/v0.1.3...v1.0.0
[0.1.3]: https://github.com/maiani/qmeqng/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/maiani/qmeqng/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/maiani/qmeqng/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/maiani/qmeqng/releases/tag/v0.1.0
