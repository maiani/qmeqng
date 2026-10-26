# Changelog

All notable changes to qmeq-ng are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/). The version comes from git through
setuptools-scm: `X.Y.devN+g<hash>` between releases, `X.Y.Z` on a commit tagged
`vX.Y.Z`.

## [Unreleased]

## [0.1.2] - 2026-10-26

### Fixed

- `RTD2` with `coherences="auto"` (the default) no longer eliminates a
  quasi-degenerate coherence whose first-order escape rates are small but which
  something else couples to strongly. Retention now compares the splitting
  against the coherence's coupling scale in the first-order kernel, which
  carries the principal-value (Lamb-shift) field, and against the second-order
  escape rates, i.e. cotunneling, which the solve adds once the order-2 kernel
  exists, rebuilding that kernel if the retained set grows. For a singly
  occupied doublet in a Coulomb valley, splittings below either scale were
  eliminated with a bare resolvent, giving currents off by a factor of two
  (and negative where they are not) and independent of the splitting.
  `solve_coupling_sweep` and `relaxation_spectrum` apply the same rule. See
  `docs/derivations.md` §4.11. On the 16-state reference point the retained
  set is unchanged and the cost within a few per cent; a point that
  cotunneling refines builds its order-2 kernel twice.

Validation: the full suite (1022 passed, 15 skipped, 3 xfailed); the three new
tests fail on 0.1.1.

### Changed

- Python 3.14 or later is required.
- The `dev` extra takes the current ty release instead of an exact pin.

## [0.1.1] - 2026-10-16

### Fixed

- RTD2 energy and heat covariances include the traced contact-current Laplace
  derivative for shared levels, including interacting models, complex tunnel
  amplitudes and retained coherences. This term is second order in the kernel
  and third order in noise; extracting unexpanded cumulants retains it.
  Stationary currents and particle-current noise are unchanged.

### Added

- Contact energy validation documentation, quadrature refinement checks and
  weak-coupling error-magnitude bounds alongside the scattering convergence tests.
- Independent finite-Laplace contact-memory checks and a single-level analytic
  regression, with the two-resolvent derivation verified symbolically in the
  companion qmeq-explainer repository.

Derivation: qmeq-explainer commit
`f8b9dae3ed7857a8716e81a795256399be57b3a9`, `sections/14_heat.tex`,
Eqs. `contactmemoryresolvents`--`contactmemorysingle`. Validation covers 112
targeted tests across contact memory, energy noise/transport, kernel operations,
coherence reduction and citations; the full suite is not part of this run.

## [0.1.0] - 2026-10-12

The first release.

### Added

- `ng.solve(system, method)`: the stationary state, charge, spin, energy and
  heat currents, and the counting statistics of a finite fermionic device
  between non-interacting leads, each lead at its own chemical potential and
  temperature.
- Methods: `RTD1`, `Redfield`, `Davies`, `ULE`, `RTD2` and `NEGF`. `RTD2`
  retains or eliminates the coherences and works at a thermal bias; `NEGF` is
  exact for a non-interacting device, superconducting leads included.
- Device pairing: a pairing term in the Hamiltonian is read through parity
  sectors by the first-order methods and in Nambu form by `NEGF`; `RTD2`
  refuses it.
- Counting statistics: noise and cross-correlations of the counted currents,
  including the memory term at second order; higher cumulants
  (`cumulant_order`); the energy and heat noise.
- Models: `Hubbard` on an arbitrary graph of sites, with Zeeman fields and spin
  frames; `FockSpace`, `Channel` and `System` for any Hamiltonian written as an
  operator expression; `compat.system_from_qmeq` for QmeQ inputs.
- `relaxation_spectrum`, `solve_coupling_sweep`, `scattering_matrix` and
  `greens_function`.
- `result.diagnostics`: whether a solved point lies inside its method's domain,
  with `check()` raising when it does not.
- Fourteen tutorial notebooks, five of which reproduce published results.
- Python 3.13 or later; NumPy and SciPy are the only runtime dependencies.
  `src/` type-checks clean under `ty`, pinned in the `dev` extra.

[Unreleased]: https://github.com/maiani/qmeq-ng/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/maiani/qmeq-ng/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/maiani/qmeq-ng/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/maiani/qmeq-ng/releases/tag/v0.1.0
