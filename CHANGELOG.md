# Changelog

All notable changes to qmeq-ng are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/). The version comes from git through
setuptools-scm: `X.Y.devN+g<hash>` between releases, `X.Y.Z` on a commit tagged
`vX.Y.Z`.

## [Unreleased]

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

[Unreleased]: https://github.com/maiani/qmeq-ng/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/maiani/qmeq-ng/releases/tag/v0.1.0
