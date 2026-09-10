# Validation

Independent checks. Nothing in `src/` may import from this directory.

## `negf/` -- the exact non-interacting reference

An exact scattering/NEGF solution for the non-interacting limit, taken from
QmeQ's test suite and standalone: it imports only NumPy and SciPy, neither this
package nor QmeQ. `test_negf_solver.py` pins its own conventions (33 tests,
passing here).

This is the most valuable thing in the repository that this project did not
write, because it is the only certification anchor that does not come from the
code being certified. It is exact at `U = 0`, **at all orders in Gamma**, for
arbitrary complex hopping, non-collinear Zeeman fields, arbitrary bias, and
**unequal lead temperatures** -- and it computes cumulants, not just currents.
That makes it the anchor for three things the explainer note lists as open:

- unequal-temperature integrals, where it is exact at `dT != 0`;
- energy and heat counting, via the exact non-interacting counting statistics;
- **third order**, whose binding constraint was stated as "no independent
  reference exists" -- expand this to `O(Gamma^3)` and there is one.

## `qmeq_crosscheck/` -- comparison against QmeQ

Maps an operating point onto QmeQ's builder and compares assembled
observables. Author-side: needs QmeQ installed, and is skipped otherwise.

## `from-qmeq/` -- invariants and fixture patterns

`test_structural_invariants.py` is QmeQ's own structural test set for the RTD
noise kernel -- column sums, current conservation, counted versus ordinary
current, equilibrium, covariance symmetry, aggregate versus lead-resolved. It
is close to the invariant contract in `ARCHITECTURE.md` Sec. 5, already
executable; port it rather than rewrite it. `reference_data.py` is the
immutable-fixture loader pattern.
