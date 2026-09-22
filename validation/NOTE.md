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

## `bruteforce/` -- the exact finite-mode Nakajima--Zwanzig kernel

A dot and a handful of discrete lead levels in one Fock space, with `P`, `Q`,
`L_0` and `L_T(chi)` written down as matrices and the resolvent inverted. It
contains no diagram, imports only NumPy and SciPy, and is exact at **any `U`**.

It is the complement of `negf/` rather than a competitor. That reference is
exact to all orders in the coupling and computes cumulants, but only at
`U = 0`, so it certifies the *numbers* of a non-interacting dot. This one gives
up the continuum -- no wide-band limit, no thermodynamic limit, and `z` cannot
go to zero because a finite mode set has a level spacing -- and in exchange
certifies the *assembly* of an interacting kernel: fermionic signs, Keldysh
branch ordering, cut energies, transfer vectors and the coherence blocks, with
counting fields, at finite `U`.

`test_nz.py` pins its own conventions (11 tests). The one that carries the
weight builds `Sigma^(2)` and `Sigma^(4)` from the operator expansion and
compares them against the `lambda` expansion of the exact generator, which is
obtained by inverting the full dot-and-lead Liouvillian and shares no line of
code with them; it checks both that the residual falls as `lambda^2`, so
nothing of the wrong order is present, and that Richardson extrapolation lands
on the directly constructed self-energy, so the coefficient is right too.

## `qmeq_crosscheck/` -- comparison against QmeQ

Maps an operating point onto QmeQ's builder and compares assembled observables.
Author-side: needs QmeQ installed, and is skipped otherwise.

It carries its own `contracts.py` (the packet schema) and `dqd_model.py` (the
Fock-space operators), which import nothing from `src/`. That is deliberate. A
cross-check that reconstructs the density matrix with the operators of the code
it is checking cannot detect an error in those operators, and `dqd_model.py` is
an elementary construction anyone can read against the definitions.
`tests/test_crosscheck_model.py` pins it.

## Removed, and why

Two things that lived here were never independent checks. Recording that is the
point of this section: the directory's whole claim is independence, and the
cheapest way to lose it is to keep comparing code against its own ancestry.

`from-qmeq/` held QmeQ's own structural test set for the RTD noise kernel --
column sums, current conservation, counted versus ordinary current,
equilibrium, covariance symmetry, aggregate versus lead-resolved. Those are now
`tests/test_invariants.py`, restated for this package's interface and run
against *every* method rather than one, with positivity and a cross-correlation
check added. The originals imported `qmeq` and asserted things about QmeQ, so
they passed here without exercising a single line of this package.

`reference/` held the inherited pre-rewrite solver. It shares its lineage and
its derivations with `src/`, so agreement between the two established nothing.
The nonsecular Lindblad Lamb shift is the worked example: the same spectrum was
attached to the wrong intermediate charge sector in both, and in the benchmark
oracle they were both descended from. Agreement between those implementations
could not detect that common Lindblad error; it did not imply an error in their
RTD results. What found it was a derivation from the
source equations, and what pins it now is `tests/test_lindblad.py`, which
integrates the two spectral principal values directly rather than comparing one
implementation with another. Its packet schema and Fock-space operators moved
to `qmeq_crosscheck/`, which is the only thing that still needed them.

The frozen `tests/data/baseline.npz` went with `scripts/freeze_baseline.py`,
which built it from that solver. It was a characterisation fixture -- what the
inherited code did on the day the rewrite started -- and no test read it.
