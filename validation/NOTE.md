# Validation

Independent checks. Nothing in `src/` may import from this directory.

## `negf/` -- the exact non-interacting reference

The tests of the exact scattering/NEGF solution for the non-interacting limit.
The solver itself, taken from QmeQ's test suite, is now the `"NEGF"` method in
the package (`src/qmeqng/negf.py`, reached through
`src/qmeqng/noninteracting.py`). It works on plain arrays and shares none of
the kernels' convention layers; `test_negf_solver.py` pins its own conventions.

It is the most valuable thing in the repository that this project did not
write, because it is the certification anchor that does not come from the code
being certified. It is exact at `U = 0`, **at all orders in Gamma**, for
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

`discrete.py` makes this package's own diagrams answer the same question, by
replacing the one scalar that carries a first-order diagram's whole lead
structure -- the wide-band line integral -- with the same finite sum. The
comparison in `test_discrete.py` is then *exact*: same modes, same `z`, no
continuum limit and no convergence study, with the state labelling, the
amplitudes, the branch signs, the transfer vectors and the placement of the
weight at the cut left exactly as `src/` wrote them.

`discrete_second_order.py` does the same at order 4, replacing only
`second_order.line_integrals` by a double sum over the modes.
`test_discrete_second_order.py` compares the whole second-order kernel, every
block and both topologies, to roundoff, with `U`, a flux, a thermal bias, a
counting field and the Laplace derivative. Two continuum identities do not
survive a finite lead, and the module says so where it works around them: a
line's occupation follows the branch of its opening vertex, not its `eta`
alone; and the population block's four-partner insertion is replaced by
explicit enumeration (`docs/derivations.md` §4.6).

These two are the only checks here that compare a kernel *block by block* at
finite `U`, with a flux.

The first thing it caught was in the reference rather than in the package: `nz.py`
had the electron-entering amplitude as `conj(g)` where its own documented
convention calls for `g` -- the time reverse of the intended model. Neither
`test_nz.py` nor any real-amplitude check could see it, because both of the
former's constructions call the same `tunnelling()` and the two models differ
only by a phase. That is the argument for two implementations rather than one,
made against this directory's own code.

## `qmeq_crosscheck/` -- comparison against QmeQ

Maps an operating point onto QmeQ's builder and compares assembled observables.
Author-side: needs QmeQ installed, and is skipped otherwise.

It carries its own `contracts.py` (the packet schema) and `dqd_model.py` (the
Fock-space operators), which import nothing from `src/`. That is deliberate. A
cross-check that reconstructs the density matrix with the operators of the code
it is checking cannot detect an error in those operators, and `dqd_model.py` is
an elementary construction anyone can read against the definitions.
`tests/test_crosscheck_model.py` pins it.
