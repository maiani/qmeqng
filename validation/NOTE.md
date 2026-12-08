# Validation

Run these checks from a qmeq-ng checkout. For the finite-mode construction
and the stand-alone NEGF convention checks, install the test dependencies:

```sh
python -m pip install -e ".[test]"
python -m pytest -q validation/bruteforce validation/negf/test_negf_solver.py
```

For the additional comparisons with a compiled QmeQ installation, see the
[QmeQ cross-check guide](qmeq_crosscheck/README.md).

## Spin-selective doublet

Run `python -m pytest -q tests/test_altermagnetic_dot.py` with the test
dependencies to check RTD1 current plateaus, the RTD2 transverse pole and the
exact resonant transmission. The
[reference entry](../docs/references.md#maianietal2026) maps each observable to
its regime and gives the equations used in the test.

## `negf/` — exact non-interacting reference

The normal-state NEGF solver originated in QmeQ's tests and is now part of
qmeq-ng. It takes single-particle matrices and channel amplitudes and provides
an independent check on the **master-equation kernels** at zero interaction,
including complex hoppings and unequal lead temperatures. The NEGF convention
tests compare this implementation with closed forms. Separate convergence
tests measure the error of RTD currents and noise as the tunnel broadening
decreases. Interacting finite-mode checks are described below.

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

The first thing it caught was in the reference rather than in the package:
`nz.py` had the electron-entering amplitude as `conj(g)` where its own
documented convention calls for `g` -- the time reverse of the intended model.
Neither `test_nz.py` nor any real-amplitude check could see it, because both of
the former's constructions call the same `tunnelling()` and the two models
differ only by a phase. That is the argument for two implementations rather than
one, made against this directory's own code.

## `qmeq_crosscheck/` -- comparison against QmeQ

Maps an operating point onto QmeQ's builder and compares assembled observables.
Author-side: needs QmeQ installed, and is skipped otherwise.

It carries its own `contracts.py` (the packet schema) and `dqd_model.py` (the
Fock-space operators), which import nothing from `src/`. That is deliberate. A
cross-check that reconstructs the density matrix with the operators of the code
it is checking cannot detect an error in those operators, and `dqd_model.py` is
an elementary construction anyone can read against the definitions.
`tests/test_crosscheck_model.py` pins it.
