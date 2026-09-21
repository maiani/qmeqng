# Tutorials

Run any of them from the repository root:

    PYTHONPATH=src python3 examples/01_first_transport_calculation.py

They print numbers rather than drawing figures, so they work over ssh and their
output can be diffed. `tests/test_examples.py` runs every one of them, so a
change that breaks a tutorial fails the suite.

The sequence is a superset of QmeQ's tutorial set: 01-07 cover the same ground
in the same order, and 08-09 are models QmeQ has no tutorial for.

| | what it shows |
|---|---|
| `01_first_transport_calculation.py` | build, wire, solve, read a current; five methods side by side |
| `02_coulomb_blockade.py` | two resonances from one orbital, and why the plateau between them is an energy cost |
| `03_bias_and_gate_sweeps.py` | the Coulomb diamonds as a printed stability diagram, and reading `U` off them |
| `04_coherence_and_approximations.py` | where the methods disagree, graded against an exact large-bias result |
| `05_energy_and_heat_transport.py` | **not implemented yet** — a specification for energy and heat currents, see below |
| `06_second_order_and_cotunnelling.py` | the valley current first order cannot see, identified by its `Gamma^2` scaling |
| `07_counting_statistics.py` | the second cumulant, Fano factors, and why noise discriminates better than current |
| `08_spinless_double_dot.py` | `spins=None`, and a sweep of interdot hopping against gate |
| `09_chains_and_rings.py` | chains and rings, the exponential wall, and what the degeneracy warning is for |

## `05` does not run, on purpose

qmeq-ng computes charge and spin currents and their noise. It does not yet
compute energy or heat currents — open item 1 in `AGENTS.md`. Tutorial 05 is
written against the API that feature should have, so it reads as a
specification rather than a wish: `ng.energy_counters_of(leads)` and
`ng.heat_counters_of(leads)`, returning the shape `solve` already takes, so
that their noise and cross-correlations come for free.

Its gate is `xfail(strict=True)`. The day the feature lands the suite fails
until the marker comes off, which is a better reminder than a note.

## Where the QmeQ comparisons went

They used to run at the end of `01` and `02` and print both numbers. A
tutorial that ends by running another library teaches the migration rather than
the package, and it makes QmeQ a soft dependency of the documentation, so they
now live in `validation/qmeq_crosscheck/test_tutorial_parity.py` — author-side,
where `AGENTS.md` puts cross-validation.

Moving them made them stronger. Printed side by side, an agreement is something
a reader has to notice; asserted, it is `rel=1e-12`. QmeQ's `pyPauli` and this
package's `RTD1` are the same approximation, as are the two `Redfield`s, so
they agree to machine precision rather than approximately — two independently
written implementations of the same kernel, in different conventions, landing
on the same number.

The amplitude translation is one line. QmeQ's `tleads` entry `t` and this
package's `coupling` entry `g` are related by `g = sqrt(2 pi) t`, so a QmeQ
model written with `t0 = sqrt(gam / 2 pi)` becomes `g = sqrt(gam)` here.
Nothing else converts: there is no `dband` to set, because these kernels are
cutoff free, and no `itype`, because there is only one principal-value
convention.

## What `04` and `07` are actually for

Every method here shares the same golden-rule rates, so at weak coupling a
current does not discriminate between them. Three things do, and these two
tutorials measure all of them: a coherence-weighted observable, an exactly
known limit, and the second cumulant.

On a near-degenerate double dot the dark-mode occupation comes out 0.400 from
the secular generator — exactly its population-only value — and 0.410 from
every method that keeps the coherences. On a serial double dot at large bias,
where Stoof and Nazarov's closed form is exact, the coherent methods reproduce
it to machine precision while the secular one saturates at `Gamma/3` and is
three times too large at `2T/Gamma = 0.4`. And on the same near-degenerate dot
the currents span 27% across the five methods while the Fano factors span 104%.
