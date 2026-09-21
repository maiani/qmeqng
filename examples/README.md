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
| `05_energy_and_heat_transport.py` | energy and heat currents, the Seebeck effect, the thermopower, and the second law |
| `06_second_order_and_cotunnelling.py` | the valley current first order cannot see, identified by its `Gamma^2` scaling |
| `07_counting_statistics.py` | the second cumulant, Fano factors, and why noise discriminates better than current |
| `08_spinless_double_dot.py` | `spins=None`, and a sweep of interdot hopping against gate |
| `09_chains_and_rings.py` | chains and rings, the exponential wall, and what the degeneracy warning is for |

## `05` is first order only

`solve(..., energy=True)` gives `result.energy_current` and
`result.heat_current`. Both are first order only, and asking for them at second
order raises rather than returning a first-order answer under a second-order
name. The reason is in the note: the counting weight is the energy of the
tunnelling line, and at one line the flanking resolvents pin it, so no moment
of it is needed and no cutoff enters. At second order it is integrated instead,
and those moments are open work.

One consequence is worth knowing, because it is where this package goes past
QmeQ rather than matching it: nothing in the first-order derivation asks the
tunnel amplitudes to be real, so a tunnel phase is admitted. QmeQ's own
second-order kernel fills the energy current with `NaN` when any amplitude is
complex, and `validation/qmeq_crosscheck/test_energy_parity.py` records that.

## The QmeQ comparisons

The tutorials teach this package and do not import QmeQ. The comparisons are
author-side and live in `validation/qmeq_crosscheck/test_tutorial_parity.py`,
where `AGENTS.md` puts cross-validation, and they are asserted rather than
printed: `rel=1e-12`.

QmeQ's `pyPauli` and this package's `RTD1` are the same approximation, as are
its `pyRedfield` and this package's `Redfield`, so each pair agrees to machine
precision rather than approximately — two independently written implementations
of one kernel, in different conventions, landing on the same number.

`Redfield` and `RTD(order=1, coherences="keep")` are *not* the same kernel,
which is the one thing here worth knowing. Both keep their coherences, and they
differ in where a coherent column reads its Fermi weight: `Redfield` dresses
each amplitude at its own transition energy, which is what Bloch–Redfield
means, and the RTD kernel reads it off the cut. They agree exactly wherever the
index the cut leaves untouched is a population label — so a model with no split
same-charge pair cannot tell them apart — and differ at that pair's splitting
otherwise. Both are first-order closures, so the gap is `Gamma^2` and neither
is wrong.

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
