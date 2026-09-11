# Examples

Run any of them from the repository root:

    PYTHONPATH=src python3 examples/01_single_orbital.py

They print numbers rather than drawing figures, so they work over ssh and their
output can be diffed. Where an example has a QmeQ counterpart it also runs QmeQ
and prints both, because "the API is nicer" is only worth saying if the physics
is the same.

| | what it shows | QmeQ counterpart |
|---|---|---|
| `01_single_orbital.py` | the whole API on the smallest interesting model; five methods side by side | `example1a_spinful_single_orbital.py` |
| `02_spinless_double_dot.py` | `spins=None`, and a sweep of interdot hopping against gate | `example2_spinless_double_dot.py` |
| `03_chain.py` | chains and rings, the exponential wall, and what the degeneracy warning is for | none -- QmeQ has no chain example |
| `04_coherence_and_noise.py` | where the five methods disagree, and the observable that can see it | none |

## What the cross-checks establish

`01` and `02` compare against QmeQ's `pyPauli` and `py1vN`. Those are the same
approximations as this package's `RTD1` and `Redfield`, so they agree to
**machine precision** — 2e-15 and 7e-15 — not approximately. That is the
statement worth having: two independently written implementations of the same
kernel, in different conventions, landing on the same number.

The amplitude translation is one line. QmeQ's `tleads` entry `t` and this
package's `coupling` entry `g` are related by `g = sqrt(2 pi) t`, so a QmeQ
example written with `t0 = sqrt(gam / 2 pi)` becomes `g = sqrt(gam)` here.
Nothing else converts: there is no `dband` to set, because these kernels are
cutoff free, and no `itype`, because there is only one principal-value
convention.

## What `04` is actually for

Every method here shares the same golden-rule rates, so at weak coupling a
current does not discriminate between them. Two things do, and `04` measures
both: a coherence-weighted observable, and the second cumulant. On a
near-degenerate double dot the dark-mode occupation comes out 0.400 from the
secular generator — exactly its population-only value — and 0.524 from every
method that keeps the coherences. The gap closes as the coupling weakens, which
is how you know it is the nonsecular sector and not a bug.

It also shows the retention threshold behaving as a convergence parameter: zero
retains nothing and gives a different current; anything from five broadenings up
retains the same 54 coherences and the same current to every digit printed.
