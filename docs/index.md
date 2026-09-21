# Documentation

Four pages, and which one you want depends on what you are doing.

| page | for |
|---|---|
| [api.md](api.md) | **Start here.** The two API layers, every public name, and what each decision is a reaction to in QmeQ. |
| [methods.md](methods.md) | Which method to use, what it is derived for, and where it stops being right. |
| [derivations.md](derivations.md) | What building the kernels established that the derivation note did not say, what it said wrongly, and what is still open. |
| [references.md](references.md) | The literature, with stable keys, and the LaTeX-label citation convention. |

Two more things are documentation and do not live here.

**The derivations of record are the `qmeq-explainer` note**, a LaTeX document in
a sibling checkout. Source cites it by LaTeX label — `[explainer:eq:Wfinal]` —
never by number, and `tests/test_citations.py` checks that every cited label
still exists, so the citation graph cannot rot silently. `derivations.md` is the
ledger from this side: it records what the note got wrong and how it was caught,
which is not the note's own business to say.

**The module docstrings are the reference manual.** Each module opens with what
it is for, what convention it fixes, and which check settles it — `qmeqng.kernel`
on the pair basis and the size wall, `qmeqng.system` on state order and
amplitude normalisation, `qmeqng.lindblad` on the two closures and the three
Lamb shifts, `qmeqng.diagnostics` on identities versus domain conditions. There
is no generated API reference, because a generated page of signatures would add
nothing those docstrings do not already say.

## These pages are executed, not proofread

`tests/test_docs_sync.py` runs every Python block on every page, in order,
sharing one namespace per page. It also checks that every public name is
mentioned somewhere, that every `ng.<name>` in the prose resolves, and that both
API layers are described — with the layers taken from which module each name
comes from, not from a heading, so the check cannot be satisfied by editing a
title.

This is not decoration. Written the usual way, the API page acquired two result
accessors that had been removed, a headline example whose model was past the
basis size wall, and an operating point at four times the coupling the methods
are valid at. Every word of it read plausibly.

## Running the tutorials

`examples/` holds nine runnable tutorials, from a single orbital to a chain and
a ring, with [its own README](../examples/README.md). They are a superset of
QmeQ's tutorial set, and `tests/test_examples.py` runs every one of them. They
print rather than plot, so `python examples/01_first_transport_calculation.py`
is the fastest way to see what the library does.

One of them, `05_energy_and_heat_transport.py`, does not run: it is written
against the energy- and heat-current API that does not exist yet, and its gate
is `xfail(strict=True)` so the suite says so the day it lands.
