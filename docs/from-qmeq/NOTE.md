# Material copied from QmeQ

One file now: [REFERENCES.md](REFERENCES.md), QmeQ's verified bibliography with
stable keys. It is a superset of [../references.md](../references.md), which
carries the entries this package actually cites; the rest are kept because
several of them are the literature for work that is open rather than absent
(`GergsEtAl2018` for unequal temperatures above first order,
`KarraschMedenSchoenhammer2010` for the pole expansion).

QmeQ is BSD-2-Clause; the notice is retained in
[../../licenses/QMEQ-LICENSE.md](../../licenses/QMEQ-LICENSE.md).

## What was here, and why it went

Twelve more pages were copied across at the start, for the conventions,
provenance and pitfalls they record. Each has now either been absorbed or has
turned out to document something this package does not have:

* **`conventions/density-matrix-layout.md`, `state-indexing.md`, `typing.md`.**
  The packed real `phi0` vector, the four `indexing` modes, and the class
  hierarchy that made the type unions necessary. All three are decisions this
  package took the other way, and [../api.md](../api.md) says so under "What
  QmeQ does that we do not". There is nothing left to migrate: the replacement
  conventions are stated where they are used, in `qmeqng.kernel` and
  `qmeqng.system`.
* **`conventions/rtd-kernels.md`.** Deleted deliberately rather than for tidiness.
  It derives the orientation of the bare resolvent from the free molecular line,
  and that derivation reaches the sign that
  [../derivations.md](../derivations.md) §1.3 found to be wrong -- a sign that
  is invisible in every current, because trace preservation protects it, and
  costs a factor of ten in the noise. Keeping a persuasive derivation of the
  wrong convention next to the corrected one is how it comes back.
* **`conventions/where-the-time-goes.md`.** QmeQ's profiling concluded that the
  loops were right and the answer was Cython. This package's architecture
  concluded the opposite -- assemble the diagram set as data and evaluate whole
  columns -- and `AGENTS.md` and `ROADMAP.md` WP7 own the topic with current
  numbers. Two contradictory performance doctrines in one repository is worse
  than one.
* **`guide/approaches.md`, `theory/lambshift.md`, `transport-options.md`,
  `counting-statistics.md`.** The approach catalogue became
  [../methods.md](../methods.md), written for the five methods that exist here
  rather than the eight that exist there. The Lamb shift is derived in the
  `qmeq-explainer` note (`sec:threelamb`), which is where derivations of record
  live. `transport-options.md` is entirely `dband`, `itype` and
  `principal_part`: these kernels are cutoff-free, so the topic does not exist.
  Counting statistics is the one real gap -- the mechanism here is a
  transfer-resolved decomposition rather than a numerical derivative, and it has
  no page yet.
* **`TODO.md`, `CHANGELOG.md`.** QmeQ's own development history. The part that
  transfers is the *class* of bug, and that is recorded first-hand in
  [../derivations.md](../derivations.md) for this lineage, with the executable
  check that settles each one.

**Deliberately never copied: the solver itself.** `qmeq/approach/`,
`qmeq/specfunc/` and `qmeq/builder/` are not here and should not be. This
project is a successor in intent, not a fork ([AGENTS.md](../../AGENTS.md));
importing QmeQ's kernels would make it one, and would entangle a rewrite with
code whose conventions are the thing being reconsidered. QmeQ stays where it
belongs: on the other side of a comparison, in `validation/`.
