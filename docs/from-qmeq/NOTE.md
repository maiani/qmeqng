# Material copied from QmeQ

Reference material taken from the QmeQ working tree, for the conventions,
provenance and known pitfalls it records. Copied, not adopted: where a
convention here conflicts with a choice in
[../../ARCHITECTURE.md](../../ARCHITECTURE.md), the architecture wins and the
difference should be written down.

QmeQ is BSD-2-Clause; the notice is retained in
[../../licenses/QMEQ-LICENSE.md](../../licenses/QMEQ-LICENSE.md).

| file | why it is here |
|---|---|
| `REFERENCES.md` | verified bibliography with stable keys; the equation-level citations this project's docstrings should use |
| `conventions/rtd-kernels.md` | the RTD kernel conventions, including the unequal-temperature bandwidth regulator |
| `conventions/density-matrix-layout.md`, `state-indexing.md` | how QmeQ packs populations and coherences -- direct input to open question Q2 |
| `conventions/where-the-time-goes.md` | QmeQ's own performance analysis; independent evidence for the architecture's cost model |
| `theory/counting-statistics.md`, `lambshift.md`, `transport-options.md` | the derivations as QmeQ states them |
| `guide/approaches.md` | the catalogue of each approach's limitations, including the complex-amplitude NaN in energy and heat currents |
| `TODO.md`, `CHANGELOG.md` | development history: which bugs were real, and what they looked like before they were found |

**Deliberately not copied: the solver itself.** `qmeq/approach/`,
`qmeq/specfunc/` and `qmeq/builder/` are not here, and should not be. This
project is a successor in intent, not a fork
([AGENTS.md](../../AGENTS.md)); importing QmeQ's kernels would make it one, and
would entangle a rewrite with code whose conventions are the thing being
reconsidered. QmeQ stays where it belongs: on the other side of a comparison,
in `validation/`.
