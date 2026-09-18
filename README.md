# qmeq-ng

A next-generation quantum master equation solver: Lindblad and real-time
diagrammatic (RTD) kernels with full counting statistics, for interacting
quantum dots with a generic particle-number-conserving Hamiltonian.

## Provenance

This is a copy of the reference solver from

    terminal-bench-science/tasks/physical-sciences/physics/dqd-transport
    at commit bd27c980

which was written as the **answer key** for that benchmark task. The physics is
unchanged by the copy; the derivations behind it are written up separately in
the `qmeq-explainer` note.

> **Read before making this repository public.** It contains a complete,
> validated second-order RTD kernel with counting statistics for exactly the
> model that benchmark grades. Publishing it makes the `dqd-transport` task
> solvable by lookup. That may well be the right trade — but it should be a
> deliberate decision, not a side effect of `git push`.

### What the copy changed (no physics)

- **Benchmark canary markers stripped** — 46 lines across 25 files. Those
  markers exist to tag benchmark material; they must not travel into an
  unrelated package, and they would be leaked verbatim by publication.
- `reference` → `qmeqng`, and `dqd_model` → `qmeqng.models.dqd`.
- Per-file `sys.path` surgery pointing into the benchmark tree replaced by a
  single `tests/conftest.py`.
- The visible input packet is vendored as `tests/fixtures/packet.json`. The
  hidden packet is benchmark-private and is *not* vendored; the tests that
  needed it are dropped from the copied suite.
- Benchmark-only drivers moved to `benchmark-attic/`, outside the package.

## Layout

    src/qmeqng/
      rtd.py             second-order RTD kernel, counting derivatives
      rtd_integrals.py   phi/f/b, the digamma principal value, Ozaki poles,
                         the direct and exchange integrals and their limits
      solver.py          Lindblad and RTD drivers, observables
      canonical_basis.py eigensystem with a fixed phase convention
      contracts.py       benchmark packet schema -- see "next steps"
      models/dqd.py      the double quantum dot, as one model among many
    tests/               physics tests carried over from the benchmark's QA set
    validation/
      negf/              exact non-interacting scattering/NEGF reference, the
                         one anchor not descended from the code it certifies
      qmeq_crosscheck/   comparison against QmeQ, author-side, with its own
                         packet schema and Fock-space operators
    benchmark-attic/     benchmark-specific drivers, kept for reference

## Lindblad shift validation

The ULE uses Nathan--Rudner D7 with corrected D8 from the
[2021 erratum, Eq. (6)](https://doi.org/10.1103/PhysRevB.104.119901).
For lower and upper intermediate charge sectors the corrections are
`delta_f(-x1,-x2)` and `delta_f(y1,y2)`, respectively. Direct geometric
principal-value tests cover each family separately, its assembly, diagonal
perturbation theory, and the common bandwidth logarithm. Agreement with QmeQ
or the benchmark is an additional consistency check, not independent proof.

The vendored benchmark bundle remains an immutable historical characterization;
its superseded Lindblad rows are not current correctness targets. The live
benchmark's regenerated keys are checked by its author-side qmeq-ng verifier.
See [the derivation notes](docs/derivations.md) for energy conventions.

## Next steps

In the order that pays off, and each with its own acceptance test:

1. **Lift the benchmark I/O out of the core.** `contracts.py` is the packet and
   CSV schema of one task; the physics should not import it. `rtd.py` needs
   exactly one constant from it.
2. **Rebuild the first-order kernel as one enumeration** over diagram classes,
   with a separate readable function per class rather than the present nested
   index loops. Acceptance test: it must reproduce the existing `dd`, `dn` and
   `nd` blocks to machine precision. The coherence-to-coherence block
   `W_nn` then falls out rather than being written by hand -- and that block is
   what the partial (slow/fast) elimination needs.
3. **Separate blocks from reduction.** The retained block set is physics;
   whether coherences are eliminated is linear algebra. Schur complements
   compose, so one assembly should serve the population-only, partial and
   full-retention reductions.
4. **Generalise off the double dot.** `canonical_basis` currently reaches into
   `models.dqd` for the mode count; the core should take an eigensystem, not a
   model.
5. **Promote the invariants to tests**: column sums to zero, Hermiticity
   pairing, the Pauli limit, coherence diagonal against the outflow rates,
   agreement between reductions, the equal-temperature limit.

## Requirements

Python 3, NumPy, SciPy. The QmeQ cross-check under `validation/` additionally
needs QmeQ, and is author-side only.
