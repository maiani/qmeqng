# QmeQ cross-check

Author-side adapters for comparing QmeQ with qmeq-ng. `contracts.py` parses
transport packets, `conversion.py` builds QmeQ inputs, and `observables.py`
extracts currents, cumulants and occupations using the independent Fock-space
operators in `dqd_model.py`. These modules do not depend on the removed
`validation/reference/` solver.

Run the live comparison tests from the qmeq-ng repository root with the
intended QmeQ checkout on `PYTHONPATH`:

```bash
PYTHONPATH=src:/path/to/qmeq QMEQ_BACKEND=cython pytest tests/test_qmeq_crosscheck.py -q
```

`test_energy_parity.py` pins the charge, energy and heat currents against
QmeQ's first-order kernels and `pyRTD`; `test_noise_parity.py` pins the charge
covariance against QmeQ's counting, as an identity where the approximations
coincide and as the known memory-term or `Gamma^3` gap where they do not. QmeQ
has no energy counting, so energy and heat cumulants are graded against
`qmeqng.negf` and the fluctuation--dissipation theorem instead.

`compare_reference.py` is a read-only comparator for externally generated
QmeQ caches and answer keys; it does not generate either. Invoke it as a module:

```bash
python -m validation.qmeq_crosscheck.compare_reference \
  --cache-dir /path/to/qmeq-cache --reference-dir /path/to/answer-keys
```

It compares matching packet files and screens any recorded diagnostics.
RTD2 `N_D` is excluded because this adapter does not reconstruct eliminated
coherences. The benchmark's generators and hidden data remain in its own
repository. Its `authoring/verify_with_qmeqng.sh` checks the current answer
keys against qmeq-ng's public API without vendoring another solver here.

Cross-implementation agreement checks consistency; the shared Lindblad
lineage cannot establish correctness. Direct spectral principal-value tests
in `tests/test_lindblad.py` validate the corrected shift independently.
