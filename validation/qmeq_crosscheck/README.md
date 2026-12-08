# QmeQ cross-check

These adapters compare qmeqng and QmeQ on the same model. `contracts.py`
parses transport packets, `conversion.py` builds QmeQ inputs, and
`observables.py` extracts currents, cumulants and occupations using the
independent Fock-space operators in `dqd_model.py`.

The comparisons require the compiled backend of QmeQ 1.2.0 or later.
Install the `validation` extra from the qmeqng checkout. To validate a local
QmeQ build, install that checkout first in the same environment.

```sh
python -m pip install -e ".[validation]"
python -c "import qmeq; print(qmeq.__version__, qmeq.get_backend_status())"
QMEQ_BACKEND=cython python -m pytest -q tests/test_qmeq_crosscheck.py \
    validation/qmeq_crosscheck validation/negf/test_bridge_qmeq.py
```

`test_energy_parity.py` pins the charge, energy and heat currents against QmeQ's
first-order kernels and `pyRTD`; `test_noise_parity.py` pins the charge
covariance against QmeQ's counting. The first-order RTD comparison isolates
the kernel memory term. At second order the test checks agreement with real
amplitudes and convergence with QmeQ's bandwidth for a tunnel phase. The
energy and heat covariance tests use non-interacting NEGF and equilibrium
fluctuation–dissipation relations.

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
keys against qmeqng's public API without vendoring another solver here.

Cross-implementation agreement checks consistency; the shared Lindblad
lineage cannot establish correctness. Direct spectral principal-value tests
in `tests/test_lindblad.py` validate the corrected shift independently.
