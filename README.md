# qmeqng

qmeqng calculates stationary transport and zero-frequency counting statistics
for finite fermionic devices coupled to leads. A single model can be solved with
several quantum master equations or, for a quadratic device, exactly with
non-equilibrium Green's functions (NEGF).

## Installation

Use Python 3.14 or later. NumPy and SciPy are the runtime dependencies. The
distribution is named `qmeqng` and the import is `qmeqng`.

From the [prefix.dev](https://prefix.dev) channel, with pixi or conda:

```sh
pixi workspace channel add https://prefix.dev/andmai/science
pixi add qmeqng
# or
conda install -c https://prefix.dev/andmai/science -c conda-forge qmeqng
```

From a [GitHub release](https://github.com/maiani/qmeqng/releases), install
the wheel with `python -m pip install ./qmeqng-1.0.0-py3-none-any.whl`. From
the repository root, install into your active environment with:

```sh
python -m pip install .
```

## Quick start

```python
import qmeqng as ng

# One spinful orbital with charging energy U, between two biased leads.
dot = ng.Hubbard(sites=("d",), spinful=True, energy=0.0, zeeman=0.2, charging=20.0)
leads = ng.biased(
    [
        ng.Lead("L", mu=0.0, temperature=1.0, coupling={"d": 0.1}, spinful=True),
        ng.Lead("R", mu=0.0, temperature=1.0, coupling={"d": 0.1}, spinful=True),
    ],
    bias=5.0,
)
counters = ng.counters_of(leads)

for method in ("RTD1", "Redfield", "Davies", "ULE", "RTD2"):
    result = ng.solve(dot.wire(leads), method, counters=counters)
    print(method, result.current["I_L"], result.noise[("I_L", "I_L")])

# Without the interaction the same device is solved exactly.
free = ng.Hubbard(sites=("d",), spinful=True, energy=0.0, zeeman=0.2, charging=0.0)
exact = ng.solve(free.wire(leads), "NEGF", counters=counters)
```

Positive particle current flows from a lead into the device. Here
`I_L` sums the two spin channels in the left lead and
`noise[("I_L", "I_L")]` is the variance of that transfer per unit time.

## Choosing a solver

| Physical problem | Methods in v1.0 |
| --- | --- |
| Sequential tunnelling through an interacting device with normal leads | `RTD1` retains driven, quasi-degenerate coherences automatically. `Redfield` retains all coherences with Bloch–Redfield transition weights. |
| A positive density matrix at first order | `Davies` uses the secular approximation. `ULE` retains nonsecular coherences. |
| Cotunnelling through an interacting device with normal leads | `RTD2` includes terms through second order in the tunnel broadening and selects coherences automatically. The device must conserve particle number. |
| Quadratic device, including stationary superconducting junctions | `NEGF` treats the coupling to the leads to all orders. Superconducting reservoirs must share a chemical potential. |

A static pairing term on the **device** is supported by the first-order methods
with normal leads. A finite superconducting gap in a **lead** requires the
quadratic Nambu NEGF solver in v1.0. For a solved point,
`result.diagnostics.problems()` reports numerical and weak-coupling checks.
The method guide gives the assumptions behind each approximation.
[Method guide](docs/methods.md)

## Documentation and examples

The [documentation overview](docs/index.md) links the guides by question.
To preview the Zensical site from a checkout, run:

```sh
python -m pip install -e ".[docs]"
python -m zensical serve
```

Run `python -m zensical build --clean --strict` to generate the site in `site/`.

- [API guide](docs/api.md) covers model construction, counter definitions,
  result fields and coupling sweeps.
- [Counting statistics](docs/counting-statistics.md) explains signs, noise
  normalisation, energy and heat, and higher cumulants.
- [Tutorial notebooks](examples/README.md) include Coulomb blockade, spin
  valves, Andreev reflection and Josephson junctions.
- [Derivation notes](docs/derivations.md) and [references](docs/references.md)
  connect the kernels to formulas and validation cases.
- [Release notes](CHANGELOG.md) describe the changes by version.

## Development and validation

From a checkout, install the development dependencies and run the checks:

```sh
python -m pip install -e ".[dev]"
ruff check .
rumdl check .
python -m pytest tests
```

Use `rumdl fmt .` to format Markdown. Add `--runslow` to pytest to include the
longer reference sweeps and the stability-diagram notebook. Independent
finite-mode checks and comparisons with QmeQ are described in the
[validation guide](validation/NOTE.md).

qmeqng has its own solver and API. The adapter
`qmeqng.compat.system_from_qmeq` reads supported QmeQ model inputs. The
double-dot regression fixture records reference values from the
`dqd-transport` benchmark. Its provenance and known discrepancies are documented
in [the comparison tests](tests/test_dqd_reference.py).

## License

[MIT](LICENSE.md)
