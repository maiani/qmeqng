# qmeqng documentation

qmeqng calculates stationary currents, noise and higher cumulants for finite
fermionic devices coupled to leads. Compare quantum master equations on the
same device, or solve a quadratic device exactly with non-equilibrium Green's
functions.

## First calculation

With Python 3.14 or later, install from a checkout with
`python -m pip install .`. The [installation guide][install] also covers Conda
and release wheels.

This spinless level connects a source at positive chemical potential to a
drain at negative chemical potential. The Davies solver gives the stationary
particle current from each lead into the level.

```python
import qmeqng as ng

dot = ng.Hubbard(sites=("d",), spinful=False, energy=0.0)
leads = [
    ng.Lead("L", mu=0.5, temperature=1.0, coupling={"d": 0.1}, spinful=False),
    ng.Lead("R", mu=-0.5, temperature=1.0, coupling={"d": 0.1}, spinful=False),
]
result = ng.solve(dot.wire(leads), "Davies", counters=ng.counters_of(leads))
print(result.current["I_L"], result.current["I_R"])
```

The two currents have equal magnitudes. The source current is positive. The
[first transport notebook][first] builds a spinful dot using both the Hubbard
and operator APIs.

[install]: https://github.com/maiani/qmeqng/blob/main/README.md#installation
[first]: https://github.com/maiani/qmeqng/blob/main/examples/01_first_transport_calculation.ipynb

## Guides

| Question | Guide |
| --- | --- |
| How do I define a device and read its stationary state? | [Model and solver API](api.md) |
| Which approximation applies to my device and reservoirs? | [Methods and validity](methods.md) |
| What do the current signs, noise and higher cumulants mean? | [Counting statistics](counting-statistics.md) |
| How do I reproduce a transport calculation? | [Fourteen worked tutorials](https://github.com/maiani/qmeqng/blob/main/examples/README.md) |
| Which analytical limits and independent calculations test the solver? | [Validation](https://github.com/maiani/qmeqng/blob/main/validation/NOTE.md) and [contact energy checks](contact-validation.md) |
| Where do the equations come from? | [Derivations and corrections](derivations.md) and [references by citation key](references.md) |

The module docstrings give the pair-basis convention, state ordering, amplitude
normalisation and other details needed to work directly with the kernels.
Citations of the form `[explainer:eq:Wfinal]` identify equations in the
companion `qmeq-explainer` note. The citation tests check those labels when that
checkout is available. The documentation tests execute the Python examples in
this directory in order, with a separate namespace for each page.
