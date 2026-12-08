# qmeq-ng documentation

For a first calculation, follow the [installation and quick start](../README.md)
or open the
[first transport notebook](../examples/01_first_transport_calculation.ipynb).
The notebook constructs the same dot using both the Hubbard and operator APIs.

| Question | Guide |
| --- | --- |
| How do I define a device and read its stationary state? | [Model and solver API](api.md) |
| Which approximation applies to my device and reservoirs? | [Methods and validity](methods.md) |
| What do the current signs, noise and higher cumulants mean? | [Counting statistics](counting-statistics.md) |
| How do I reproduce a transport calculation? | [Fourteen worked tutorials](../examples/README.md) |
| Which analytical limits and independent calculations test the solver? | [Validation](../validation/NOTE.md) and [contact energy checks](contact-validation.md) |
| Where do the equations come from? | [Derivations and corrections](derivations.md) and [references by citation key](references.md) |

The module docstrings give the pair-basis convention, state ordering, amplitude
normalisation and other details needed to work directly with the kernels.
Citations of the form `[explainer:eq:Wfinal]` identify equations in the
companion `qmeq-explainer` note. The citation tests check those labels when that
checkout is available. The documentation tests execute the Python examples in
this directory in order, with a separate namespace for each page.
