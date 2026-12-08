# Counting statistics

A counter assigns a weight to each named lead channel. A particle moving
from a lead into the device contributes its weight to the counted transfer.
For a spinful lead, `counters_of(leads)` supplies a particle counter with
weights `(+1, +1)` and a spin counter with weights `(+1/2, -1/2)` along the
lead's spin axis. With no explicit counters, `solve` reports each channel
separately. The package uses units with `ħ = k_B = 1`.

## Current, noise and the Fano factor

For a transfer $X_a$ accumulated in time $t$, the stationary current is
$\lim_{t\to\infty}\langle X_a\rangle/t$. The zero-frequency noise of two
counters is $\lim_{t\to\infty}\operatorname{Cov}(X_a,X_b)/t$. A unidirectional
Poisson process of single particles has `S = |I|`. Multiply the particle-current
covariance by `2 e²` when comparing with the electrical shot-noise convention in
which `S = 2 e |I_e|`.

```python
import numpy as np
import qmeqng as ng

dot = ng.Hubbard(sites=("d",), spinful=False, energy=0.1)
leads = [
    ng.Lead("L", mu=0.4, temperature=0.2, coupling={"d": 0.05}, spinful=False),
    ng.Lead("R", mu=-0.4, temperature=0.2, coupling={"d": 0.04}, spinful=False),
]
result = ng.solve(
    dot.wire(leads),
    "RTD1",
    counters=ng.counters_of(leads),
    energy=True,
    cumulant_order=3,
)
left = result.current["I_L"]
auto = result.noise[("I_L", "I_L")]
fano = auto / abs(left)
assert left > 0 and fano > 0
assert np.isclose(left, -result.current["I_R"])
assert np.isclose(auto, -result.noise[("I_L", "I_R")])
assert np.allclose(result.cumulants["I_L"][:2], [left, auto])
```

Here the currents have opposite signs because the stationary device conserves
particle number. At zero frequency the two lead transfers are anticorrelated.
At equilibrium the mean current can vanish while thermal noise remains finite,
so the Fano factor is undefined at zero current.

## Energy and heat

With `energy=True`, the heat current from a reservoir is its energy current
minus its chemical potential times its particle current. For a counter spanning
several reservoirs, the subtraction is made per channel before summing.

```python
heat = result.energy_current["I_L"] - leads[0].mu * left
assert np.isclose(result.heat_current["I_L"], heat)
charge_heat = result.charge_heat_noise[("I_L", "I_R")]
```

The example's mixed covariance counts particles at L and heat at R, in that
order. RTD1, RTD2, Davies, ULE and normal-state NEGF provide energy, heat and
mixed covariances with both `energy=True` and `counting=True`. Redfield provides
mean energy and heat currents only for these observables. Nambu NEGF supports
particle counting with the [superconducting counter restrictions](api.md)
and rejects `energy=True`.

## Higher cumulants

`cumulant_order=n` requests the first `n` cumulants along each supplied particle
or spin counter for integer orders 1 through 4. The contour derivative amplifies
numerical roundoff by a factor of $n!/r^n$ at radius $r$. The third entry,
`result.cumulants["I_L"][2]`, is the third cumulant per unit time. The arrays
hold one counting direction at a time. Cross-correlations between two counters
are available in `result.noise`. The RTD calculation includes the Laplace
derivative of the kernel in extracting the cumulants. The quadratic NEGF
calculation uses the scattering determinant. See the
[counting tutorial][tutorial] for a comparison with a renewal-process Fano
factor and the
[contact energy checks](contact-validation.md) for the RTD2 energy covariance.

[tutorial]: https://github.com/maiani/qmeqng/blob/main/examples/07_counting_statistics.ipynb
