# Contact energy validation

The contact counting construction in `src/qmeqng/rtd/contact.py` follows
`qmeq-explainer/sections/14_heat.tex`, equations `contactsource`,
`compositeline`, `spikefractions`, `contactmarkov`, `contactmoments`,
`freecontactnoise` and `contactmemory`. The companion derivation is pinned by
commit in the
[0.1.1 release notes](https://github.com/maiani/qmeqng/blob/main/CHANGELOG.md#011---2026-10-16).

`tests/test_energy_noise.py` checks the first moment against the contact
current, band-edge cancellation, equilibrium fluctuation-dissipation relations
including an interacting model, and the noninteracting limit against scattering.
The scattering checks bound both the convergence exponent and the error
magnitude at the weakest tested coupling. A one-percent weak-coupling error
bound measures the quality of the perturbative approximation; it is not a
numerical quadrature tolerance or an exact interacting benchmark.

The contact quadrature refinement test varies `_REACH`, `_EPSABS` and `_EPSREL`
individually on an interacting, thermally biased, complex-amplitude model. Each
evaluation creates fresh caches and compares the first, charge-energy and
energy-energy moment blocks. The defaults remain 60 thermal widths, absolute
tolerance `1e-15` and relative tolerance `1e-12`. These private controls make
refinement testable without changing the public API or physical convention.

Refining this interacting fixture tests the quadrature at that operating
point. The scattering comparison supplies an independent continuum reference
in the non-interacting limit.

`tests/test_contact_memory.py` checks the traced contact derivative against
finite differences of the finite-Laplace reservoir response on an interacting
device, including coherent input columns and complex amplitudes. It also pins
the single-level Fermi-slope coefficient, covariance under a degenerate basis
rotation, and the derivative's sign and magnitude in charge-heat noise.
The explainer's `verification/check_contact_memory.py` obtains the underlying
resolvents from exact fermionic commutators using symbolic algebra.

The derivative is order `Gamma^2` in the kernel and its noise contribution is
order `Gamma^3`. It is retained when extracting cumulants without re-expanding
them in the coupling. `EnergyMoments.contact_dz_trace` carries only the traced
row needed for second cumulants, in the stored Laplace orientation; it does not
claim a full finite-Laplace contact superoperator or higher energy cumulants.
