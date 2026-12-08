# Tutorials

The notebooks include their figures and numerical results. To run them
interactively from the repository root, install the notebook dependencies
and JupyterLab in your active environment:

```sh
python -m pip install -e ".[notebooks]" jupyterlab
python -m jupyterlab examples/
```

To execute a notebook and save its outputs without JupyterLab, install the
`notebooks` extra and run `python scripts/execute_notebooks.py 04`, replacing
`04` with its number. The script records a hash of the code cells. The test
suite checks that hash and executes the notebook assertions. Use `--runslow`
to include tutorial 03's full stability diagram.

The sequence moves from a single orbital through interacting transport,
second order and counting statistics to chains, rings, a spin valve and
superconducting junctions and minimal Kitaev chains. Five of the tutorials
reproduce published results: Stoof and Nazarov's serial double dot (4),
Thielmann *et al.*'s cotunnelling noise (6), König and Martinek's spin
precession (10), the poor man's Majorana spectra of Leijnse and Flensberg and of
Dvir *et al.* (13), and the three-site chain of Bordin *et al.* and ten Haaf
*et al.* (14). See the [references](../docs/references.md).

| | what it teaches |
| --- | --- |
| [01_first_transport_calculation](01_first_transport_calculation.ipynb) | build, wire, solve, read a current and a noise; the same model through the low-level layer |
| [02_coulomb_blockade](02_coulomb_blockade.ipynb) | two resonances from one orbital, their `(T/2) ln 2` shift, and the blockade as an activation energy |
| [03_bias_and_gate_sweeps](03_bias_and_gate_sweeps.ipynb) | the stability diagram, every line of it predicted from the addition energies, and `U` read off it |
| [04_coherence_and_approximations](04_coherence_and_approximations.ipynb) | a dark orbital that only coherent methods can fill, and Stoof and Nazarov's exact current |
| [05_energy_and_heat_transport](05_energy_and_heat_transport.ipynb) | energy and heat currents, the Seebeck effect, a dot as a heat engine, the second law, and second order |
| [06_second_order_and_cotunnelling](06_second_order_and_cotunnelling.ipynb) | elastic and inelastic cotunnelling, and the super-Poissonian noise of Thielmann *et al.* |
| [07_counting_statistics](07_counting_statistics.ipynb) | Fano factors against the renewal formula, lead correlations, and noise that separates methods the current cannot |
| [08_spinless_double_dot](08_spinless_double_dot.ipynb) | `spinful=False`, the exact solution as a tool, and the coherence reductions of second order |
| [09_chains_and_rings](09_chains_and_rings.ipynb) | the basis wall, reading the degeneracy warning, and an Aharonov--Bohm notch |
| [10_quantum_dot_spin_valve](10_quantum_dot_spin_valve.ipynb) | ferromagnetic leads in the low-level layer, the exchange field, and König and Martinek's two signatures |
| [11_andreev_reflection](11_andreev_reflection.ipynb) | a superconducting lead, resonant Andreev reflection, charge in units of `2e`, and the proximity effect |
| [12_josephson_junction](12_josephson_junction.ipynb) | two superconductors and a phase, Andreev bound states, the supercurrent, and junctions no method solves yet |
| [13_poor_mans_majoranas](13_poor_mans_majoranas.ipynb) | the two-site Kitaev chain and its sweet spot, the conductance spectra of Leijnse and Flensberg and of Dvir *et al.*, a proximitised dot, and the spinful device with spin–orbit coupling |
| [14_minimal_kitaev_chain](14_minimal_kitaev_chain.ipynb) | a third site and a second superconductor: cubic protection, edge and bulk zero modes set by the phase, and the five-dot device solved without its Fock space |

`11` to `14` use `"NEGF"` and the exact scattering matrix, the tools that read a
superconducting lead, on non-interacting devices, and grade them against
closed forms. `12` ends with the junctions nothing here solves yet, a biased
one and an interacting one, and shows how each is refused.

## Which method to use

Near a degeneracy, the stationary current and noise can depend on the
coherence between two levels. In v1.0, both RTD1 and RTD2 retain
quasi-degenerate coherences automatically. Tutorials 04, 08 and 09 explicitly
select `ng.RTD(order=1, coherences="eliminate")` for their population-only
comparison. Tutorial 10 shows the role of a degenerate spin doublet.

In a Coulomb-blockade valley, cotunnelling can dominate the sequential current.
Tutorial 06 compares these orders, and tutorial 07 shows how the noise
distinguishes methods with similar mean currents. The
[method guide](../docs/methods.md) describes the validity limits for each
solver.
