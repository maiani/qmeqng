# Tutorials

Jupyter notebooks, committed with their outputs so that they read as
documents here. To run them, install the `notebooks` extra and open them from
the repository root:

    pip install -e ".[notebooks]"
    jupyter lab examples/

After editing one, refresh its outputs with

    python scripts/execute_notebooks.py 04

which runs it top to bottom and records a hash of its code cells.
`tests/test_examples.py` executes every notebook, checks that its outputs come
from the code it shows, and relies on the `assert`s each one makes about its
own claims, so a change that breaks a tutorial fails the suite.

The sequence moves from a single orbital through interacting transport,
second order and counting statistics to chains, rings, a spin valve and
superconducting junctions and minimal Kitaev chains. Five of the tutorials
reproduce published results: Stoof and Nazarov's serial double dot (4),
Thielmann *et al.*'s cotunnelling noise (6), König and Martinek's spin
precession (10), the poor man's Majorana spectra of Leijnse and Flensberg and of
Dvir *et al.* (13), and the three-site chain of Bordin *et al.* and ten Haaf
*et al.* (14). The references are in `docs/references.md`.

| | what it teaches |
|---|---|
| `01_first_transport_calculation` | build, wire, solve, read a current and a noise; the same model through the low-level layer |
| `02_coulomb_blockade` | two resonances from one orbital, their `(T/2) ln 2` shift, and the blockade as an activation energy |
| `03_bias_and_gate_sweeps` | the stability diagram, every line of it predicted from the addition energies, and `U` read off it |
| `04_coherence_and_approximations` | a dark orbital that only coherent methods can fill, and Stoof and Nazarov's exact current |
| `05_energy_and_heat_transport` | energy and heat currents, the Seebeck effect, a dot as a heat engine, the second law, and second order |
| `06_second_order_and_cotunnelling` | elastic and inelastic cotunnelling, and the super-Poissonian noise of Thielmann *et al.* |
| `07_counting_statistics` | Fano factors against the renewal formula, lead correlations, and noise that separates methods the current cannot |
| `08_spinless_double_dot` | `spinful=False`, the exact solution as a tool, and the coherence reductions of second order |
| `09_chains_and_rings` | the basis wall, reading the degeneracy warning, and an Aharonov--Bohm notch |
| `10_quantum_dot_spin_valve` | ferromagnetic leads in the low-level layer, the exchange field, and König and Martinek's two signatures |
| `11_andreev_reflection` | a superconducting lead, resonant Andreev reflection, charge in units of `2e`, and the proximity effect |
| `12_josephson_junction` | two superconductors and a phase, Andreev bound states, the supercurrent, and junctions no method solves yet |
| `13_poor_mans_majoranas` | the two-site Kitaev chain and its sweet spot, the conductance spectra of Leijnse and Flensberg and of Dvir *et al.*, a proximitised dot, and the spinful device with spin–orbit coupling |
| `14_minimal_kitaev_chain` | a third site and a second superconductor: cubic protection, edge and bulk zero modes set by the phase, and the five-dot device solved without its Fock space |

`11` to `14` use `"NEGF"` and the exact scattering matrix, the tools that read a
superconducting lead, on non-interacting devices, and grade them against
closed forms. `12` ends with the junctions nothing here solves yet, a biased
one and an interacting one, and shows how each is refused.

## Which method to use

The tutorials keep returning to one rule, so it is worth stating once. Every
method here shares the golden-rule rates, so at weak coupling and with split
levels they agree on the current. They part in three places:

- **Near a degeneracy.** When a same-charge splitting is not large against the
  broadening, the coherence between the two states carries weight. `RTD1` drops
  it, and so does a secular generator between states that are not exactly
  degenerate; `Redfield`, `ULE` and `RTD2` keep it. Tutorials 4, 8, 9 and 10
  show four different ways this matters.
- **Inside a Coulomb valley.** First order sees only thermally activated
  transport there; the cotunnelling current is second order (Tutorial 6).
- **In the noise.** A second cumulant is more sensitive than a current to both
  of the above (Tutorials 6 and 7).

`Redfield` and `RTD(order=1, coherences="keep")` are not the same kernel. Both
keep their coherences, and they differ in where a coherent column reads its
Fermi weight: `Redfield` dresses each amplitude at its own transition energy,
and the real-time kernel reads it off the cut. They agree exactly wherever the
index the cut leaves untouched is a population label, and differ at that
pair's splitting otherwise. Both are first-order closures, so the gap is
`Gamma^2` and neither is wrong.
