"""The high-level model and lead helpers.

They are convenience over ``System`` and ``FockSpace``, so what matters is that
they build exactly what the long form builds -- and that the two ways a caller
could silently double a term are refused instead.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng.hubbard import Hubbard, biased
from qmeqng.leads import Lead, counters_of, dark_mode_number


def test_a_spinful_dot_builds_the_hamiltonian_the_long_form_builds():
    dot = Hubbard(
        sites=("1", "2"),
        energy={"1": -1.2, "2": -1.0},
        hopping={("1", "2"): 0.08 + 0.03j},
        charging={"1": 4.0, "2": 4.2},
        interaction=2.5,
        zeeman={"1": (0.03, 0.025, 0.09), "2": 0.07},
    )
    space = dot.space()
    assert space.modes == ("1.up", "1.dn", "2.up", "2.dn")

    expected = space.zero
    for orbital, energy, charging in (("1", -1.2, 4.0), ("2", -1.0, 4.2)):
        up, down = f"{orbital}.up", f"{orbital}.dn"
        expected = expected + energy * (space.n(up) + space.n(down))
        expected = expected + charging * (space.n(up) * space.n(down))
    for orbital, (bx, by, bz) in (("1", (0.03, 0.025, 0.09)), ("2", (0.0, 0.0, 0.07))):
        up, down = f"{orbital}.up", f"{orbital}.dn"
        expected = expected + 0.5 * bz * (space.n(up) - space.n(down))
        expected = expected + 0.5 * (bx - 1j * by) * space.transfer(up, down)
        expected = expected + 0.5 * (bx + 1j * by) * space.transfer(down, up)
    for spin in ("up", "dn"):
        expected = expected + (0.08 + 0.03j) * space.transfer(
            f"1.{spin}", f"2.{spin}"
        )
        expected = expected + (0.08 - 0.03j) * space.transfer(
            f"2.{spin}", f"1.{spin}"
        )
    n1 = space.n("1.up") + space.n("1.dn")
    n2 = space.n("2.up") + space.n("2.dn")
    expected = expected + 2.5 * (n1 * n2)

    assert np.allclose(dot.hamiltonian(space).matrix, expected.matrix)
    assert dot.hamiltonian().is_hermitian


def test_scalars_broadcast_over_orbitals():
    dot = Hubbard(sites=("a", "b", "c"), energy=-0.5, charging=3.0)
    space = dot.space()
    total = sum(
        space.n(f"{orbital}.{spin}").matrix
        for orbital in ("a", "b", "c")
        for spin in ("up", "dn")
    )
    charging = sum(
        space.n(f"{orbital}.up").matrix @ space.n(f"{orbital}.dn").matrix
        for orbital in ("a", "b", "c")
    )
    assert np.allclose(dot.hamiltonian().matrix, -0.5 * total + 3.0 * charging)


def test_a_scalar_interorbital_applies_to_every_distinct_pair():
    dot = Hubbard(sites=("a", "b", "c"), interaction=1.0)
    pairs = dot._interaction_pairs()
    assert set(pairs) == {("a", "b"), ("a", "c"), ("b", "c")}


def test_listing_a_hop_twice_is_refused_rather_than_doubled():
    """The Hermitian partner is added automatically, so a second entry would
    double the term silently."""
    with pytest.raises(ValueError, match="would double the term silently"):
        Hubbard(sites=("a", "b"), hopping={("a", "b"): 1.0, ("b", "a"): 1.0})
    with pytest.raises(ValueError, match="joins a site to itself"):
        Hubbard(sites=("a",), hopping={("a", "a"): 1.0})
    with pytest.raises(ValueError, match="unique"):
        Hubbard(sites=("a", "a"))


def test_unknown_orbitals_in_a_parameter_are_refused():
    with pytest.raises(ValueError, match="unknown sites"):
        Hubbard(sites=("a",), energy={"b": 1.0}).hamiltonian()


def test_a_bad_zeeman_shape_is_refused():
    dot = Hubbard(sites=("a",), zeeman={"a": (1.0, 2.0)})
    with pytest.raises(ValueError, match="three components"):
        dot.hamiltonian()


def test_gating_shifts_every_level_together():
    dot = Hubbard(sites=("a", "b"), energy={"a": 1.0, "b": -2.0})
    shifted = dot.gated(0.5)
    space = shifted.space()
    difference = shifted.hamiltonian(space).matrix - dot.hamiltonian(space).matrix
    number = space.number.matrix
    assert np.allclose(difference, -0.5 * number)


def test_a_spinful_lead_is_two_channels():
    lead = Lead("L", mu=0.2, temperature=0.05, coupling={"1": 0.3, "2": 0.1})
    channels = lead.channels()
    assert [channel.name for channel in channels] == ["L.up", "L.dn"]
    assert all(channel.mu == 0.2 for channel in channels)
    assert channels[0].coupling == {"1.up": 0.3, "2.up": 0.1}
    assert channels[1].coupling == {"1.dn": 0.3, "2.dn": 0.1}


def test_counters_are_the_sum_and_the_difference():
    leads = [
        Lead("L", mu=0.2, temperature=0.05, coupling={"1": 0.3}),
        Lead("R", mu=-0.2, temperature=0.05, coupling={"1": 0.3}),
    ]
    counters = counters_of(leads)
    assert counters["I_L"] == {"L.up": 1.0, "L.dn": 1.0}
    assert counters["I_L_spin"] == {"L.up": 0.5, "L.dn": -0.5}
    assert set(counters) == {"I_L", "I_L_spin", "I_R", "I_R_spin"}
    assert set(counters_of(leads, spin=False)) == {"I_L", "I_R"}


def test_a_polarised_lead_has_no_spin_current():
    lead = Lead(
        "P", mu=0.0, temperature=0.05, coupling={"1": 0.3}, spins=("up",)
    )
    assert len(lead.channels()) == 1
    with pytest.raises(ValueError, match="two spin labels"):
        lead.spin_counter()
    assert set(counters_of([lead])) == {"I_P"}


def test_biased_splits_two_leads_symmetrically():
    leads = [
        Lead("L", mu=0.0, temperature=0.05, coupling={"1": 0.3}),
        Lead("R", mu=0.0, temperature=0.05, coupling={"1": 0.3}),
    ]
    left, right = biased(leads, bias=0.4, thermal_bias=0.02)
    assert (left.mu, right.mu) == (0.2, -0.2)
    assert left.temperature == pytest.approx(0.06)
    assert right.temperature == pytest.approx(0.04)
    with pytest.raises(ValueError, match="splits two leads"):
        biased(leads[:1], bias=0.4)


def test_the_dark_mode_is_orthogonal_to_the_coupling_it_names():
    """It is the combination the lead cannot reach, so a state prepared in it
    is dark to that lead."""
    dot = Hubbard(sites=("1", "2"))
    space = dot.space()
    coupling = {"1": 0.3 + 0.1j, "2": -0.2}
    dark = dark_mode_number(space, coupling)
    assert dark.is_hermitian
    eigenvalues = np.linalg.eigvalsh(dark.matrix)
    assert eigenvalues.min() > -1e-12
    assert eigenvalues.max() == pytest.approx(2.0, abs=1e-12)
    # The dark mode annihilates whatever the lead's own combination creates:
    # one electron in the bright mode has zero dark occupation. The lead
    # couples through ``sum_i g_i d^dag_i`` [qmeqng.system], so the bright
    # creation operator carries ``g`` unconjugated.
    empty = np.zeros(space.dim, dtype=complex)
    empty[0] = 1.0
    norm = np.sqrt(sum(abs(value) ** 2 for value in coupling.values()))
    bright = sum(
        coupling[site] * space.cdag(f"{site}.up").matrix
        for site in ("1", "2")
    ) / norm
    occupied = bright @ empty
    assert occupied.conj() @ (dark.matrix @ occupied) == pytest.approx(
        0.0, abs=1e-14
    )
    with pytest.raises(ValueError, match="two-dimensional space"):
        dark_mode_number(space, {"1": 1.0})


def test_the_whole_high_level_path_solves():
    dot = Hubbard(
        sites=("1", "2"),
        energy={"1": -0.4, "2": -0.2},
        hopping={("1", "2"): 0.05},
        charging=1.5,
        interaction=0.8,
        zeeman=0.02,
    )
    leads = biased(
        [
            Lead("L", mu=0.0, temperature=0.05, coupling={"1": 0.06}),
            Lead("R", mu=0.0, temperature=0.05, coupling={"2": 0.05}),
        ],
        bias=0.5,
    )
    result = ng.solve(dot.wire(leads), "RTD1", counters=counters_of(leads))
    assert set(result.current) == {"I_L", "I_L_spin", "I_R", "I_R_spin"}
    assert result.current["I_L"] + result.current["I_R"] == pytest.approx(
        0.0, abs=1e-14
    )
