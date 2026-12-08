"""The high-level model and lead helpers.

They are convenience over ``System`` and ``FockSpace``, so what matters is that
they build exactly what the long form builds -- and that the two ways a caller
could silently double a term are refused instead.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng.hubbard import Hubbard, dark_mode_number
from qmeqng.leads import Lead, biased, counters_of


def test_a_spinful_dot_builds_the_hamiltonian_the_long_form_builds():
    dot = Hubbard(
        sites=("1", "2"),
        spinful=True,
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
        expected = expected + (0.08 + 0.03j) * space.transfer(f"1.{spin}", f"2.{spin}")
        expected = expected + (0.08 - 0.03j) * space.transfer(f"2.{spin}", f"1.{spin}")
    n1 = space.n("1.up") + space.n("1.dn")
    n2 = space.n("2.up") + space.n("2.dn")
    expected = expected + 2.5 * (n1 * n2)

    assert np.allclose(dot.hamiltonian(space).matrix, expected.matrix)
    assert dot.hamiltonian().is_hermitian


@pytest.mark.parametrize(
    "build",
    [
        lambda: Hubbard(sites=("a",)),
        lambda: Hubbard.chain(3, hopping=1.0),
        lambda: Lead("L", mu=0.0, temperature=0.05, coupling={"a": 0.1}),
        lambda: dark_mode_number(
            Hubbard(sites=("a", "b"), spinful=True).space(), {"a": 1.0, "b": 1.0}
        ),
    ],
    ids=["Hubbard", "chain", "Lead", "dark_mode_number"],
)
def test_the_local_space_is_always_stated(build):
    """Neither a spin-degenerate orbital nor a spinless level is the obvious
    site, so omitting ``spinful`` is an error rather than a guess."""
    with pytest.raises(TypeError, match="spinful"):
        build()


def test_spinful_fixes_the_local_fock_space():
    """One orbital per site: ``|0>, |up>, |dn>, |up dn>`` or ``|0>, |1>``."""
    spinful = Hubbard(sites=("a", "b"), spinful=True)
    spinless = Hubbard(sites=("a", "b"), spinful=False)
    assert spinful.modes == ("a.up", "a.dn", "b.up", "b.dn")
    assert spinless.modes == ("a", "b")
    assert spinful.space().dim == 4**2
    assert spinless.space().dim == 2**2
    with pytest.raises(ValueError, match="no second spin"):
        Hubbard(sites=("a",), spinful=False, charging=1.0)
    with pytest.raises(ValueError, match="no spin to split"):
        Hubbard(sites=("a",), spinful=False, zeeman=0.1)


@pytest.mark.parametrize("spinful", [True, False])
def test_a_lead_that_does_not_match_the_model_is_refused(spinful):
    """A lead reaches the model's modes by name, so a mismatch has no modes to
    couple to."""
    dot = Hubbard(sites=("a",), spinful=spinful)
    matching = Lead("L", mu=0.0, temperature=0.05, coupling={"a": 0.1}, spinful=spinful)
    other = Lead(
        "R", mu=0.0, temperature=0.05, coupling={"a": 0.1}, spinful=not spinful
    )
    assert dot.wire([matching]).channel_names == matching.channel_names
    with pytest.raises(ValueError, match=r"leads \['R'\] do not match"):
        dot.wire([matching, other])


@pytest.mark.parametrize("spinful", [True, False])
def test_a_site_may_be_any_hashable_label(spinful):
    """A lattice coordinate is a site: ``str`` spells it in the mode names, and
    a lead keyed by the same label reaches exactly those modes."""
    a, b = (0, 0), (0, 1)
    model = Hubbard(
        sites=(a, b), spinful=spinful, energy={a: 0.1}, hopping={(a, b): 0.2}
    )
    lead = Lead("L", mu=0.1, temperature=0.05, coupling={a: 0.1}, spinful=spinful)
    spelled = (
        ("(0, 0).up", "(0, 0).dn", "(0, 1).up", "(0, 1).dn")
        if spinful
        else ("(0, 0)", "(0, 1)")
    )
    assert model.modes == spelled
    reached = {mode for channel in lead.channels() for mode in channel.coupling}
    assert reached == set(spelled[: 2 if spinful else 1])
    model.wire([lead])
    with pytest.raises(ValueError, match="unique"):
        Hubbard(sites=(1, "1"), spinful=spinful)


def test_a_wire_numbers_its_sites_and_closes_into_a_ring():
    wire = Hubbard.chain(4, spinful=False, hopping=0.3, interaction=0.5)
    assert wire.sites == (1, 2, 3, 4)
    assert set(wire.hopping) == set(wire.interaction) == {(1, 2), (2, 3), (3, 4)}
    ring = Hubbard.chain(4, spinful=False, hopping=0.3, interaction=0.5, closed=True)
    assert (
        set(ring.hopping) == set(ring.interaction) == {(1, 2), (2, 3), (3, 4), (4, 1)}
    )
    with pytest.raises(ValueError, match="at least three sites"):
        Hubbard.chain(2, spinful=False, hopping=0.3, closed=True)
    with pytest.raises(ValueError, match="needs a closed wire"):
        Hubbard.chain(4, spinful=False, hopping=0.3, flux=0.1)


@pytest.mark.parametrize("n_sites", [3, 5])
@pytest.mark.parametrize("flux", [0.7, np.pi, -2.1])
def test_a_threaded_ring_has_the_levels_its_flux_predicts(n_sites, flux):
    """The hopping product round ``1 -> ... -> n -> 1`` is ``t^n e^{i flux}``,
    and the one-electron levels are ``eps + 2 t cos((2 pi m + flux) / n)``."""
    t, eps = 0.3, -0.2
    ring = Hubbard.chain(
        n_sites, spinful=False, hopping=t, energy=eps, closed=True, flux=flux
    )
    loop = [*zip(range(1, n_sites), range(2, n_sites + 1)), (n_sites, 1)]
    assert np.prod([ring.hopping[bond] for bond in loop]) == pytest.approx(
        t**n_sites * np.exp(1j * flux), abs=1e-14
    )
    m = np.arange(n_sites)
    predicted = np.sort(eps + 2 * t * np.cos((2 * np.pi * m + flux) / n_sites))
    assert np.allclose(np.linalg.eigvalsh(ring.one_body()), predicted, atol=1e-14)


def _conductances(model, contacts, energy=0.05):
    """``G[to][from]`` between single-channel spinless probes, at zero temperature."""
    leads = [
        Lead(name, mu=0.0, temperature=0.05, coupling=coupling, spinful=False)
        for name, coupling in contacts.items()
    ]
    matrix = ng.scattering_matrix(model.wire(leads), [energy])
    return {a: {b: matrix.conductance(a, b)[0] for b in contacts} for a in contacts}


def test_a_three_terminal_ring_is_nonreciprocal_as_a_field_requires():
    """Onsager--Buttiker: ``G_ab(flux) = G_ba(-flux)``, since conjugating the
    Hamiltonian reverses the flux; and ``G_ab != G_ba`` at a generic flux, since
    a field breaks time reversal and three probes can see it."""
    contacts = {"A": {1: 0.4}, "B": {3: 0.4}, "C": {5: 0.4}}
    flux, t, eps = 0.9, 0.3, 0.02
    # On the m = 1 level, where the probes transmit and the chirality is large.
    level = eps + 2 * t * np.cos((2 * np.pi + flux) / 6)

    def conductances(flux):
        ring = Hubbard.chain(
            6, spinful=False, hopping=t, energy=eps, closed=True, flux=flux
        )
        return _conductances(ring, contacts, energy=level)

    forward, backward = conductances(flux), conductances(-flux)
    for a in contacts:
        for b in contacts:
            assert forward[a][b] == pytest.approx(backward[b][a], abs=1e-12)
    assert abs(forward["A"]["B"] - forward["B"]["A"]) > 0.1 * abs(forward["A"]["B"])


def test_spreading_the_flux_is_a_gauge_choice_only_for_single_site_contacts():
    """The even spread and the whole phase on the closing bond agree for leads
    that each touch one site, and disagree once a lead touches two: it closes a
    smaller loop, which the two placements thread differently."""
    flux, t = 1.1, 0.3
    spread = Hubbard.chain(
        4, spinful=False, hopping=t, energy=0.02, closed=True, flux=flux
    )
    closing = Hubbard(
        sites=(1, 2, 3, 4),
        spinful=False,
        energy=0.02,
        hopping={(1, 2): t, (2, 3): t, (3, 4): t, (4, 1): t * np.exp(1j * flux)},
    )
    single = {"A": {1: 0.4}, "B": {3: 0.4}}
    assert _conductances(spread, single)["A"]["B"] == pytest.approx(
        _conductances(closing, single)["A"]["B"], abs=1e-12
    )
    bridged = {"A": {1: 0.4, 2: 0.4}, "B": {3: 0.4}}
    assert (
        abs(
            _conductances(spread, bridged)["A"]["B"]
            - _conductances(closing, bridged)["A"]["B"]
        )
        > 1e-3
    )


def test_scalars_broadcast_over_orbitals():
    dot = Hubbard(sites=("a", "b", "c"), spinful=True, energy=-0.5, charging=3.0)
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
    dot = Hubbard(sites=("a", "b", "c"), spinful=True, interaction=1.0)
    pairs = dot._interaction_pairs()
    assert set(pairs) == {("a", "b"), ("a", "c"), ("b", "c")}


def test_listing_a_hop_twice_is_refused_rather_than_doubled():
    """The Hermitian partner is added automatically, so a second entry would
    double the term silently."""
    with pytest.raises(ValueError, match="would double the term silently"):
        Hubbard(
            sites=("a", "b"), spinful=True, hopping={("a", "b"): 1.0, ("b", "a"): 1.0}
        )
    with pytest.raises(ValueError, match="joins a site to itself"):
        Hubbard(sites=("a",), spinful=True, hopping={("a", "a"): 1.0})
    with pytest.raises(ValueError, match="unique"):
        Hubbard(sites=("a", "a"), spinful=True)


def test_unknown_orbitals_in_a_parameter_are_refused():
    with pytest.raises(ValueError, match="unknown sites"):
        Hubbard(sites=("a",), spinful=True, energy={"b": 1.0}).hamiltonian()


def test_a_bad_zeeman_shape_is_refused():
    with pytest.raises(ValueError, match="three components"):
        Hubbard(sites=("a",), spinful=True, zeeman={"a": (1.0, 2.0)})


@pytest.mark.parametrize(
    "parameters",
    [
        {"zeeman": {"b": 0.1}},
        {"charging": {"b": 1.0}},
        {"interaction": {("a", "b"): 1.0}},
    ],
)
def test_a_parameter_on_an_unknown_site_is_refused_at_definition(parameters):
    with pytest.raises(ValueError, match="unknown sites"):
        Hubbard(sites=("a",), spinful=True, **parameters)


@pytest.mark.parametrize(
    "parameters",
    [
        {"energy": 0.1 + 0.2j},
        {"charging": {"a": 1.0j}},
        {"interaction": 0.5j},
    ],
)
def test_an_imaginary_energy_or_interaction_is_refused(parameters):
    with pytest.raises(ValueError, match="must be real"):
        Hubbard(sites=("a", "b"), spinful=True, **parameters)


def test_a_non_finite_scalar_hopping_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        Hubbard(sites=("a", "b"), spinful=True, hopping={("a", "b"): np.nan})


def test_gating_shifts_every_level_together():
    dot = Hubbard(sites=("a", "b"), spinful=True, energy={"a": 1.0, "b": -2.0})
    shifted = dot.gated(0.5)
    space = shifted.space()
    difference = shifted.hamiltonian(space).matrix - dot.hamiltonian(space).matrix
    number = space.number.matrix
    assert np.allclose(difference, -0.5 * number)


def test_a_spinful_lead_is_two_channels():
    lead = Lead(
        "L", mu=0.2, temperature=0.05, coupling={"1": 0.3, "2": 0.1}, spinful=True
    )
    channels = lead.channels()
    assert [channel.name for channel in channels] == ["L.up", "L.dn"]
    assert all(channel.mu == 0.2 for channel in channels)
    assert channels[0].coupling == {"1.up": 0.3, "2.up": 0.1}
    assert channels[1].coupling == {"1.dn": 0.3, "2.dn": 0.1}


def test_counters_are_the_sum_and_the_difference():
    leads = [
        Lead("L", mu=0.2, temperature=0.05, coupling={"1": 0.3}, spinful=True),
        Lead("R", mu=-0.2, temperature=0.05, coupling={"1": 0.3}, spinful=True),
    ]
    counters = counters_of(leads)
    assert counters["I_L"] == {"L.up": 1.0, "L.dn": 1.0}
    assert counters["I_L_spin"] == {"L.up": 0.5, "L.dn": -0.5}
    assert set(counters) == {"I_L", "I_L_spin", "I_R", "I_R_spin"}
    assert set(counters_of(leads, spin=False)) == {"I_L", "I_R"}


def test_a_spinless_lead_is_one_channel_with_no_spin_current():
    lead = Lead("P", mu=0.0, temperature=0.05, coupling={"1": 0.3}, spinful=False)
    (channel,) = lead.channels()
    assert channel.name == "P"
    assert dict(channel.coupling) == {"1": 0.3}
    with pytest.raises(ValueError, match="spinless"):
        lead.spin_counter()
    assert set(counters_of([lead])) == {"I_P"}


def test_biased_splits_two_leads_symmetrically():
    leads = [
        Lead("L", mu=0.0, temperature=0.05, coupling={"1": 0.3}, spinful=True),
        Lead("R", mu=0.0, temperature=0.05, coupling={"1": 0.3}, spinful=True),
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
    dot = Hubbard(sites=("1", "2"), spinful=True)
    space = dot.space()
    coupling = {"1": 0.3 + 0.1j, "2": -0.2}
    dark = dark_mode_number(space, coupling, spinful=True)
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
    bright = (
        sum(coupling[site] * space.cdag(f"{site}.up").matrix for site in ("1", "2"))
        / norm
    )
    occupied = bright @ empty
    assert occupied.conj() @ (dark.matrix @ occupied) == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(ValueError, match="two-dimensional space"):
        dark_mode_number(space, {"1": 1.0}, spinful=True)


def test_the_whole_high_level_path_solves():
    dot = Hubbard(
        sites=("1", "2"),
        spinful=True,
        energy={"1": -0.4, "2": -0.2},
        hopping={("1", "2"): 0.05},
        charging=1.5,
        interaction=0.8,
        zeeman=0.02,
    )
    leads = biased(
        [
            Lead("L", mu=0.0, temperature=0.05, coupling={"1": 0.06}, spinful=True),
            Lead("R", mu=0.0, temperature=0.05, coupling={"2": 0.05}, spinful=True),
        ],
        bias=0.5,
    )
    result = ng.solve(dot.wire(leads), "RTD1", counters=counters_of(leads))
    assert set(result.current) == {"I_L", "I_L_spin", "I_R", "I_R_spin"}
    assert result.current["I_L"] + result.current["I_R"] == pytest.approx(
        0.0, abs=1e-14
    )


def test_a_lead_with_a_reservoir_its_channels_refuse_is_refused_at_definition():
    with pytest.raises(ValueError, match="positive and finite"):
        Lead("L", mu=0.0, temperature=-0.1, coupling={"a": 0.1}, spinful=True)
    with pytest.raises(ValueError, match="couples to no mode"):
        Lead("L", mu=0.0, temperature=0.1, coupling={}, spinful=False)
