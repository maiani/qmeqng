"""Each screen fires on a point that deserves it and stays quiet otherwise.

A diagnostic that never fires is worthless and a diagnostic that always fires is
worse, so every test here comes in that pair. The identity screens are driven by
corrupting a result, because a genuine violation would be a bug elsewhere and
could not be summoned on demand; the two domain screens are driven by real
operating points, because those fail on their own.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import systems

from qmeqng import RTD, solve
from qmeqng.result import StationaryState
from qmeqng.diagnostics import (
    Diagnostics,
    DomainError,
    diagnose,
    splitting_over_broadening,
)


def _with_density(result, density):
    """The same result with its density matrix replaced, to break a screen."""
    return replace(
        result,
        state=StationaryState(result.system, density, result.escape_rates),
    )


@pytest.fixture(scope="module")
def clean():
    """A well-behaved point: weak coupling, well separated levels."""
    return solve(systems.interacting_dot(scale=0.02), "RTD2")


def _slightly_negative(density: np.ndarray) -> np.ndarray:
    """A copy whose smallest population is -1e-6 of the largest, trace intact.

    Written as one helper because a negativity test that also broke the trace
    would be testing the trace screen instead.
    """
    density = density.copy()
    populations = np.real(np.diag(density))
    lowest, highest = int(np.argmin(populations)), int(np.argmax(populations))
    target = -1.0e-6 * populations[highest]
    density[highest, highest] += populations[lowest] - target
    density[lowest, lowest] = target
    return density


def test_a_good_point_passes_every_screen(clean):
    assert clean.diagnostics.problems() == []
    assert str(clean.diagnostics) == "all screens passed"
    clean.diagnostics.check()


def test_the_diagnostics_property_is_the_module_function(clean):
    assert clean.diagnostics == diagnose(clean)


def test_a_broken_trace_is_reported(clean):
    broken = _with_density(clean, clean.density * 1.01)
    problems = broken.diagnostics.problems()
    assert any("trace" in line for line in problems)
    with pytest.raises(DomainError, match="not normalised"):
        broken.diagnostics.check()


def test_a_non_hermitian_density_matrix_is_reported(clean):
    density = clean.density.copy()
    density[0, 1] += 0.01j
    problems = _with_density(clean, density).diagnostics.problems()
    assert any("Hermitian" in line for line in problems)


def test_a_negative_population_is_reported(clean):
    density = clean.density.copy()
    density[0, 0] = -0.05
    density[1, 1] += 0.05
    problems = _with_density(clean, density).diagnostics.problems()
    assert any("physical region" in line for line in problems)


def test_the_negativity_is_relative_to_the_largest_population(clean):
    """A negative population a thousand times smaller than the largest is not
    a failure: the truncation is allowed to put a little weight below zero."""
    density = _slightly_negative(clean.density)
    diagnostics = _with_density(clean, density).diagnostics
    assert diagnostics.negativity == pytest.approx(1.0e-6, rel=1e-3)
    assert diagnostics.problems() == []


def test_a_broken_current_conservation_is_reported(clean):
    currents = clean.current_array.copy()
    currents[0] *= 1.5
    problems = replace(clean, current_array=currents).diagnostics.problems()
    assert any("sum to zero" in line for line in problems)


def test_an_asymmetric_covariance_is_reported(clean):
    covariance = np.asarray(clean.noise_array).copy()
    covariance[0, 1] += 0.3 * abs(covariance[0, 0])
    problems = replace(clean, noise_array=covariance).diagnostics.problems()
    assert any("not symmetric" in line for line in problems)


def test_a_negative_covariance_eigenvalue_is_reported(clean):
    scale = float(np.max(np.abs(clean.noise_array)))
    covariance = np.asarray(clean.noise_array) - 2.0 * scale * np.eye(
        clean.noise_array.shape[0]
    )
    problems = replace(clean, noise_array=covariance).diagnostics.problems()
    assert any("not a" in line and "covariance" in line for line in problems)


def test_the_covariance_screens_are_absent_without_counting():
    result = solve(systems.interacting_dot(scale=0.02), "RTD2", counting=False)
    diagnostics = result.diagnostics
    assert diagnostics.covariance_asymmetry is None
    assert diagnostics.covariance_min_eigenvalue is None
    assert diagnostics.problems() == []


def test_the_conservation_screens_are_absent_for_arbitrary_counters():
    """There is no law that says a spin current sums to zero over counters."""
    system = systems.interacting_dot(scale=0.02)
    result = solve(
        system,
        "RTD2",
        counters={
            "charge": {name: 1.0 for name in system.channel_names if "L" in name},
            "spin": {"L.up": +0.5, "L.dn": -0.5},
        },
    )
    diagnostics = result.diagnostics
    assert diagnostics.current_imbalance is None
    assert diagnostics.covariance_row_sum is None
    assert diagnostics.covariance_asymmetry is not None


def test_strong_coupling_is_reported_as_outside_the_domain():
    """The screen that no identity can catch: the answer is simply wrong."""
    result = solve(systems.interacting_dot(scale=4.0), "RTD2")
    diagnostics = result.diagnostics
    assert diagnostics.coupling_ratio > 0.2
    assert any("weak-coupling" in line for line in diagnostics.problems())


def test_a_small_splitting_is_reported_only_when_coherences_are_eliminated():
    """The gap condition belongs to the elimination, not to the spectrum.

    ``eliminate`` divides by the bare splitting and must be warned about;
    ``keep`` divides by nothing and must not be, on the very same system.
    """
    system = systems.quasi_degenerate(splitting=2.0e-4, scale=0.05)
    strict = solve(system, RTD(order=2, coherences="eliminate"))
    assert strict.eliminated_coherences > 0
    assert strict.diagnostics.min_gap_ratio < 5.0
    assert any(
        "same-charge splitting" in line for line in strict.diagnostics.problems()
    )

    retained = solve(system, RTD(order=2, coherences="keep"))
    assert retained.eliminated_coherences == 0
    # Same spectrum, same ratio -- and no complaint, because nothing divided.
    assert retained.diagnostics.min_gap_ratio == pytest.approx(
        strict.diagnostics.min_gap_ratio, rel=1e-9
    )
    assert not any(
        "same-charge splitting" in line for line in retained.diagnostics.problems()
    )


def test_first_order_never_reports_the_gap_condition():
    """RTD1 drops coherences rather than eliminating them, so no splitting
    appears in a denominator anywhere [explainer:eq:K2]."""
    system = systems.quasi_degenerate(splitting=1.0e-5, scale=0.05)
    result = solve(system, "RTD1")
    assert result.eliminated_coherences == 0
    assert not any(
        "same-charge splitting" in line for line in result.diagnostics.problems()
    )


# The first-order closure that drops every coherence. Since 0.1.3 the default
# RTD1 retains a quasi-degenerate, driven pair (docs/derivations.md §4.12), so
# the diagnostics of dropping are exercised on this one.
DROPPING_RTD1 = RTD(order=1, coherences="eliminate")


def _dropped_complaints(result):
    return [line for line in result.diagnostics.problems() if "dropped" in line]


def test_a_driven_coherence_that_is_dropped_is_reported():
    """The failure the gap condition cannot see: nothing is divided by the
    splitting, but the coherence a first-order or secular closure throws away
    would have been as large as the populations."""
    system = systems.quasi_degenerate(splitting=1.0e-5, scale=0.05)
    for method in (DROPPING_RTD1, "Davies"):
        result = solve(system, method, counting=False)
        assert result.dropped_coherences > 0, method
        assert result.dropped_coherence_weight > 0.2, method
        assert _dropped_complaints(result), method
    for method in ("RTD1", "Redfield", "ULE", RTD(order=2, coherences="auto")):
        result = solve(system, method, counting=False)
        assert result.dropped_coherences == 0
        assert not _dropped_complaints(result)


def test_an_undriven_degenerate_pair_is_not_reported():
    """A spin doublet at zero field is exactly degenerate, but spin-conserving
    leads never drive the coherence between its two states, so dropping it
    loses nothing -- and the most ordinary model there is must not be flagged."""
    system = systems.anderson_dot(
        level=-0.5, splitting=0.0, charging=4.0, bias=0.4, temperature=0.1, gamma=0.02
    )
    result = solve(system, DROPPING_RTD1, counting=False)
    assert result.dropped_coherences > 0
    assert result.dropped_coherence_weight == 0.0
    assert not _dropped_complaints(result)


def test_a_conserved_quantity_hidden_by_dropping_coherences_is_reported():
    """A four-site ring at zero flux has a combination of two corners that no
    lead reaches, so its occupation is conserved and the stationary state is
    not unique. The coherent methods refuse, and so does the default RTD1,
    which retains the degenerate pair; the population-only closure picks an
    arbitrary basis in it, never sees the conserved quantity, and returns a
    current -- which only its diagnostics can then flag."""
    import qmeqng as ng

    hopping = {
        ("s1", "s2"): 0.3,
        ("s2", "s3"): 0.3,
        ("s3", "s4"): 0.3,
        ("s4", "s1"): 0.3,
    }
    ring = ng.Hubbard(
        sites=("s1", "s2", "s3", "s4"), energy=-0.5, hopping=hopping, spinful=False
    )
    leads = ng.biased(
        [
            ng.Lead(
                "L", mu=0.0, temperature=0.05, coupling={"s1": 0.06}, spinful=False
            ),
            ng.Lead(
                "R", mu=0.0, temperature=0.05, coupling={"s3": 0.06}, spinful=False
            ),
        ],
        bias=0.4,
    )
    system = ring.wire(leads)
    for method in ("Redfield", "RTD1"):
        with pytest.raises(ng.StationaryStateError):
            solve(system, method, counting=False)
    result = solve(system, DROPPING_RTD1, counting=False)
    assert result.dropped_coherence_weight == np.inf
    assert any("non-unique" in line for line in _dropped_complaints(result))


def test_the_dropped_weight_falls_as_the_splitting_opens():
    """A driven coherence settles at about ``Gamma / splitting`` of the
    populations, which is what lets it share the gap condition's threshold."""
    weights = [
        solve(
            systems.quasi_degenerate(splitting=splitting, scale=0.05),
            DROPPING_RTD1,
            counting=False,
        ).dropped_coherence_weight
        for splitting in (1.0e-4, 1.0e-2, 1.0e-1)
    ]
    assert weights[0] > weights[1] > weights[2]
    assert weights[2] < 0.2 < weights[0]


def test_a_gkls_generator_eliminates_nothing():
    system = systems.quasi_degenerate(splitting=1.0e-5, scale=0.05)
    for method in ("Davies", "ULE"):
        result = solve(system, method)
        assert result.eliminated_coherences == 0


def test_the_limits_are_arguments_not_constants(clean):
    """A caller caching a reference key wants a stricter bound than a sweep."""
    diagnostics = _with_density(clean, _slightly_negative(clean.density)).diagnostics
    assert diagnostics.problems() == []
    assert diagnostics.problems(max_negativity=1.0e-9) != []
    with pytest.raises(DomainError, match="physical region"):
        diagnostics.check(max_negativity=1.0e-9)


def test_problems_are_ordered_worst_first(clean):
    density = clean.density.copy()
    density[0, 1] += 1.0e-9j
    broken = _with_density(clean, density * 1.5)
    problems = broken.diagnostics.problems()
    assert len(problems) >= 2
    assert "trace" in problems[0]


def test_the_splitting_ratio_matches_the_retention_comparison():
    """The screen and ``reduce.retention_mask`` measure the same thing.

    If these two drifted apart, a point could pass the screen and still have
    its coherences eliminated, or the reverse.
    """
    from qmeqng.kernel import PairBasis
    from qmeqng.reduce import retention_mask

    system = systems.quasi_degenerate(splitting=1.5e-3, scale=0.05)
    result = solve(system, "RTD2")
    ratio = splitting_over_broadening(
        system.energies, system.charges, result.escape_rates
    )
    basis = PairBasis.from_charges(system.charges)
    for threshold in (0.5 * ratio, 2.0 * ratio):
        keep = retention_mask(
            basis,
            system.energies,
            result.escape_rates,
            mode="auto",
            threshold=threshold,
        )
        retains_something = bool(keep[basis.n_populations :].any())
        assert retains_something == (threshold > ratio)


def test_a_system_with_no_coherences_has_an_unbounded_ratio():
    """No charge sector holds two states, so there is no ratio to bound."""
    system = systems.single_level().at(1.0)
    assert (
        splitting_over_broadening(
            system.energies, system.charges, np.ones(system.n_states)
        )
        == np.inf
    )


def test_every_field_is_reachable_from_a_solve(clean):
    """A field nothing fills is a field nothing tests."""
    diagnostics = clean.diagnostics
    for name in Diagnostics.__dataclass_fields__:
        assert getattr(diagnostics, name) is not None, name


def test_a_state_given_a_density_and_no_escape_rates_reports_none(clean):
    state = StationaryState(clean.system, clean.density)
    assert state.escape_rates is None
    assert state.formed and np.array_equal(state.density, clean.density)
