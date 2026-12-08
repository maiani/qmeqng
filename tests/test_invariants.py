"""Identities every method must satisfy, checked on every method.

These are exact statements about the true solution, so each one holds for a
Markovian closure and a diagrammatic kernel alike, and a violation is a defect
rather than a disagreement between approximations. Keeping them in one
cross-method file is the point: an invariant asserted for one method and not the
others is how an implementation acquires a sector nothing checks.

The set is QmeQ's own structural test set for its counting kernel -- column
sums, current conservation, counted versus ordinary current, equilibrium,
covariance symmetry, aggregate versus lead-resolved -- restated for this
package's interface, plus positivity and the cross-correlation check, which it
did not have. What is *not* here is anything that compares two methods'
numbers: approximations may legitimately disagree, and where they must not,
``tests/test_negf_orders.py`` grades them against an exact solution instead.
"""

from __future__ import annotations

import numpy as np
import pytest

import systems

from qmeqng import Channel, FockSpace, System, solve

# Every method, by the name a user would type. Redfield is RTD(1, keep) and is
# listed because a configuration alias can still be wired up wrongly.
METHODS = ("RTD1", "RTD2", "Redfield", "Davies", "ULE")

# Weak enough that every method is inside its domain, so a failure here is
# structural and not a truncation artefact.
WEAK = 0.02


def phased_three_lead(*, scale: float = WEAK) -> System:
    """Two hybridised spinless levels with a flux, and three reservoirs.

    Two properties this file needs and a spinful orbital does not have: a
    complex four-amplitude product, which is the only case where the imaginary
    part of a second-order diagram contributes at all, and more than two
    counters, without which the row-sum rule alone would force the covariance's
    off-diagonal and the cross-correlation check would say nothing.
    """
    space = FockSpace(["a", "b"])
    hop = 0.18 + 0.11j
    hamiltonian = (
        0.35 * space.n("a")
        - 0.22 * space.n("b")
        + hop * space.transfer("a", "b")
        + np.conj(hop) * space.transfer("b", "a")
    )
    amplitude = np.sqrt(scale)
    channels = [
        Channel(
            "L",
            mu=+0.6,
            temperature=0.5,
            coupling={"a": amplitude * 0.9, "b": amplitude * 0.35 * np.exp(0.7j)},
        ),
        Channel(
            "R",
            mu=-0.6,
            temperature=0.5,
            coupling={"a": amplitude * 0.4 * np.exp(-0.4j), "b": amplitude * 1.0},
        ),
        Channel(
            "P",
            mu=0.0,
            temperature=0.5,
            coupling={"a": amplitude * 0.25, "b": amplitude * 0.3 * np.exp(1.1j)},
        ),
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


@pytest.fixture(scope="module", params=["interacting", "phased"])
def system(request):
    if request.param == "interacting":
        return systems.interacting_dot(scale=WEAK)
    return phased_three_lead()


def equilibrium_system(*, temperature: float = 0.05) -> System:
    """One spinful orbital with every reservoir at the same mu and T."""
    space = FockSpace(["up", "dn"])
    hamiltonian = (
        -0.3 * (space.n("up") + space.n("dn"))
        + 0.02 * (space.n("up") - space.n("dn"))
        + 1.1 * space.n("up") * space.n("dn")
    )
    channels = [
        Channel(
            f"{lead}.{spin}",
            mu=0.0,
            temperature=temperature,
            coupling={spin: 0.1 if lead == "L" else 0.07},
        )
        for lead in ("L", "R")
        for spin in ("up", "dn")
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


@pytest.mark.parametrize("method", METHODS)
def test_the_density_matrix_is_one(method, system):
    """Trace one, Hermitian, and a non-negative spectrum."""
    density = solve(system, method, counting=False).density
    assert np.trace(density).real == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(density, density.conj().T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(density)) > -1e-10


@pytest.mark.parametrize("method", METHODS)
def test_the_currents_sum_to_zero(method, system):
    """Charge does not accumulate on the dot in a stationary state."""
    result = solve(system, method, counting=False)
    total = float(np.sum(result.current_array))
    scale = float(np.max(np.abs(result.current_array)))
    assert abs(total) < 1e-11 * scale


@pytest.mark.parametrize("method", METHODS)
def test_counting_does_not_change_the_current(method, system):
    """The first moment of the tilted kernel is the current.

    Two code paths compute it -- one differentiates the transfer-resolved
    blocks, the other contracts the weights against the kernel directly -- and
    they must agree exactly, not approximately.
    """
    counted = solve(system, method, counting=True)
    direct = solve(system, method, counting=False)
    np.testing.assert_allclose(
        counted.current_array, direct.current_array, rtol=1e-12, atol=1e-18
    )


@pytest.mark.parametrize("method", METHODS)
def test_equilibrium_carries_no_current_and_no_bias_in_the_noise(method):
    """Equal mu and equal T: every current vanishes identically.

    Not to within a tolerance set by the coupling -- the vertex weights are
    equal and opposite term by term, so this is exact arithmetic and a residual
    would mean a sign is wrong somewhere that a biased point cannot see.
    """
    result = solve(equilibrium_system(), method)
    for name, value in result.current.items():
        assert abs(value) < 1e-14, f"{name} = {value!r}"
    # The covariance survives: at equilibrium it is the Johnson-Nyquist noise,
    # which is not zero. Graded against the exact reference in
    # tests/test_negf_orders.py; here only its structure is asserted.
    assert np.max(np.abs(result.noise_array)) > 0.0


@pytest.mark.parametrize("method", METHODS)
def test_the_covariance_is_a_covariance(method, system):
    """Symmetric, positive semidefinite, and rows summing to zero.

    The row sum is charge conservation again, one level up: the total
    transferred charge is constant, so its variance with anything is zero.
    """
    covariance = np.real(solve(system, method).noise_array)
    scale = float(np.max(np.abs(covariance)))
    assert np.max(np.abs(covariance - covariance.T)) < 1e-11 * scale
    assert np.min(np.linalg.eigvalsh(covariance)) > -1e-11 * scale
    assert np.max(np.abs(covariance.sum(axis=1))) < 1e-11 * scale


@pytest.mark.parametrize("method", METHODS)
def test_a_counter_is_a_linear_combination_of_channels(method, system):
    """Grouping channels into a counter is exactly summing their entries.

    This is what makes ``counters`` a free parameter rather than a feature with
    its own kernel: a counter enters only through the weights, so a lead current
    is the sum of its channel currents and a lead covariance the sum over both
    index sets. Anything else would mean the counting fields were applied
    somewhere they do not belong.
    """
    names = list(system.channel_names)
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(name.split(".")[0], []).append(name)
    assert len(groups) >= 2, names

    resolved = solve(system, method)
    grouped = solve(
        system,
        method,
        counters={
            group: {name: 1.0 for name in members} for group, members in groups.items()
        },
    )

    position = {name: index for index, name in enumerate(resolved.counters)}
    for group, members in groups.items():
        expected = sum(resolved.current[name] for name in members)
        assert grouped.current[group] == pytest.approx(expected, rel=1e-11, abs=1e-18)
    for first, left in groups.items():
        for second, right in groups.items():
            expected = sum(
                resolved.noise_array[position[a], position[b]]
                for a in left
                for b in right
            )
            assert grouped.noise[first, second] == pytest.approx(
                expected, rel=1e-10, abs=1e-18
            )


@pytest.mark.parametrize("method", METHODS)
def test_the_covariance_has_genuine_cross_correlations(method, system):
    """The off-diagonal is not zero, and not merely minus the diagonal.

    A covariance that came out diagonal would satisfy symmetry and positivity
    and still be wrong; with two leads the row-sum rule alone would force the
    off-diagonal, so this needs a system with more than two channels to say
    anything -- which both fixtures have.
    """
    covariance = np.real(solve(system, method).noise_array)
    assert covariance.shape[0] > 2
    off_diagonal = covariance - np.diag(np.diag(covariance))
    assert np.max(np.abs(off_diagonal)) > 1e-3 * np.max(np.abs(covariance))


@pytest.mark.parametrize("method", METHODS)
def test_every_screen_passes_on_a_weakly_coupled_point(method, system):
    """The diagnostics agree with the assertions above, on every method.

    Redundant by construction, and deliberately so: it is the test that fails
    if :mod:`qmeqng.diagnostics` stops measuring what these tests measure.
    """
    solve(system, method).diagnostics.check()
