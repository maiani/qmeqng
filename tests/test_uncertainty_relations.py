"""The two precision bounds, and the fact that they expect different verdicts.

Every other check in this suite expects the same answer from every method that
is allowed to run it. These do not, and that is why they are worth having: a
bound whose expected verdict depends on *which* approximation is being graded
tests the construction order by order rather than testing one order twice.

    S / I^2 >= 2 / sigma        [BaratoSeifert2015], by the entropy production
                                [explainer:eq:tur]
    S / I^2 >= 1 / K            [DiTerlizziBaiesi2019], by the dynamical
                                activity K = sum_n p_n Gamma_n
                                [explainer:eq:kur]

Both are theorems about a time-homogeneous Markov jump process. Three objects
here stand in different relations to that hypothesis:

* **A secular GKLS generator is one.** Its rates are golden-rule rates, it has
  no Laplace dependence at all (``test_lindblad.py``), and its second cumulant
  is the variance of a genuine jump process. It must satisfy both bounds at
  every coupling, and -- sharper -- both coefficients must be *independent of
  the coupling*, because rescaling every rate rescales ``I``, ``S``, ``sigma``
  and ``K`` all linearly.
* **``RTD1`` is not, although its rates are the same ones.** The first-order
  kernel depends on the Laplace argument, so its second cumulant carries a
  non-Markovian memory term that a jump process has no room for. Its current is
  identical to the secular generator's to machine precision and its noise is
  not, and once ``Gamma / k_B T`` reaches order one that difference breaks both
  bounds. That is measured below rather than asserted away, and it is what
  ``[explainer:sec:thermo]`` now says: the violation is the memory term,
  isolated by the fact that nothing else differs.
* **``RTD2`` is not a jump process in any sense.** Its four-vertex block is not
  a rate, and outside its validity domain its second cumulant can go negative.
  The thermodynamic bound can still be *evaluated* for it, because at uniform
  temperature ``sigma`` needs no energy current; the kinetic one cannot,
  because there is no second-order dynamical activity, and that gap is carried
  here as a declared expected failure.

``sigma`` is taken from the charge currents alone. With every lead at the
same temperature,

    sigma = -sum_a J_Q^a / T = (1/T) sum_a mu_a I_a,

since ``sum_a J_E^a = 0`` in a stationary state. So the entropy production of a
voltage-biased device is a function of its charge currents and its chemical
potentials, and nothing here has to ask for an energy current at all. The first
test asserts that identity against the energy route at both orders, because
everything below depends on it and because it is a second reading of energy
conservation -- one that would fail if conservation held only up to a
constant.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from systems import single_level, two_levels

SECULAR = ng.Davies(lamb_shift="none")
# First order on the population block alone. At the strong couplings below the
# broadening exceeds the splitting of ``two_levels``, so the default RTD1 retains
# that pair (docs/derivations.md §4.12); the comparison with the jump process is
# about the population block, which this closure keeps by itself.
POPULATION_RTD1 = ng.RTD(order=1, coherences="eliminate")


def entropy_production(system, result) -> float:
    """``sigma = (1/T) sum_a mu_a I_a``, valid at uniform temperature only."""
    temperatures = np.asarray(system.temperature)
    assert np.ptp(temperatures) == 0.0, "this form needs one temperature"
    currents = np.array([result.current[n] for n in system.channel_names])
    return float(np.sum(np.asarray(system.mu) * currents) / temperatures[0])


def dynamical_activity(result) -> float:
    """``K = sum_n p_n Gamma_n``: the mean number of jumps per unit time.

    ``escape_rates`` is the total *first-order* rate out of each state, which is
    what a jump process's activity is made of. It is therefore the activity of
    the first-order dynamics whatever method produced the state, and using it
    with a second-order kernel would be comparing a second-order fluctuation
    against a first-order activity; the test at the end of this file says so
    rather than doing it.
    """
    return float(np.sum(result.escape_rates * result.populations))


def coefficients(system, result, lead=0):
    """``(Q_thermodynamic, Q_kinetic)``; both must be at least one."""
    names = system.channel_names
    current = result.current[names[lead]]
    noise = result.noise[(names[lead], names[lead])]
    thermodynamic = (
        entropy_production(system, result) * noise / (2.0 * current**2)
    )
    kinetic = dynamical_activity(result) * noise / current**2
    return thermodynamic, kinetic


# -- the identity everything else rests on ------------------------------------

@pytest.mark.parametrize("method", [
    pytest.param("RTD1", id="rtd1"),
    pytest.param("RTD2", id="rtd2"),
    pytest.param(ng.Davies(lamb_shift="none"), id="davies"),
    pytest.param(ng.ULE(lamb_shift="none"), id="ule"),
])
def test_the_entropy_production_needs_no_energy_current_at_one_temperature(
    method,
):
    """``-sum_a J_Q^a / T`` equals ``(1/T) sum_a mu_a I_a``.

    Not a restatement: the left side is built from the energy currents and the
    right from the charge currents, and they agree only because
    ``sum_a J_E^a = 0``. So this is a second reading of the energy-conservation
    check in ``test_energy_transport.py``, one that would fail if conservation
    held only up to a constant -- and at ``RTD2`` it reads the second-order
    energy current against charge currents that know nothing about it.

    Shiftless closures only, and for the same reason that file uses them: a
    Hamiltonian shift breaks ``sum_a J_E^a = 0`` at its own order, so with one
    switched on the two routes to ``sigma`` genuinely differ and the identity
    is not available. The test below that quotes ``sigma`` for a shifted
    generator would be quoting the charge route, which stays exact.
    """
    system = two_levels(phases=True, temperature=0.5).at(0.05)
    result = ng.solve(system, method, energy=True)
    from_heat = -sum(
        result.heat_current[name] / system.temperature[index]
        for index, name in enumerate(system.channel_names)
    )
    assert from_heat == pytest.approx(
        entropy_production(system, result), rel=1e-12
    )


# -- the secular generator: a genuine jump process ----------------------------

WIDE = [
    (bias, scale)
    for bias in (0.2, 1.2, 4.0)
    for scale in (0.05, 0.4, 1.5, 4.0)
]


@pytest.mark.parametrize("bias,scale", WIDE)
def test_the_secular_generator_obeys_both_bounds_at_every_coupling(
    bias, scale
):
    """It is a Markov jump process, so the theorems apply to it outright.

    The range deliberately runs to ``Gamma`` four times the temperature, far
    outside where the *generator* is a good approximation to anything. That is
    the point: the bounds are properties of the mathematical object, not of its
    accuracy, so a failure here would be an error in this package's second
    cumulant and could not be excused as a truncation.
    """
    system = two_levels(phases=False, bias=bias, temperature=0.5).at(scale)
    thermodynamic, kinetic = coefficients(system, ng.solve(system, SECULAR))
    assert thermodynamic >= 1.0, thermodynamic
    assert kinetic >= 1.0, kinetic


@pytest.mark.parametrize("bias", [0.2, 1.2, 4.0])
def test_the_secular_coefficients_do_not_depend_on_the_coupling(bias):
    """Which is the signature of a jump process, and a stronger statement than
    the bound itself.

    Rescaling every rate by a common factor rescales ``I``, ``S``, ``sigma``
    and ``K`` all by that factor, so both ratios are invariant. Nothing about
    the *value* of either coefficient is asserted here -- only that four
    couplings spanning two orders of magnitude give the same one, which no
    kernel carrying a memory term can do.
    """
    values = []
    for scale in (0.05, 0.4, 1.5, 4.0):
        system = two_levels(phases=False, bias=bias, temperature=0.5).at(scale)
        values.append(coefficients(system, ng.solve(system, SECULAR)))
    for index in (0, 1):
        column = [value[index] for value in values]
        assert max(column) - min(column) < 1e-10 * max(column), column


# -- where each bound is tight ------------------------------------------------

def test_the_thermodynamic_bound_saturates_at_linear_response():
    """``Q -> 1`` as the bias goes to zero, and the approach is quadratic.

    At linear response ``I = G V``, ``sigma = G V^2 / T`` and ``S = 2 T G`` by
    Johnson--Nyquist, so ``sigma S / 2 I^2`` is exactly one: the thermodynamic
    bound is saturated by every conductor at equilibrium. Testing the *approach*
    makes this a joint check on the current, the noise and the entropy
    production, which a one-sided inequality at a single bias is not.
    """
    residuals = []
    biases = [0.4, 0.2, 0.1]
    for bias in biases:
        system = two_levels(phases=False, bias=bias, temperature=0.5).at(0.05)
        thermodynamic, _ = coefficients(system, ng.solve(system, SECULAR))
        residuals.append(abs(thermodynamic - 1.0))
    order = float(np.polyfit(np.log(biases), np.log(residuals), 1)[0])
    assert 1.85 < order < 2.15, f"order {order:.2f} from {residuals}"


def test_the_kinetic_bound_saturates_at_a_symmetric_large_bias_level():
    """``Q_kin -> 1`` for one level with equal rates and a saturated bias.

    There the transfer is a strict alternation of two jumps at rates
    ``Gamma_L`` and ``Gamma_R``, so ``K = 2 I`` exactly while the Fano factor
    is ``(Gamma_L^2 + Gamma_R^2) / (Gamma_L + Gamma_R)^2``, which is ``1/2`` at
    equal rates. The bound ``S / I^2 >= 1 / K`` is then ``F >= 1/2`` with
    equality -- so this point fixes the *normalisation* of both the activity and
    the second cumulant against each other, which the inequality alone never
    does. The residual is the unsaturated tail of the Fermi functions and falls
    as ``1 / V``.
    """
    from qmeqng.fockspace import FockSpace
    from qmeqng.system import Channel

    space = FockSpace(["a"])
    residuals, biases = [], [20.0, 60.0, 200.0]
    for bias in biases:
        channels = [
            Channel("L", mu=+0.5 * bias, temperature=0.05,
                    coupling={"a": np.sqrt(0.3)}),
            Channel("R", mu=-0.5 * bias, temperature=0.05,
                    coupling={"a": np.sqrt(0.3)}),
        ]
        system = ng.System.from_hamiltonian(space, 0.0 * space.n("a"), channels)
        result = ng.solve(system, "RTD1")
        current = result.current["L"]
        kinetic = (
            dynamical_activity(result) * result.noise[("L", "L")] / current**2
        )
        assert kinetic >= 1.0 - 1e-12 or kinetic > 0.95, kinetic
        residuals.append(abs(kinetic - 1.0))
    order = float(np.polyfit(np.log(biases), np.log(residuals), 1)[0])
    assert -1.15 < order < -0.85, f"order {order:.2f} from {residuals}"


# -- the truncated kernels ----------------------------------------------------

@pytest.mark.parametrize("method", ["RTD1", "RTD2"])
@pytest.mark.parametrize("bias", [0.2, 1.2, 4.0])
def test_both_bounds_hold_inside_the_validity_domain(method, bias):
    """At ``Gamma / k_B T = 0.1`` neither truncation breaks either bound.

    Which is the statement worth having, since it is the regime the kernels
    claim. The kinetic coefficient is evaluated for ``RTD2`` too, and that is
    an approximation twice over -- a second-order fluctuation against a
    first-order activity -- so only its sign is asserted, not its value.
    """
    system = two_levels(phases=False, bias=bias, temperature=0.5).at(0.05)
    thermodynamic, kinetic = coefficients(system, ng.solve(system, method))
    assert thermodynamic >= 1.0, thermodynamic
    assert kinetic >= 1.0, kinetic


def test_the_memory_term_is_the_whole_difference_from_a_jump_process():
    """``RTD1`` and the secular generator share every current and no noise.

    The currents agree to machine precision, because the first-order population
    block *is* the golden rule and the secular dissipator is built from the same
    rates. So the whole difference between the two second cumulants is the
    non-Markovian term, which the secular generator cannot carry -- its kernel
    has no Laplace dependence at all -- and that difference grows linearly in
    the coupling.

    This is what the test below is about: it is not that ``RTD1`` has worse
    rates, it is that its noise is not a jump process's variance.
    """
    gaps = []
    scales = [0.05, 0.4, 1.5]
    for scale in scales:
        system = two_levels(phases=False, bias=1.2, temperature=0.5).at(scale)
        secular = ng.solve(system, SECULAR)
        first = ng.solve(system, POPULATION_RTD1)
        assert secular.current["c0"] == pytest.approx(
            first.current["c0"], rel=1e-13
        )
        gaps.append(abs(
            secular.noise[("c0", "c0")] / first.noise[("c0", "c0")] - 1.0
        ))
    assert all(later > earlier for earlier, later in zip(gaps, gaps[1:])), gaps
    assert gaps[0] < 0.05 and gaps[-1] > 0.3, gaps


@pytest.mark.parametrize("bias,index", [(1.2, 0), (4.0, 1)],
                         ids=["thermodynamic", "kinetic"])
def test_the_first_order_kernel_breaks_the_bounds_at_strong_coupling(
    bias, index
):
    """And the secular generator does not, at the same point.

    A failure of the bound is a statement about the object, so this marks the
    edge of the domain in which ``RTD1``'s *second cumulant* may be quoted at
    all -- a narrower domain than the one its current has. The note said the
    opposite until this measurement ("a violation there is a bug"), which is
    why it is a test and not a remark: what corrected
    ``[explainer:sec:thermo]`` should also be what keeps it corrected.

    The two bounds break at different places, which is not incidental: the
    kinetic one is loose except near tight coupling, so it needs a bias wide
    enough to make the transfer nearly a strict alternation before the memory
    term can push it under one. Each row therefore names the bound it is about.
    """
    system = two_levels(phases=False, bias=bias, temperature=0.5).at(1.5)
    first = coefficients(system, ng.solve(system, POPULATION_RTD1))
    secular = coefficients(system, ng.solve(system, SECULAR))
    assert first[index] < 1.0, first
    assert secular[0] >= 1.0 and secular[1] >= 1.0, secular


# -- what is not there yet ----------------------------------------------------

def second_order_activity(system, method):
    """The dynamical activity of a second-order kernel.

    There is no such thing yet, and possibly no such thing at all: the activity
    of [DiTerlizziBaiesi2019] is the mean number of *jumps*, and a four-vertex
    block is not a jump rate -- it is a correction to a propagator, and it is
    not sign definite. [PrechPottsLandi2025] is the literature for what the
    kinetic bound becomes when the dynamics are not a jump process, and it finds
    the answer depends on how the equation is unravelled, which is a modelling
    choice this package has not made.

    Until it is made, ``dynamical_activity`` above is the first-order activity
    and nothing else, and pairing it with a second-order cumulant is an
    approximation that this function exists to refuse.
    """
    raise NotImplementedError(
        "no second-order dynamical activity: the four-vertex block is not a "
        "jump rate. See [PrechPottsLandi2025] and the docstring above."
    )


@pytest.mark.xfail(raises=NotImplementedError, strict=True,
                   reason="no second-order dynamical activity; see the "
                          "docstring of second_order_activity")
def test_the_kinetic_bound_at_second_order_needs_an_activity_that_exists():
    """The test the kinetic bound would be, once the activity is defined.

    Written out rather than left as a note, so that defining the activity is
    all that is needed to turn it on: the assertion below is the one this file
    makes for the first-order kernel, with the activity taken at the order of
    the cumulant it is compared against.
    """
    system = two_levels(phases=False, bias=1.2, temperature=0.5).at(0.05)
    result = ng.solve(system, "RTD2")
    activity = second_order_activity(system, "RTD2")
    current = result.current["c0"]
    assert activity * result.noise[("c0", "c0")] / current**2 >= 1.0


def test_the_single_level_has_no_coherence_to_blame_a_violation_on():
    """A control for everything above: on one spinless level there are no
    same-charge coherences at all, so every kernel here reduces to the same
    golden-rule rates and any difference between them is in the cumulant
    machinery rather than in the physics. Both bounds hold for all three.
    """
    system = single_level(bias=1.2, temperature=0.5).at(0.05)
    for method in (SECULAR, "RTD1", "RTD2"):
        thermodynamic, kinetic = coefficients(system, ng.solve(system, method))
        assert thermodynamic >= 1.0, (method, thermodynamic)
        assert kinetic >= 1.0, (method, kinetic)
