"""The second-order kernel at a thermal bias, graded rather than asserted.

Four claims are kept apart here, because they can fail independently and a
failure in each means something different.

**The pieces.** :mod:`qmeqng.rtd.unequal_integrals` recomputes what
:mod:`qmeqng.rtd.unequal_temperature` computes scalar, by a different
quadrature; its convergence parameters are measured against a converged
reference rather than merely shown to be stable.

**The map.** Equations [explainer:eq:specialisation] and
[explainer:eq:imagpart] connect a diagram to the master integral. At one shared
temperature both sides are known, so the map is checked there -- against the
quoted closed forms for the real part and the pole expansion for the imaginary
one -- for both topologies, both branches, ``mu != 0`` and ``T != 1``. That is
the only place a closed comparison is possible, which is exactly why it is worth
making: only the right-hand side survives when the temperatures differ.

**The kernel.** Forcing the thermal-bias path onto an *unbiased* system must
reproduce that system's observables, which is stronger than a ``dT -> 0`` limit
because every argument stays generic instead of approaching a boundary. The
limit is asserted too, as a rate rather than a tolerance.

**The physics.** ``qmeqng.negf`` is exact at unequal lead temperatures and
shares no code with ``src/``, so the residual of a method complete through
``Gamma^2`` must vanish as ``Gamma^3`` there too. That is the acceptance test,
and it is the one that would catch a map that is self-consistent and wrong.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest

import qmeqng as ng
from qmeqng.kernel import PairBasis
from qmeqng.rtd import integrals, pole_integrals, unequal_integrals
from qmeqng.rtd import unequal_temperature as scalar
from qmeqng.rtd.second_order import second_order_kernel
from qmeqng.system import System
from qmeqng.negf import (
    NoninteractingModel,
    cumulants,
    current_analytic,
)

from systems import single_level, three_leads, two_levels

# The regularisation constant of the Ozaki expansion, ln(D_eff / 2 pi T)
# [explainer:eq:polecutoff]. It is not a fitted correction, and it is not a
# free number either: ``imaginary_part`` returns the Richardson combination
# ``(f - 6 f_2 + 8 f_4) / 3`` over contour reaches S, 2S and 4S, and each term
# carries ``ln(D / 2 pi T)`` with its own reach, so the combination carries
#
#     [ln S - 6 ln 2S + 8 ln 4S] / 3 = ln S + (10/3) ln 2
#
# in units of ``2 pi T``. Written out it tracks ``CONTOUR_SCALE`` instead of
# silently disagreeing with it; a least-squares fit over the argument triples
# recovers this to nine figures at every reach from S/4 to 4S, which is what
# identifies it as the contour reach rather than a fitted offset.
OZAKI_LOGARITHM = math.log(pole_integrals.CONTOUR_SCALE / (2.0 * math.pi)) + (
    10.0 / 3.0
) * math.log(2.0)

SCALES = np.array([0.08, 0.04, 0.02, 0.01, 0.005, 0.0025])

# Two leads at a ratio no rational snap would reach. Nothing downstream needs
# one [explainer:eq:Mminusclosed]; this is how that is asserted.
IRRATIONAL = (0.5, 0.5 * math.sqrt(2.0))


def _column(*values):
    return [np.asarray(value, dtype=float).reshape(-1) for value in values]


def _equal_temperature_pair(exchange, branch, energies, mu, temperature):
    """``(J', J'')`` from the equal-temperature path, for one argument triple."""
    offsets = np.array(
        [
            mu[0],
            mu[0] + mu[1],
            mu[1] if exchange else mu[0],
        ]
    )
    y, g, x = (np.asarray(energies) - offsets) / temperature
    closed_form = integrals.exchange if exchange else integrals.direct
    columns = _column(branch, x, g, y)
    first = math.pi / temperature * closed_form(*columns)[0]
    second = pole_integrals.imaginary_part(
        exchange, *_column(branch, *energies), temperature, *_column(*mu)
    )[0]
    return first, second


def _triples(seed=17):
    """Argument triples spanning both topologies, both branches, mu != 0, T != 1."""
    generator = np.random.default_rng(seed)
    for temperature, first_mu, second_mu in (
        (1.0, 0.0, 0.0),
        (0.7, 0.45, -0.30),
        (1.3, -0.8, 0.25),
    ):
        for hole in (+1, -1):
            for branch in (+1, -1):
                energies = generator.uniform(-2.0, 2.0, 3)
                yield (
                    energies,
                    (first_mu, hole * second_mu),
                    temperature,
                    branch,
                )


# -- the pieces ---------------------------------------------------------------
@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_the_vectorised_ladder_sum_reproduces_the_scalar_one():
    """``Q`` is the one transcendental object here [explainer:eq:Qsum].

    The scalar version sums 4000 terms with an adaptive tail; the vectorised one
    sums 256 and closes with a fixed Gauss--Legendre rule after ``n = edge e^t``
    turns the tail into an integral of ``(a + t) e^(-t)``. They are different
    quadratures of the same sum, so agreement is evidence and not a tautology.

    The suppressed warning is scipy's, and it is about the *reference*: adaptive
    quadrature on ``[edge, inf)`` of an integrand decaying as ``ln n / n^2``
    reports a suspected divergence at some truncations and not others -- 1000,
    1500 and 4000 terms warn, 2000 does not, while all four agree with the
    vectorised sum to 5e-9. Its erratic appearance is the point: it is a
    property of that tail rule, and it is why the module under test uses a fixed
    rule on a substituted variable instead. Picking a term count that happens not
    to warn would hide the one piece of information the warning carries.
    """
    generator = np.random.default_rng(4)
    for _ in range(4):
        cuts = generator.uniform(-2.0, 2.0, 3)
        first_mu, second_mu = generator.uniform(-0.5, 0.5, 2)
        first_t, second_t = generator.uniform(0.4, 1.4, 2)
        reference = scalar.residue_sum(
            *[complex(value) for value in cuts],
            first_mu,
            first_t,
            second_mu,
            second_t,
            terms=4000,
        )
        vectorised = unequal_integrals._residue_sum(
            *[np.array([value + 0j]) for value in cuts],
            np.array([first_mu]),
            np.array([first_t]),
            np.array([second_mu]),
            np.array([second_t]),
            terms=unequal_integrals.RESIDUE_TERMS,
            nodes=unequal_integrals.TAIL_NODES,
            reach=unequal_integrals.TAIL_REACH,
        )[0]
        assert abs(reference - vectorised) < 1e-7 * max(abs(reference), 1.0)


# What the ladder sum has to be worth. The kernel is almost blind to it, because
# the leading truncation error of `Q` is asymptotically independent of the cut
# energies and therefore enters a diagram as `s x constant` -- branch-odd, and
# so cancelled by the branch partner, exactly as the bandwidth logarithm is
# [explainer:sec:dTsafe]. Measured, a kernel built with 8 terms and one built
# with 4096 agree to 2e-15.
#
# A counted moment is not blind to it: a diagram and its branch partner carry
# different transfer and energy weights, so the constant survives in every
# second moment [explainer:eq:Qtail]. Heat noise, a small difference of large
# moments, magnifies it most. The accuracy is therefore set by the counted
# moments, and is checked on them below; the diagram-against-diagram map tests
# need it as well, since nothing cancels there.
LADDER_ACCURACY = 1.0e-12


def test_the_defaults_resolve_the_ladder_sum():
    """Absolute accuracy of the shipped parameters, not merely their stability.

    Asserting that raising a parameter "does not move the answer" is weaker than
    it looks -- a sum truncated in the same place twice moves very little. So
    this compares the defaults against a reference converged in all three at
    once, over a whole column of generic arguments rather than one triple.
    """
    generator = np.random.default_rng(3)
    size = 512
    energies = generator.uniform(-2.0, 2.0, (3, size))
    branch = generator.choice([-1.0, 1.0], size)
    columns = (
        branch,
        *energies,
        np.full(size, 0.3),
        np.full(size, 0.5),
        np.full(size, -0.2),
        np.full(size, 0.8),
    )
    for exchange in (False, True):
        reference = unequal_integrals.diagram_integrals(
            exchange, *columns, terms=4096, nodes=192, reach=44.0
        )
        shipped = unequal_integrals.diagram_integrals(exchange, *columns)
        for wanted, got in zip(reference, shipped):
            error = np.max(np.abs(wanted - got) / np.maximum(np.abs(wanted), 1.0))
            assert error < LADDER_ACCURACY, (exchange, error)


def test_the_truncation_error_is_branch_odd_and_cancels():
    """Why the sum length costs so little, stated as the structure it has.

    The tail of [explainer:eq:Qsum] is asymptotically independent of the cut
    constants -- ``(v_n - a_1)(v_n - a_3) -> v_n^2`` and the digamma argument
    goes to ``rho n`` -- so truncating it adds the *same* number to every
    diagram, which ``J' = s Im M^-`` turns into ``s`` times a constant. That is
    branch-odd, and the branch partner cancels it: the same mechanism that
    disposes of the bandwidth logarithm [explainer:sec:dTsafe], applied to a
    quadrature error rather than a regulator.

    Asserted at both levels, because either alone would be a coincidence: the
    error really is ``s`` times one constant across generic arguments, and the
    kernel really is insensitive to a thirty-two-fold change in the sum length.
    """
    generator = np.random.default_rng(11)
    size = 8
    energies = generator.uniform(-2.0, 2.0, (3, size))
    branch = generator.choice([-1.0, 1.0], size)
    columns = (
        branch,
        *energies,
        np.full(size, 0.3),
        np.full(size, 0.5),
        np.full(size, -0.2),
        np.full(size, 0.8),
    )
    converged = unequal_integrals.diagram_integrals(
        False, *columns, terms=4096, nodes=192, reach=44.0
    )
    truncated = unequal_integrals.diagram_integrals(False, *columns, terms=8)
    error = truncated[0] - converged[0]
    # One constant, to within ten per cent once the edge term has removed the
    # leading part, and it flips with the branch.
    scaled = error / branch
    assert np.ptp(scaled) < 0.10 * abs(scaled.mean())
    assert abs(scaled.mean()) > 1e-7, "too small to be testing anything"

    # And the kernel does not see it.
    from unittest.mock import patch

    model = two_levels(phases=True, temperature=(0.5, 0.8))
    system = model.at(0.04)
    reference = second_order_kernel(system, counting=False).total
    short = functools.partial(unequal_integrals.diagram_integrals, terms=8)
    with patch("qmeqng.rtd.second_order.unequal_integrals.diagram_integrals", short):
        coarse = second_order_kernel(system, counting=False).total
    moved = np.max(np.abs(coarse - reference)) / np.max(np.abs(reference))
    assert moved < 1e-12, moved


@pytest.mark.parametrize("branch", [1.0, -1.0])
def test_the_crossed_coincidence_carries_the_derivative_of_the_smooth_function(branch):
    """At ``a_1 = a_2 - a_3`` the crossed family sits on ``L``'s removable
    singularity [explainer:eq:dTdegen], and the Laplace shift moves ``a_1`` but
    not ``a_2 - a_3``. The limit must therefore carry ``I''/2`` per unit shift,
    as the smooth function does; a limit evaluated at ``a_1`` alone carries
    ``I''``. In a double dot the coincidence is structural, whenever
    ``E(one) + E(three) = E(initial) + E(two)``, so a finite difference across
    it is the reference.
    """
    generator = np.random.default_rng(23)
    size = 16
    first, second = generator.uniform(-1.5, 1.5, (2, size))
    energies = np.array([first, second, second - first])
    lines = (
        np.full(size, 0.3),
        np.full(size, 0.5),
        np.full(size, -0.2),
        np.full(size, 0.5),
    )
    branches = np.full(size, branch)
    _, d_real, _, d_imag = unequal_integrals.diagram_integrals_with_shift(
        True, branches, *energies, *lines
    )
    # Small enough for the O(step^2) error, large enough that the generic
    # branch of L does not lose digits to cancellation.
    step = 1e-4
    upper = unequal_integrals.diagram_integrals(
        True, branches, *(energies + step), *lines
    )
    lower = unequal_integrals.diagram_integrals(
        True, branches, *(energies - step), *lines
    )
    for got, high, low in ((d_real, upper[0], lower[0]), (d_imag, upper[1], lower[1])):
        reference = (high - low) / (2 * step)
        assert np.abs(got - reference).max() < 1e-6 * np.abs(reference).max()


@pytest.mark.parametrize("temperature", [0.5, (0.5, 0.8)], ids=["equal", "biased"])
def test_counted_moments_see_the_truncation_and_the_defaults_resolve_it(temperature):
    """The branch-odd cancellation is a property of the kernel alone.

    The truncation constant of [explainer:eq:Qsum] cancels between branch
    partners in ``K``, but the partners carry different charge and energy
    weights, so it survives in the counted second moments. With 8 terms the
    kernel stays put while those moments move; the shipped parameters, which
    carry the Euler--Maclaurin edge term [explainer:eq:Qtail], match a
    reference converged in all three to roundoff. At one temperature this is
    the counting path of a fluxed system, which takes ``J'`` from ``M^-``.
    """
    from unittest.mock import patch

    system = two_levels(phases=True, temperature=temperature).at(0.04)
    basis = PairBasis.from_charges(system.charges)
    identity = np.eye(system.n_channels)

    def build(**options):
        integral = functools.partial(
            unequal_integrals.diagram_integrals_with_shift, **options
        )
        with patch(
            "qmeqng.rtd.second_order.unequal_integrals.diagram_integrals_with_shift",
            integral,
        ):
            kernel = second_order_kernel(
                system, basis, counting=True, energy_counting=True
            )
        charge = np.array(
            [[kernel.second_moment(u, v) for v in identity] for u in identity]
        )
        return kernel.total, charge, kernel.energy_moments.second

    reference = build(terms=4096, nodes=192, reach=44.0)
    shipped = build()
    coarse = build(terms=8)

    def moved(got, wanted):
        return np.abs(got - wanted).max() / np.abs(wanted).max()

    assert moved(coarse[0], reference[0]) < 1e-12
    for got, wanted in zip(coarse[1:], reference[1:]):
        assert moved(got, wanted) > 1e-8, "too small to be testing anything"
    for got, wanted in zip(shipped, reference):
        assert moved(got, wanted) < 1e-12


@pytest.mark.parametrize(
    "override",
    [{"terms": 1024}, {"nodes": 192}, {"reach": 44.0}],
    ids=["terms", "nodes", "reach"],
)
def test_the_sum_length_and_the_tail_rule_are_convergence_parameters(override):
    """Raising any of the three on its own must not move the answer.

    Each controls a different error -- truncating the ladder, resolving the tail
    integral, and how far that integral reaches -- so a defect in one is not
    hidden by the others being generous. This is the per-parameter companion to
    the absolute check above.
    """
    energies, mu, temperature, branch = next(iter(_triples(seed=23)))
    for exchange in (False, True):
        arguments = (
            exchange,
            *_column(branch, *energies),
            *_column(mu[0], temperature, mu[1], temperature),
        )
        base = unequal_integrals.diagram_integrals(*arguments)
        raised = unequal_integrals.diagram_integrals(*arguments, **override)
        for first, second in zip(base, raised):
            assert abs(first[0] - second[0]) < LADDER_ACCURACY * max(abs(first[0]), 1.0)


@pytest.mark.parametrize("ratio", [1 / 16, 1 / 4, 4.0, 16.0, 64.0])
def test_far_apart_temperatures_still_converge(ratio):
    """The defaults must hold up where the two ladders are nothing alike.

    ``Q``'s digamma argument advances by ``rho = T_1 / T_2`` per term, so a
    small ratio walks it slowly and a large one races it away; the tail
    substitution ``n = edge e^t`` was chosen for the shape at ``rho ~ 1``.
    There is no independent closed form to compare against once the
    temperatures differ, so what is asserted is that raising both convergence
    parameters together does not move the answer -- which is the only honest
    statement available at a ratio of 64.
    """
    generator = np.random.default_rng(9)
    first_t = 0.5
    for exchange in (False, True):
        for branch in (+1, -1):
            energies = generator.uniform(-2.0, 2.0, 3)
            arguments = (
                exchange,
                *_column(branch, *energies),
                *_column(0.3, first_t, -0.2, first_t * ratio),
            )
            base = unequal_integrals.diagram_integrals(*arguments)
            fine = unequal_integrals.diagram_integrals(
                *arguments, terms=2048, nodes=192, reach=44.0
            )
            for coarse, refined in zip(base, fine):
                assert abs(coarse[0] - refined[0]) < 1e-7 * max(abs(coarse[0]), 1.0), (
                    ratio
                )


def test_the_crossed_family_carries_no_bandwidth_logarithm():
    """``L`` is the whole coefficient of ``ln D`` [explainer:eq:MQPL], and for
    the crossed family the one inside ``I_T2(a3)`` cancels the one inside ``M``
    [explainer:eq:crossedreduction]. So the nested family returns a nonzero
    ``L`` for a branch sum to cancel, and the crossed one returns nothing to
    cancel."""
    energies, mu, temperature, branch = next(iter(_triples(seed=11)))
    cuts = [np.array([branch * energy + 0j]) for energy in energies]
    potentials = _column(branch * mu[0], temperature, branch * mu[1], temperature)
    _, nested = unequal_integrals.master_minus(False, *cuts, *potentials)
    _, crossed = unequal_integrals.master_minus(True, *cuts, *potentials)
    assert abs(np.asarray(nested)[0]) > 1e-3
    assert np.all(np.asarray(crossed) == 0.0)


def test_the_one_removable_singularity_is_continuous():
    """``a_1 = a_3`` is the only coincidence this representation has.

    The equal-temperature forms have five, and they are artefacts of the Bose
    identity rather than of the physics [explainer:eq:dTdegen]. The one that
    survives is checked the way those are: the generic expression, evaluated at
    a splitting that shrinks, must approach the limit branch. Checked on ``L``
    itself, because that is where the division is, and then on a whole diagram,
    because the crossed family reaches the same coincidence through
    ``a_1 = a_2 - a_3`` and would not be covered otherwise.
    """
    first_mu, temperature = np.array([0.3]), np.array([0.7])
    pole = np.array([0.45 + 0j])
    limit = unequal_integrals._resolvent_pair(pole, pole.copy(), first_mu, temperature)
    previous = None
    for splitting in (1e-3, 1e-5, 1e-7):
        generic = unequal_integrals._resolvent_pair(
            pole, pole - splitting, first_mu, temperature
        )
        error = abs(generic[0] - limit[0])
        assert previous is None or error < 0.2 * previous
        previous = error
    assert previous < 1e-6

    # And through a diagram, for both topologies: nested hits it at E1 = E3,
    # crossed at E1 = E2 - E3.
    for exchange, energies in ((False, (0.4, -0.25, 0.4)), (True, (0.4, 0.15, -0.25))):
        columns = _column(1.0, *energies, 0.2, 0.6, -0.1, 0.9)
        at_limit = unequal_integrals.diagram_integrals(exchange, *columns)
        for splitting in (1e-4, 1e-6):
            moved = list(energies)
            moved[0] += splitting
            nearby = unequal_integrals.diagram_integrals(
                exchange, *_column(1.0, *moved, 0.2, 0.6, -0.1, 0.9)
            )
            for wanted, got in zip(at_limit, nearby):
                assert abs(wanted[0] - got[0]) < 1e-3, (exchange, splitting)


# -- the map ------------------------------------------------------------------
@pytest.mark.parametrize("exchange", [False, True], ids=["nested", "crossed"])
def test_the_map_reproduces_the_equal_temperature_closed_forms(exchange):
    """[explainer:eq:specialisation]: ``(pi/T) D = s Im M^-``.

    This is the half that has an independent closed form to be checked against,
    and it needs no constant: the factor is exactly ``s``.
    """
    worst = 0.0
    for energies, mu, temperature, branch in _triples():
        reference, _ = _equal_temperature_pair(
            exchange, branch, energies, mu, temperature
        )
        first, _ = unequal_integrals.diagram_integrals(
            exchange,
            *_column(branch, *energies),
            *_column(mu[0], temperature, mu[1], temperature),
        )
        worst = max(worst, abs(first[0] - reference) / max(abs(reference), 1.0))
    assert worst < 1e-7, worst


@pytest.mark.parametrize("exchange", [False, True], ids=["nested", "crossed"])
def test_the_map_reproduces_the_pole_expansion_up_to_its_regularisation(exchange):
    """[explainer:eq:imagpart]: ``J'' = -Re M^-``, cutoff free.

    The two halves are regularised differently and that is the one place the
    comparison needs care: ``D`` is cutoff free by construction while the Ozaki
    expansion keeps a bandwidth logarithm, so the identity against the
    implementation reads ``pole = -Re[M^- - c L]`` [explainer:eq:polecutoff].
    One ``c`` covers every case here, which is what makes it the regularisation
    and not a fitted correction -- and for the crossed family ``L`` is zero, so
    there is nothing for a constant to hide behind.

    The two families are held to different bounds because they are limited by
    different things. The nested one reaches 2e-9 at the default reach, and
    tightens to 3e-11 as the reach grows, so it is limited by the pole sum and
    not by the closed form. The crossed one has no ``L``, so its residual is the
    Ozaki truncation alone; it is bounded here and shown to converge by
    :func:`test_the_crossed_residual_is_pole_truncation`, which is what says
    the closed form is the accurate side of this comparison rather than the
    graded one.
    """
    tolerance = 1.0e-5 if exchange else 1.0e-8
    worst = 0.0
    for energies, mu, temperature, branch in _triples():
        _, reference = _equal_temperature_pair(
            exchange, branch, energies, mu, temperature
        )
        potentials = _column(mu[0], temperature, mu[1], temperature)
        _, second = unequal_integrals.diagram_integrals(
            exchange, *_column(branch, *energies), *potentials
        )
        _, left = unequal_integrals.master_minus(
            exchange,
            *[np.array([branch * energy + 0j]) for energy in energies],
            *_column(branch * mu[0], temperature, branch * mu[1], temperature),
        )
        predicted = second[0] + OZAKI_LOGARITHM * np.real(left)[0]
        worst = max(worst, abs(predicted - reference) / max(abs(reference), 1.0))
    assert worst < tolerance, worst


def test_the_crossed_residual_is_pole_truncation():
    """Which side of the crossed comparison is the approximate one.

    The crossed topology has no bandwidth logarithm, so the residual against
    the pole expansion is that expansion's own truncation and nothing else.
    Doubling the contour reach must therefore shrink it -- and it does, by
    about a factor of four or five a doubling, which is the ``1/S^2`` the
    Richardson combination leaves behind.

    Asserting the rate rather than a tolerance is what makes this a statement
    about the pole sum. A fixed bound would be satisfied just as well if the
    closed form were the wrong one by a constant.
    """
    residuals = []
    for scale in (1250.0, 2500.0, 5000.0, 10000.0):
        worst = 0.0
        for energies, mu, temperature, branch in _triples():
            reference = pole_integrals.imaginary_part(
                True,
                *_column(branch, *energies),
                temperature,
                *_column(*mu),
                contour_scale=scale,
            )[0]
            _, second = unequal_integrals.diagram_integrals(
                True,
                *_column(branch, *energies),
                *_column(mu[0], temperature, mu[1], temperature),
            )
            worst = max(
                worst,
                abs(second[0] - reference) / max(abs(reference), 1.0),
            )
        residuals.append(worst)

    for coarse, fine in zip(residuals, residuals[1:]):
        assert coarse / fine > 3.0, residuals


@pytest.mark.parametrize("exchange", [False, True], ids=["nested", "crossed"])
def test_the_shift_derivatives_are_exact(exchange):
    """Seeding the cut constants gives ``d/dE`` with no step size.

    Checked against a central difference of the *same* expression, so what is
    asserted is the differentiation and not the formula -- which the two tests
    above pin separately.
    """
    step = 1e-5
    for energies, mu, temperature, branch in _triples(seed=31):
        potentials = _column(mu[0], temperature, mu[1], temperature)

        def value(shift, energies=energies, potentials=potentials, branch=branch):
            return unequal_integrals.diagram_integrals(
                exchange, *_column(branch, *(energies + shift)), *potentials
            )

        forward, backward = value(step), value(-step)
        analytic = unequal_integrals.diagram_integrals_with_shift(
            exchange, *_column(branch, *energies), *potentials
        )
        for index, slot in enumerate((1, 3)):
            difference = (forward[index][0] - backward[index][0]) / (2.0 * step)
            assert abs(analytic[slot][0] - difference) < 1e-6 * max(
                abs(difference), 1.0
            )


# -- the kernel ---------------------------------------------------------------
def test_the_thermal_bias_path_reproduces_the_equal_temperature_observables(
    monkeypatch,
):
    """Force the thermal-bias path onto a system whose leads agree.

    The two paths must then produce the same answer out of entirely different
    mathematics -- no Bose identity, no ``phi``, no Ozaki quadrature -- which is
    a far stronger statement than a ``dT -> 0`` limit, because every argument is
    generic rather than near a boundary.
    """
    model = two_levels(phases=True)
    system = model.at(0.05)
    expected = ng.solve(system, ng.RTD(order=2), counting=True)
    monkeypatch.setattr(System, "equal_temperatures", property(lambda self: False))
    obtained = ng.solve(system, ng.RTD(order=2), counting=True)

    for lead in expected.current:
        assert abs(expected.current[lead] - obtained.current[lead]) < 1e-9 * max(
            abs(expected.current[lead]), 1e-30
        )
    for pair in expected.noise:
        # The Ozaki path carries a contour-dependent multiple of ``L`` that
        # cancels in an observable and not in a block, so this is asserted on
        # the observable and at the accuracy of that expansion.
        assert abs(expected.noise[pair] - obtained.noise[pair]) < 1e-5 * max(
            abs(expected.noise[pair]), 1e-30
        )


def test_the_kernel_is_continuous_as_the_bias_closes():
    """``dT -> 0`` must reach the equal-temperature kernel, not merely approach
    something. Asserted as a *rate*: halving the bias must halve the difference,
    which a constant offset -- a wrong term that happens to be small -- fails."""
    model = two_levels(phases=True)
    reference = second_order_kernel(model.at(0.05), counting=False).total
    differences = []
    for bias in (0.02, 0.01, 0.005):
        warm = two_levels(phases=True, temperature=(0.5, 0.5 + bias))
        kernel = second_order_kernel(warm.at(0.05), counting=False).total
        differences.append(np.abs(kernel - reference).max())
    differences = np.array(differences)
    order = float(np.polyfit(np.log([0.02, 0.01, 0.005]), np.log(differences), 1)[0])
    assert 0.85 < order < 1.15, f"order {order:.2f} from {differences}"


def test_an_irrational_temperature_ratio_needs_no_snap():
    """The rational snap is a property of ``M``, not of the kernel.

    ``P`` is the only piece of [explainer:eq:MQPL] that needs a common period,
    and it is exactly the branch difference [explainer:eq:branchjump], so the
    branch a diagram calls for does not contain it [explainer:eq:Mminusclosed].
    Nothing in the kernel path may therefore reach
    :func:`qmeqng.rtd.unequal_temperature.commensurate`.
    """
    from unittest.mock import patch

    model = two_levels(phases=True, temperature=IRRATIONAL)
    with patch(
        "qmeqng.rtd.unequal_temperature.commensurate",
        side_effect=AssertionError("the kernel must not need a snap"),
    ):
        kernel = second_order_kernel(model.at(0.05), counting=True)
    assert np.all(np.isfinite(kernel.total))
    assert np.abs(kernel.total.sum(axis=0)).max() < 1e-12 * np.abs(kernel.total).max()


# -- the physics --------------------------------------------------------------
def _exact(model, scale):
    return NoninteractingModel(
        hamiltonian=model.single_particle,
        couplings=model.couplings_at(scale).T,
        mu=model.mu,
        temperature=model.temperature,
        lead_of_channel=np.arange(model.mu.size),
    )


def _residuals(model, method, quantity="current", scales=SCALES):
    weights = np.zeros(model.mu.size)
    weights[0] = 1.0
    errors = []
    for scale in scales:
        result = ng.solve(model.at(scale), method, counting=(quantity == "noise"))
        reference = _exact(model, scale)
        if quantity == "current":
            exact = float(current_analytic(reference, weights))
            errors.append(abs(result.current["c0"] - exact))
        else:
            exact = float(np.real(cumulants(reference, weights, order=2)[2]))
            errors.append(abs(result.noise[("c0", "c0")] - exact))
    return np.array(errors)


def _fitted_order(errors, scales=SCALES):
    return float(np.polyfit(np.log(scales), np.log(errors), 1)[0])


@pytest.mark.negf
@pytest.mark.parametrize(
    ("label", "model", "tail"),
    [
        ("single level", single_level(temperature=(0.4, 0.75)), False),
        ("two levels", two_levels(phases=False, temperature=(0.5, 0.8)), True),
        ("with a flux", two_levels(phases=True, temperature=(0.5, 0.8)), False),
        ("irrational ratio", two_levels(phases=True, temperature=IRRATIONAL), False),
        ("three leads", three_leads(), True),
    ],
    ids=["single", "levels", "flux", "irrational", "three"],
)
def test_the_current_still_gains_an_order_at_a_thermal_bias(label, model, tail):
    """The acceptance test. ``qmeqng.negf`` is exact at unequal lead
    temperatures and shares no code with ``src/``, so a kernel complete through
    ``Gamma^2`` must have a residual falling as ``Gamma^3`` -- at a thermal bias
    exactly as at one temperature.

    ``tail`` fits the four weakest couplings instead of all six, and is set where
    the leading coefficient is small enough that the strongest points are
    dominated by the next order: the two-level real-amplitude residual changes
    sign among them, and the three-lead fixture's residual is some thirty times
    smaller than the same fixture at one temperature, which is a property of that
    temperature assignment and not of the kernel. The pointwise errors are in the
    message, because a fit just outside the window and a fit one whole order out
    are different stories.
    """
    scales = SCALES[2:] if tail else SCALES
    errors = _residuals(model, ng.RTD(order=2), scales=scales)
    order = _fitted_order(errors, scales)
    assert 2.70 < order < 3.30, f"{label}: order {order:.2f} from {errors}"


@pytest.mark.negf
def test_first_order_does_not_gain_it():
    """The control. First order is complete at ``Gamma`` and nothing about a
    thermal bias changes that, so its residual stays at ``Gamma^2``. Without
    this, a second-order block that silently evaluated to zero would still pass
    the test above at any order the first-order kernel happens to reach."""
    errors = _residuals(
        two_levels(phases=False, temperature=(0.5, 0.8)), ng.RTD(order=1)
    )
    order = _fitted_order(errors)
    assert 1.85 < order < 2.20, f"order {order:.2f} from {errors}"


@pytest.mark.negf
def test_a_purely_thermal_bias_drives_the_right_current():
    """Zero voltage, unequal temperatures: the current is thermoelectric.

    This is the configuration no equal-temperature kernel can produce at all,
    and it is graded rather than merely asserted to be nonzero -- a sign error
    somewhere in the map would give a current of the right magnitude and the
    wrong direction, which an order fit against a signed exact value catches.
    """
    model = two_levels(phases=False, bias=0.0, temperature=(0.35, 0.9))
    errors = _residuals(model, ng.RTD(order=2))
    order = _fitted_order(errors)
    assert 2.70 < order < 3.30, f"order {order:.2f} from {errors}"
    current = ng.solve(model.at(0.02), ng.RTD(order=2)).current["c0"]
    assert abs(current) > 1e-4, "a thermal bias must drive a current"
    exact = float(current_analytic(_exact(model, 0.02), np.array([1.0, 0.0])))
    assert np.sign(current) == np.sign(exact)


@pytest.mark.negf
def test_three_temperatures_grade_the_ordered_line_pairs():
    """Two leads cannot see whether the two lines are the right way round.

    The map is asymmetric in the lines once ``T_1 != T_2`` -- line 1 carries the
    outer resolvents and line 2 the inner half-line integral -- and with two
    leads the only mixed pairs are each other's mirror, so an implementation
    that swapped them could be absorbed into a relabelling. Three distinct
    temperatures cannot. This fixture also makes the current odd in the flux,
    so it grades the amplitude orientation at the same time.
    """
    model = three_leads()
    assert len(set(model.temperature.tolist())) == 3
    errors = _residuals(model, ng.RTD(order=2), scales=SCALES[2:])
    order = _fitted_order(errors, SCALES[2:])
    assert 2.70 < order < 3.30, f"order {order:.2f} from {errors}"

    # The control that says the shortened fit is about this fixture and not
    # about the bias: put the three leads at one temperature and the same
    # residual is thirty times larger and fits 3.00 over the whole range.
    warm = three_leads(temperature=0.65)
    reference = _residuals(warm, ng.RTD(order=2))
    assert 2.85 < _fitted_order(reference) < 3.15
    assert (
        reference[0] > 10.0 * _residuals(model, ng.RTD(order=2), scales=SCALES[:1])[0]
    )


@pytest.mark.negf
@pytest.mark.parametrize(
    ("label", "model"),
    [
        ("with a flux", two_levels(phases=True, temperature=(0.5, 0.8))),
        ("irrational ratio", two_levels(phases=True, temperature=IRRATIONAL)),
    ],
    ids=["flux", "irrational"],
)
def test_the_noise_gains_an_order_at_a_thermal_bias_too(label, model):
    """The counting path differentiates the same closed form, so it has to
    inherit the order. It is asserted separately because a kernel error that
    preserves the trace, the stationary state and the trace row of the first
    counting derivative separates the two cumulants [explainer:sec:orderleak]."""
    errors = _residuals(model, ng.RTD(order=2), "noise")
    order = _fitted_order(errors)
    assert 2.70 < order < 3.30, f"{label}: order {order:.2f} from {errors}"


@pytest.mark.negf
@pytest.mark.parametrize("mode", ["eliminate", "auto", "keep"])
def test_every_reduction_reaches_third_order_under_a_bias(mode):
    """``coherences="keep"`` is what routes the *coherence-indexed* blocks
    through the thermal-bias path.

    ``Sigma^(2)_ds``, ``_sd`` and ``_ss`` are built by a different function from
    ``Sigma^(2)_dd``, with its own row and column pinning, and on the default
    reduction of a well-split spectrum they are never built at all -- so without
    this the biased path would be covered only on the population block. The
    three reductions are one block set reduced differently and must all inherit
    the order.
    """
    model = two_levels(phases=True, temperature=(0.5, 0.8))
    errors = _residuals(model, ng.RTD(order=2, coherences=mode))
    order = _fitted_order(errors)
    assert 2.70 < order < 3.30, f"{mode}: order {order:.2f} from {errors}"


def test_a_degenerate_spectrum_survives_a_thermal_bias():
    """A spinful dot at zero field, thermally biased.

    Exact degeneracy is the configuration that once made ``RTD2`` return
    ``nan``: the degenerate pair cannot be eliminated, so it has to
    be retained, and retaining it is what routes the coherence-indexed blocks
    through the thermal-bias path *and* drives ``L`` onto its removable
    singularity, since the two cut energies then coincide exactly. Both at once
    is the corner worth naming.
    """
    from qmeqng.fockspace import FockSpace
    from qmeqng.system import Channel, System

    space = FockSpace(["up", "dn"])
    hamiltonian = -0.35 * (space.n("up") + space.n("dn")) + 1.2 * space.n(
        "up"
    ) * space.n("dn")
    channels = [
        Channel(
            f"{lead}.{spin}",
            mu=+0.25 if lead == "L" else -0.25,
            temperature=0.06 if lead == "L" else 0.10,
            coupling={spin: 0.4 * (0.10 if lead == "L" else 0.08)},
        )
        for lead in ("L", "R")
        for spin in ("up", "dn")
    ]
    system = System.from_hamiltonian(space, hamiltonian, channels)
    assert not system.equal_temperatures

    result = ng.solve(system, ng.RTD(order=2), counting=True)
    for lead in result.current:
        assert np.isfinite(result.current[lead])
    for pair in result.noise:
        assert np.isfinite(result.noise[pair])
    populations = np.real(np.asarray(result.populations))
    assert np.all(populations > -1e-12)
    assert abs(populations.sum() - 1.0) < 1e-10
    # Charge conservation across the four channels, which no integral path may
    # break and which the four-partner insertion is supposed to make automatic.
    assert abs(sum(result.current.values())) < 1e-10 * max(
        abs(value) for value in result.current.values()
    )


def test_an_interacting_dot_still_cotunnels_at_a_thermal_bias():
    """No exact oracle exists here, so this asserts what can be asserted.

    Deep in Coulomb blockade the second-order block is what carries the current,
    so it must not be numerically empty; and the kernel must still preserve the
    trace and leave a positive stationary state, which a thermal bias has no
    business breaking. What this cannot check is the *value* -- that is what the
    non-interacting grading above is for.
    """
    from qmeqng.fockspace import FockSpace
    from qmeqng.system import Channel, System

    space = FockSpace(["up", "dn"])
    hamiltonian = (
        -0.4 * (space.n("up") + space.n("dn"))
        + 0.03 * (space.n("up") - space.n("dn"))
        + 1.6 * space.n("up") * space.n("dn")
    )
    channels = [
        Channel(
            f"{lead}.{spin}",
            mu=+0.3 if lead == "L" else -0.3,
            temperature=0.05 if lead == "L" else 0.085,
            coupling={spin: 0.5 * (0.11 if lead == "L" else 0.09)},
        )
        for lead in ("L", "R")
        for spin in ("up", "dn")
    ]
    system = System.from_hamiltonian(space, hamiltonian, channels)
    assert not system.equal_temperatures

    first = ng.solve(system, ng.RTD(order=1))
    second = ng.solve(system, ng.RTD(order=2))
    populations = np.real(np.asarray(second.populations))
    assert np.all(populations > -1e-12)
    assert abs(populations.sum() - 1.0) < 1e-10
    # Blockade: the elastic first-order current is exponentially suppressed and
    # cotunnelling is what is left, so the two orders must differ by more than
    # rounding.
    assert abs(second.current["L.up"] - first.current["L.up"]) > 1e-6 * abs(
        second.current["L.up"]
    )


@pytest.mark.negf
def test_the_two_cumulants_converge_at_the_same_order_under_a_bias():
    model = two_levels(phases=True, temperature=(0.5, 0.8))
    method = ng.RTD(order=2)
    current = _fitted_order(_residuals(model, method, "current"))
    noise = _fitted_order(_residuals(model, method, "noise"))
    assert abs(current - noise) < 0.35, f"{current:.2f} vs {noise:.2f}"
