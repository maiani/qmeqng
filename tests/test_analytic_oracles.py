"""Published closed forms, used as oracles where this package has none.

Everything here grades a number against a formula taken from the literature,
not against another implementation and not against a stored array. That matters
because of where the formulas reach. The exact reference in ``qmeqng.negf``
is exact and says nothing at all about an interacting dot; QmeQ is interacting
but is a second computation of the same approximation, not independent physics.
The gap between them -- interacting, and above first order, and coherent -- is
where three convention errors have already hidden in this lineage
(``docs/derivations.md``), and it is the gap these oracles cover.

Four of them, and what each one can refute:

* **Sukhorukov and Loss's weak-cotunnelling fluctuation--dissipation theorem**
  [SukhorukovBurkardLoss2001] fixes the *noise* against the *current* in a
  Coulomb valley, with no free parameter and at any interaction. In the valley
  a first-order kernel gives zero current and zero noise, so the relation is
  vacuous at ``RTD1`` and is entirely a statement about the four-vertex block
  and its counting derivatives.
* **König and Martinek's exchange field** [KonigMartinek2003] is a closed form
  in digamma functions for a *degenerate interacting* dot, and it is built from
  the principal-value part of the first-order kernel -- the part every sum rule
  here is blind to. It is an angle, so the amplitude normalisation and the
  bandwidth drop out of it, and it reverses with the loop phase, so it also
  pins the amplitude-conjugation convention, which no rate and no gauge check
  can see.
* **Agarwalla and Segal's current--occupation relation** [AgarwallaSegal2017]
  needs no oracle at all: it binds the drain current to the dot occupation,
  exactly, at arbitrary interaction and arbitrary coupling.
* **Elattari and Gurvitz's large-bias noise** [ElattariGurvitz2002] is the
  second-cumulant companion of the Stoof--Nazarov current that
  ``test_lindblad.py`` already uses, on the same model and from the same
  lineage.

A fifth, **Thielmann et al.** [ThielmannEtAl2005], is a second implementation
rather than a closed form, so it is QmeQ-class evidence in kind. It is here
because the feature it predicts -- a super-Poissonian Fano factor from
spin-flip cotunnelling, at a bias where first order gets the scale wrong -- is
qualitative, and a qualitative prediction needs no tolerance to be wrong about.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import psi

import qmeqng as ng
from qmeqng.observables import StationaryStateError
from systems import (
    SPIN_SPACE,
    anderson_dot,
    serial_double_dot,
    spin_operators,
    spin_valve,
)


def fitted_order(couplings, residuals) -> float:
    """The exponent of a power law through ``(coupling, residual)``."""
    return float(np.polyfit(np.log(couplings), np.log(residuals), 1)[0])


# -- Sukhorukov and Loss: the weak-cotunnelling FDT ---------------------------

# A Coulomb valley with both thresholds 0.5 away and T = 0.02, so
# ``k_B T << Delta_+-`` by a factor of 25 and sequential tunnelling is shut.
VALLEY = dict(level=-0.5, charging=1.0, temperature=0.02)
VALLEY_BIASES = [0.05, 0.1, 0.2]
VALLEY_COUPLINGS = [2.0e-4, 1.0e-4, 5.0e-5]


def valley_current_and_noise(bias, gamma):
    system = anderson_dot(bias=bias, gamma=gamma, **VALLEY)
    source = {name: 1.0 for name in system.channel_names if name[0] == "L"}
    result = ng.solve(system, "RTD2", counters={"I": source})
    return result.current["I"], result.noise[("I", "I")]


@pytest.mark.parametrize("bias", VALLEY_BIASES)
def test_the_cotunnelling_noise_obeys_the_nonequilibrium_fdt(bias):
    """``S = e coth(dmu / 2 k_B T) I`` in the Coulomb valley.

    [SukhorukovBurkardLoss2001, Eq. (12)] at zero frequency, where the two
    ``+-`` terms coincide. The theorem assumes only that the leads' particle
    numbers commute with everything but the tunnelling, so it holds for
    *any* dot spectrum and *any* interaction; what it needs is that sequential
    tunnelling is forbidden (``Delta_+- > 0``), that ``k_B T << Delta_+-``, and
    that the tunnelling is at its first non-vanishing order.

    That last condition is what this test measures rather than tolerates: the
    relation is exact only at leading order, so the residual must *vanish
    linearly in the coupling* rather than sit below a threshold. Asserting a
    tolerance instead would record how weakly coupled the point happened to be.

    Note this package's noise is the second cumulant rate ``d Var / dt``, which
    is the same convention as the paper's ``S`` -- both give ``S = e I`` in the
    Poissonian limit, where the more common convention gives ``2 e I``.
    """
    residuals = []
    for gamma in VALLEY_COUPLINGS:
        current, noise = valley_current_and_noise(bias, gamma)
        predicted = current / np.tanh(bias / (2.0 * VALLEY["temperature"]))
        residuals.append(abs(noise / predicted - 1.0))
    order = fitted_order(VALLEY_COUPLINGS, residuals)
    assert 0.85 < order < 1.15, f"order {order:.2f} from {residuals}"
    assert residuals[-1] < 2e-3, residuals


@pytest.mark.parametrize("gamma", VALLEY_COUPLINGS)
def test_the_first_order_kernel_has_no_stationary_state_in_the_valley(gamma):
    """Which is why the test above grades ``RTD2`` and nothing else.

    The statement is stronger than "the first-order current is small". In a
    Coulomb valley nothing leaves the singly-occupied doublet at first order
    -- both sequential rates are suppressed by ``exp(-Delta / k_B T)``, here
    ``exp(-25)`` -- so that subspace is dynamically isolated and *every* state
    in it is stationary. The first-order kernel therefore has no unique answer
    to return, and says so rather than returning one.

    What unblocks it is cotunnelling, which connects the two spin states
    through a virtual excursion instead of a real one and is algebraic rather
    than exponential in ``Delta / k_B T``. So the relation above is a statement
    about the four-vertex block and about nothing ``RTD1`` contains, and a
    Zeeman splitting does not change that: it splits the doublet without
    letting anything out of it.
    """
    system = anderson_dot(bias=0.1, gamma=gamma, **VALLEY)
    source = {name: 1.0 for name in system.channel_names if name[0] == "L"}
    with pytest.raises(StationaryStateError):
        ng.solve(system, "RTD1", counters={"I": source}, counting=False)
    ng.solve(system, "RTD2", counters={"I": source}, counting=False)


# -- König and Martinek: the exchange field -----------------------------------

# Level, charging and angle. The third row sits at the particle-hole symmetric
# point ``level = -charging / 2``, where the two digammas coincide, ``A`` is
# zero by symmetry and the spin must not precess at all.
SPIN_VALVE_ROWS = [
    (-2.0, 10.0, np.pi / 2),
    (-2.0, 10.0, 1.0),
    (1.0, 6.0, 2.0),
    (-5.0, 10.0, np.pi / 3),
    (0.4, 3.0, 2.6),
]


def precession_angle(level, charging, angle, temperature, polarisation=1.0):
    """``tan alpha`` of [KonigMartinek2003, Eq. (7)], with the generalisation to
    arbitrary polarisation stated below it: ``tan alpha_p = p tan alpha_{p=1}``.

    ``A`` is a *difference* of two digammas, so the additive bandwidth
    logarithm that a single principal value carries cancels out of it. This
    package drops that logarithm analytically rather than carrying a cutoff
    (``qmeqng.specfunc``), which is the same statement from the other side.
    """
    beta = 1.0 / temperature
    weight = (1.0 / np.pi) * np.real(
        psi(0.5 + 1j * beta * level / (2.0 * np.pi))
        - psi(0.5 + 1j * beta * (level + charging) / (2.0 * np.pi))
    )
    occupation = 1.0 / (np.exp(beta * np.array([level, level + charging])) + 1.0)
    return (
        polarisation
        * weight
        * np.cos(0.5 * angle)
        / (1.0 - occupation[0] + occupation[1])
    )


def solved_precession(system):
    """``tan alpha = S_z / S_y`` of the stationary state.

    ``coherences="keep"`` rather than the default, and that is the physics
    rather than a setting: the spin sits in the coherence between the two
    exactly degenerate one-electron states, and a first-order kernel that drops
    its coherences returns no spin at all. ``Redfield`` is the same kernel; the
    two placements coincide here because the pair the cut leaves untouched is
    degenerate.
    """
    result = ng.solve(system, ng.RTD(order=1, coherences="keep"), counting=False)
    spin_y, spin_z = spin_operators()
    return result.expectation(spin_z) / result.expectation(spin_y)


@pytest.mark.parametrize("level,charging,angle", SPIN_VALVE_ROWS)
@pytest.mark.parametrize("polarisation", [1.0, 0.7, 0.3])
def test_the_exchange_field_has_the_published_closed_form(
    level, charging, angle, polarisation
):
    """The accumulated spin precesses by exactly the published angle.

    This is the sharpest external check in the suite on three things at once,
    and it is the only one that reaches all three.

    *The principal-value part of the first-order kernel.* ``A`` is built from
    ``Re psi(1/2 + i beta eps / 2 pi)``, which is this package's ``phi`` and
    nothing else; the golden-rule rates enter only through the denominator.
    ``docs/derivations.md`` §1.2 records that a wrong sign there is invisible
    to trace preservation, Hermiticity, the golden rule, the coherence-diagonal
    rule and every degenerate limit.

    *The interacting degenerate corner.* The exact reference stops at
    ``U = 0``, where this effect does not exist at all; QmeQ stops at
    non-degenerate, and the dot here is a spin doublet. That corner was
    previously covered only by a negative statement -- that it runs nothing the
    graded corners do not.

    *The amplitude-conjugation convention.* ``alpha`` is odd in the loop phase
    (the test below), so its sign is a statement about which of ``g`` and
    ``conj(g)`` multiplies ``d^dag``. Conjugating every amplitude is the time
    reverse of the model: same spectrum, same ``|M|^2``, same rates, and the
    opposite answer here.

    The comparison is an equality rather than a convergence order, because
    ``alpha`` is independent of ``Gamma`` -- the exchange field and the escape
    rate are both first order and the ratio is not -- and the residual is the
    linear-response truncation of the finite bias, which the test below
    measures.
    """
    system = spin_valve(
        level=level,
        charging=charging,
        angle=angle,
        polarisation=polarisation,
        temperature=1.0,
        bias=1e-4,
        gamma=1e-3,
    )
    assert solved_precession(system) == pytest.approx(
        precession_angle(level, charging, angle, 1.0, polarisation),
        rel=1e-6,
        abs=1e-7,
    )


def test_the_precession_is_what_the_charging_energy_buys():
    """``A = 0`` at ``level = -charging / 2`` and at ``charging = 0``.

    Two controls the formula makes, and both are sharp rather than small. At
    the particle-hole symmetric point the two digammas take the same argument
    up to a sign and ``phi`` is even, so ``A`` vanishes identically; with no
    charging energy the two arguments are equal outright. In both cases the
    accumulated spin must lie exactly along ``y``, and a kernel that leaked any
    other principal value into the coherence block would tilt it.
    """
    for level, charging in ((-5.0, 10.0), (-1.5, 3.0), (0.7, 0.0)):
        system = spin_valve(
            level=level,
            charging=charging,
            angle=1.2,
            temperature=1.0,
        )
        assert abs(solved_precession(system)) < 1e-7


def accumulated_spin(level, charging, angle, temperature, bias):
    """``S_y`` of [KonigMartinek2003]: ``(eV / 4 k_B T) P_1 cos^2 alpha
    sin(theta / 2)``, from the solution for ``P^dn_up`` stated just above its
    Eq. (7).

    ``P_1 = 2 exp(-beta eps) / Z`` with
    ``Z = 1 + 2 exp(-beta eps) + exp(-beta (2 eps + U))`` is the equilibrium
    probability of single occupation, quoted in the same paragraph. Their
    ``|S| = (eV / 4 k_B T) P_1 cos alpha sin(theta / 2)`` is the length of the
    spin; the ``y`` component carries one more factor of ``cos alpha``.
    """
    partition = (
        1.0
        + 2.0 * np.exp(-level / temperature)
        + np.exp(-(2.0 * level + charging) / temperature)
    )
    single = 2.0 * np.exp(-level / temperature) / partition
    alpha = np.arctan(precession_angle(level, charging, angle, temperature))
    return (
        bias / (4.0 * temperature) * single * np.cos(alpha) ** 2 * np.sin(0.5 * angle)
    )


@pytest.mark.parametrize("level,charging,angle", SPIN_VALVE_ROWS)
def test_the_accumulated_spin_has_the_published_size_and_sign(level, charging, angle):
    """``S_y`` itself, not just the angle it makes -- and this is the test that
    pins the amplitude-conjugation convention.

    ``tan alpha`` is *even* in the magnetisation angle, because
    ``alpha ~ cos(theta / 2)``: reversing ``theta`` reverses the frame along
    with the spin and the angle between them is unchanged. ``S_y`` is *odd*,
    because it carries ``sin(theta / 2)``. Since the four amplitudes of this
    model enclose a loop phase equal to ``theta``, conjugating every amplitude
    is the same as reversing ``theta``, so ``S_y``'s sign is exactly the
    observable that separates ``g`` from ``conj(g)`` in the coupling entry.
    Nothing built from ``|M|^2`` can, and no gauge transformation can either
    (``qmeqng.system``); this package's own record of that blind spot is why
    the test is worth its own name.

    It also fixes the *normalisation*: ``S_y`` carries ``P_1``, the equilibrium
    probability of single occupation, so the whole prefactor is graded and not
    only the ratio the test above grades.
    """
    bias = 1.0e-4
    system = spin_valve(
        level=level,
        charging=charging,
        angle=angle,
        temperature=1.0,
        bias=bias,
        gamma=1.0e-3,
    )
    spin_y, _ = spin_operators()
    measured = ng.solve(
        system,
        ng.RTD(order=1, coherences="keep"),
        counting=False,
    ).expectation(spin_y)
    assert measured == pytest.approx(
        accumulated_spin(level, charging, angle, 1.0, bias),
        rel=1e-6,
    )


def test_the_spin_reverses_with_the_loop_phase_and_the_angle_does_not():
    """The two halves of the statement above, asserted against each other.

    A test that only ever looked at ``S_y`` could be satisfied by a kernel that
    had the precession right and the frame backwards, and a test that only
    looked at ``alpha`` would miss a conjugation error entirely. Requiring one
    to be odd and the other even is what pins both.
    """
    common = dict(level=-2.0, charging=10.0, temperature=1.0)
    spin_y, _ = spin_operators()

    def solved(angle):
        result = ng.solve(
            spin_valve(angle=angle, **common),
            ng.RTD(order=1, coherences="keep"),
            counting=False,
        )
        return result.expectation(spin_y), solved_precession(
            spin_valve(angle=angle, **common)
        )

    forward_spin, forward_angle = solved(+1.1)
    reversed_spin, reversed_angle = solved(-1.1)
    assert forward_spin == pytest.approx(-reversed_spin, rel=1e-6)
    assert forward_angle == pytest.approx(reversed_angle, rel=1e-6)
    assert abs(forward_angle) > 1.0


@pytest.mark.parametrize("polarisation", [1.0, 0.6])
@pytest.mark.parametrize("level,charging", [(-2.0, 10.0), (1.0, 6.0)])
def test_the_spin_valve_conductance_has_the_published_angular_shape(
    level, charging, polarisation
):
    """``G(theta) ~ 1 - p^2 cos^2 alpha(theta) sin^2(theta / 2)``.

    The central result of [KonigMartinek2003], stated just below its Eq. (7). The test above grades the stationary
    *state*; this grades the *current*, so it is what says the coherence is
    read correctly on the way out as well as filled correctly on the way in.
    Without the exchange field ``alpha`` would be zero and the shape would be
    the single-particle ``cos theta``; the reduction of the spin-valve effect
    at every ``theta != pi`` is the interaction.

    Ratios between two finite angles rather than the paper's normalisation to
    ``theta = 0``: at ``p = 1`` and ``theta = 0`` both leads talk to the same
    spin direction, the orthogonal one is a dark state, and the stationary
    state is not unique. Taking a ratio also removes ``G^{lin,max}``, which
    carries the coupling and the temperature.
    """
    reference = 0.4

    def conductance(angle):
        system = spin_valve(
            level=level,
            charging=charging,
            angle=angle,
            polarisation=polarisation,
            temperature=1.0,
        )
        source = {n: 1.0 for n in system.channel_names if n[0] == "L"}
        return ng.solve(
            system,
            ng.RTD(order=1, coherences="keep"),
            counters={"I": source},
            counting=False,
        ).current["I"]

    def shape(angle):
        alpha = np.arctan(precession_angle(level, charging, angle, 1.0, polarisation))
        return 1.0 - polarisation**2 * np.cos(alpha) ** 2 * np.sin(0.5 * angle) ** 2

    base, base_shape = conductance(reference), shape(reference)
    for angle in (0.8, 1.5, np.pi / 2, 2.5, 3.0):
        assert conductance(angle) / base == pytest.approx(
            shape(angle) / base_shape, rel=1e-6
        )


# -- Agarwalla and Segal: the current--occupation relation --------------------

NUMBER = SPIN_SPACE.n("up") + SPIN_SPACE.n("dn")


def drain_current_and_occupation(reach, gamma, method="RTD2"):
    """``(I_R, n_d)`` with the drain emptied to ``-reach`` and the source
    filled to ``+reach``.

    ``anderson_dot`` splits its ``gamma`` evenly between the two leads, so the
    per-lead width is ``gamma`` when twice it is asked for, and that per-lead
    width is the ``Gamma`` of the relation.
    """
    system = anderson_dot(
        level=-0.4,
        charging=1.6,
        temperature=0.05,
        bias=2.0 * reach,
        gamma=2.0 * gamma,
    )
    drain = {name: 1.0 for name in system.channel_names if name[0] == "R"}
    result = ng.solve(system, method, counters={"I": drain}, counting=False)
    return -result.current["I"], result.expectation(NUMBER)


REACHES = [20.0, 50.0, 100.0, 200.0, 500.0]


def test_the_drain_current_is_the_escape_rate_times_the_occupation():
    """``<I_R> = e Gamma <n_d>`` as ``mu_R -> -infinity``.

    [AgarwallaSegal2017, Eq. (19)]. It assumes symmetric, energy-independent
    hybridisation and a unidirectional current, and it assumes *nothing* about
    the interaction -- not its strength, not its form, and not that a
    perturbative expansion exists. So it is a constraint that survives exactly
    where this package has no oracle.

    At first order it is the golden rule and says nothing (asserted below). At
    second order it is a real constraint, because it requires the ``Gamma^2``
    correction to the drain current to be exactly ``Gamma`` times the
    ``Gamma^2`` correction to the occupation, with none of its own.

    What is measured is the approach to the limit, and it has a law: the
    residual falls as ``Gamma / |mu_R|``, one power of each. The ``1/|mu_R|``
    is the algebraic tail of the cotunnelling integrals -- the drain's Fermi
    function is exponentially small long before this matters -- so the
    departure is a property of second-order transport and not of the Fermi
    factor. Asserting the exponents rather than a tolerance is what makes that
    distinction testable.
    """
    residuals = []
    for reach in REACHES:
        current, occupation = drain_current_and_occupation(reach, 0.02)
        residuals.append(abs(current / (0.02 * occupation) - 1.0))
    order = fitted_order(REACHES, residuals)
    assert -1.1 < order < -0.9, f"order {order:.2f} from {residuals}"

    couplings = [0.04, 0.02, 0.01, 0.005]
    scaled = []
    for gamma in couplings:
        current, occupation = drain_current_and_occupation(200.0, gamma)
        scaled.append(abs(current / (gamma * occupation) - 1.0))
    order = fitted_order(couplings, scaled)
    assert 0.9 < order < 1.1, f"order {order:.2f} from {scaled}"


def test_the_relation_is_empty_at_first_order():
    """It holds to roundoff there, so the test above grades ``RTD2`` alone.

    With the drain empty the first-order outflow *is* ``Gamma`` times the
    occupation, term by term, and no arrangement of the golden rule can break
    it. That is worth asserting rather than assuming: it is what says the check
    above is a second-order check.
    """
    current, occupation = drain_current_and_occupation(200.0, 0.02, "RTD1")
    assert current == pytest.approx(0.02 * occupation, rel=1e-13)


# -- Elattari and Gurvitz: the large-bias noise of a serial double dot ---------


def elattari_gurvitz(gamma_left, gamma_right, hopping, detuning):
    """Current and noise of a serial double dot at large bias, with the
    interdot Coulomb blockade.

    [ElattariGurvitz2002, Eqs. (13) and (14)] -- their ``Omega_0`` is the
    interdot hopping and their ``epsilon`` the detuning. The current is the Stoof--Nazarov form
    ``test_lindblad.py`` already uses, written over a common denominator:
    multiplying that one's numerator and denominator by ``4 Gamma_L`` gives
    this one exactly, which is worth knowing because it means the noise here
    descends from the same rate equations as the current there.

    Their ``S(0) = 2 e I (1 - ...)`` is the convention in which Poissonian
    noise is ``2 e I``; this package's second cumulant is half of that, so the
    bracket multiplies ``I`` rather than ``2 I``.
    """
    denominator = (
        4.0 * hopping**2 * (2.0 * gamma_left + gamma_right)
        + gamma_left * gamma_right**2
        + 4.0 * detuning**2 * gamma_left
    )
    current = 4.0 * gamma_left * gamma_right * hopping**2 / denominator
    fano = (
        1.0
        - 8.0
        * gamma_left
        * hopping**2
        * (
            4.0 * detuning**2 * (gamma_right - gamma_left)
            + gamma_right
            * (3.0 * gamma_left * gamma_right + gamma_right**2 + 8.0 * hopping**2)
        )
        / denominator**2
    )
    return current, current * fano


# The last row is super-Poissonian, which the symmetric rows are not: it is
# what says the bracket is being read and not just its Poissonian prefactor.
NOISE_ROWS = [
    (0.5, 0.5, 0.5, 0.0),
    (0.5, 0.5, 0.5, 1.0),
    (0.5, 2.0, 0.5, 0.0),
    (0.3, 1.1, 0.7, 0.9),
    (0.5, 0.5, 2.0, 0.0),
    (1.7, 0.2, 0.4, 2.0),
]


@pytest.mark.parametrize("gamma_left,gamma_right,hopping,detuning", NOISE_ROWS)
def test_the_large_bias_noise_matches_the_analytic_rate_equations(
    gamma_left, gamma_right, hopping, detuning
):
    """The second cumulant of the same model whose first cumulant is already
    graded from outside.

    ``test_lindblad.py`` grades the current against Stoof--Nazarov; this adds
    the noise, from the paper that solved the same rate equations with a
    counting index. The noise is where this package's own record of silent
    errors lives -- an orientation that is invisible in every current is a
    factor of ten in the noise (``docs/derivations.md``) -- so a second
    cumulant with an oracle from outside is worth more than a current with one.
    """
    system = serial_double_dot(
        gamma_left=gamma_left,
        gamma_right=gamma_right,
        hopping=hopping,
        detuning=detuning,
    )
    result = ng.solve(
        system,
        ng.ULE(lamb_shift="none"),
        counters={"L": {"L": 1.0}, "R": {"R": 1.0}},
    )
    current, noise = elattari_gurvitz(gamma_left, gamma_right, hopping, detuning)
    assert result.current["L"] == pytest.approx(current, rel=1e-9)
    assert result.noise[("L", "L")] == pytest.approx(noise, rel=1e-9)


def test_the_analytic_noise_reaches_both_sides_of_poissonian():
    """Guards the rows above from all lying on one side of ``F = 1``.

    A formula for the Fano factor that was wrong by a sign in its bracket would
    still pass a suite of sub-Poissonian points if the bracket happened to be
    small, so at least one row has to be super-Poissonian and at least one
    strongly sub-Poissonian.
    """
    fanos = [
        elattari_gurvitz(*row)[1] / elattari_gurvitz(*row)[0] for row in NOISE_ROWS
    ]
    assert max(fanos) > 1.0
    assert min(fanos) < 0.6


# -- Thielmann et al.: spin-flip cotunnelling and super-Poissonian noise -------

# The parameters of their Fig. 3: k_B T = 0.1, eps_dn = -1.5, eps_up = 0.5,
# U = 4, so the spin-flip excitation energy is eps_co = eps_up - eps_dn = 2.
THIELMANN = dict(level=-1.5, splitting=2.0, charging=4.0, temperature=0.1)
EXCITATION = 2.0


def fano_factor(bias, gamma, method):
    system = anderson_dot(bias=bias, gamma=gamma, **THIELMANN)
    source = {name: 1.0 for name in system.channel_names if name[0] == "L"}
    result = ng.solve(system, method, counters={"I": source})
    return result.noise[("I", "I")] / result.current["I"]


@pytest.mark.parametrize("bias", [1.8, 2.0, 2.2, 2.6])
def test_spin_flip_cotunnelling_makes_the_noise_super_poissonian(bias):
    """``F > 1`` around the spin-flip excitation energy.

    [ThielmannEtAl2005]. The mechanism is bunching: transfers through the
    spin-up level arrive in bursts during the intervals when the dot is not
    blocked by a spin-down electron, and the level acquires its occupation by
    *inelastic cotunnelling*. Nothing in a sum rule produces a Fano factor
    above one, and a second-order kernel that filled the excited population by
    the wrong mechanism would put the peak somewhere else.
    """
    assert fano_factor(bias, 0.05, "RTD2") > 1.0


def test_the_fano_factor_is_sub_poissonian_once_sequential_tunnelling_opens():
    """And between one half and one, which is the uncorrelated-to-bunched
    range a two-barrier device can occupy. It is the control on the test above:
    a kernel whose noise was simply too large everywhere would pass that one
    and fail this."""
    for bias in (3.4, 4.0):
        assert 0.5 < fano_factor(bias, 0.05, "RTD2") < 1.0


def test_the_peak_is_second_order_at_the_couplings_that_reach_experiment():
    """It coincides with first order only below ``Gamma / k_B T ~ 5e-4``.

    The paper's own statement, and the reason its calculation had to go to
    second order: in the Coulomb-blockade regime the second-order rates depend
    on energy only *algebraically*, while the first-order ones are
    exponentially suppressed, so the crossover between them is slow and covers
    the whole experimentally relevant range of ``Gamma / k_B T``.

    Asserted as a crossover rather than as a single number: the two orders must
    agree to a part in a thousand at the weakest coupling and disagree by more
    than a tenth at the strongest, which no accidental tolerance satisfies.
    """
    weak = [fano_factor(EXCITATION, 5e-5, m) for m in ("RTD1", "RTD2")]
    strong = [fano_factor(EXCITATION, 5e-2, m) for m in ("RTD1", "RTD2")]
    assert abs(weak[1] / weak[0] - 1.0) < 1e-3, weak
    assert abs(strong[1] / strong[0] - 1.0) > 0.1, strong


def test_reducing_the_coupling_raises_the_peak():
    """Monotone in ``Gamma``, as their Fig. 3 is.

    The direction is the content: second-order processes *reduce* the Fano
    factor here rather than enhancing it, because they populate the blocking
    state through a channel that is open at all biases. A sign error in the
    second-order contribution to either cumulant would reverse this while
    leaving every equality above intact.
    """
    peaks = [
        fano_factor(EXCITATION, gamma, "RTD2") for gamma in (5e-2, 1e-2, 1e-3, 5e-5)
    ]
    assert all(later > earlier for earlier, later in zip(peaks, peaks[1:])), peaks
