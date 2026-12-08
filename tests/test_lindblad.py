"""The two GKLS closures, and the Lamb shift each of them chooses.

The dissipators are unambiguous; the Hamiltonian shift is not, off the diagonal,
and cannot be at this order [explainer:sec:threelamb]. So what is tested here is
(a) that both generators are genuinely of GKLS form, (b) that they share every
golden-rule rate, and (c) direct spectral principal values for both charge families, plus
the necessary checks: zero on the diagonal, cutoff free, and quadratic in mismatch.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import lindblad
from qmeqng.kernel import PairBasis
from qmeqng.system import Sectors

from systems import interacting_dot, serial_double_dot, two_levels


@pytest.fixture
def system():
    return two_levels(phases=True).at(0.2)


@pytest.mark.parametrize("secular", [False, True], ids=["ule", "davies"])
def test_the_generator_preserves_trace_and_hermiticity(system, secular):
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system,
        basis,
        secular=secular,
        lamb_shift_weight="secular" if secular else "ule",
    )
    trace = np.zeros(basis.size)
    trace[basis.populations] = 1.0
    scale = np.abs(kernel.total).max()
    assert np.abs(trace @ kernel.total).max() < 1e-13 * scale
    permutation = basis.conjugate_permutation
    assert np.allclose(
        kernel.total[np.ix_(permutation, permutation)],
        np.conj(kernel.total),
        atol=1e-14 * scale,
    )


@pytest.mark.parametrize("secular", [False, True], ids=["ule", "davies"])
def test_a_memoryless_generator_has_no_laplace_dependence(system, secular):
    """So the non-Markovian term of the noise formula vanishes identically
    rather than being switched off by a flag."""
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=secular, lamb_shift_weight="none"
    )
    assert kernel.derivatives == {}
    assert np.abs(kernel.total_derivative).max() == 0.0


def test_the_ule_uses_one_jump_per_channel_and_direction(system):
    """Using one jump per *transition* instead is the fully secular equation,
    which cannot generate a coherence at all."""
    jumps = lindblad.jump_operators(system, secular=False)
    assert len(jumps) == 2 * system.n_channels
    transfers = sorted(transfer for _, _, transfer in jumps)
    assert transfers == [-1] * system.n_channels + [+1] * system.n_channels


def test_davies_splits_each_of_those_by_bohr_frequency(system):
    secular = lindblad.jump_operators(system, secular=True)
    nonsecular = lindblad.jump_operators(system, secular=False)
    assert len(secular) > len(nonsecular)
    # Each secular jump connects states of one transition energy only.
    for operator, _, _ in secular:
        rows, columns = np.nonzero(np.abs(operator) > 0.0)
        gaps = np.abs(system.energies[rows] - system.energies[columns])
        assert np.ptp(gaps) < 1e-8 * max(gaps.max(), 1.0)


def test_bohr_grouping_merges_only_within_the_tolerance():
    frequencies = np.array([1.0, 1.0 + 1e-12, 2.0, 2.0 - 1e-12, 5.0])
    groups = lindblad.bohr_groups(frequencies, 1e-9)
    assert sorted(len(group) for group in groups) == [1, 2, 2]
    apart = lindblad.bohr_groups(frequencies, 1e-15)
    assert len(apart) == 5


def test_davies_and_ule_share_every_population_rate(system):
    """The arithmetic and geometric means agree whenever the two transition
    energies coincide, so the two closures differ only off the secular
    diagonal [explainer:eq:geom]."""
    basis = PairBasis.from_charges(system.charges)
    populations = basis.populations
    blocks = [
        lindblad.gkls_kernel(
            system, basis, secular=secular, lamb_shift_weight="none"
        ).total[populations, populations]
        for secular in (True, False)
    ]
    scale = np.abs(blocks[0]).max()
    assert np.abs(blocks[0] - blocks[1]).max() < 1e-13 * scale


def test_the_secular_generator_cannot_populate_a_coherence(system):
    """Which is the physics a coherence-weighted observable probes."""
    basis = PairBasis.from_charges(system.charges)
    kernel = lindblad.gkls_kernel(
        system, basis, secular=True, lamb_shift_weight="secular"
    )
    source = kernel.total[basis.coherences, basis.populations]
    assert np.abs(source).max() < 1e-14 * np.abs(kernel.total).max()
    nonsecular = lindblad.gkls_kernel(
        system, basis, secular=False, lamb_shift_weight="ule"
    )
    assert np.abs(nonsecular.total[basis.coherences, basis.populations]).max() > 0.0


def test_the_lamb_shift_is_hermitian_and_charge_block_diagonal(system):
    for weight in ("secular", "arithmetic", "ule"):
        shift = lindblad.lamb_shift(system, weight)
        assert np.allclose(shift, shift.conj().T, atol=1e-14)
        different = system.charges[:, None] != system.charges[None, :]
        assert np.abs(shift[different]).max() == 0.0


def test_the_secular_shift_is_diagonal_where_the_spectrum_is_not_degenerate(
    system,
):
    shift = lindblad.lamb_shift(system, "secular")
    off = shift - np.diag(np.diag(shift))
    assert np.abs(off).max() < 1e-14 * np.abs(np.diag(shift)).max()


def test_the_three_weights_agree_on_the_diagonal(system):
    """The level renormalisation is ordinary second-order perturbation theory
    and is not a matter of choice; only the off-diagonal is."""
    diagonals = [
        np.diag(lindblad.lamb_shift(system, weight)).real
        for weight in ("secular", "arithmetic", "ule")
    ]
    assert np.allclose(diagonals[0], diagonals[1], rtol=1e-10)
    assert np.allclose(diagonals[0], diagonals[2], rtol=1e-10)


def test_the_three_weights_differ_off_the_diagonal(system):
    arithmetic = lindblad.lamb_shift(system, "arithmetic")
    ule = lindblad.lamb_shift(system, "ule")
    off = ~np.eye(system.n_states, dtype=bool)
    assert np.abs((ule - arithmetic)[off]).max() > 0.0


def test_the_ule_correction_vanishes_on_the_diagonal():
    for argument in (-2.0, 0.0, 1.3):
        assert lindblad.ule_shift_correction(argument, argument) == 0.0


def test_the_ule_correction_is_second_order_in_the_mismatch():
    """It is half the principal value of a squared difference, so halving the
    mismatch must quarter it [see the module docstring]."""
    centre = 0.4
    values = [
        abs(lindblad.ule_shift_correction(centre + gap, centre - gap))
        for gap in (0.08, 0.04, 0.02)
    ]
    ratios = [values[0] / values[1], values[1] / values[2]]
    assert all(3.5 < ratio < 4.5 for ratio in ratios), ratios


def test_the_ule_correction_is_symmetric_in_its_arguments():
    first, second = -0.7, 1.9
    assert lindblad.ule_shift_correction(first, second) == pytest.approx(
        lindblad.ule_shift_correction(second, first), rel=1e-9
    )


def cauchy_ule_correction(first, second):
    """The same principal value by a different algorithm: QAWC takes the 1/v
    weight exactly, with no fold onto v > 0 and no breakpoints."""
    from scipy.integrate import quad
    from scipy.special import expit

    def numerator(v):
        return 0.5 * (np.sqrt(expit(v - first)) - np.sqrt(expit(v - second))) ** 2

    reach = max(abs(first), abs(second)) + 60.0
    return quad(
        numerator, -reach, reach, weight="cauchy", wvar=0.0, limit=500, epsabs=1e-14
    )[0]


@pytest.mark.parametrize(
    "first,second",
    [
        (0.0499999999999981, -0.04999999999999977),  # the pair that exposed it
        (2.0000000000001, -2.0),
        (-7.5, 7.5000000001),
        (26.0, -25.99999999999999),
    ],
)
def test_the_ule_correction_survives_a_particle_hole_symmetric_pair(first, second):
    """``|first|`` and ``|second|`` equal to roundoff used to be two breakpoints
    a roundoff apart; quad failed on the sliver between them and returned the
    correction several per cent off, with an IntegrationWarning."""
    import warnings

    from scipy.integrate import IntegrationWarning

    lindblad.ule_shift_correction.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        value = lindblad.ule_shift_correction(first, second)
    assert value == pytest.approx(cauchy_ule_correction(first, second), rel=1e-9)


def test_the_ule_current_is_particle_hole_symmetric_through_its_lamb_shift():
    """A spinless double dot is its own particle-hole mirror about
    ``eps = -U/2``, so the ULE current at ``eps`` and at ``-U - eps`` must agree.
    At ``eps = -5.2`` the Lamb shift meets the symmetric pair above, and the
    mirror images used to differ by ``1e-5``."""

    def current(energy):
        dot = ng.Hubbard(
            sites=("l", "r"),
            energy=energy,
            hopping={("l", "r"): 0.01},
            interaction={("l", "r"): 5.0},
            spinful=False,
        )
        leads = ng.biased(
            [
                ng.Lead(
                    "L", mu=0.0, temperature=0.2, coupling={"l": 0.1}, spinful=False
                ),
                ng.Lead(
                    "R", mu=0.0, temperature=0.2, coupling={"r": 0.1}, spinful=False
                ),
            ],
            bias=0.4,
        )
        return ng.solve(dot.wire(leads), "ULE", counting=False).current["L"]

    assert current(-5.2) == pytest.approx(current(0.2), rel=1e-12)


def test_unknown_lamb_shift_weights_are_refused(system):
    with pytest.raises(ValueError, match="unknown Lamb-shift weight"):
        lindblad.lamb_shift(system, "whatever")
    assert np.abs(lindblad.lamb_shift(system, "none")).max() == 0.0


def test_the_density_matrix_is_a_density_matrix(system):
    """A GKLS generator cannot return a negative eigenvalue, unlike a truncated
    expansion; asserting it is how we know the form was imposed and not just
    intended."""
    for method in (ng.Davies(), ng.ULE()):
        result = ng.solve(system, method, counting=False)
        assert np.allclose(result.density, result.density.conj().T, atol=1e-12)
        assert np.trace(result.density).real == pytest.approx(1.0, abs=1e-10)
        eigenvalues = np.linalg.eigvalsh(result.density)
        assert eigenvalues.min() > -1e-10, eigenvalues


def test_lindblad_conserves_current_on_an_interacting_dot():
    system = interacting_dot()
    for method in (ng.Davies(), ng.ULE()):
        result = ng.solve(
            system,
            method,
            counters={"L": {"L.up": 1.0, "L.dn": 1.0}, "R": {"R.up": 1.0, "R.dn": 1.0}},
        )
        total = result.current["L"] + result.current["R"]
        assert abs(total) < 1e-12 * abs(result.current["L"])


def direct_ule_weight(first, second, lower):
    """Independent renormalized geometric PV integral from corrected NR D8.

    No digamma or squared-difference decomposition here. The paired numerator
    tends to -1 for BOTH families. Subtract that asymptote beyond |v|=1,
    then subtract log(2*pi), which fixes the same bandwidth convention as S.
    """
    from scipy.integrate import quad
    from scipy.special import expit

    def product(v):
        z = np.array([first - v, second - v])
        occupations = expit(z) if lower else expit(-z)
        return np.sqrt(occupations.prod())

    def odd(v):
        return (1 if lower else -1) * (product(v) - product(-v))

    reach = max(abs(first), abs(second)) + 80.0
    breaks = sorted(
        {1.0, reach} | {abs(x) for x in (first, second) if 1.0 < abs(x) < reach}
    )
    result = quad(lambda v: odd(v) / v, 0.0, 1.0, epsabs=1e-12)[0]
    result += sum(
        quad(lambda v: (odd(v) + 1) / v, a, b, epsabs=1e-12)[0]
        for a, b in zip(breaks, breaks[1:])
    )
    return result - np.log(2 * np.pi)


@pytest.mark.parametrize(
    "first,second",
    [(2, 2), (-2, 3), (1, 8), (-8, -1), (-12, 2), (2, 15), (-20, 30), (450, 470)],
)
@pytest.mark.parametrize("lower", [True, False])
def test_ule_weights_use_the_physical_spectrum(first, second, lower):
    from qmeqng import specfunc

    mean = -0.5 * float(specfunc.phi(first) + specfunc.phi(second))
    args = (-first, -second) if lower else (first, second)
    assert mean + lindblad.ule_shift_correction(*args) == pytest.approx(
        direct_ule_weight(first, second, lower), abs=2e-10
    )


def test_ule_assembly_against_direct_spectral_integrals(system):
    expected = np.zeros((system.n_states, system.n_states), complex)
    for channel in range(system.n_channels):
        M = system.amplitudes[channel]
        mu, T = system.mu[channel], system.temperature[channel]
        E = system.energies
        for b in range(system.n_states):
            for bp in range(system.n_states):
                if system.charges[b] != system.charges[bp]:
                    continue
                for k in range(system.n_states):
                    if system.charges[k] == system.charges[b] - 1:
                        x, y = (E[b] - E[k] - mu) / T, (E[bp] - E[k] - mu) / T
                        expected[b, bp] += (
                            M[b, k]
                            * M[bp, k].conjugate()
                            * direct_ule_weight(x, y, True)
                            / (2 * np.pi)
                        )
                    elif system.charges[k] == system.charges[b] + 1:
                        x, y = (E[k] - E[b] - mu) / T, (E[k] - E[bp] - mu) / T
                        expected[b, bp] += (
                            M[k, b].conjugate()
                            * M[k, bp]
                            * direct_ule_weight(x, y, False)
                            / (2 * np.pi)
                        )
    np.testing.assert_allclose(
        lindblad.lamb_shift(system, "ule"), expected, atol=2e-11, rtol=1e-10
    )


@pytest.mark.parametrize("gap", [-4.1, 0.7, 1.5, 7.3])
@pytest.mark.parametrize("lower", [True, False])
def test_diagonal_has_the_rayleigh_schrodinger_energy_denominator(gap, lower):
    """Independent second-order perturbation theory, with a physical band.

    Emission costs gap-epsilon, absorption epsilon-gap. QAWC integrates the
    actual lead energy (not the production correction's scaled variable).
    Analytic flat-tail terms remove the exact shifted integration endpoints.
    """
    from scipy.integrate import quad
    from scipy.special import expit

    mu, T, D = 0.7, 0.4, 100.0

    def occupation(epsilon):
        return expit((epsilon - mu) / T) if lower else expit(-(epsilon - mu) / T)

    integral = quad(occupation, -D, D, weight="cauchy", wvar=gap, epsabs=1e-12)[0]
    integral *= -1 if lower else 1
    tail = (D - gap if lower else D + gap) / (2 * np.pi * T)
    assert integral + np.log(tail) == pytest.approx(
        direct_ule_weight((gap - mu) / T, (gap - mu) / T, lower), abs=2e-11
    )


def test_both_charge_families_have_the_same_bandwidth_logarithm():
    # Both *direct* integrals have the same -log(D) asymptote, including
    # off-diagonal pairs. This fixes the common logarithm, not which bath
    # spectrum belongs to which intermediate; direct assembly tests fix that.
    from scipy.integrate import quad
    from scipy.special import expit

    for lower in (True, False):

        def finite(cut):
            def numerator(v):
                args = np.array([1 - v, 8 - v])
                return (1 if lower else -1) * np.sqrt(
                    (expit(args) if lower else expit(-args)).prod()
                )

            return quad(
                lambda v: (numerator(v) - numerator(-v)) / v,
                0,
                cut,
                points=[1, 8, 40],
                epsabs=1e-11,
            )[0]

        assert finite(200) - finite(100) == pytest.approx(-np.log(2), abs=2e-11)


@pytest.mark.parametrize("lower", [True, False])
def test_each_intermediate_family_in_isolation(lower):
    """Prevent cancellation between two wrong family assignments.

    Synthetic matrix elements isolate one path in a charge-conserving model;
    nonzero mu and complex phases test the energy direction and conjugation.
    This is an assembly test, not a canonical anticommutator test.
    """
    from types import SimpleNamespace

    energies = np.array([-0.6, 0.1, 2.0, 4.3])
    charges = np.array([0, 1, 1, 2])
    amplitude = np.zeros((4, 4), dtype=complex)
    if lower:
        amplitude[1, 0], amplitude[2, 0] = 0.12 + 0.03j, -0.07 + 0.11j
    else:
        amplitude[3, 1], amplitude[3, 2] = 0.12 + 0.03j, -0.07 + 0.11j
    mu, temperature = 0.7, 0.4
    system = SimpleNamespace(
        energies=energies,
        charges=charges,
        amplitudes=[amplitude],
        n_states=4,
        n_channels=1,
        mu=[mu],
        temperature=[temperature],
        sectors=Sectors("charge", charges),
    )
    shift = lindblad.lamb_shift(system, "ule")
    for b in (1, 2):
        for bp in (1, 2):
            if lower:
                gaps = energies[[b, bp]] - energies[0]
                product = amplitude[b, 0] * amplitude[bp, 0].conjugate()
            else:
                gaps = energies[3] - energies[[b, bp]]
                product = amplitude[3, b].conjugate() * amplitude[3, bp]
            x, y = (gaps - mu) / temperature
            expected = product * direct_ule_weight(x, y, lower) / (2 * np.pi)
            assert shift[b, bp] == pytest.approx(expected, abs=2e-12)
    np.testing.assert_allclose(shift, shift.conj().T, atol=1e-14)
    assert np.max(np.abs(shift[charges[:, None] != charges[None, :]])) == 0


def test_common_bandwidth_term_is_a_fermionic_anticommutator(system):
    """Physical canonical channels, separate from synthetic path isolation."""
    for amplitude in system.amplitudes:
        anticommutator = amplitude @ amplitude.conj().T + amplitude.conj().T @ amplitude
        scalar = np.trace(anticommutator) / system.n_states
        np.testing.assert_allclose(
            anticommutator,
            scalar * np.eye(system.n_states),
            atol=1e-14,
        )


# An analytic oracle from outside both this package and QmeQ. The rows below
# are (Gamma_L, Gamma_R, Omega, epsilon); the asymmetric ones are what fix the
# 2 + Gamma_R/Gamma_L structure rather than the bare 3 of the symmetric case.
LARGE_BIAS_ROWS = [
    (0.5, 0.5, 0.5, 0.0),
    (0.5, 0.5, 0.5, 1.0),
    (0.5, 0.5, 0.5, 2.0),
    (0.5, 0.5, 2.0, 0.0),
    (0.5, 2.0, 0.5, 0.0),
    (0.3, 1.1, 0.7, 0.9),
    (1.7, 0.2, 0.4, 2.0),
]


def stoof_nazarov_current(gamma_left, gamma_right, hopping, detuning):
    """Stationary current of a serial double dot at large bias.

    T. H. Stoof and Yu. V. Nazarov, Phys. Rev. B 53, 1050 (1996), Eq. (8),
    with their T the interdot hopping and their eps_0 the detuning. This is
    the spinless form; the spin-resolved rate equations of Gurvitz and Prager,
    Phys. Rev. B 53, 15932 (1996), Eq. (46), carry Gamma_R/(2 Gamma_L) here.
    """
    return (
        hopping**2
        * gamma_right
        / (
            hopping**2 * (2 + gamma_right / gamma_left)
            + gamma_right**2 / 4
            + detuning**2
        )
    )


def large_bias_current(system, method):
    result = ng.solve(system, method, counters={"L": {"L": 1.0}, "R": {"R": 1.0}})
    return result.current["L"]


def renormalised_double_dot(system, gamma_left):
    """Detuning and hopping of the one-electron block once the ULE shift is in.

    The site basis is read off the leads rather than assumed: summing
    ``C^L_{bk} conj(C^L_{b'k})`` over the empty dot gives ``Gamma_L`` times the
    projector onto the dot that the source couples to, so ``2 P - 1`` is the
    ``sigma_z`` of the two-site basis the analytic formula is written in.
    """
    sectors = system.charge_sectors
    empty, single = sectors[0], sectors[1]
    amplitude = system.amplitudes[system.channel("L")]
    projector = (
        np.array(
            [
                [
                    sum(amplitude[b, k] * np.conj(amplitude[bp, k]) for k in empty)
                    for bp in single
                ]
                for b in single
            ]
        ).real
        / gamma_left
    )
    sigma_z = 2 * projector - np.eye(2)

    block = (
        np.diag(system.energies[single]).astype(complex)
        + lindblad.lamb_shift(system, "ule")[np.ix_(single, single)]
    )
    block -= np.trace(block) / 2 * np.eye(2)
    detuning = float(np.trace(block @ sigma_z).real)
    splitting = 2 * abs(np.linalg.eigvalsh(block)).max()
    return detuning, np.sqrt(max(splitting**2 - detuning**2, 0.0)) / 2


@pytest.mark.parametrize("gamma_left,gamma_right,hopping,detuning", LARGE_BIAS_ROWS)
def test_the_bare_dissipator_reproduces_the_analytic_large_bias_current(
    gamma_left, gamma_right, hopping, detuning
):
    """The one Lindblad check here graded from outside, dissipator alone."""
    system = serial_double_dot(
        gamma_left=gamma_left,
        gamma_right=gamma_right,
        hopping=hopping,
        detuning=detuning,
    )
    current = large_bias_current(system, ng.ULE(lamb_shift="none"))
    assert current == pytest.approx(
        stoof_nazarov_current(gamma_left, gamma_right, hopping, detuning),
        rel=1e-9,
    )


@pytest.mark.parametrize("gamma_left,gamma_right,hopping,detuning", LARGE_BIAS_ROWS)
def test_the_ule_shift_renormalises_the_dot_rather_than_breaking_the_formula(
    gamma_left, gamma_right, hopping, detuning
):
    """The shift is a Hamiltonian, so the oracle survives it.

    Switching the shift on moves the current away from the formula at the bare
    parameters -- at finite detuning by about a percent. It is not an error:
    reading the renormalised detuning and hopping off ``H_LS`` and evaluating
    the *same* closed form recovers the solved current exactly. A tolerance on
    the departure would only record how large the shift happened to be; this
    asserts what the shift is.
    """
    system = serial_double_dot(
        gamma_left=gamma_left,
        gamma_right=gamma_right,
        hopping=hopping,
        detuning=detuning,
    )
    current = large_bias_current(system, ng.ULE())
    shifted_detuning, shifted_hopping = renormalised_double_dot(system, gamma_left)
    assert current == pytest.approx(
        stoof_nazarov_current(
            gamma_left, gamma_right, shifted_hopping, shifted_detuning
        ),
        rel=1e-9,
    )
    assert shifted_detuning != detuning


@pytest.mark.parametrize(
    "gamma,hopping,detuning",
    [
        (0.5, 0.1, 0.0),
        (0.5, 0.5, 0.0),
        (0.5, 2.0, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.5, 2.0),
        (0.5, 0.5, 4.0),
        (0.2, 0.5, 1.0),
        (1.0, 0.5, 1.0),
        (0.3, 0.7, 0.9),
    ],
)
def test_the_detuning_renormalisation_has_the_derived_closed_form(
    gamma, hopping, detuning
):
    """An independent closed form for the shift, not a fit to it.

    At equal rates the wide-band ULE weight reduces, to leading order in
    ``T/eV`` and in the dot energies over ``U``, to

        d_eps = (Gamma/2pi) [ ln((U + eV/2)/(U - eV/2))
                              + 8 Omega^2/(eV sqrt(eps^2 + 4 Omega^2))
                              - eps/U ].

    The first term is the charging-energy denominator ``U -+ eV/2`` that the
    two leads see through the doubly occupied state; the second is the level
    splitting resolved inside the bias window. What is dropped is the
    ``O(T/eV)`` smearing of the lead Fermi edge, which is why this holds to a
    few percent rather than exactly. Unequal rates leave an uncancelled
    ``ln(eV/2T)``, so the check is stated where it was derived.
    """
    charging, bias = 1.0e3, 100.0
    system = serial_double_dot(
        gamma_left=gamma,
        gamma_right=gamma,
        hopping=hopping,
        detuning=detuning,
        charging=charging,
        bias=bias,
    )
    shifted_detuning, _ = renormalised_double_dot(system, gamma)
    splitting = np.sqrt(detuning**2 + 4 * hopping**2)
    derived = (
        gamma
        / (2 * np.pi)
        * (
            np.log((charging + bias / 2) / (charging - bias / 2))
            + 8 * hopping**2 / (bias * splitting)
            - detuning / charging
        )
    )
    assert shifted_detuning - detuning == pytest.approx(derived, rel=0.1)
