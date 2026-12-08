"""The Nambu solver: superconducting leads, exactly, at zero interaction.

Three kinds of check, kept apart. Structural: the BCS local function is the
momentum integral it replaces, the doubling's particle--hole symmetry holds,
currents are conserved, and nothing depends on the reference temperature that
splits the integrals into a Matsubara and a real-axis part. Reductions: at zero
gap the normal solver of :mod:`qmeqng.negf`, which builds its scattering
matrix separately and shares the contour evaluation,
and at large gap the explainer's static pairing model [explainer:eq:largegapderived].
Closed forms: the Andreev current [explainer:eq:andreevcurrent], its binomial
counting statistics in charge two [explainer:eq:andreevfcs], and the large-gap
Josephson current, each approached as ``1/|Delta|``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.integrate import quad, quad_vec

import qmeqng as ng
from qmeqng import nambu, negf, noninteracting
from qmeqng.fockspace import FockSpace
from qmeqng.specfunc import fermi
from qmeqng.system import Channel, DegenerateSubspaceWarning, System

RNG_SEED = 20260924


def _random_device(rng, n, m, scale=0.6):
    h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    couplings = scale * (rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m)))
    return 0.5 * (h + h.conj().T), couplings


def _pairing(m, pairs):
    """``pairing`` with ``pairing[a, b] = Delta`` for each ``(a, b, Delta)``."""
    matrix = np.zeros((m, m), dtype=complex)
    for a, b, delta in pairs:
        matrix[a, b], matrix[b, a] = delta, -delta
    return matrix


def normal_superconductor(
    level,
    gamma_n,
    gamma_s,
    bias,
    temperature,
    gap,
    phase=0.0,
    zeeman=0.0,
    temperature_s=None,
    field=0.0,
):
    """One spinful level between a normal lead and a BCS lead.

    Modes ``(up, dn)``; channels ``(N.up, N.dn, S.up, S.dn)``.
    """
    temperature_s = temperature if temperature_s is None else temperature_s
    couplings = np.zeros((2, 4), dtype=complex)
    couplings[0, 0] = couplings[1, 1] = np.sqrt(gamma_n)
    couplings[0, 2] = couplings[1, 3] = np.sqrt(gamma_s)
    return nambu.NambuModel(
        hamiltonian=np.diag([level + field / 2, level - field / 2]).astype(complex),
        couplings=couplings,
        mu=np.array([bias, bias, 0.0, 0.0]),
        temperature=np.array([temperature, temperature, temperature_s, temperature_s]),
        pairing=_pairing(4, [(2, 3, gap * np.exp(1j * phase))]),
        band_offset=np.array([0.0, 0.0, zeeman / 2, -zeeman / 2]),
    )


def josephson_junction(level, gamma, phase, temperature, gap):
    """One spinful level between two BCS leads at phases ``+-phase/2``."""
    couplings = np.full((2, 4), 0.0, dtype=complex)
    couplings[0, 0] = couplings[1, 1] = couplings[0, 2] = couplings[1, 3] = np.sqrt(
        gamma
    )
    return nambu.NambuModel(
        hamiltonian=level * np.eye(2, dtype=complex),
        couplings=couplings,
        mu=np.zeros(4),
        temperature=np.full(4, temperature),
        pairing=_pairing(
            4,
            [
                (0, 1, gap * np.exp(0.5j * phase)),
                (2, 3, gap * np.exp(-0.5j * phase)),
            ],
        ),
        band_offset=np.zeros(4),
    )


def andreev_probability(omega, level, gamma_n, gamma_s):
    """``R_A`` of [explainer:eq:andreevcurrent]."""
    return (gamma_n**2 * gamma_s**2 / 4) / np.abs(
        (omega + 0.5j * gamma_n) ** 2 - level**2 - gamma_s**2 / 4
    ) ** 2


def andreev_current(level, gamma_n, gamma_s, bias, temperature):
    """``I_N = 2 int dw/2pi R_A (f^e - f^h)`` [explainer:eq:andreevcurrent]."""
    reach = abs(bias) + 40 * temperature
    value, _ = quad(
        lambda w: (
            andreev_probability(w, level, gamma_n, gamma_s)
            * (fermi((w - bias) / temperature) - fermi((w + bias) / temperature))
        ),
        -reach,
        reach,
        points=[-bias, bias],
        limit=400,
        epsabs=1e-14,
    )
    return 2.0 * value / (2.0 * np.pi)


# -- the lead ----------------------------------------------------------------
def test_the_bcs_function_is_the_band_integral_it_replaces():
    """[explainer:eq:bcslocal], with an unsplit and a split band offset.

    ``(1/2pi) int dxi [z - H(xi)]^{-1}`` over the lead's doubled Hamiltonian
    ``[[E + xi, -P], [-P^dag, -E - xi]]``, the ``-Delta c^dag c^dag`` mean field.
    The offsets are not opposite, so the test also shows that only their
    difference enters.
    """
    delta, offsets = 0.7 * np.exp(0.4j), np.array([0.25, -0.05])
    pairing = _pairing(2, [(0, 1, delta)])
    model = nambu.NambuModel(
        np.zeros((1, 1)),
        np.array([[1.0, 0.5]]),
        np.zeros(2),
        np.full(2, 0.1),
        pairing,
        offsets,
    )

    def band(z):
        def resolvent(xi):
            e = np.diag(offsets + xi)
            lead = np.block([[e, -pairing], [-pairing.conj().T, -e]])
            return np.linalg.inv(z * np.eye(4) - lead).ravel()

        value, _ = quad_vec(resolvent, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-11)
        return value.reshape(4, 4) / (2.0 * np.pi)

    for z in (0.3 + 0.2j, 1.1 + 0.05j, -1.3 + 0.1j, 0.6j):
        np.testing.assert_allclose(
            model.lead_function(z, real_axis=False)[0],
            band(z),
            atol=1e-9,
        )


@pytest.mark.parametrize("energy", [0.2, -0.5, 0.9, 1.2, -1.6])
def test_the_real_axis_branch_is_the_retarded_limit(energy):
    model = normal_superconductor(
        0.1, 0.2, 0.5, 0.0, 0.1, gap=0.8, phase=0.3, zeeman=0.3
    )
    np.testing.assert_allclose(
        model.lead_function(energy, real_axis=True)[0],
        model.lead_function(energy + 1e-11j, real_axis=False)[0],
        atol=1e-8,
    )


def test_the_bcs_density_of_states_is_the_diagonal_above_the_gap():
    model = normal_superconductor(0.0, 0.1, 1.0, 0.0, 0.1, gap=1.0)
    for energy in (1.5, -2.0):
        lead = model.lead_function(energy, real_axis=True)[0]
        assert lead[2, 2] == pytest.approx(
            -0.5j * abs(energy) / np.sqrt(energy**2 - 1.0),
            rel=1e-12,
        )
    inside = model.lead_function(0.4, real_axis=True, normal=False)[0]
    np.testing.assert_allclose(inside, inside.conj().T, atol=1e-15)


# -- structure ---------------------------------------------------------------
def test_the_propagator_has_the_particle_hole_symmetry():
    """``G^r(w) = -tau_x G^r(-w)^* tau_x`` [explainer:eq:phsymmetry]."""
    model = normal_superconductor(
        0.3,
        0.2,
        1.0,
        0.5,
        0.05,
        gap=1.5,
        phase=0.7,
        zeeman=0.4,
        field=0.2,
    )
    swap = np.kron(np.array([[0.0, 1.0], [1.0, 0.0]]), np.eye(2))
    for energy in (0.05, 0.3, 1.1, 2.5):
        forward = model.retarded(energy, real_axis=True)[0]
        backward = model.retarded(-energy, real_axis=True)[0]
        np.testing.assert_allclose(forward, -swap @ backward.conj() @ swap, atol=1e-14)


def test_zero_gap_is_the_normal_solver():
    """Currents, correlations, covariance and cumulants of :mod:`qmeqng.negf`.

    The two solvers share only the Fermi function. The Nambu one integrates
    against Matsubara sums and a real-axis correction, and doubles every
    channel; the normal one uses digamma functions of ``h - i Gamma/2``.
    """
    rng = np.random.default_rng(RNG_SEED)
    h, couplings = _random_device(rng, 2, 3)
    mu, temperature = np.array([0.3, -0.2, 0.05]), np.array([0.1, 0.25, 0.15])
    normal = negf.NoninteractingModel(h, couplings, mu, temperature, np.arange(3))
    model = nambu.NambuModel(
        h, couplings, mu, temperature, np.zeros((3, 3)), np.zeros(3)
    )
    expected_currents, _ = negf.channel_currents(normal)
    expected_correlation = negf.correlation_matrix(normal)
    for reference in (None, 0.05, 0.3):
        currents, correlation = nambu.stationary(model, reference_temperature=reference)
        np.testing.assert_allclose(currents, expected_currents, atol=1e-13)
        np.testing.assert_allclose(
            correlation[:2, :2], expected_correlation, atol=1e-11
        )
        np.testing.assert_array_equal(correlation[:2, 2:], 0.0)
    np.testing.assert_allclose(
        nambu.normal_covariance(model),
        negf.channel_covariance(normal),
        atol=1e-14,
    )
    weights = np.array([1.0, -0.5, 0.0])
    np.testing.assert_allclose(
        nambu.cumulants(model, weights, order=3).real,
        negf.cumulants(normal, weights, order=3).real,
        atol=1e-11,
    )


def test_nothing_depends_on_the_reference_temperature():
    """The Matsubara part and the real-axis part, graded against each other.

    Two orbitals, complex couplings, a split superconductor at its own
    temperature and a biased normal lead, so both parts carry weight at every
    reference, above and below the gap.
    """
    rng = np.random.default_rng(RNG_SEED + 1)
    h, couplings = _random_device(rng, 2, 4, scale=0.5)
    model = nambu.NambuModel(
        h,
        couplings,
        np.array([0.2, -0.3, 0.0, 0.0]),
        np.array([0.05, 0.1, 0.08, 0.08]),
        _pairing(4, [(2, 3, 0.9 * np.exp(0.6j))]),
        np.array([0.0, 0.0, 0.15, -0.15]),
    )
    currents, correlation = nambu.stationary(model)
    for reference in (0.03, 0.2):
        other_currents, other = nambu.stationary(model, reference_temperature=reference)
        np.testing.assert_allclose(other_currents, currents, atol=1e-12)
        np.testing.assert_allclose(other, correlation, atol=1e-9)


def test_charge_is_conserved_and_only_phase_differences_matter():
    """``sum_c I_c = 0`` without device pairing, and a common gauge.

    Rotating every gap by ``e^{i chi}`` is undone by ``d -> e^{i chi/2} d``,
    which leaves ``h`` and the normal part of the correlation alone and turns
    ``<d d>`` by ``e^{i chi}``.
    """
    rng = np.random.default_rng(RNG_SEED + 2)
    h, couplings = _random_device(rng, 2, 6, scale=0.5)

    def build(chi):
        return nambu.NambuModel(
            h,
            couplings,
            np.array([0.3, 0.3, 0.0, 0.0, 0.0, 0.0]),
            np.full(6, 0.07),
            _pairing(
                6,
                [
                    (2, 3, 1.2 * np.exp(1j * (chi + 0.4))),
                    (4, 5, 0.9 * np.exp(1j * (chi - 1.0))),
                ],
            ),
            np.array([0.0, 0.0, 0.1, -0.1, 0.0, 0.0]),
        )

    currents, correlation = nambu.stationary(build(0.0))
    assert abs(currents.sum()) < 1e-12
    rotated_currents, rotated = nambu.stationary(build(1.3))
    np.testing.assert_allclose(rotated_currents, currents, atol=1e-12)
    np.testing.assert_allclose(rotated[:2, :2], correlation[:2, :2], atol=1e-10)
    np.testing.assert_allclose(
        rotated[:2, 2:], np.exp(1.3j) * correlation[:2, 2:], atol=1e-10
    )


# -- large gap ---------------------------------------------------------------
def test_large_gap_is_the_static_pairing_model():
    """[explainer:eq:largegapderived] at ``|Delta| -> infinity``.

    Two orbitals, complex couplings to both spin components of the
    superconductor and to a normal lead: the finite-gap solution approaches
    the device with ``Delta_d = -(1/2) e^{i phi} Pi`` and no superconductor, and
    the charge that pairing removes from the device is the current into the
    superconductor.
    """
    rng = np.random.default_rng(RNG_SEED + 3)
    h, normal = _random_device(rng, 2, 2, scale=0.4)
    _, paired = _random_device(rng, 2, 2, scale=0.5)
    phase, mu, temperature = 0.8, np.array([0.3, -0.1]), np.array([0.1, 0.07])
    projector = np.outer(paired[:, 0], paired[:, 1]) - np.outer(
        paired[:, 1], paired[:, 0]
    )
    static = nambu.NambuModel(
        h,
        normal,
        mu,
        temperature,
        np.zeros((2, 2)),
        np.zeros(2),
        device_pairing=-0.5 * np.exp(1j * phase) * projector,
    )
    static_currents, static_correlation = nambu.stationary(static)
    errors = []
    for gap in (1e3, 1e4):
        model = nambu.NambuModel(
            h,
            np.hstack([normal, paired]),
            np.concatenate([mu, [0.0, 0.0]]),
            np.concatenate([temperature, [0.05, 0.05]]),
            _pairing(4, [(2, 3, gap * np.exp(1j * phase))]),
            np.zeros(4),
        )
        currents, correlation = nambu.stationary(model)
        errors.append(
            max(
                np.abs(currents[:2] - static_currents).max(),
                np.abs(correlation - static_correlation).max(),
                abs(currents[2:].sum() + static_currents.sum()),
            )
        )
    assert errors[1] < 1e-4
    assert 8.0 < errors[0] / errors[1] < 12.0


def test_large_gap_andreev_current():
    """[explainer:eq:andreevcurrent], the error falling as ``1/|Delta|``."""
    arguments = (0.3, 0.2, 1.0, 0.5, 0.05)
    expected = andreev_current(*arguments)
    errors = []
    for gap in (1e3, 1e4):
        currents, _ = nambu.stationary(normal_superconductor(*arguments, gap=gap))
        assert currents[:2].sum() == pytest.approx(-currents[2:].sum(), abs=1e-14)
        errors.append(abs(currents[:2].sum() - expected) / expected)
    assert errors[1] < 1e-4
    assert 8.0 < errors[0] / errors[1] < 12.0


@pytest.mark.parametrize(("level", "phase"), [(0.0, 2.0), (0.5, 1.5), (2.0, 2.5)])
def test_large_gap_josephson_current(level, phase):
    """``I_L = -(Gamma^2 sin phi / 2 E_A) tanh(E_A / 2T)``, into the dot from L.

    Large-gap pairing ``-(Gamma/2)(e^{i phi_L} + e^{i phi_R}) d_up^dag d_dn^dag``
    + h.c. makes the current operator of lead ``L`` ``-2 dH/dphi_L``, so
    ``I_L = -2 dF/dphi`` with ``F = -2T ln 2cosh(E_A/2T)`` and
    ``E_A = sqrt(eps^2 + Gamma^2 cos^2(phi/2))``. This is an equilibrium
    problem with no normal lead: the Matsubara part alone.
    """
    temperature = 0.01
    bound = np.sqrt(level**2 + np.cos(phase / 2) ** 2)
    expected = -np.sin(phase) / (2 * bound) * np.tanh(bound / (2 * temperature))
    currents, _ = nambu.stationary(
        josephson_junction(level, 1.0, phase, temperature, 1e4)
    )
    assert currents.sum() == pytest.approx(0.0, abs=1e-12)
    assert currents[:2].sum() == pytest.approx(expected, rel=5e-4)


def test_large_gap_counting_is_binomial_in_charge_two():
    """[explainer:eq:andreevfcs]: ``C_1 .. C_4`` of the normal lead."""
    level, gamma_n, gamma_s, bias, temperature = 0.4, 0.3, 1.0, 0.6, 0.05
    gap = 1e4
    model = normal_superconductor(level, gamma_n, gamma_s, bias, temperature, gap)
    radius, nodes = 0.2, 32
    lam = radius * np.exp(2j * np.pi * np.arange(nodes) / nodes)

    def generating(omega):
        fe, fh = (
            fermi((omega - bias) / temperature),
            fermi((omega + bias) / temperature),
        )
        # Invert the two-by-two subgap dot propagator. Retaining the BCS
        # energy dependence matters for C4, where opposite signs nearly cancel.
        root = np.sqrt((gap - omega) * (gap + omega))
        induced = gamma_s * gap / (2 * root)
        energy = omega * (1 + gamma_s / (2 * root)) + 0.5j * gamma_n
        probability = abs(gamma_n * induced / (energy**2 - level**2 - induced**2)) ** 2
        return np.log(
            1
            + probability
            * (
                (np.exp(2j * lam) - 1) * fe * (1 - fh)
                + (np.exp(-2j * lam) - 1) * fh * (1 - fe)
            )
        )

    reach = bias + 40 * temperature
    total, _ = quad_vec(generating, -reach, reach, points=[-bias, bias], epsabs=1e-14)
    orders = np.arange(5)
    modes = np.fft.fft(total / (2 * np.pi))[:5] / nodes
    expected = (
        (-1j) ** orders * np.array([1, 1, 2, 6, 24]) * modes / radius**orders
    ).real
    computed = nambu.cumulants(model, np.array([1.0, 1.0]), order=4).real
    np.testing.assert_allclose(computed[1:], expected[1:], rtol=2e-4)
    currents, _ = nambu.stationary(model)
    assert computed[1] == pytest.approx(currents[:2].sum(), rel=1e-10)
    assert computed[2] == pytest.approx(nambu.normal_covariance(model).sum(), rel=1e-10)


def test_pair_amplitude_at_large_gap():
    """``<d_dn d_up> = (Gamma_S / 4 E_A) tanh(E_A / 2T)`` for a weak normal lead.

    Its sign is that of the large-gap ground state ``(|0> + |2>)/sqrt 2`` of
    ``-(Gamma_S/2)(d_up^dag d_dn^dag + h.c.)``, and its phase follows the gap's.
    """
    for level in (0.0, 0.7):
        for phase in (0.0, 1.1):
            model = normal_superconductor(
                level, 1e-3, 1.0, 0.0, 0.01, gap=1e4, phase=phase
            )
            _, correlation = nambu.stationary(model)
            bound = np.sqrt(level**2 + 0.25)
            expected = np.exp(1j * phase) / (4 * bound) * np.tanh(bound / 0.02)
            # C[j, n + k] = <d_k d_j>: j = up, k = dn.
            assert correlation[0, 3] == pytest.approx(expected, abs=2e-3)
            assert correlation[1, 2] == pytest.approx(-expected, abs=2e-3)


# -- what is refused ---------------------------------------------------------
# -- counting above the gap -------------------------------------------------
# The superconductors' quasiparticle channels enter the scattering matrix
# through the square root of their spectral function, uncounted, so it is
# unitary at every energy and the count holds at any bias.
def test_the_full_scattering_matrix_is_unitary_at_every_energy():
    """Inside the gap, beside every edge of both spin-split blocks, and above.

    The edges are at ``+-0.85`` and ``+-1.15``. Exactly on one the lead
    function steps ``EDGE_OFFSET`` off the axis, and unitarity holds to that
    order; the integrals never sample an edge itself.
    """
    model = normal_superconductor(
        0.3,
        0.4,
        0.8,
        1.5,
        0.2,
        gap=1.0,
        phase=0.7,
        zeeman=0.3,
        field=0.2,
    )
    beside = [
        edge + side * distance
        for edge in (-1.15, -0.85, 0.85, 1.15)
        for side in (-1.0, 1.0)
        for distance in (1e-4, 1e-8)
    ]
    for energy in (-2.5, -1.2, -0.9, 0.0, 0.4, 1.3, 4.0, *beside):
        s = nambu.channel_scattering_matrix(model, energy)
        np.testing.assert_allclose(s.conj().T @ s, np.eye(s.shape[0]), atol=1e-12)
    on_edge = nambu.channel_scattering_matrix(model, 0.85)
    np.testing.assert_allclose(on_edge.conj().T @ on_edge, np.eye(8), atol=1e-9)


def test_inside_the_gap_the_quasiparticle_channels_are_closed():
    """Their rows are the identity there, and the normal block is unitary alone."""
    model = normal_superconductor(0.3, 0.4, 0.8, 0.2, 0.05, gap=1.0, phase=0.7)
    s = nambu.channel_scattering_matrix(model, 0.3)
    np.testing.assert_allclose(s[4:, 4:], np.eye(4), atol=1e-15)
    assert np.abs(s[:4, 4:]).max() < 1e-15 and np.abs(s[4:, :4]).max() < 1e-15
    block = nambu.normal_scattering_matrix(model, 0.3)
    np.testing.assert_allclose(block.conj().T @ block, np.eye(4), atol=1e-13)


@pytest.mark.parametrize("bias", [0.5, 1.5, 3.0])
def test_counting_above_the_gap_gives_the_current(bias):
    """The first cumulant of the scattering formula against the current of the
    Green's-function formula [explainer:eq:nambucurrent], which shares only the
    retarded function with it, below and well above the gap."""
    model = normal_superconductor(0.2, 0.3, 0.6, bias, 0.15, gap=1.0, phase=0.4)
    currents, _ = nambu.stationary(model)
    first = nambu.cumulants(model, [1.0, 1.0], order=3)[1].real
    assert first == pytest.approx(currents[:2].sum(), rel=1e-12)


def test_counting_reaches_the_normal_solver_as_the_gap_closes():
    """At zero gap the superconductor is a normal lead at ``mu = 0``; left
    uncounted, the normal solver of :mod:`qmeqng.negf`, an independent
    implementation, gives the cumulants of the other lead. The difference
    closes linearly in the gap."""
    reference_model = normal_superconductor(
        0.2, 0.3, 0.6, 1.2, 0.15, gap=1.0, phase=0.4
    )
    plain = negf.NoninteractingModel(
        hamiltonian=np.asarray(reference_model.hamiltonian),
        couplings=np.asarray(reference_model.couplings),
        mu=np.asarray(reference_model.mu),
        temperature=np.asarray(reference_model.temperature),
        lead_of_channel=np.arange(4),
    )
    reference = negf.cumulants(plain, np.array([1.0, 1.0, 0.0, 0.0]), order=3)[1:]
    differences = []
    for gap in (1e-3, 1e-4):
        model = normal_superconductor(0.2, 0.3, 0.6, 1.2, 0.15, gap=gap, phase=0.4)
        got = nambu.cumulants(model, [1.0, 1.0], order=3)[1:]
        differences.append(np.max(np.abs(got - reference) / np.abs(reference)))
    assert differences[1] < 1e-3
    assert 8.0 < differences[0] / differences[1] < 12.0


def test_johnson_nyquist_holds_with_quasiparticles():
    """``S = 2 T G`` at zero bias with ``T = 0.4 Delta``, where quasiparticles
    carry a share of the conductance; ``G`` from the currents by a central
    difference."""
    temperature, step = 0.4, 1e-4
    noise = nambu.normal_covariance(
        normal_superconductor(0.2, 0.3, 0.6, 0.0, temperature, gap=1.0)
    ).sum()
    currents = [
        nambu.stationary(
            normal_superconductor(0.2, 0.3, 0.6, sign * step, temperature, gap=1.0)
        )[0][:2].sum()
        for sign in (+1.0, -1.0)
    ]
    conductance = (currents[0] - currents[1]) / (2.0 * step)
    assert noise == pytest.approx(2.0 * temperature * conductance, rel=1e-7)


def test_solve_counts_above_the_gap():
    """The same through :func:`qmeqng.solve`: a bias of twice the gap."""
    _, leads, system = _junction(bias=2.0, gap=1.0, temperature=0.05)
    result = ng.solve(system, "NEGF", counters=ng.counters_of(leads, spin=False))
    assert result.noise[("I_N", "I_N")] > 0.0
    assert result.noise[("I_N", "I_N")] == pytest.approx(result.noise[("I_S", "I_S")])


def test_a_josephson_junction_out_of_equilibrium_is_not_unique():
    """Without a normal lead only equilibrium fixes the bound states."""
    model = josephson_junction(0.2, 1.0, 1.0, 0.05, 2.0)
    nambu.stationary(model)
    warmer = nambu.NambuModel(
        model.hamiltonian,
        model.couplings,
        model.mu,
        np.array([0.05, 0.05, 0.1, 0.1]),
        model.pairing,
        model.band_offset,
    )
    with pytest.raises(negf.NonUniqueStateError, match="reached by no normal channel"):
        nambu.stationary(warmer)


def test_a_decoupled_mode_is_not_unique():
    model = normal_superconductor(0.2, 0.2, 1.0, 0.1, 0.05, gap=2.0)
    couplings = np.array(model.couplings)
    couplings[1] = 0.0
    with pytest.raises(negf.NonUniqueStateError, match="couples to no channel"):
        nambu.stationary(
            nambu.NambuModel(
                model.hamiltonian,
                couplings,
                model.mu,
                model.temperature,
                model.pairing,
                model.band_offset,
            )
        )


def test_a_channel_with_two_partners_is_refused():
    with pytest.raises(nambu.UnsupportedModelError, match="one pair"):
        nambu.NambuModel(
            np.zeros((1, 1)),
            np.ones((1, 3)),
            np.zeros(3),
            np.full(3, 0.1),
            _pairing(3, [(0, 1, 1.0), (0, 2, 0.5)]),
            np.zeros(3),
        )


# -- through solve -----------------------------------------------------------
def _junction(level=0.5, bias=0.7, gap=50.0, phase=0.0, mu_s=0.0, temperature=0.01):
    dot = ng.Hubbard(sites=("d",), spinful=True, energy=level + mu_s)
    leads = [
        ng.Lead(
            "N",
            mu=bias + mu_s,
            temperature=temperature,
            coupling={"d": np.sqrt(0.2)},
            spinful=True,
        ),
        ng.Lead(
            "S",
            mu=mu_s,
            temperature=temperature,
            coupling={"d": 1.0},
            spinful=True,
            delta=gap * np.exp(1j * phase),
        ),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DegenerateSubspaceWarning)
        return dot, leads, dot.wire(leads)


def test_solve_reads_the_pairing_and_conserves_charge():
    dot, leads, system = _junction()
    counters = ng.counters_of(leads, spin=False)
    result = ng.solve(system, "NEGF", counters=counters, cumulant_order=2)
    assert result.current["I_N"] == pytest.approx(-result.current["I_S"], abs=1e-14)
    assert result.noise[("I_N", "I_N")] == pytest.approx(result.noise[("I_S", "I_S")])
    assert result.cumulants["I_N"][0] == pytest.approx(result.current["I_N"], rel=1e-10)
    assert result.cumulants["I_N"][1] == pytest.approx(
        result.noise[("I_N", "I_N")], rel=1e-10
    )
    assert result.diagnostics.problems() == []


def test_a_paired_system_has_no_first_order_escape_rates():
    """A first-order rate into a superconductor is set by its gap, so reading
    the paired channel as a normal lead would report a rate that does not
    exist. Without the gap the same junction has them."""
    _, _, paired = _junction()
    assert ng.solve(paired, "NEGF", counting=False).escape_rates is None
    _, _, normal = _junction(gap=0.0)
    rates = ng.solve(normal, "NEGF", counting=False).escape_rates
    assert rates.shape == (normal.system().n_states,) and np.all(rates > 0.0)


def test_the_superconductors_mu_is_the_frame():
    """Shifting every level and chemical potential together changes nothing."""
    space = FockSpace(["d.up", "d.dn"])
    pair = space.c("d.dn") * space.c("d.up")
    results = []
    for mu_s in (0.0, 0.3):
        dot, leads, system = _junction(mu_s=mu_s)
        result = ng.solve(system, "NEGF", counters=ng.counters_of(leads, spin=False))
        results.append(
            (
                result.current["I_N"],
                result.noise[("I_N", "I_N")],
                result.expectation(pair),
                result.expectation(space.number),
            )
        )
    np.testing.assert_allclose(results[1], results[0], rtol=1e-10)


def test_the_state_carries_the_correlations_it_was_built_from():
    """Every ``<d^dag d>`` and ``<d d>`` read off the density matrix."""
    dot, leads, system = _junction(phase=0.9)
    result = ng.solve(system, "NEGF", counting=False)
    model = noninteracting.nambu_model(system)
    _, correlation = nambu.stationary(model)
    space = FockSpace(["d.up", "d.dn"])
    density = result.density
    assert np.trace(density).real == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.eigvalsh(density).min() > -1e-12
    for j, first in enumerate(space.modes):
        for k, second in enumerate(space.modes):
            normal = result.system.in_eigenbasis(space.cdag(second) * space.c(first))
            anomalous = result.system.in_eigenbasis(space.c(second) * space.c(first))
            assert np.trace(normal @ density) == pytest.approx(
                correlation[j, k], abs=1e-12
            )
            assert np.trace(anomalous @ density) == pytest.approx(
                correlation[j, 2 + k],
                abs=1e-12,
            )


def test_without_pairing_the_state_is_the_normal_gaussian_state():
    rng = np.random.default_rng(RNG_SEED + 4)
    space = FockSpace(["a", "b", "c"])
    h, couplings = _random_device(rng, 3, 2)
    hamiltonian = sum(
        h[j, k] * space.cdag(first) * space.c(second)
        for j, first in enumerate(space.modes)
        for k, second in enumerate(space.modes)
    )
    channels = [
        Channel(
            name,
            0.1 * index,
            0.1,
            dict(zip(space.modes, couplings[:, index], strict=True)),
        )
        for index, name in enumerate(("L", "R"))
    ]
    system = System.from_hamiltonian(space, hamiltonian, channels)
    correlation = negf.correlation_matrix(noninteracting.single_particle_model(system))
    doubled = np.block(
        [
            [correlation, np.zeros((3, 3))],
            [np.zeros((3, 3)), np.eye(3) - correlation.T],
        ]
    )
    np.testing.assert_allclose(
        noninteracting.gaussian_state(system, doubled),
        noninteracting.density_matrix(system, correlation),
        atol=1e-13,
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"energy": True}, "energy and heat"),
        ({"counters": None}, "unequally"),
        ({"counters": {"I_S_spin": {"S.up": 0.5, "S.dn": -0.5}}}, "unequally"),
    ],
)
def test_what_solve_refuses_with_a_superconducting_lead(change, message):
    _, leads, system = _junction()
    arguments = {"counters": ng.counters_of(leads, spin=False), **change}
    with pytest.raises(ng.MethodError, match=message):
        ng.solve(system, "NEGF", **arguments)


def test_the_currents_of_any_counter_need_no_counting():
    _, leads, system = _junction()
    result = ng.solve(system, "NEGF", counting=False)
    assert result.current["S.up"] == pytest.approx(result.current["S.dn"], rel=1e-10)
    assert result.noise_array is None


def test_an_interacting_junction_is_refused():
    dot = ng.Hubbard(sites=("d",), spinful=True, energy=-1.0, charging=2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DegenerateSubspaceWarning)
        system = dot.wire(
            [
                ng.Lead(
                    "N", mu=0.1, temperature=0.05, coupling={"d": 0.3}, spinful=True
                ),
                ng.Lead(
                    "S",
                    mu=0.0,
                    temperature=0.05,
                    coupling={"d": 1.0},
                    spinful=True,
                    delta=5.0,
                ),
            ]
        )
    with pytest.raises(ng.MethodError, match="non-interacting"):
        ng.solve(system, "NEGF", counting=False)
