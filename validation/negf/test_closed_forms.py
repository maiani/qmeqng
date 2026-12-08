"""The closed forms of the exact solver, against the integrals they replace.

:func:`qmeqng.negf.correlation_matrix` and :func:`qmeqng.negf.channel_currents`
evaluate the Fermi-weighted resolvent integrals in closed form, as a matrix
digamma function and a Sylvester equation [explainer:eq:fermiresolvent,
eq:sylvestercorrelation]. :func:`qmeqng.negf.channel_covariance` takes the
second Taylor coefficient of the Levitov--Lesovik--Klich determinant
analytically [explainer:eq:buttikernoise]. Each is graded here against the
integral it replaces, done by direct quadrature on the real axis -- a route
that shares with it only the scattering matrix -- with a flux, unequal
temperatures, a bias and three channels, and at an exceptional point of
``h - i Gamma / 2``, where an eigenvector basis would fail.
"""

import numpy as np
import pytest
from scipy.integrate import quad_vec

from qmeqng.negf import (
    NoninteractingModel,
    _cumulant_integrand,
    channel_covariance,
    channel_currents,
    correlation_matrix,
)


def three_channel_ring():
    """Two levels, a flux through the hopping, three channels, all unequal."""
    return NoninteractingModel(
        hamiltonian=np.array([[0.3, 0.2 * np.exp(0.7j)], [0.2 * np.exp(-0.7j), -0.4]]),
        couplings=np.array(
            [[0.5, 0.2j, 0.3 * np.exp(1.1j)], [0.1 * np.exp(-0.4j), 0.6, 0.25]]
        ),
        mu=np.array([0.4, -0.2, 0.1]),
        temperature=np.array([0.3, 0.15, 0.5]),
        lead_of_channel=np.array([0, 1, 2]),
    )


def exceptional_point(detuning=0.0):
    """``h - i Gamma / 2`` is a Jordan block at ``detuning = 0``.

    Level 0 couples to channel 0 and level 1 to channel 1, with widths
    ``g0^2`` and ``g1^2``; the two eigenvalues coalesce at the hopping
    ``t = (g0^2 - g1^2) / 4``.
    """
    g0, g1 = 0.4, 0.1
    t = (g0**2 - g1**2) / 4.0 * (1.0 + detuning)
    return NoninteractingModel(
        hamiltonian=np.array([[0.2, t], [t, 0.2]], dtype=complex),
        couplings=np.array([[g0, 0.0], [0.0, g1]], dtype=complex),
        mu=np.array([0.5, -0.3]),
        temperature=np.array([0.3, 0.2]),
        lead_of_channel=np.array([0, 1]),
    )


def _real_line(integrand, model):
    """``integrand`` over the whole real axis, broken at the model's features."""
    points = np.concatenate(
        [
            model.mu,
            np.linalg.eigvalsh(model.hamiltonian),
        ]
    )
    edges = [-np.inf, *sorted(points), np.inf]
    return sum(
        quad_vec(integrand, low, high, epsabs=1e-14, epsrel=1e-12)[0]
        for low, high in zip(edges[:-1], edges[1:])
    )


def landauer_currents(model):
    """``int dE/(2 pi) E^p sum_c' |S_cc'|^2 (f_c - f_c')``, ``p = 0, 1``."""

    def integrand(energy):
        probability = np.abs(model.scattering_matrix(energy)) ** 2
        f = model.occupations(energy)
        particle = np.sum(probability * (f[:, None] - f[None, :]), axis=1)
        return np.concatenate([particle, energy * particle]) / (2.0 * np.pi)

    n = model.nchannels
    value = _real_line(integrand, model)
    return value[:n], value[n:]


def lesser_integral(model):
    """``int dE/(2 pi) G^r (sum_c Gamma_c f_c) G^a``."""
    a = model.amplitude_matrix()

    def integrand(energy):
        retarded = model.retarded(energy)
        source = (a * model.occupations(energy)) @ a.conj().T
        return (retarded @ source @ retarded.conj().T).ravel() / (2.0 * np.pi)

    return _real_line(integrand, model).reshape(model.nstates, model.nstates)


@pytest.mark.parametrize(
    "model", [three_channel_ring(), exceptional_point()], ids=["ring", "exceptional"]
)
def test_the_closed_forms_are_the_real_axis_integrals(model):
    """Currents of charge and energy, and the correlation matrix.

    The energy current has no band edge: the ``ln D`` each channel's
    closed form omits is the same for all of them and cancels.
    """
    particle, energy = channel_currents(model)
    expected_particle, expected_energy = landauer_currents(model)
    scale = np.max(np.abs(expected_particle))
    np.testing.assert_allclose(particle, expected_particle, atol=1e-11 * scale)
    np.testing.assert_allclose(energy, expected_energy, atol=1e-11 * scale)
    np.testing.assert_allclose(
        correlation_matrix(model), lesser_integral(model), atol=1e-11
    )


def test_an_exceptional_point_is_continuous():
    """No eigenvector basis enters, so the Jordan block is an ordinary point."""
    at = correlation_matrix(exceptional_point())
    for detuning in (1e-7, -1e-7):
        near = correlation_matrix(exceptional_point(detuning))
        np.testing.assert_allclose(near, at, atol=1e-7)


def test_the_energy_covariance_is_the_second_contour_cumulant():
    """The analytic Taylor coefficient against the Cauchy-extracted one.

    Every counter ``a . N + b . E`` of the ``(N_c, E_c)`` covariance, against
    the Levitov--Lesovik--Klich determinant at ``Q = diag(a + b E)``.
    """
    model = three_channel_ring()
    covariance = channel_covariance(model, energy=True)
    rng = np.random.default_rng(3)
    for _ in range(3):
        a, b = rng.normal(size=(2, model.nchannels))
        contour = quad_vec(
            lambda energy: _cumulant_integrand(
                model, energy, a + b * energy, 2, 0.1, 32
            )[2],
            *model.transport_window(),
            epsabs=1e-13,
            epsrel=1e-10,
        )[0].real
        vector = np.concatenate([a, b])
        assert vector @ covariance @ vector == pytest.approx(contour, rel=1e-8)


def test_a_mode_coupled_to_no_channel_is_refused():
    """Its occupation is whatever it started with, so no stationary state is unique."""
    model = NoninteractingModel(
        hamiltonian=np.diag([0.1, 0.4]).astype(complex),
        couplings=np.array([[0.3, 0.2], [0.0, 0.0]], dtype=complex),
        mu=np.array([0.1, -0.1]),
        temperature=np.array([0.2, 0.2]),
        lead_of_channel=np.array([0, 1]),
    )
    with pytest.raises(ValueError, match="couples to no channel"):
        correlation_matrix(model)
