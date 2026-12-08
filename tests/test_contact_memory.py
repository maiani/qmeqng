"""Contact memory against a finite-z reservoir response, including coherences."""

from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.special import digamma, expit

import qmeqng as ng
from qmeqng.kernel import EnergyMoments, PairBasis
from qmeqng.observables import LAPLACE_ORIENTATION
from qmeqng.rtd.contact import contact_moments


def _system():
    space = ng.FockSpace(["a", "b"])
    return ng.System.from_hamiltonian(
        space,
        0.17 * space.n("a")
        - 0.24 * space.n("b")
        + 0.09 * (space.transfer("a", "b") + space.transfer("b", "a"))
        + 1.3 * space.n("a") * space.n("b"),
        [
            ng.Channel("L", mu=0.3, temperature=0.15, coupling={"a": 0.14, "b": 0.08j}),
            ng.Channel(
                "R", mu=-0.2, temperature=0.21, coupling={"a": 0.11j, "b": 0.17}
            ),
        ],
    )


def _finite_z_trace(system, basis, z):
    """Two free reservoir resolvents, reduced before taking z to zero.

    The separate CAS check in the explainer obtains these two denominators
    from commutators on the tensor-product dot/reservoir Fock space. Here the
    remaining Fermi integral is evaluated in closed form at positive real z,
    without differentiating or calling the implementation's scalar helpers.
    """

    def integral(c, e):
        t, mu = system.temperature[c], system.mu[c]
        psi = digamma(0.5 + (z + 1j * (e - mu)) / (2 * math.pi * t))
        f = 0.5 - psi.imag / math.pi
        principal = psi.real + math.log(2 * math.pi * t)
        return f / 2 + 1j * principal / (2 * math.pi)

    result = np.zeros((system.n_channels, basis.size), complex)
    for g in range(system.n_channels):
        for h in range(system.n_channels):
            if h == g:
                continue
            overlap = np.vdot(system.couplings[h], system.couplings[g])
            for x, y, kappa in (
                (g, h, 1j * overlap.conjugate()),
                (h, g, -1j * overlap),
            ):
                for i, (a, b) in enumerate(basis.pairs):
                    for m, e in enumerate(system.energies):
                        rx, ry = system.amplitudes[x], system.amplitudes[y]
                        lower = rx[m, a] * ry[m, b].conjugate()
                        upper = rx[b, m] * ry[a, m].conjugate()
                        result[g, i] -= (
                            kappa
                            * lower
                            / 2
                            * (
                                integral(x, e - system.energies[b])
                                + integral(y, e - system.energies[a]).conjugate()
                            )
                        )
                        result[g, i] += (
                            kappa
                            * upper
                            / 2
                            * (
                                1
                                - integral(x, system.energies[a] - e)
                                - integral(y, system.energies[b] - e).conjugate()
                            )
                        )
    return result


def test_interacting_contact_memory_is_the_finite_z_derivative():
    system = _system()
    basis = PairBasis.from_charges(system.charges)
    physical = LAPLACE_ORIENTATION * contact_moments(system, basis).contact_dz_trace
    step = 1e-5
    reference = (
        -3 * _finite_z_trace(system, basis, 0)
        + 4 * _finite_z_trace(system, basis, step)
        - _finite_z_trace(system, basis, 2 * step)
    ) / (2 * step)
    np.testing.assert_allclose(physical, reference, rtol=2e-7, atol=1e-12)
    assert np.max(abs(physical[:, basis.coherences])) > 1e-7
    np.testing.assert_allclose(physical.sum(axis=0), 0, atol=1e-16)
    np.testing.assert_allclose(
        physical[:, basis.conjugate_permutation], physical.conj(), atol=1e-15
    )


def test_shared_level_memory_has_the_fermi_slope_coefficient():
    space = ng.FockSpace(["d"])
    e, gl, gr, ml, mr, tl, tr = 0.17, 0.02, 0.03, 0.3, -0.2, 0.15, 0.21
    system = ng.System.from_hamiltonian(
        space,
        e * space.n("d"),
        [
            ng.Channel("L", mu=ml, temperature=tl, coupling={"d": math.sqrt(gl)}),
            ng.Channel("R", mu=mr, temperature=tr, coupling={"d": math.sqrt(gr)}),
        ],
    )
    fl, fr = expit((ml - e) / tl), expit((mr - e) / tr)
    expected = -gl * gr / 2 * (-fl * (1 - fl) / tl + fr * (1 - fr) / tr)
    basis = PairBasis.from_charges(system.charges)
    physical = LAPLACE_ORIENTATION * contact_moments(system, basis).contact_dz_trace
    np.testing.assert_allclose(physical[0], expected, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(physical[1], -expected, rtol=1e-12, atol=1e-16)


def test_contact_memory_survives_moment_arithmetic_and_restriction():
    system = _system()
    basis = PairBasis.from_charges(system.charges)
    moments = contact_moments(system, basis)
    empty = EnergyMoments.zeros(system.n_channels, basis.size)
    positions = np.arange(basis.size)[basis.populations]
    for combined in (empty + moments, moments + empty):
        got = combined.scaled(0.7).restricted(positions).contact_dz_trace
        np.testing.assert_allclose(got, 0.7 * moments.contact_dz_trace[:, positions])
    eliminated = contact_moments(system, basis, np.array([], dtype=int))
    assert not np.any(eliminated.contact_dz_trace[:, basis.coherences])
    doubled = (moments + moments).contact_dz_trace
    np.testing.assert_allclose(doubled, 2 * moments.contact_dz_trace)


def test_contact_memory_is_covariant_under_a_degenerate_basis_rotation():
    system = _system()
    sector = np.flatnonzero(system.charges == 1)
    energies = system.energies.copy()
    energies[sector] = np.mean(energies[sector])
    system = replace(system, energies=energies)
    unitary = np.eye(system.n_states, dtype=complex)
    unitary[np.ix_(sector, sector)] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    rotated = replace(system, amplitudes=unitary.conj().T @ system.amplitudes @ unitary)
    density = np.diag([0.1, 0.2, 0.3, 0.4]).astype(complex)
    density[sector[0], sector[1]] = 0.03 + 0.02j
    density[sector[1], sector[0]] = 0.03 - 0.02j
    basis = PairBasis.from_charges(system.charges)
    before = contact_moments(system, basis).contact_dz_trace @ basis.pack(density)
    after = contact_moments(rotated, basis).contact_dz_trace @ basis.pack(
        unitary.conj().T @ density @ unitary
    )
    np.testing.assert_allclose(before, after, rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize("mode", ["eliminate", "keep"])
def test_contact_memory_reaches_only_energy_covariances(mode, monkeypatch):
    """Exercise assembly, reduction and the memory orientation end to end."""
    from qmeqng.rtd import second_order

    system = _system()
    corrected = ng.solve(system, ng.RTD(order=2, coherences=mode), energy=True)
    original = second_order.contact_moments

    def omitted(*args, **kwargs):
        return replace(original(*args, **kwargs), contact_dz_trace=None)

    monkeypatch.setattr(second_order, "contact_moments", omitted)
    control = ng.solve(system, ng.RTD(order=2, coherences=mode), energy=True)
    assert corrected.current == control.current
    assert corrected.energy_current == control.energy_current
    assert corrected.noise == control.noise
    difference = corrected.heat_noise["L", "L"] - control.heat_noise["L", "L"]
    assert abs(difference) > 1e-9
    basis = PairBasis.from_charges(system.charges)
    kept = None if mode == "keep" else np.array([], dtype=int)
    row = LAPLACE_ORIENTATION * original(system, basis, kept).contact_dz_trace[0]
    response = (row @ basis.pack(corrected.density)).real
    # Charge/heat mixed noise uses the unchanged charge current, so this also
    # pins the stored Laplace orientation without relying on an energy-current
    # reconstruction convention for retained nondegenerate coherences.
    mixed_difference = (
        corrected.charge_heat_noise["L", "L"] - control.charge_heat_noise["L", "L"]
    )
    assert mixed_difference == pytest.approx(
        corrected.current["L"] * response, rel=1e-10, abs=1e-14
    )
