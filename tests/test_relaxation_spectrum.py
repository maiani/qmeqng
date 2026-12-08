"""The relaxation spectrum, with the memory of the kernel linearized.

``relaxation_spectrum`` solves ``K(0) v = lambda (1 - K_z) v``. Its only new
ingredient is the use of ``K_z`` in a pole problem, so the decisive check
grades ``K_z`` against something that shares no code with the diagram
machinery: the second-order (Born) Nakajima--Zwanzig kernel of a two-orbital
Anderson dot, written below in closed form at *any* complex Laplace variable
from the lead correlation functions,

    K(z) rho = -Tr_B L_T (z - L_0)^{-1} L_T (rho x rho_B),

with the energy integrals done by the digamma function. Its ``K(0)`` is RTD1
with the coherences kept, and its derivative at ``z = 0``, taken here by finite
differences of the closed form, is the true ``K_z``. A wrong
``LAPLACE_ORIENTATION`` or a sign in the reduction moves the poles at
``O(Gamma^2 / T)`` and fails this at once.

The rest is structural: at ``U = 0`` the slow poles are exact in closed form,
``-(g_a + g_b) / 2`` from the eigenvalues ``g`` of ``Gamma_L + Gamma_R``, and
the memory must not move them; the stationary ``0`` survives; the defaults
follow the order.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import digamma

import qmeqng as ng

BAND = 100.0
GAMMA_L = 0.01 * np.array([[1.45, 0.45], [0.45, 0.55]])
GAMMA_R = 0.01 * np.array([[0.6, -0.3j], [0.3j, 1.4]])
# (epsilon, U, bias, T): a Coulomb valley, a resonance, an asymmetric point.
POINTS = [(-0.25, 1.0, 0.0, 0.05), (-1.0, 1.0, 0.19, 0.05), (0.1, 0.6, 0.3, 0.03)]

# Fock basis |0>, |0'>, |1'>, |2> with Jordan--Wigner signs.
D0 = np.zeros((4, 4))
D0[0, 1] = D0[2, 3] = 1.0
D1 = np.zeros((4, 4))
D1[0, 2], D1[1, 3] = 1.0, -1.0
CHARGE = np.array([0, 1, 1, 2])
PHYSICAL = [(a, b) for a in range(4) for b in range(4) if CHARGE[a] == CHARGE[b]]


def factor(gamma):
    """Rows ``g`` with ``gamma = g^dag g``: one channel per eigenvector."""
    values, vectors = np.linalg.eigh(gamma)
    return np.sqrt(np.clip(values, 0.0, None))[:, None] * vectors.conj().T


def system(epsilon, interaction, bias, temperature):
    dot = ng.Hubbard(
        sites=("p", "m"),
        energy=epsilon,
        interaction={("p", "m"): interaction},
        spinful=False,
    )
    leads = [
        ng.Lead(
            f"{name}{index}",
            mu=mu,
            temperature=temperature,
            coupling={"p": row[0], "m": row[1]},
            spinful=False,
        )
        for name, gamma, mu in (("L", GAMMA_L, bias / 2), ("R", GAMMA_R, -bias / 2))
        for index, row in enumerate(factor(gamma))
    ]
    return dot.wire(leads)


def fermi_integral(w, temperature, upper):
    """``int f(e) / (w - e) de`` on a flat band, continued from Im w >< 0."""
    beta = 1.0 / temperature
    sign = 1.0 if upper else -1.0
    return (
        np.log(beta * BAND / (2 * np.pi))
        - digamma(0.5 + sign * beta * w / (2j * np.pi))
        - sign * 0.5j * np.pi
    )


def born_kernel(z, epsilon, interaction, bias, temperature):
    """``L_0 + K(z)`` on the charge-diagonal elements, in closed form."""
    energy = np.array([0.0, epsilon, epsilon, 2 * epsilon + interaction])
    omega = energy[:, None] - energy[None, :]
    weights = []
    for gamma, mu in ((GAMMA_L, bias / 2), (GAMMA_R, -bias / 2)):
        up = fermi_integral(-omega + 1j * z - mu, temperature, True)
        low = fermi_integral(omega - 1j * z - mu, temperature, False)
        # Weights of Y_ab after free evolution: f and 1 - f, either direction.
        p_minus, q_minus = 1j * up, 1j * (-1j * np.pi - up)
        p_plus, q_plus = -1j * low, -1j * (1j * np.pi - low)
        for row in factor(gamma) / np.sqrt(2 * np.pi):
            weights.append(
                (row[0] * D0 + row[1] * D1, p_minus, q_minus, p_plus, q_plus)
            )
    matrix = np.zeros((len(PHYSICAL), len(PHYSICAL)), dtype=complex)
    for column, (i, j) in enumerate(PHYSICAL):
        rho = np.zeros((4, 4), dtype=complex)
        rho[i, j] = 1.0
        out = -1j * (energy[:, None] * rho - rho * energy[None, :])
        for a, p_minus, q_minus, p_plus, q_plus in weights:
            ad = a.conj().T
            for left, y, sign in (
                (ad, (a @ rho) * q_minus, -1),
                (a, (ad @ rho) * p_plus, -1),
                (ad, (rho @ a) * p_minus, 1),
                (a, (rho @ ad) * q_plus, 1),
            ):
                out += sign * (left @ y - y @ left)
        for row, (bra, ket) in enumerate(PHYSICAL):
            matrix[row, column] = out[bra, ket]
    return matrix


def same_set(a, b):
    """The larger of the two directed Hausdorff distances between spectra."""
    a, b = np.asarray(a), np.asarray(b)
    return max(
        np.max(np.min(np.abs(a[:, None] - b[None, :]), axis=1)),
        np.max(np.min(np.abs(b[:, None] - a[None, :]), axis=1)),
    )


KEEP = ng.RTD(order=1, coherences="keep")


@pytest.mark.parametrize("point", POINTS)
def test_markov_poles_are_the_born_kernel_at_zero(point):
    spectrum = ng.relaxation_spectrum(system(*point), KEEP, memory=False)
    expected = np.linalg.eigvals(born_kernel(0.0, *point))
    assert same_set(spectrum.eigenvalues, expected) < 1e-12


@pytest.mark.parametrize("point", POINTS)
def test_memory_poles_use_the_true_laplace_derivative(point):
    """``K_z`` is the derivative of the closed form, orientation included."""
    step = 1e-6
    derivative = (born_kernel(step, *point) - born_kernel(-step, *point)) / (2 * step)
    k0 = born_kernel(0.0, *point)
    expected = np.linalg.eigvals(np.linalg.solve(np.eye(len(k0)) - derivative, k0))
    spectrum = ng.relaxation_spectrum(system(*point), KEEP, memory=True)
    assert same_set(spectrum.eigenvalues, expected) < 1e-10
    # And the memory is not negligible here, so the check has teeth.
    markov = ng.relaxation_spectrum(system(*point), KEEP, memory=False)
    assert same_set(spectrum.eigenvalues, markov.eigenvalues) > 1e-6


@pytest.mark.parametrize("bias", [0.0, 0.2])
def test_noninteracting_poles_are_exact_with_memory(bias):
    g = np.linalg.eigvalsh(GAMMA_L + GAMMA_R)
    exact = [0.0, -g[0], -g[1], -(g[0] + g[1]) / 2, -(g[0] + g[1])]
    for memory in (False, True):
        spectrum = ng.relaxation_spectrum(
            system(-0.3, 0.0, bias, 0.05), "RTD2", memory=memory
        )
        assert same_set(spectrum.eigenvalues, exact) < 1e-12


def test_defaults_follow_the_order():
    problem = system(*POINTS[0])
    assert ng.relaxation_spectrum(problem, "RTD2").memory
    assert not ng.relaxation_spectrum(problem, KEEP).memory


def test_the_stationary_mode_comes_first():
    spectrum = ng.relaxation_spectrum(system(*POINTS[0]), "RTD2")
    assert abs(spectrum.eigenvalues[0]) < 1e-12
    assert np.all(spectrum.eigenvalues.real[1:] < 0.0)
    stationary = spectrum.vectors[:, 0]
    assert np.max(np.abs(spectrum.generator @ stationary)) < 1e-12
    # Poles of a Hermiticity-preserving propagator come in conjugate pairs.
    assert same_set(spectrum.eigenvalues, spectrum.eigenvalues.conj()) < 1e-12


def test_only_a_real_time_kernel_has_a_spectrum_with_memory():
    with pytest.raises(ng.MethodError, match="real-time kernel"):
        ng.relaxation_spectrum(system(*POINTS[0]), "Redfield")
