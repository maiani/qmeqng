"""Normal-state analytical checks from [MaianiEtAl2026], in units e = hbar = k_B = 1."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import digamma, expit

import qmeqng as ng


def doublet(
    level,
    interaction,
    width,
    polarization,
    angle,
    *,
    bias=0.0,
    splitting=0.0,
    temperature=1.0,
):
    """Two equal-width contacts whose pseudospin axes enclose angle."""
    channels = []
    for lead, theta, mu in (("L", 0.0, bias / 2), ("R", angle, -bias / 2)):
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        for label, weight, spinor in (
            ("+", 1 + polarization, (c, 1j * s)),
            ("-", 1 - polarization, (1j * s, c)),
        ):
            amplitudes = np.sqrt(width * weight) * np.array(spinor)
            channels.append(
                ng.Channel(
                    lead + label,
                    mu,
                    temperature,
                    {"up": amplitudes[0], "dn": amplitudes[1]},
                )
            )
    return ng.Problem(
        modes=("up", "dn"),
        one_body=np.diag([level + splitting / 2, level - splitting / 2]),
        channels=tuple(channels),
        two_body={("up", "dn", "dn", "up"): interaction} if interaction else {},
    )


@pytest.mark.parametrize(
    ("polarization", "angle"), [(0.0, 1.2), (0.8, 0.0), (0.8, 1.2), (0.8, np.pi)]
)
def test_resonant_transmission(polarization, angle):
    """Eq. (S57), summed over the two eigenchannels of each contact."""
    level = 0.37
    problem = doublet(level, 0.0, 0.12, polarization, angle)
    matrix = ng.scattering_matrix(problem, [level])
    expected = 2 * (1 - polarization**2) / (1 - (polarization * np.cos(angle / 2)) ** 2)
    # The retarded Green function carries an infinitesimal imaginary broadening.
    assert matrix.probability(("R+", "R-"), ("L+", "L-"))[0] == pytest.approx(
        expected, rel=1e-10
    )


def equilibrium_coefficients(level, interaction, polarization):
    """Eqs. (S50)–(S54) for T = 1, per unit total mean width g and g squared."""
    e0, e2 = level, level + interaction
    f0, f2 = expit(-e0), expit(-e2)
    df0, df2 = -f0 * (1 - f0), -f2 * (1 - f2)
    scale = 1 / (2 * np.pi)
    field_factor = (
        digamma(0.5 + 1j * scale * e0) - digamma(0.5 + 1j * scale * e2)
    ).real

    def derivatives(energy):
        # Differentiate the integral representation of Re psi(1/2 + i E / 2 pi).
        def weight(t):
            return t * np.exp(-t / 2) / -np.expm1(-t)

        first = quad(lambda t: weight(t) * np.sin(scale * energy * t), 0.0, np.inf)[0]
        second = quad(
            lambda t: t * weight(t) * np.cos(scale * energy * t), 0.0, np.inf
        )[0]
        return scale * first, scale**2 * second

    dw0, ddw0 = derivatives(e0)
    dw2, ddw2 = derivatives(e2)
    integral = -(ddw0 + ddw2 + 2 * (dw0 - dw2) / interaction)
    thermal = (1 - f0 - f2) * (
        (dw0 + dw2) / 2 + field_factor / interaction + (f0 - f2) * field_factor / 2
    )
    damping1 = 1 - f0 + f2
    damping2 = (integral - (1 - polarization**2) * thermal) / np.pi
    field1 = polarization * field_factor / np.pi
    field2 = polarization * (
        (1 - 2 * f0) * df0 + (1 - 2 * f2) * df2 - 2 * (df0 - df2) / interaction
    )
    return np.array([-damping1, abs(field1)]), np.array(
        [-damping2, np.sign(field1) * field2]
    )


@pytest.mark.filterwarnings(
    "ignore:charge sector 1 has eigenvalues:qmeqng.system.DegenerateSubspaceWarning"
)
@pytest.mark.parametrize("level", [-1.3, -3.9])
def test_transverse_pole_to_second_order(level):
    """Separate the quadratic damping and frequency shift from the leading pole."""
    interaction, polarization, angle = 6.0, 0.8, np.pi / 2
    first, second = equilibrium_coefficients(
        level, interaction, polarization * np.cos(angle / 2)
    )
    quadratic = []
    for width in (0.01, 0.005):
        g = 2 * width
        problem = doublet(level, interaction, width, polarization, angle)
        for order in (1, 2):
            method = ng.RTD(order=order, coherences="keep")
            values = ng.relaxation_spectrum(problem, method).eigenvalues
            (pole,) = values[values.imag > 1e-8]
            components = np.array([pole.real, pole.imag])
            if order == 1:
                np.testing.assert_allclose(components / g, first, rtol=1e-10)
            else:
                quadratic.append((components - g * first) / g**2)
    # The generalized eigenproblem retains higher orders. Extrapolate the O(g)
    # remainder in the quadratic coefficient using the two widths.
    np.testing.assert_allclose(
        2 * quadratic[1] - quadratic[0], second, rtol=1e-4, atol=1e-9
    )


@pytest.mark.parametrize("gate", [0.25, -1.25])
@pytest.mark.parametrize("rate_ratio", [1.0, 2.0, 4.0])
def test_resolved_sequential_plateaus(gate, rate_ratio):
    """Four stationary charge-balance currents for the split doublet of Fig. 4."""
    a, b = rate_ratio * 1e-4, 1e-4
    width, polarization = (a + b) / 2, (a - b) / (a + b)
    if gate < 0:  # Particle-hole conjugation interchanges the two rates.
        a, b = b, a
    expected = [b / 2, (a + b) / 3, (a + 2 * b) / 4, (a + b) / 2]
    for bias, plateau in zip((0.5, 1.5, 2.5, 3.1), expected, strict=True):
        problem = doublet(
            gate,
            1.0,
            width,
            polarization,
            0.0,
            bias=bias,
            splitting=0.2,
            temperature=0.002,
        )
        result = ng.solve(
            problem, "RTD1", counters={"L": {"L+": 1.0, "L-": 1.0}}, counting=False
        )
        assert result.current["L"] == pytest.approx(plateau, rel=1e-10, abs=1e-16)
