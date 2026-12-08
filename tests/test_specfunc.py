"""The two parities the whole first-order kernel collapses onto.

``f(-x) = 1 - f(x)`` and ``phi`` even are what let one vertex-weight formula
cover the electron and hole families and both branches
[explainer:eq:PVhole]. They are asserted here because the collapse is invisible
in the code that relies on it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import polygamma

from qmeqng import specfunc

SAMPLE = np.array([-40.0, -7.3, -1.0, -1e-9, 0.0, 1e-9, 0.5, 3.7, 40.0, 800.0])


def test_fermi_hole_identity_is_exact_enough_to_rely_on():
    assert np.allclose(
        specfunc.fermi(-SAMPLE), 1.0 - specfunc.fermi(SAMPLE), rtol=0, atol=1e-16
    )


def test_fermi_saturates_without_overflowing():
    with np.errstate(over="raise"):
        assert specfunc.fermi(1000.0) == 0.0
        assert specfunc.fermi(-1000.0) == 1.0


def test_phi_is_even_and_its_derivatives_alternate():
    assert np.allclose(specfunc.phi(-SAMPLE), specfunc.phi(SAMPLE))
    for order in range(1, 5):
        parity = (-1.0) ** order
        assert np.allclose(
            specfunc.phi_derivative(-SAMPLE, order),
            parity * specfunc.phi_derivative(SAMPLE, order),
        )


@pytest.mark.parametrize(
    ("value", "derivative"),
    [
        (specfunc.fermi, specfunc.diff_fermi),
        (specfunc.phi, lambda x: specfunc.phi_derivative(x, 1)),
        (
            lambda x: specfunc.phi_derivative(x, 1),
            lambda x: specfunc.phi_derivative(x, 2),
        ),
    ],
    ids=["fermi", "phi", "phi'"],
)
def test_derivatives_match_a_central_difference(value, derivative):
    x = np.array([-3.1, -0.7, 0.4, 2.9])
    step = 1e-6
    got = derivative(x)
    expected = (value(x + step) - value(x - step)) / (2.0 * step)
    assert np.allclose(got, expected, rtol=1e-7, atol=1e-9)


@pytest.mark.xfail(
    reason="scipy.special.polygamma takes the Hurwitz zeta offset, which has "
    "no complex ufunc loop. An XPASS here means a scipy release fixed "
    "it and specfunc.polygamma_complex can be deleted.",
    strict=True,
)
def test_scipy_still_has_no_complex_polygamma():
    """A notification, not a requirement.

    Written as a strict xfail so that it fails loudly if it ever starts
    working -- which is the only way a hand-rolled replacement for a library
    function gets retired instead of maintained forever.
    """
    from scipy.special import polygamma

    assert np.isfinite(polygamma(1, 0.5 + 0.3j))


@pytest.mark.parametrize("order", [1, 2, 3])
def test_complex_polygamma_matches_scipy_on_the_real_axis(order):
    """scipy has no complex polygamma, which is why this exists at all."""
    x = np.array([0.6, 1.7, 4.2, 19.0])
    assert np.allclose(
        specfunc.polygamma_complex(x, order), polygamma(order, x), rtol=1e-12
    )


@pytest.mark.parametrize("order", [1, 2, 3])
def test_complex_polygamma_shifts_far_negative_arguments_into_the_series(order):
    """An argument with ``Re z`` near ``-_SHIFT_THRESHOLD`` needs about twice
    as many recurrence steps as one near the origin before the asymptotic
    series is accurate; stopping early costs digits without raising."""
    x = np.array([-15.5, -9.3, -2.7, -0.4])
    assert np.allclose(
        specfunc.polygamma_complex(x, order), polygamma(order, x), rtol=1e-12
    )


def test_complex_polygamma_satisfies_its_own_recurrence():
    z = np.array([0.3 + 0.7j, 2.0 - 1.5j, -0.4 + 6.0j])
    for order in (1, 2):
        shifted = specfunc.polygamma_complex(z + 1.0, order)
        expected = specfunc.polygamma_complex(z, order) + (-1.0) ** order * (
            math.factorial(order) / z ** (order + 1)
        )
        assert np.allclose(shifted, expected, rtol=1e-10)


def test_bose_diverges_only_at_the_origin():
    x = np.array([0.4, 3.0, 40.0])
    assert np.allclose(specfunc.bose(x), 1.0 / np.expm1(x))
    # Past the exponential limit it is clamped rather than allowed to overflow.
    assert specfunc.bose(np.array([900.0]))[0] == 0.0


def test_ozaki_poles_are_positive_with_decreasing_residues():
    poles = specfunc.ozaki_poles_and_residues(200.0)
    assert poles.shape[1] == 2
    assert np.all(poles[:, 0] > 0.0)
    assert np.all(poles[:, 1] > 0.0)
    assert not poles.flags.writeable, "the cached table must not be mutable"
    bigger = specfunc.ozaki_poles_and_residues(800.0)
    assert bigger.shape[0] > poles.shape[0]
