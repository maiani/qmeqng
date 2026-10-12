"""Forward-mode duals against central differences, real and complex.

The duals are how the second-order closed forms and the pole expansion are
differentiated without a second copy of either. If they are wrong, ``dK/dz`` is
wrong everywhere and nothing else in the suite would say so directly.
"""
from __future__ import annotations

import numpy as np
import pytest

from qmeqng import dual as ad
from qmeqng import specfunc

STEP = 1e-6


def central(function, x):
    return (function(x + STEP) - function(x - STEP)) / (2.0 * STEP)


@pytest.mark.parametrize(
    ("lifted", "plain", "sample"),
    [
        (ad.fermi, specfunc.fermi, np.array([-3.0, -0.2, 1.4])),
        (ad.bose, specfunc.bose, np.array([0.5, 2.0, 5.0])),
        (ad.phi, specfunc.phi, np.array([-3.0, -0.2, 1.4])),
    ],
)
def test_real_functions_differentiate_correctly(lifted, plain, sample):
    got = lifted(ad.Dual.seed(sample)).tangent
    expected = central(plain, sample)
    assert np.allclose(got, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("order", [1, 3, 5])
def test_the_fermi_derivative_polynomials_are_the_derivatives(order):
    """``f^(1)`` is the slope of the Fermi function, and each further odd order is
    the second derivative of the one two below, by a second central difference."""
    x = np.array([-2.3, -0.4, 0.0, 0.9, 3.1])
    got = ad.fermi_derivative(specfunc.fermi(x), order)
    if order == 1:
        assert np.allclose(got, central(specfunc.fermi, x), rtol=1e-7, atol=1e-10)
        return

    def below(u):
        return ad.fermi_derivative(specfunc.fermi(u), order - 2)

    step = 1e-4
    expected = (below(x + step) - 2.0 * below(x) + below(x - step)) / step**2
    assert np.allclose(got, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("order", range(7))
def test_phi_derivative_is_the_derivative_ladder_of_phi(order):
    """Order 0 is ``phi`` and every order is ``specfunc``'s; each order is the
    tangent of the one below it, and even orders are even, odd orders odd."""
    sample = np.array([-3.0, -0.2, 0.0, 1.4])
    parity = (-1.0) ** order
    assert np.allclose(
        ad.phi_derivative(-sample, order), parity * ad.phi_derivative(sample, order)
    )
    if order == 0:
        assert np.allclose(ad.phi_derivative(sample, 0), specfunc.phi(sample), atol=0)
    lifted = ad.phi_derivative(ad.Dual.seed(sample), order)
    assert np.allclose(lifted.value, ad.phi_derivative(sample, order), atol=0)
    expected = central(lambda x: ad.phi_derivative(x, order), sample)
    assert np.allclose(lifted.tangent, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("order", [1, 2])
def test_complex_polygamma_differentiates_correctly(order):
    z = np.array([0.5 + 0.3j, 2.0 - 1.1j, -0.4 + 4.0j])
    got = ad.polygamma(ad.Dual.seed(z), order).tangent
    expected = central(lambda x: specfunc.polygamma_complex(x, order), z)
    assert np.allclose(got, expected, rtol=1e-6, atol=1e-9)


def test_complex_digamma_differentiates_correctly():
    z = np.array([0.5 + 0.3j, 2.0 - 1.1j])
    got = ad.digamma(ad.Dual.seed(z)).tangent
    expected = central(ad.digamma, z)
    assert np.allclose(got, expected, rtol=1e-6, atol=1e-9)


def test_arithmetic_obeys_the_product_and_quotient_rules():
    a = ad.Dual.seed(np.array([2.0, -1.5]), 1.0)
    b = ad.Dual.seed(np.array([0.7, 3.1]), 2.0)
    assert np.allclose(
        (a * b).tangent, a.tangent * b.value + a.value * b.tangent
    )
    assert np.allclose(
        (a / b).tangent,
        (a.tangent * b.value - a.value * b.tangent) / b.value**2,
    )
    assert np.allclose((a + b).tangent, a.tangent + b.tangent)
    assert np.allclose((a - b).tangent, a.tangent - b.tangent)
    assert np.allclose((-a).tangent, -a.tangent)


def test_numpy_on_the_left_does_not_silently_lose_the_tangent():
    """Without ``__array_ufunc__ = None`` numpy wins the operator lookup and
    builds an object array, dropping the derivative with no error at all."""
    a = ad.Dual.seed(np.array([1.0, 2.0]))
    scaled = np.array([3.0, 4.0]) * a
    assert isinstance(scaled, ad.Dual)
    assert np.allclose(scaled.tangent, [3.0, 4.0])
    assert isinstance(np.array([1.0, 1.0]) - a, ad.Dual)
    assert isinstance(np.array([1.0, 1.0]) / a, ad.Dual)


def test_where_selects_both_components():
    a = ad.Dual.seed(np.array([1.0, 2.0]), 5.0)
    b = ad.Dual.seed(np.array([3.0, 4.0]), 7.0)
    picked = ad.where(np.array([True, False]), a, b)
    assert np.allclose(picked.value, [1.0, 4.0])
    assert np.allclose(picked.tangent, [5.0, 7.0])
    plain = ad.where(np.array([True, False]), np.zeros(2), np.ones(2))
    assert not isinstance(plain, ad.Dual)


def test_array_plumbing_keeps_the_tangent():
    a = ad.Dual.seed(np.arange(6.0).reshape(2, 3))
    assert a[:, None].value.shape == (2, 1, 3)
    assert a[:, None].tangent.shape == (2, 1, 3)
    assert np.allclose(a.sum(axis=1).tangent, [3.0, 3.0])
    assert a.shape == (2, 3)


def test_primal_works_on_both_kinds():
    assert ad.primal(np.array([1.0])) == np.array([1.0])
    assert ad.primal(ad.Dual.seed(np.array([2.0]))) == np.array([2.0])
