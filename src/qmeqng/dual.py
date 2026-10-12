"""Forward-mode dual numbers over NumPy arrays.

The second-order closed forms have four branches each and mix ``phi``, ``phi'``,
``phi''``, ``f``, ``f'`` and a cancelling ``b(g) ~ 1/g``
[explainer:app:secondorder]. Their Laplace derivative is needed for the noise
formula, and writing it out by hand would mean maintaining a second copy of
exactly the algebra that is hardest to check -- including all four degenerate
limits, differentiated.

So the derivative is obtained by evaluating the *same* expressions on dual
numbers. This is exact differentiation, not a finite difference: there is no
step size, no truncation error, and no amplification of roundoff by a ``1/dE^2``
prefactor. The derivative is analytic, as every Laplace derivative in this
package is [explainer:eq:cohdz], and the formulas exist once.

A :class:`Dual` carries ``value`` and ``tangent`` arrays of the same shape,
representing ``value + eps * tangent`` with ``eps^2 = 0``. Seed an input with
``Dual.seed(x)`` for each variable that moves with the differentiation
parameter, evaluate, and read ``result.tangent``. Values and tangents may be
real or complex.

Branch selection is the one thing that needs care: masks must be computed from
primal values, and :func:`where` selects on both components. Since the Laplace
shift moves every cut argument by the same amount, the differences the masks
test -- ``x - y``, ``g - x - y`` -- are either invariant or shift with it, and
either way the mask is evaluated at the point of interest, ``z = 0``.

``tests/test_dual.py`` checks every operation against a central difference and
against a closed-form derivative where one exists.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scipy.special import psi

from . import specfunc


@dataclass(frozen=True)
class Dual:
    """``value + eps * tangent`` with ``eps**2 = 0``, elementwise over arrays."""

    value: np.ndarray
    tangent: np.ndarray

    # Without this, ``ndarray * Dual`` would let NumPy win the operator lookup
    # and build an object-dtype array of Duals -- which silently loses the
    # tangent instead of raising. Setting it to None makes NumPy return
    # NotImplemented so Python falls back to ``Dual.__rmul__``.
    __array_ufunc__ = None

    @classmethod
    def seed(cls, value: np.ndarray, direction: complex = 1.0) -> Dual:
        """A variable moving at ``direction`` with the parameter.

        Parameters
        ----------
        value
            The point to differentiate at.
        direction
            The tangent to carry; ``1.0`` is the unit seed.

        Returns
        -------
        Dual
            Value and tangent together.
        """
        value = np.asarray(value)
        return cls(value, np.full(value.shape, direction, dtype=value.dtype))

    @classmethod
    def constant(cls, value: np.ndarray) -> Dual:
        """A dual with a zero tangent: a quantity the parameter does not move.

        Parameters
        ----------
        value
            The constant.

        Returns
        -------
        Dual
            With a zero tangent of matching shape.
        """
        value = np.asarray(value)
        return cls(value, np.zeros_like(value))

    @staticmethod
    def _split(other: Dual | np.ndarray | complex) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(other, Dual):
            return other.value, other.tangent
        value = np.asarray(other)
        return value, np.zeros_like(value)

    def __add__(self, other: Dual | np.ndarray | float) -> Dual:
        value, tangent = self._split(other)
        return Dual(self.value + value, self.tangent + tangent)

    __radd__ = __add__

    def __neg__(self) -> Dual:
        return Dual(-self.value, -self.tangent)

    def __sub__(self, other: Dual | np.ndarray | float) -> Dual:
        value, tangent = self._split(other)
        return Dual(self.value - value, self.tangent - tangent)

    def __rsub__(self, other: Dual | np.ndarray | float) -> Dual:
        value, tangent = self._split(other)
        return Dual(value - self.value, tangent - self.tangent)

    def __mul__(self, other: Dual | np.ndarray | float) -> Dual:
        value, tangent = self._split(other)
        return Dual(
            self.value * value, self.tangent * value + self.value * tangent
        )

    __rmul__ = __mul__

    def __truediv__(self, other: Dual | np.ndarray | float) -> Dual:
        value, tangent = self._split(other)
        return Dual(
            self.value / value,
            (self.tangent * value - self.value * tangent) / (value * value),
        )

    def __rtruediv__(self, other: Dual | np.ndarray | float) -> Dual:
        value, tangent = self._split(other)
        return Dual(
            value / self.value,
            (tangent * self.value - value * self.tangent)
            / (self.value * self.value),
        )

    def chain(self, value: np.ndarray, derivative: np.ndarray) -> Dual:
        """Apply a scalar function given its value and derivative at ``self``.

        Parameters
        ----------
        value
            ``g(self.value)``.
        derivative
            ``g'(self.value)``.

        Returns
        -------
        Dual
            ``g(self)``, with the tangent carried through the chain rule.
        """
        return Dual(value, derivative * self.tangent)

    # -- array plumbing, so callers need no dual-aware helpers of their own ---
    def __getitem__(self, key) -> Dual:
        return Dual(self.value[key], self.tangent[key])

    def sum(self, axis: int | None = None) -> Dual:
        """Both components summed: differentiation commutes with a sum.

        Parameters
        ----------
        axis
            As ``numpy.sum``; ``None`` sums everything.

        Returns
        -------
        Dual
            Value and tangent each summed.
        """
        return Dual(self.value.sum(axis=axis), self.tangent.sum(axis=axis))

    def reshape(self, *shape) -> Dual:
        """Reshape both components alike.

        Parameters
        ----------
        *shape
            As ``numpy.reshape``.

        Returns
        -------
        Dual
            Reshaped.
        """
        return Dual(self.value.reshape(*shape), self.tangent.reshape(*shape))

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the value part.

        Returns
        -------
        tuple of int
            The tangent always matches it.
        """
        return self.value.shape

    @property
    def real(self) -> Dual:
        """Real part of both components.

        Returns
        -------
        Dual
            Real valued.
        """
        return Dual(self.value.real, self.tangent.real)

    @property
    def imag(self) -> Dual:
        """Imaginary part of both components.

        Returns
        -------
        Dual
            Real valued.
        """
        return Dual(self.value.imag, self.tangent.imag)


def primal(value: Dual | np.ndarray | float) -> np.ndarray:
    """The value part, whether or not the argument carries a tangent.

    Parameters
    ----------
    value
        A dual number or a plain array.

    Returns
    -------
    numpy.ndarray
        The value part, or the argument unchanged.
    """
    return value.value if isinstance(value, Dual) else np.asarray(value)


def cumulative_sum(
    value: Dual | np.ndarray, axis: int = -1
) -> Dual | np.ndarray:
    """``np.cumsum`` that carries the tangent, which is linear so it just sums.

    Parameters
    ----------
    value
        A dual number or a plain array.
    axis
        As ``numpy.cumsum``.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    if not isinstance(value, Dual):
        return np.cumsum(value, axis=axis)
    return Dual(
        np.cumsum(value.value, axis=axis), np.cumsum(value.tangent, axis=axis)
    )


def where(
    mask: np.ndarray,
    when_true: Dual | np.ndarray,
    when_false: Dual | np.ndarray,
) -> Dual | np.ndarray:
    """``np.where`` that also selects the tangent when either side is dual.

    Parameters
    ----------
    mask
        Boolean selector.
    when_true, when_false
        The two branches; either may be dual.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when either branch is, plain otherwise.
    """
    if not isinstance(when_true, Dual) and not isinstance(when_false, Dual):
        return np.where(mask, when_true, when_false)
    true_value, true_tangent = Dual._split(when_true)
    false_value, false_tangent = Dual._split(when_false)
    return Dual(
        np.where(mask, true_value, false_value),
        np.where(mask, true_tangent, false_tangent),
    )


# -- the scalar functions the closed forms use, lifted to duals -------------
# Each pairs a plain function with its derivative. Keeping them here rather
# than inside `specfunc` leaves that module free of any dual awareness.

def _lift(argument: Dual | np.ndarray, function, derivative) -> Dual | np.ndarray:
    """``function(argument)``, carrying the tangent through ``derivative``."""
    if not isinstance(argument, Dual):
        return function(argument)
    return argument.chain(function(argument.value), derivative(argument.value))


def fermi(argument: Dual | np.ndarray) -> Dual | np.ndarray:
    """``1 / (exp(x) + 1)``, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    return _lift(argument, specfunc.fermi, specfunc.diff_fermi)


def fermi_derivative(occupation, order: int):
    """``f^(n)`` for odd ``n <= 5``, as a polynomial in the occupation ``f``.

    ``f^(1) = f^2 - f``, and each further derivative is ``f^(1) d/df`` of the
    previous one, so ``f^(3) = 6f^4 - 12f^3 + 7f^2 - f`` and
    ``f^(5) = 120f^6 - 360f^5 + 390f^4 - 180f^3 + 31f^2 - f``. Being a
    polynomial, it lifts to duals with no help.

    Parameters
    ----------
    occupation
        ``f(x)``: real, complex or dual.
    order
        1, 3 or 5.

    Returns
    -------
    Dual or numpy.ndarray
        ``f^(order)(x)``, of the type of ``occupation``.
    """
    coefficients = {
        1: (1.0, -1.0),
        3: (6.0, -12.0, 7.0, -1.0),
        5: (120.0, -360.0, 390.0, -180.0, 31.0, -1.0),
    }[order]
    value = coefficients[0]
    for coefficient in coefficients[1:]:
        value = value * occupation + coefficient
    return value * occupation


def _bose_derivative(x: np.ndarray) -> np.ndarray:
    """``d/dx 1/(exp(x) - 1) = -b (1 + b)``."""
    occupation = specfunc.bose(x)
    return -occupation * (1.0 + occupation)


def bose(argument: Dual | np.ndarray) -> Dual | np.ndarray:
    """``1 / (exp(x) - 1)``, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    return _lift(argument, specfunc.bose, _bose_derivative)


def phi(argument: Dual | np.ndarray) -> Dual | np.ndarray:
    """The principal-value function, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    return phi_derivative(argument, 0)


def phi_derivative(argument: Dual | np.ndarray, order: int) -> Dual | np.ndarray:
    """``d^n phi / d x^n``, lifted to duals: :func:`qmeqng.specfunc.phi_derivative`.

    Parameters
    ----------
    argument
        A dual number or a plain array.
    order
        The derivative order, at least zero.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    return _lift(
        argument,
        lambda x: specfunc.phi_derivative(x, order),
        lambda x: specfunc.phi_derivative(x, order + 1),
    )


def digamma(argument: Dual | np.ndarray) -> Dual | np.ndarray:
    """``psi(z)``, complex, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    return _lift(argument, psi, lambda z: specfunc.polygamma_complex(z, 1))


def polygamma(argument: Dual | np.ndarray, order: int) -> Dual | np.ndarray:
    """``psi^(order)(z)``, complex, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.
    order
        The derivative order, at least one.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    return _lift(
        argument,
        lambda z: specfunc.polygamma_complex(z, order),
        lambda z: specfunc.polygamma_complex(z, order + 1),
    )
