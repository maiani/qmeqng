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
prefactor. It satisfies the same requirement analytic derivatives were wanted
for (AGENTS.md, "Derivatives are analytic, never finite differences") while
keeping one copy of the formulas.

A :class:`Dual` carries ``value`` and ``tangent`` arrays of the same shape,
representing ``value + eps * tangent`` with ``eps^2 = 0``. Seed an input with
``Dual.seed(x)`` for each variable that moves with the differentiation
parameter, evaluate, and read ``result.tangent``. Real or complex: the pole
expansion in ``rtd/pole_integrals.py`` differentiates itself the same way, with
complex arguments throughout.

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
# Each is the one-line pairing of a value with its derivative. Keeping them here
# rather than inside `specfunc` leaves that module free of any dual awareness.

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
    if not isinstance(argument, Dual):
        return specfunc.fermi(argument)
    return argument.chain(
        specfunc.fermi(argument.value), specfunc.diff_fermi(argument.value)
    )


def diff_fermi(argument: Dual | np.ndarray) -> Dual | np.ndarray:
    """``d f / d x``, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    if not isinstance(argument, Dual):
        return specfunc.diff_fermi(argument)
    occupation = specfunc.fermi(argument.value)
    # d/dx [-f(1-f)] = -f'(1-2f) with f' = -f(1-f)
    second = occupation * (1.0 - occupation) * (1.0 - 2.0 * occupation)
    return argument.chain(specfunc.diff_fermi(argument.value), second)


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
    if not isinstance(argument, Dual):
        return specfunc.bose(argument)
    occupation = specfunc.bose(argument.value)
    # d/dx 1/(exp(x)-1) = -b(x)(1+b(x))
    return argument.chain(occupation, -occupation * (1.0 + occupation))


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
    if not isinstance(argument, Dual):
        return specfunc.phi(argument)
    return argument.chain(
        specfunc.phi(argument.value), specfunc.diff_phi(argument.value)
    )


def diff_phi(argument: Dual | np.ndarray) -> Dual | np.ndarray:
    """``d phi / d x``, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    if not isinstance(argument, Dual):
        return specfunc.diff_phi(argument)
    return argument.chain(
        specfunc.diff_phi(argument.value), specfunc.diff2_phi(argument.value)
    )


def diff2_phi(argument: Dual | np.ndarray) -> Dual | np.ndarray:
    """``d^2 phi / d x^2``, lifted to duals.

    Parameters
    ----------
    argument
        A dual number or a plain array.

    Returns
    -------
    Dual or numpy.ndarray
        Dual when the argument is, plain otherwise.
    """
    if not isinstance(argument, Dual):
        return specfunc.diff2_phi(argument)
    return argument.chain(
        specfunc.diff2_phi(argument.value),
        # phi'''(x) = -Im psi'''(1/2 + i x / 2pi) / (2 pi)^3, following the
        # same alternation of real and imaginary parts as phi' and phi''.
        -np.imag(
            specfunc.polygamma_complex(
                0.5 + 1j * argument.value / specfunc.TWO_PI, 3
            )
        )
        / specfunc.TWO_PI**3,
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
    if not isinstance(argument, Dual):
        return psi(argument)
    return argument.chain(
        psi(argument.value),
        specfunc.polygamma_complex(argument.value, 1),
    )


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
    if not isinstance(argument, Dual):
        return specfunc.polygamma_complex(argument, order)
    return argument.chain(
        specfunc.polygamma_complex(argument.value, order),
        specfunc.polygamma_complex(argument.value, order + 1),
    )
