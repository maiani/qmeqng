"""Stationary state and cumulants, from a transfer-resolved kernel.

Everything here is an exact moment of the blocks in
:class:`~qmeqng.kernel.Kernel`. Nothing is differentiated numerically, and no
counting field is ever given a value: because the tilted kernel is the finite sum
``W(chi) = sum_q exp(i q . chi) K_q``, its derivatives at ``chi = 0`` are

    K_chi        = i sum_q q K_q                 = i * kernel.moment(u)
    K_chi_chi    = - sum_q (q.u)(q.v) K_q        = - kernel.second_moment(u, v)
    K_chi_z      = i sum_q q dK_q/dz             = i * kernel.moment(u, dz)

so the cumulant formulas of [explainer:sec:poleexpansion] become one line each.

## The two formulas

With ``rho`` the stationary state, ``<1|`` the trace row and ``R`` the
pseudo-inverse of the generator on the complement of ``rho``:

    I_A   = <1| M_A |rho>                                    [explainer:eq:current]

    S_AB  = <1| Q_AB |rho> - <1| M_A R M_B + M_B R M_A |rho>
            + I_A B_B + I_B B_A                              [explainer:eq:crossnoise]

    B_X   = <1| M'_X - M_X R D |rho>

where ``M_X`` is the first moment with weights ``X``, ``Q_AB`` the second moment,
``D = sum_q dK_q/dz``, and ``M'_X`` the first moment of the derivatives. The last
two terms are the **non-Markovian correction**: present whenever the kernel
depends on ``z``, which from RTD2 on is always.

The current has no ``z``-derivative in it at all. That is not an approximation --
it follows from trace preservation holding at *every* ``z``, which makes
``<1| K_z = 0`` [explainer:eq:leftnull]. It is the reason a memory kernel still
gives the naive current formula, and it is a cheap test: if ``<1| K_z`` is not
zero to machine precision, a diagram is missing.

## The pseudo-inverse

``R = Q K^+ Q`` with ``Q = 1 - |rho><1|`` is formed as
``Q (K + |rho><1|)^-1 Q``: adding the rank-one projector makes the generator
invertible without perturbing its action on the complement, which is both exact
and better conditioned than a least-squares pseudo-inverse of a matrix whose
nonzero singular values all scale with ``Gamma``.
"""
from __future__ import annotations

import numpy as np

from .kernel import Kernel

# The stationary state must be unique. A second singular value this small,
# relative to the largest, means a decoupled sector and an ill-posed problem --
# not a numerical difficulty to be worked around.
UNIQUENESS_TOLERANCE = 1.0e-9

# How far the stationary solution may miss being a null vector, relative to the
# generator's scale, before the solve is reported as failed.
STATIONARY_TOLERANCE = 1.0e-8

# The kernels store ``dK/dz`` in the convention in which each vertex carries its
# Laplace shift as ``u -> u + p z / T``. That composes to **-i times** the true
# derivative with respect to the Laplace variable, because the physical shift of
# a cut energy is ``-i z`` (see rtd/second_order.py). So the true ``K_z`` is
# ``LAPLACE_ORIENTATION`` times what ``Kernel.derivatives`` holds, and the memory
# term of the noise formula carries that factor.
#
# This is the single most consequential convention in the package: it is
# invisible in every current (trace preservation kills the z-derivative there,
# [explainer:eq:leftnull]), invisible in the zero-bias noise (the memory term is
# proportional to the current), and wrong by a factor of i everywhere else.
# ``tests/test_negf_orders.py`` is what pins it.
LAPLACE_ORIENTATION = 1j


class StationaryStateError(RuntimeError):
    """Raised when the stationary state is not unique or not attainable."""


def trace_row(kernel: Kernel) -> np.ndarray:
    """``<1|``: sums the populations and ignores the coherences."""
    row = np.zeros(kernel.basis.size, dtype=complex)
    row[kernel.basis.populations] = 1.0
    return row


def stationary_state(generator: np.ndarray, trace: np.ndarray) -> np.ndarray:
    """The normalised right null vector of ``generator``.

    Taken from a singular-value decomposition and normalised afterwards, rather
    than by stacking the trace row onto the generator. Stacking an ``O(1)``
    constraint onto a matrix whose nonzero singular values all scale with
    ``Gamma`` squares the condition number, and the defect grows as the coupling
    weakens -- so no choice of operating point avoids it. One step of inverse
    iteration then polishes the null residual without reintroducing the mixing.
    """
    values = np.linalg.svd(generator, compute_uv=False)
    if values.size > 1 and values[-2] <= UNIQUENESS_TOLERANCE * values[0]:
        raise StationaryStateError(
            "the stationary state is not unique: the two smallest singular "
            f"values are {values[-1]:.3e} and {values[-2]:.3e} against a "
            f"largest of {values[0]:.3e}. A decoupled sector or a conserved "
            "quantity makes the problem ill-posed rather than merely hard."
        )
    _, _, right = np.linalg.svd(generator)
    state = right[-1].conj()
    normalisation = complex(trace @ state)
    if normalisation == 0.0:
        raise StationaryStateError(
            "the stationary null vector is traceless, so it cannot be "
            "normalised to a density matrix"
        )
    state = state / normalisation
    regularised = generator + np.outer(state, trace)
    state = np.linalg.solve(regularised, state)
    state = state / complex(trace @ state)

    residual = np.abs(generator @ state).max()
    scale = np.abs(generator).max()
    if residual > STATIONARY_TOLERANCE * scale:
        raise StationaryStateError(
            f"the stationary solve left a residual of {residual:.3e} against a "
            f"generator scale of {scale:.3e}"
        )
    return state


def pseudo_inverse(
    generator: np.ndarray, state: np.ndarray, trace: np.ndarray
) -> np.ndarray:
    """``R = Q K^+ Q`` with ``Q = 1 - |state><trace|``."""
    size = generator.shape[0]
    projector = np.eye(size) - np.outer(state, trace)
    regularised = generator + np.outer(state, trace)
    return projector @ np.linalg.inv(regularised) @ projector


def current(
    kernel: Kernel,
    generator: np.ndarray,
    state: np.ndarray,
    weights: np.ndarray,
) -> float:
    """``I = <1| M |rho>`` for one weighted combination of channels."""
    trace = trace_row(kernel)
    return float(np.real(trace @ kernel.moment(weights) @ state))


def cumulants(
    kernel: Kernel,
    generator: np.ndarray,
    state: np.ndarray,
    weight_set: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """First and second stationary cumulants for a set of weightings.

    Parameters
    ----------
    weight_set
        ``(n_counters, n_channels)``; row ``A`` is the channel weighting of
        counted quantity ``A``. Charge, spin and any other linear combination
        are the same call with different rows.

    Returns
    -------
    currents, covariance
        ``(n_counters,)`` and ``(n_counters, n_counters)``, both real.
    """
    weight_set = np.atleast_2d(np.asarray(weight_set, dtype=float))
    trace = trace_row(kernel)
    resolvent = pseudo_inverse(generator, state, trace)
    derivative = kernel.total_derivative

    moments = [kernel.moment(row) for row in weight_set]
    moment_derivatives = [
        kernel.moment(row, derivative=True) for row in weight_set
    ]

    currents = np.array(
        [float(np.real(trace @ moment @ state)) for moment in moments]
    )
    # B_X: the non-Markovian correction factor, one per counted quantity.
    memory = np.array([
        complex(
            trace
            @ (moment_dz - moment @ resolvent @ derivative)
            @ state
        )
        for moment, moment_dz in zip(moments, moment_derivatives)
    ])

    n_counters = weight_set.shape[0]
    covariance = np.zeros((n_counters, n_counters), dtype=float)
    for first in range(n_counters):
        for second in range(first, n_counters):
            joint = kernel.second_moment(weight_set[first], weight_set[second])
            value = complex(
                trace @ joint @ state
                - trace
                @ (
                    moments[first] @ resolvent @ moments[second]
                    + moments[second] @ resolvent @ moments[first]
                )
                @ state
            )
            value += LAPLACE_ORIENTATION * (
                currents[first] * memory[second]
                + currents[second] * memory[first]
            )
            covariance[first, second] = value.real
            covariance[second, first] = value.real
    return currents, covariance
