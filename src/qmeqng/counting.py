"""Counting-field contours and the numerical range of their derivatives."""

import math
from operator import index

import numpy as np


# Differentiating a sampled contour amplifies roundoff by n! / radius**n.
# The fourth derivative is checked against single-level and Andreev statistics.
MAX_CUMULANT_ORDER = 4


def check_order(order: int, nodes: int = 32) -> int:
    """Return a supported integer order before forming the contour."""
    try:
        n = index(order)
    except TypeError:
        n = 0
    if not 1 <= n <= MAX_CUMULANT_ORDER or isinstance(order, (bool, np.bool_)):
        raise ValueError(
            f"cumulant order must be an integer from 1 to {MAX_CUMULANT_ORDER}, got {order!r}"
        )
    if nodes <= n:
        raise ValueError(f"the counting contour needs more than {n} nodes")
    return n


def normalized_counter(weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale a counting direction to unit maximum weight before differentiation.

    The nth cumulant is homogeneous of degree n in these weights. Restoring
    their units after extraction avoids shrinking the contour for small weights.
    """
    scale = float(np.max(np.abs(weights), initial=0))
    return (weights / scale, scale) if scale else (weights, 0.0)


def scattering_logdet(
    scattering: np.ndarray,
    occupation: np.ndarray,
    weights: np.ndarray,
    radius: float,
    nodes: int,
    energy: float,
) -> np.ndarray:
    """Levitov–Lesovik log determinant on a circle in the counting field.

    With D = S† exp(-iλQ) S exp(iλQ), unitarity gives D-I directly from
    S[j,k] * expm1(iλ(q[k]-q[j])). Compute log det(I+B) from log1p of
    the eigenvalues of B = f(D-I), preserving small off-resonant transfers.
    """
    field = radius * np.exp(2j * np.pi * np.arange(nodes) / nodes)
    # det(D) = 1. In a nearly filled band one can equivalently count holes
    # with the opposite field: multiply (I-f+fD) by D^-1 and cycle the
    # diagonal phase through the determinant.
    if np.min(occupation) > 0.5:
        occupation = 1 - occupation
        field = -field
    differences = weights[None, :] - weights[:, None]
    change = scattering * np.expm1(1j * field[:, None, None] * differences)
    delta = occupation[:, None] * (scattering.conj().T @ change)
    eigenvalues = np.linalg.eigvals(delta)
    if np.any(eigenvalues == -1):
        raise FloatingPointError(
            f"det M vanished at E={energy!r}; reduce the counting radius"
        )
    values = np.log1p(eigenvalues).sum(axis=-1)
    closed = np.concatenate([values.imag, values.imag[:1]])
    unwrapped = np.unwrap(closed)
    if abs(unwrapped[-1] - unwrapped[0]) > 1e-6:
        raise FloatingPointError(
            f"det M wound around the counting contour at E={energy!r}; reduce radius"
        )
    return values.real + 1j * unwrapped[:-1]


def contour_cumulants(values: np.ndarray, order: int, radius: float) -> np.ndarray:
    """Differentiate the (possibly energy-integrated) log determinant at zero."""
    orders = np.arange(order + 1)
    modes = np.fft.fft(values)[: order + 1] / values.size
    factorials = np.array([math.factorial(m) for m in range(order + 1)])
    return (-1j / radius) ** orders * factorials * modes
