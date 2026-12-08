"""A Zeeman field, and the spin frame along it.

Shared by :class:`~qmeqng.hubbard.Hubbard`, whose sites take a field, and
:class:`~qmeqng.leads.Lead`, whose superconductor may: a scalar means a field
along ``z``, three components are the full vector, and either enters as
``(1/2) B . sigma``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

FieldValue = float | Sequence[float]


def field_vector(value: FieldValue) -> np.ndarray:
    """A scalar means a field along z; a triple is the full vector.

    Parameters
    ----------
    value
        ``B_z``, or ``(B_x, B_y, B_z)``.

    Returns
    -------
    numpy.ndarray
        Real, ``(3,)``.

    Raises
    ------
    ValueError
        If ``value`` is neither a scalar nor three components.
    """
    vector = np.asarray(value, dtype=float)
    if vector.ndim == 0:
        return np.array([0.0, 0.0, float(vector)])
    if vector.shape != (3,):
        raise ValueError(
            "a Zeeman field is a scalar (meaning Bz) or three components, "
            f"got shape {vector.shape}"
        )
    return vector


def spin_frame(field: np.ndarray) -> tuple[np.ndarray, float]:
    """The SU(2) rotation to a field's own axis, and the signed splitting there.

    ``field . sigma = U diag(s, -s) U^dagger``, with the columns of ``U`` the
    spinors of the two components in the ``(up, dn)`` basis. A field along z
    keeps the identity and a signed ``s = B_z``, so a collinear lead is not
    rotated at all; any other field takes ``s = |B|`` and

        U = [[cos(t/2), -e^{-i p} sin(t/2)], [e^{i p} sin(t/2), cos(t/2)]],

    for the polar and azimuthal angles ``t`` and ``p`` of the field.

    ``det U = 1`` is not a detail. A lead's singlet gap is
    ``Delta c^dag_up c^dag_dn``, which in the rotated components becomes
    ``det(U)^* Delta c^dag_+ c^dag_-``, so any other phase convention for the
    spinors would move the superconducting phase with the field direction.

    Parameters
    ----------
    field
        ``(3,)`` real field.

    Returns
    -------
    tuple
        ``(U, s)``: complex ``(2, 2)`` with ``det U = 1``, and the splitting
        between the first and the second component.
    """
    bx, by, bz = (float(component) for component in field)
    if bx == 0.0 and by == 0.0:
        return np.eye(2, dtype=complex), bz
    magnitude = math.sqrt(bx * bx + by * by + bz * bz)
    polar = math.acos(max(-1.0, min(1.0, bz / magnitude)))
    azimuth = math.atan2(by, bx)
    phase = complex(math.cos(azimuth), math.sin(azimuth))
    cosine, sine = math.cos(0.5 * polar), math.sin(0.5 * polar)
    rotation = np.array(
        [[cosine, -phase.conjugate() * sine], [phase * sine, cosine]],
        dtype=complex,
    )
    return rotation, magnitude
