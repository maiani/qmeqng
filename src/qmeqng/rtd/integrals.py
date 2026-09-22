"""The two four-vertex integral families, over whole columns of a diagram table.

A four-vertex diagram is a double energy integral [explainer:eq:doubleint]. Doing
the line that crosses one cut, factoring the remaining Fermi pair with the Bose
identity [explainer:eq:bosetrick], and doing what is left reduces it to one of
two closed forms [explainer:sec:reduction]:

    D(s; x, g, y)      nested lines, the ``direct`` family
    X(s; x, g, y)      crossed lines, the ``exchange`` family

with ``x`` and ``y`` the two outer cut arguments, ``g`` the middle one, all
dimensionless, and ``s`` the middle branch index ``p_2``. The closed forms are
[explainer:eq:directclosed] and [explainer:eq:exchangeclosed].

Both are equal-temperature forms, and exactly one step needs that: the Bose
identity requires the two occupations to share an exponential scale
[explainer:sec:dTbreaks]. When the leads differ,
:func:`~qmeqng.rtd.second_order.second_order_kernel` routes to
:mod:`qmeqng.rtd.unequal_integrals` instead, which replaces this module and
:mod:`qmeqng.rtd.pole_integrals` together.

## Degenerate limits are masks, not branches

Each closed form has apparent poles -- ``x = y`` and ``g = 0`` for ``D``,
``g = x + y`` and ``g = 0`` for ``X`` -- and they are hit at *every* degeneracy,
every resonance and at zero bias, not in exotic corners. All are removable. The
limits are evaluated as separate expressions and selected with a mask rather
than reached through an ``if/elif`` cascade: the cascade cannot vectorise, and
naming the condition is what makes the branch readable.

Every limit is checked by *numerical continuity* in
``tests/test_rtd_integrals.py`` -- the generic form at ``|x - y| = 1e-3, 1e-4,
...`` must approach the limit branch -- because these expressions mix ``phi``,
``phi'``, ``phi''``, ``f`` and ``f'`` against a cancelling ``b(g) ~ 1/g`` and
cannot be checked by inspection. That test contradicts the note's
[explainer:eq:Ddeg3] by a sign; see ``docs/derivations.md``.

## One copy of the algebra, two uses

Every expression below is written once and evaluated either on plain arrays or
on :mod:`qmeqng.dual` numbers. Seeding the three cut arguments with a unit
tangent gives the derivative of the diagram with respect to a **uniform shift of
all three cut energies**, which is what the Laplace variable ``z`` does to it,
and hence the ``dK/dz`` the noise formula needs -- exactly, with no step size and
no second copy of four differentiated limit branches.

## A free structural check

``X`` is odd in ``s``. ``D`` is odd in ``s`` apart from the lone
``(1/2) dphi / (x - y)`` term. That asymmetry is what makes the dropped
bandwidth logarithm cancel between branch partners, so an exchange integral with
any branch-even part has a sign error [explainer:app:secondorder].
"""
from __future__ import annotations

import numpy as np

from .. import dual as ad

# Two cut arguments closer than this, in units of temperature, are treated as
# coincident. It is the scale at which the generic form loses more digits to
# cancellation than the limit form loses to truncation: the numerator of the
# generic form vanishes linearly, so its relative error grows as eps/|x-y|
# while the limit's own error grows as |x-y|^2.
DEGENERACY_FLOOR = 1.0e-10

HALF = 0.5


def _safe(denominator, mask: np.ndarray):
    """``denominator`` with the masked entries replaced by one.

    The masked entries are the ones a limit branch will overwrite; replacing
    them keeps the generic expression from producing infinities whose ``nan``
    would survive the selection.
    """
    return ad.where(mask, np.ones_like(ad.primal(denominator)), denominator)


def _direct(branch, x, g, y):
    """``D(s; x, g, y)`` on arrays or duals [explainer:eq:directclosed]."""
    coincident = np.abs(ad.primal(x) - ad.primal(y)) < DEGENERACY_FLOOR
    resonant = np.abs(ad.primal(g)) < DEGENERACY_FLOOR

    phi_x, phi_y = ad.phi(x), ad.phi(y)
    delta_phi = phi_x - phi_y
    diff_phi_x, diff_phi_y = ad.diff_phi(x), ad.diff_phi(y)
    fermi_x, fermi_y = ad.fermi(x), ad.fermi(y)
    spread = _safe(x - y, coincident)

    gap = _safe(g, resonant)
    bose_g = ad.bose(gap)
    generic = (
        branch * (
            (fermi_x + bose_g) * ad.phi(gap - x)
            - (fermi_y + bose_g) * ad.phi(gap - y)
            - (bose_g + HALF) * delta_phi
        )
        + HALF * delta_phi
    ) / spread

    # x = y, generic g: differentiate the numerator once [explainer:eq:Ddeg1].
    same = (
        branch * (
            -(fermi_x + bose_g) * ad.diff_phi(gap - x)
            + ad.diff_fermi(x) * ad.phi(gap - x)
            - (bose_g + HALF) * diff_phi_x
        )
        + HALF * diff_phi_x
    )

    # g = 0, generic x != y [explainer:eq:Ddeg2]. phi is even, so phi(-x) = phi(x).
    on_resonance = (
        branch * (
            -(diff_phi_x - diff_phi_y)
            + fermi_x * phi_x
            - fermi_y * phi_y
            - HALF * delta_phi
        )
        + HALF * delta_phi
    ) / spread

    # Both at once. Sending g -> 0 in the x = y limit cancels the two 1/g terms
    # and leaves a +f(x) phi'(x); the note's [explainer:eq:Ddeg3] prints that
    # term with the opposite sign, and the continuity test picks this one.
    both = (
        branch * (
            -ad.diff2_phi(x)
            + ad.diff_fermi(x) * phi_x
            + fermi_x * diff_phi_x
            - HALF * diff_phi_x
        )
        + HALF * diff_phi_x
    )

    return ad.where(
        coincident,
        ad.where(resonant, both, same),
        ad.where(resonant, on_resonance, generic),
    )


def _exchange(branch, x, g, y):
    """``X(s; x, g, y)`` on arrays or duals [explainer:eq:exchangeclosed]."""
    pinched = np.abs(ad.primal(g) - ad.primal(x) - ad.primal(y)) < DEGENERACY_FLOOR
    resonant = np.abs(ad.primal(g)) < DEGENERACY_FLOOR

    phi_x, phi_y = ad.phi(x), ad.phi(y)
    diff_phi_x, diff_phi_y = ad.diff_phi(x), ad.diff_phi(y)
    fermi_x, fermi_y = ad.fermi(x), ad.fermi(y)

    gap = _safe(g, resonant)
    bose_g = ad.bose(gap)
    generic = (
        (fermi_x + bose_g) * (ad.phi(gap - x) - phi_y)
        + (fermi_y + bose_g) * (ad.phi(gap - y) - phi_x)
    ) / _safe(g - x - y, pinched)

    # g = x + y, so g - x = y [explainer:eq:Xdeg1]. The Bose factor here is
    # b(x + y), so it is guarded on *its own* argument vanishing and not on the
    # resonance mask -- otherwise an unselected branch produces an infinity, and
    # a library that warns about arithmetic nobody reads trains its users to
    # ignore warnings.
    vanishing_sum = np.abs(ad.primal(x) + ad.primal(y)) < DEGENERACY_FLOOR
    bose_sum = ad.bose(_safe(x + y, vanishing_sum))
    pinched_value = (
        (fermi_x + bose_sum) * diff_phi_y + (fermi_y + bose_sum) * diff_phi_x
    )

    # g = 0, generic x + y != 0 [explainer:eq:Xdeg2].
    on_resonance = -(
        fermi_x * (phi_x - phi_y)
        + fermi_y * (phi_y - phi_x)
        - (diff_phi_x + diff_phi_y)
    ) / _safe(x + y, vanishing_sum)

    # Both at once, i.e. g = 0 and y = -x. The note's appendix does not list
    # this triple limit; it follows from the g -> 0 expansion of the pinched
    # branch, where phi' odd turns f(x) phi'(-x) + f(-x) phi'(x) into
    # (1 - 2 f(x)) phi'(x).
    both = ad.diff2_phi(x) + (1.0 - 2.0 * fermi_x) * diff_phi_x

    value = ad.where(
        pinched,
        ad.where(resonant, both, pinched_value),
        ad.where(resonant, on_resonance, generic),
    )
    return branch * value


def _prepare(branch, x, g, y):
    return np.broadcast_arrays(
        np.asarray(branch, dtype=float),
        np.asarray(x, dtype=float),
        np.asarray(g, dtype=float),
        np.asarray(y, dtype=float),
    )


def direct(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """The nested family, value only.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    return _direct(branch, x, g, y)


def exchange(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """The crossed family, value only.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    return _exchange(branch, x, g, y)


def direct_with_shift(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(D, dD/d delta)`` where ``delta`` shifts all three cut arguments.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    tuple of numpy.ndarray
        ``(D, dD/d delta)``, each real and ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    result = _direct(
        branch, ad.Dual.seed(x), ad.Dual.seed(g), ad.Dual.seed(y)
    )
    return result.value, result.tangent


def exchange_with_shift(
    branch: np.ndarray, x: np.ndarray, g: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(X, dX/d delta)`` where ``delta`` shifts all three cut arguments.

    Parameters
    ----------
    branch
        ``(n_rows,)``; the middle branch index ``p_2`` of each diagram.
    x, g, y
        ``(n_rows,)`` each; the two outer cut arguments and the middle one,
        all in units of temperature.

    Returns
    -------
    tuple of numpy.ndarray
        ``(X, dX/d delta)``, each real and ``(n_rows,)``.
    """
    branch, x, g, y = _prepare(branch, x, g, y)
    result = _exchange(
        branch, ad.Dual.seed(x), ad.Dual.seed(g), ad.Dual.seed(y)
    )
    return result.value, result.tangent
