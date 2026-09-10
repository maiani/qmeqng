"""The two-vertex kernel, on the whole density matrix, in one place.

A first-order diagram has two vertices, one line and one cut, so every
contribution is built from a single scalar [explainer:eq:blockone]. Written on
the full ``(d, n)`` pair basis the entire kernel is eight superoperator terms per
channel -- four for the electron line, four for the hole line -- and the four
blocks that solvers usually assemble separately (``W_dd``, ``W_dn``, ``W_nd``,
``W_nn``) are submatrices of the result. The coherence-to-coherence block is not
extra work here; it is what the other three were slices of all along.

## The vertex weight

One formula covers all four vertex types. A vertex on branch ``p = +1`` (acting
from the left of ``rho``, the ket side) or ``p = -1`` (from the right, the bra
side), on an electron line ``eta = +1`` or a hole line ``eta = -1``, contributes

    Phi(p, eta; u, z) = pi f(x) + p i phi(x),     x = eta u + p z / T

with ``u = (E_upper - E_lower - mu) / T`` the *charge-raising* transition energy
of that vertex over its own channel's temperature, always measured in the same
direction whether the line is an electron or a hole. Its Laplace derivative is

    dPhi/dz = [ p pi f'(x) + i phi'(x) ] / T  at  z = 0, x = eta u

both signs of which matter: the ``p`` on the Fermi derivative and its absence on
the principal-value derivative is the shape that makes trace preservation exact
rather than approximate. The four cases collapse into one only because ``phi``
is even and ``f(-x) = 1 - f(x)``; see ``specfunc.py``.

Two checks fix the convention and are worth doing before trusting any of it
[explainer:sec:rtdfirst]:

* summing the two branches of a population element gives ``2 pi f``, so the
  principal values cancel and **rates never see the Lamb shift**
  [explainer:eq:etasum];
* differencing them on a coherence element leaves ``i[phi(u_1) - phi(u_2)]``,
  which is the ``(b_1, b_2)`` element of ``-i[H_LS, rho]``. Putting ``p = +1``
  on the bra side instead flips the Lamb shift's sign -- invisible in every
  population and every current at this order, visible only in coherences, and
  the most common sign error in the subject.

## The generator

With ``A`` the charge-raising amplitude matrix in the diagram normalisation,
``A[b, a] = t_{ba} = M_{ba} / sqrt(2 pi)`` for ``N_b = N_a + 1``, and ``Xi`` the
same matrix dressed elementwise with a vertex weight, each family contributes

    D(V, Xi) rho = V rho Xi' + Xi rho V' - (Xi' V) rho - rho (V' Xi)

where ``V = A`` on the electron line and ``V = A^dag`` on the hole line, and the
primed factors carry the bra-side weight rather than the conjugate of the
ket-side one -- at ``z = 0`` those coincide, away from it they differ by the sign
of the Laplace shift, which is exactly the ``dK/dz`` the noise formula needs.

The first two terms move weight between charge sectors and each transfers one
electron; the last two are the anticommutator halves and transfer nothing. That
split is the whole counting structure at this order, and it is why
:class:`~qmeqng.kernel.Kernel` keys blocks by transfer rather than differentiating
a counting field.

Trace preservation is then an identity, not a normalisation step:
``tr(V rho Xi') = tr(Xi' V rho)`` and ``tr(Xi rho V') = tr(rho V' Xi)``, so the
four terms cancel in pairs under the trace at every ``z``
[explainer:eq:tracepres].

RTD1 assembled this way **is** the nonsecular Born--Markov (Redfield) generator:
the arithmetic mean ``pi[f(u_1) + f(u_2)]`` is [explainer:eq:arith] and the
``i dphi`` terms are ``-i[H_LS, rho]``. That is why this package has no separate
Redfield approach -- it would be this function under another name.
"""
from __future__ import annotations

import math

import numpy as np

from .. import specfunc
from ..kernel import Kernel, PairBasis
from ..system import System

PI = math.pi


def vertex_weight(branch: int, electron_hole: int, scaled: np.ndarray) -> np.ndarray:
    """``pi f(x) + p i phi(x)`` with ``x = eta * scaled``, at ``z = 0``."""
    argument = electron_hole * scaled
    return PI * specfunc.fermi(argument) + branch * 1j * specfunc.phi(argument)


def vertex_weight_dz(
    branch: int, electron_hole: int, scaled: np.ndarray, temperature: float
) -> np.ndarray:
    """``d/dz`` of :func:`vertex_weight` at ``z = 0``.

    ``[p pi f'(x) + i phi'(x)] / T``. The branch sign rides on the Fermi
    derivative only; the principal-value derivative carries none, because the
    ``p`` in the weight and the ``p`` in the Laplace shift multiply to one.
    """
    argument = electron_hole * scaled
    return (
        branch * PI * specfunc.diff_fermi(argument)
        + 1j * specfunc.diff_phi(argument)
    ) / temperature


def _dressed(amplitude: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``Xi[b, a] = A[b, a] * W[b, a]``: a ket-side dressed vertex."""
    return amplitude * weight


def _dressed_dagger(amplitude: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``Xi'[a, b] = conj(A[b, a]) * W[b, a]``: a bra-side dressed vertex.

    Not ``(A * W).conj().T``, which would conjugate the weight as well. The
    distinction is invisible at ``z = 0``, where the bra weight *is* the
    conjugate of the ket weight, and is the whole content of ``dK/dz``.
    """
    return (np.conj(amplitude) * weight).T


def first_order_kernel(
    system: System, basis: PairBasis | None = None
) -> Kernel:
    """The complete two-vertex kernel, transfer resolved, on the pair basis.

    Every channel may carry its own temperature: each vertex reads its own
    lead's Fermi function and nothing here couples two channels, so unequal
    lead temperatures cost nothing at this order and need no approximation.
    """
    if basis is None:
        basis = PairBasis.from_charges(system.charges)

    energies = system.energies
    raising = system.charges[:, None] == system.charges[None, :] + 1
    transition = np.where(raising, energies[:, None] - energies[None, :], 0.0)

    blocks: dict[tuple[int, ...], np.ndarray] = {}
    derivatives: dict[tuple[int, ...], np.ndarray] = {}

    def accumulate(transfer: int, channel: int, value: np.ndarray, *, dz: bool) -> None:
        key = [0] * system.n_channels
        key[channel] = transfer
        target = derivatives if dz else blocks
        vector = tuple(key)
        target[vector] = target.get(vector, 0.0) + value

    for channel in range(system.n_channels):
        amplitude = np.where(raising, system.scaled_amplitudes[channel], 0.0)
        temperature = float(system.temperature[channel])
        scaled = (transition - system.mu[channel]) / temperature
        conjugate = np.conj(amplitude).T

        for electron_hole, transfer in ((+1, +1), (-1, -1)):
            for dz in (False, True):
                if dz:
                    ket = vertex_weight_dz(+1, electron_hole, scaled, temperature)
                    bra = vertex_weight_dz(-1, electron_hole, scaled, temperature)
                else:
                    ket = vertex_weight(+1, electron_hole, scaled)
                    bra = vertex_weight(-1, electron_hole, scaled)
                # Each sandwich term is paired with the anticommutator half
                # built from the *same* two factors, M = R L. Trace
                # preservation only constrains the sum M + N, so a mismatched
                # pairing still conserves probability -- which is why this had
                # to be settled against an exact reference rather than by a
                # structural check.
                if electron_hole == +1:
                    # Electron line: V = A raises the dot charge and carries the
                    # transfer. The bra-side weight rides on the row factor.
                    row_factor = _dressed(amplitude, bra)
                    column_factor = _dressed_dagger(amplitude, ket)
                    moving = (
                        basis.superoperator(row_factor, conjugate)
                        + basis.superoperator(amplitude, column_factor)
                    )
                    decaying = -(
                        basis.left_multiply(conjugate @ row_factor)
                        + basis.right_multiply(column_factor @ amplitude)
                    )
                else:
                    # Hole line: the same four terms with V = A^dag.
                    row_factor = _dressed_dagger(amplitude, bra)
                    column_factor = _dressed(amplitude, ket)
                    moving = (
                        basis.superoperator(row_factor, amplitude)
                        + basis.superoperator(conjugate, column_factor)
                    )
                    decaying = -(
                        basis.left_multiply(amplitude @ row_factor)
                        + basis.right_multiply(column_factor @ conjugate)
                    )
                accumulate(transfer, channel, moving, dz=dz)
                accumulate(0, channel, decaying, dz=dz)

    return Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=derivatives,
        n_channels=system.n_channels,
    )
