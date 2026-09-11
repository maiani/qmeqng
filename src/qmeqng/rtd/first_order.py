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


def coherence_source(
    system: System, basis: PairBasis
) -> dict[tuple[int, ...], np.ndarray]:
    """``Sigma_dn``: the population-row, coherence-column block, per transfer.

    Built from the component formulas [explainer:eq:Wdn_e], [eq:Wdn_h] and
    [eq:Wdn_sameside] rather than as a slice of the operator expression
    [explainer:eq:firstoperator], **because that expression cannot produce
    it**. The operator form assigns the bra-side weight to whichever factor
    acts from the right, which fixes the relative sign of the two principal
    values once and for all; ``Sigma_nd`` needs one relative sign and
    ``Sigma_dn`` needs the other. One superoperator cannot have both, and the
    note asserts that it can.

    The difference is invisible everywhere a structural check can look. Both
    conventions are trace preserving, both are Hermiticity preserving, and the
    two agree on every real part -- so every golden-rule rate, the whole
    population block, and ``Sigma_nd`` itself are untouched. It shows up only
    through the coherence elimination, as ``Re{-i Sigma_dn G Sigma_nd}``: with
    ``Sigma_dn = A + iB`` and ``Sigma_nd = C + iD`` the correct combination is
    ``(AD + BC)/dE`` and the wrong one gives ``(AD - BC)/dE``. At zero
    interaction that error lies in the null direction of the stationary
    problem, so even an exact non-interacting reference cannot see it in a
    current [explainer:sec:orderleak]. It was found by comparing against QmeQ
    and against the implementation this package was rewritten from, which agree
    with each other to 1e-9 and disagree with the operator-slice version by
    percent once the dot is interacting.

    Returns one matrix per transfer vector, shaped ``(n_states, n_coherences)``.
    """
    energies, charges = system.energies, system.charges
    pairs = basis.pairs[basis.n_populations:]
    n_states, n_coherences = system.n_states, len(pairs)
    blocks: dict[tuple[int, ...], np.ndarray] = {}

    def target(channel: int, transfer: int) -> np.ndarray:
        key = [0] * system.n_channels
        key[channel] = transfer
        key = tuple(key)
        if key not in blocks:
            blocks[key] = np.zeros((n_states, n_coherences), dtype=complex)
        return blocks[key]

    for channel in range(system.n_channels):
        amplitude = system.scaled_amplitudes[channel]
        temperature = float(system.temperature[channel])
        mu = float(system.mu[channel])

        def weight(raising_energy: float, hole: bool, phase: int) -> complex:
            """``pi f + phase i phi`` at a charge-raising transition energy."""
            x = (raising_energy - mu) / temperature
            occupation = specfunc.fermi(-x) if hole else specfunc.fermi(x)
            return PI * float(occupation) + phase * 1j * float(specfunc.phi(x))

        for column, (ket, bra) in enumerate(pairs):
            charge = int(charges[ket])
            for row in range(n_states):
                # Sandwich terms: both vertices on opposite sides of rho, so
                # the pair lands on a population one sector away and the line
                # completes a transfer [explainer:eq:Wdn_e], [eq:Wdn_h].
                if charges[row] == charge + 1:
                    pair = amplitude[row, ket] * np.conj(amplitude[row, bra])
                    target(channel, +1)[row, column] += pair * (
                        weight(energies[row] - energies[ket], False, +1)
                        + weight(energies[row] - energies[bra], False, -1)
                    )
                elif charges[row] == charge - 1:
                    pair = amplitude[bra, row] * np.conj(amplitude[ket, row])
                    target(channel, -1)[row, column] += pair * (
                        weight(energies[bra] - energies[row], True, -1)
                        + weight(energies[ket] - energies[row], True, +1)
                    )
                # Same-side terms: both vertices on one side, through a virtual
                # state, so the charge returns and nothing is transferred. They
                # only survive when the row shares an index with the coherence
                # [explainer:eq:Wdn_sameside].
                elif charges[row] == charge:
                    block = target(channel, 0)
                    for virtual in range(n_states):
                        if charges[virtual] == charge + 1:
                            gap = energies[virtual] - energies[row]
                            if bra == row:
                                block[row, column] -= (
                                    amplitude[virtual, ket]
                                    * np.conj(amplitude[virtual, row])
                                ) * weight(gap, False, -1)
                            if ket == row:
                                block[row, column] -= (
                                    amplitude[virtual, row]
                                    * np.conj(amplitude[virtual, bra])
                                ) * weight(gap, False, +1)
                        elif charges[virtual] == charge - 1:
                            gap = energies[row] - energies[virtual]
                            if bra == row:
                                block[row, column] -= (
                                    amplitude[row, virtual]
                                    * np.conj(amplitude[ket, virtual])
                                ) * weight(gap, True, -1)
                            if ket == row:
                                block[row, column] -= (
                                    amplitude[bra, virtual]
                                    * np.conj(amplitude[row, virtual])
                                ) * weight(gap, True, +1)
    return blocks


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

    # The coherence-source block is not a slice of the operator expression
    # above; see `coherence_source` for why one superoperator cannot carry both
    # relative signs. Replace it rather than add to it.
    if basis.n_coherences:
        populations, coherences = basis.populations, basis.coherences
        for key, block in coherence_source(system, basis).items():
            if key not in blocks:
                blocks[key] = np.zeros((basis.size, basis.size), dtype=complex)
        for key in blocks:
            blocks[key][populations, coherences] = 0.0
        for key, block in coherence_source(system, basis).items():
            blocks[key][populations, coherences] = block

    return Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=derivatives,
        n_channels=system.n_channels,
    )
