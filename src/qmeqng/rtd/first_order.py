"""The two-vertex kernel, on the whole density matrix, in one place.

A first-order diagram has two vertices, one line and one cut, so every
contribution is built from a single scalar [explainer:eq:blockone]. Written on
the full ``(d, n)`` pair basis the entire kernel is eight superoperator terms per
channel -- four for the electron line, four for the hole line -- and the four
blocks that solvers usually assemble separately are three submatrices of the
result plus one exception: ``W_dd``, ``W_nd`` and ``W_nn`` are slices of it,
``W_dn`` is not, and :func:`coherence_source` says why. The
coherence-to-coherence block is not extra work here; it is what ``W_dd`` and
``W_nd`` were slices of all along.

## The vertex weight

One formula covers all four vertex types. On an electron line ``eta = +1`` or a
hole line ``eta = -1``, a vertex contributes

    Phi(s, eta; u, zeta) = pi f(x) + s i phi(x),     x = eta u + s zeta / T

with ``u = (E_upper - E_lower - mu) / T`` the *charge-raising* transition energy
over the channel's own temperature, measured in the same direction whether the
line is an electron or a hole, and ``zeta = 1j z`` the energy-like continuation
of the Laplace variable (see :func:`vertex_weight_dz`). Its derivative is

    dPhi/dzeta = [ s pi f'(x) + i phi'(x) ] / T   at  zeta = 0, x = eta u

both signs of which matter: the ``s`` on the Fermi derivative and its absence on
the principal-value derivative is the shape that makes trace preservation exact
rather than approximate. The four cases collapse into one only because ``phi``
is even and ``f(-x) = 1 - f(x)``; see ``specfunc.py``.

``s`` is not a free convention, and it is **not** the Keldysh branch: it is
minus it. At the single cut of a two-vertex diagram rule (R3) gives the
resolvent ``[z + 1j(dE_cut + eta_l w)]^-1`` with ``eta_l = eta * p`` the line's
contour direction and ``p = +1`` the branch of the vertex standing before the
cut (ket side). Integrating the line against its occupation ``F`` gives

    pi F(-eta_l dE_cut) - p i phi(u),    u = -eta_l dE_cut   (mu-shifted, /T)

so ``s = -p``: **a vertex acting on the ket carries ``-i phi``**
[explainer:eq:cutweight]. Two consequences are used below. The principal value
sees the branch only -- it is blind to ``eta``, because ``phi`` is even and the
electron and hole principal values differ by exactly the sign ``eta_l = eta p``
puts back ([LeijnseWegewijs2008], below Eq. (C4)). And ``u`` is the *cut's*
energy, which need not be the transition energy of the vertex whose amplitude
carries the weight; the two coincide in every block except ``W_dn``.

The local names ``ket_*``/``bra_*`` below therefore say which density-matrix
index supplies the weight's argument, not which side of ``rho`` the vertex acts
from. Those differ, and conflating them is the sign error this module is
arranged to make impossible to write.

Two checks fix the convention and are worth doing before trusting any of it
[explainer:sec:rtdfirst]:

* summing the two branches of a population element gives ``2 pi f``, so the
  principal values cancel and **rates never see the Lamb shift**
  [explainer:eq:etasum];
* differencing them on a coherence element leaves ``i[phi(u_1) - phi(u_2)]``,
  which is the ``(b_1, b_2)`` element of ``-i[H_LS, rho]`` with the ``H_LS``
  that second-order Rayleigh-Schrodinger perturbation theory fixes without
  reference to any master equation [explainer:sec:HLScheck]. Exchanging the two
  signs inverts the Lamb shift -- invisible in every population and every
  current at this order, visible only in coherences.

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
    """``pi f(x) + s i phi(x)`` with ``x = eta * scaled``, at ``zeta = 0``.

    ``branch`` is the ``s`` of the module docstring: the sign of the
    principal-value channel, which is *minus* the Keldysh branch of the vertex
    standing before the cut. ``branch = -1`` is the weight of a vertex acting on
    the ket.
    """
    argument = electron_hole * scaled
    return PI * specfunc.fermi(argument) + branch * 1j * specfunc.phi(argument)


def vertex_weight_dz(
    branch: int, electron_hole: int, scaled: np.ndarray, temperature: float
) -> np.ndarray:
    """``d/dzeta`` of :func:`vertex_weight` at ``zeta = 0``.

    ``[s pi f'(x) + i phi'(x)] / T``. The derivative is taken in the
    energy-like variable ``zeta = 1j z``, in which the cut energy is displaced
    by ``-zeta`` and the weight's argument by ``u -> u + s zeta / T``; a
    derivative with respect to the Laplace variable ``z`` itself differs from
    this by a factor ``1j``. The sign ``s`` rides on the Fermi derivative only:
    the principal-value derivative carries none, because the ``s`` in the weight
    and the ``s`` in the shift multiply to one.
    """
    argument = electron_hole * scaled
    return (
        branch * PI * specfunc.diff_fermi(argument)
        + 1j * specfunc.diff_phi(argument)
    ) / temperature


def _dressed(amplitude: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``Xi[b, a] = A[b, a] * W[b, a]``: dressed on its row index.

    The row index is a ket label, which is what "ket-side" means here -- not
    that the factor multiplies ``rho`` from the left. Which weight it should
    carry is a separate question, answered by the caller.
    """
    return amplitude * weight


def _dressed_dagger(amplitude: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``Xi'[a, b] = conj(A[b, a]) * W[b, a]``: dressed on its column index.

    Not ``(A * W).conj().T``, which would conjugate the weight as well. The
    distinction is invisible at ``zeta = 0``, where the two weights *are*
    complex conjugates, and is the whole content of ``dK/dzeta``.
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
    pairs = np.asarray(basis.pairs[basis.n_populations:], dtype=int)
    n_states = system.n_states
    ket_of, bra_of = pairs[:, 0], pairs[:, 1]
    sector = charges[ket_of]

    # Which (row, column) pairs each family reaches, as masks rather than as
    # branches inside a loop. A sandwich term lands one charge sector away; a
    # same-side term stays in the sector and survives only on the row that
    # shares an index with the coherence.
    rises = charges[:, None] == sector[None, :] + 1
    falls = charges[:, None] == sector[None, :] - 1

    raising = charges[:, None] == charges[None, :] + 1
    transition = np.where(raising, energies[:, None] - energies[None, :], 0.0)

    blocks: dict[tuple[int, ...], np.ndarray] = {}

    def target(channel: int, transfer: int) -> np.ndarray:
        key = [0] * system.n_channels
        key[channel] = transfer
        key = tuple(key)
        if key not in blocks:
            blocks[key] = np.zeros((n_states, len(pairs)), dtype=complex)
        return blocks[key]

    for channel in range(system.n_channels):
        # Masked to the charge-raising pattern, so every sum over a virtual
        # state below can run over *all* states: the wrong sectors carry a zero
        # amplitude and drop out. That is what replaces the charge tests.
        amplitude = np.where(raising, system.scaled_amplitudes[channel], 0.0)
        scaled = (transition - system.mu[channel]) / float(
            system.temperature[channel]
        )
        # The four vertex weights, at every charge-raising transition at once.
        ket_electron = vertex_weight(+1, +1, scaled)
        bra_electron = vertex_weight(-1, +1, scaled)
        ket_hole = vertex_weight(+1, -1, scaled)
        bra_hole = vertex_weight(-1, -1, scaled)

        # Sandwich terms [explainer:eq:Wdn_e], [eq:Wdn_h]: the arithmetic mean
        # of the two Fermi functions and the difference of the two principal
        # values, which is what the two branch signs produce.
        electron = (
            amplitude[:, ket_of] * np.conj(amplitude[:, bra_of])
            * (ket_electron[:, ket_of] + bra_electron[:, bra_of])
        )
        target(channel, +1)[...] += np.where(rises, electron, 0.0)

        hole = (
            amplitude[bra_of, :].T * np.conj(amplitude[ket_of, :].T)
            * (bra_hole[bra_of, :].T + ket_hole[ket_of, :].T)
        )
        target(channel, -1)[...] += np.where(falls, hole, 0.0)

        # Same-side terms [explainer:eq:Wdn_sameside]: both vertices on one
        # side of rho through a virtual state ``v``, so the charge returns and
        # nothing is transferred. They survive only on the row that shares an
        # index with the coherence, and the sum over ``v`` is a matrix product
        # once the charge test is the amplitude mask above. Written with the
        # index sum each product performs, because that is the only way to
        # check one by reading:
        #
        #   on_bra[c, r] = sum_v  A[v, c] conj(A[v, r]) Phi^-(E_v - E_r)
        #                + sum_v  A[r, v] conj(A[c, v]) Phi^-(E_r - E_v)
        #   on_ket[r, b] = sum_v  A[v, r] conj(A[v, b]) Phi^+(E_v - E_r)
        #                + sum_v  A[b, v] conj(A[r, v]) Phi^+(E_r - E_v)
        #
        # with the electron family carrying the first line of each and the hole
        # family the second.
        on_bra = (
            amplitude.T @ (np.conj(amplitude) * bra_electron)
            + ((amplitude * bra_hole) @ np.conj(amplitude).T).T
        )
        on_ket = (
            (amplitude * ket_electron).T @ np.conj(amplitude)
            + (np.conj(amplitude) * ket_hole) @ amplitude.T
        )

        # The row a same-side term lands on is the coherence's own bra (resp.
        # ket), so each column contributes to exactly one row -- and to a
        # *different* one for the two families, since a coherence has ket != bra.
        same_side = target(channel, 0)
        column = np.arange(len(pairs))
        np.subtract.at(same_side, (bra_of, column), on_bra[ket_of, bra_of])
        np.subtract.at(same_side, (ket_of, column), on_ket[ket_of, bra_of])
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
        source = coherence_source(system, basis)
        for key in source:
            if key not in blocks:
                blocks[key] = np.zeros((basis.size, basis.size), dtype=complex)
        for key in blocks:
            blocks[key][populations, coherences] = 0.0
        for key, block in source.items():
            blocks[key][populations, coherences] = block

    return Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=derivatives,
        n_channels=system.n_channels,
    )
