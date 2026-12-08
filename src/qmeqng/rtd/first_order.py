"""The two-vertex kernel, on the whole density matrix, in one place.

A first-order diagram has two vertices, one line and one cut, so every
contribution is built from a single scalar [explainer:eq:blockone]. Written on
the full ``(d, n)`` pair basis the entire kernel is eight superoperator terms per
channel -- four for the electron line, four for the hole line -- and the four
blocks that solvers usually assemble separately are submatrices of one object.
Two of them need a placement the operator expression cannot carry: it dresses
each amplitude at its own transition energy, which is exact wherever the index
the cut leaves untouched is a population label -- ``W_dd`` and ``W_nd`` -- and
is the Born-Markov placement otherwise. ``W_dn`` and ``W_nn``, the blocks with
a coherent column, are built in components at the cut's energy by
:func:`coherence_source` and :func:`coherence_block`.

## The vertex weight

One formula covers all four vertex types. On an electron line ``eta = +1`` or a
hole line ``eta = -1``, a vertex contributes

    Phi(s, eta; u, zeta) = pi f(x) + s i phi(x),     x = eta u + s zeta / T

with ``u = (E_b - E_a - mu) / T`` for the amplitude ``A[b, a]``: the energy the
creation ``a -> b`` takes from the lead, over the channel's own temperature,
measured in the same direction whether the line is an electron or a hole, and
``zeta = 1j z`` the energy-like continuation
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
carries the weight; the two coincide wherever the untouched index is a
population label, and part company in ``W_dn`` and ``W_nn``.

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

With ``A`` the creation matrix in the diagram normalisation,
``A[b, a] = t_{ba} = C_{ba} / sqrt(2 pi)`` [explainer:eq:trescale], and ``Xi``
the same matrix dressed elementwise with a vertex weight, each family
contributes

    D(V, Xi) rho = V rho Xi' + Xi rho V' - (V' Xi) rho - rho (Xi' V)

where ``V = A`` on the electron line and ``V = A^dag`` on the hole line,
``Xi = V o Phi(-1, eta)`` and ``Xi' = V' o Phi(+1, eta)`` elementwise. Each
sandwich term is paired with the anticommutator half built from the same two
factors. The primed factors carry the bra-side weight rather than the conjugate
of the ket-side one -- at ``z = 0`` those coincide, away from it they differ by
the sign of the Laplace shift, which is exactly the ``dK/dzeta`` the noise
formula needs.

The first two terms move weight between sectors and each transfers one
electron; the last two are the anticommutator halves and transfer nothing. That
split is the whole counting structure at this order, and it is why
:class:`~qmeqng.kernel.Kernel` keys blocks by transfer rather than differentiating
a counting field.

Trace preservation is then an identity, not a normalisation step:
``tr(V rho Xi') = tr(rho Xi' V)`` and ``tr(Xi rho V') = tr(V' Xi rho)``, so the
four terms cancel in pairs under the trace at every ``z``
[explainer:eq:tracepres].

RTD1 assembled this way **is** the nonsecular Born--Markov (Redfield) generator:
the arithmetic mean ``pi[f(u_1) + f(u_2)]`` is [explainer:eq:arith], and the
``i dphi`` terms are ``-i[H_LS, rho]`` together with the cross terms
[explainer:eq:redfieldcross], which no GKLS closure carries. That is why this package has no separate
Redfield approach -- it would be this function under another name.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import specfunc
from ..kernel import EnergyMoments, Kernel, PairBasis
from ..observables import StationaryStateError, stationary_state
from ..system import System

PI = math.pi


def vertex_weight(branch: int, electron_hole: int, scaled: np.ndarray) -> np.ndarray:
    """``pi f(x) + s i phi(x)`` with ``x = eta * scaled``, at ``zeta = 0``.

    ``branch`` is the ``s`` of the module docstring: the sign of the
    principal-value channel, which is *minus* the Keldysh branch of the vertex
    standing before the cut. ``branch = -1`` is the weight of a vertex acting on
    the ket.

    Parameters
    ----------
    branch
        ``s = +-1``, as above.
    electron_hole
        ``eta = +1`` on an electron line, ``-1`` on a hole line. It flips the
        sign of the argument, which is what turns ``f`` into ``1 - f``.
    scaled
        ``(E_b - E_a - mu) / T`` for every entry ``A[b, a]`` of the creation
        matrix, the transition energy in units of that channel's temperature.

    Returns
    -------
    numpy.ndarray
        Complex, shaped like ``scaled``.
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

    Parameters
    ----------
    branch, electron_hole, scaled
        As in :func:`vertex_weight`.
    temperature
        That channel's temperature, which is the Jacobian of the scaling: the
        derivative is taken in energy and ``scaled`` is in units of ``T``.

    Returns
    -------
    numpy.ndarray
        Complex, shaped like ``scaled``.
    """
    argument = electron_hole * scaled
    return (
        branch * PI * specfunc.diff_fermi(argument)
        + 1j * specfunc.phi_derivative(argument, 1)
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


def _creation_energies(system: System) -> np.ndarray:
    """``E_b - E_a`` for every entry ``A[b, a]``: the energy each creation takes.

    Defined on the whole matrix. Where no creation connects two states the
    amplitude is zero, so the weight built from this entry multiplies nothing.
    """
    return system.energies[:, None] - system.energies[None, :]


def _channel_block(
    blocks: dict[tuple[int, ...], np.ndarray],
    n_channels: int,
    channel: int,
    transfer: int,
    shape: tuple[int, int],
) -> np.ndarray:
    """The block moving ``transfer`` electrons in ``channel`` alone.

    Created as zeros of ``shape`` if absent. A two-vertex diagram has one line,
    so its transfer vector is nonzero in one channel at most.
    """
    key = [0] * n_channels
    key[channel] = transfer
    vector = tuple(key)
    if vector not in blocks:
        blocks[vector] = np.zeros(shape, dtype=complex)
    return blocks[vector]


def _weight_function(derivative: bool, temperature: float):
    """:func:`vertex_weight`, or its Laplace derivative, bound to a channel."""
    if not derivative:
        return lambda branch, line, scaled: vertex_weight(branch, line, scaled)
    warm = float(temperature)
    return lambda branch, line, scaled: vertex_weight_dz(branch, line, scaled, warm)


def coherence_source(
    system: System, basis: PairBasis, derivative: bool = False
) -> dict[tuple[int, ...], np.ndarray]:
    """``Sigma_dn``: the population-row, coherence-column block, per transfer.

    Built from the component formulas [explainer:eq:Wdn_e], [eq:Wdn_h] and
    [eq:Wdn_sameside] rather than as a slice of the operator expression
    [explainer:eq:firstoperator], because that expression dresses each
    amplitude at its own transition energy and this block needs the cut's. The
    two differ here by the sign of both principal values -- the bracket is
    conjugated -- because the column is the coherence, so the index the cut
    leaves untouched is the one the argument is built from, and the branch and
    the argument end up on opposite vertices.

    The difference is invisible everywhere a structural check can look. Both
    placements are trace preserving, both are Hermiticity preserving, and on
    this block the two agree on every real part -- so every golden-rule rate,
    the whole population block, and ``Sigma_nd`` itself are untouched. It shows up only
    through the coherence elimination, as ``Re{-i Sigma_dn G Sigma_nd}``: with
    ``Sigma_dn = A + iB`` and ``Sigma_nd = C + iD`` the correct combination is
    ``(AD + BC)/dE`` and the wrong one gives ``(AD - BC)/dE``. At zero
    interaction that error lies in the null direction of the stationary
    problem, so even an exact non-interacting reference cannot see it in a
    current [explainer:sec:orderleak]. Independent implementations agree on
    this placement to 1e-9 and disagree with the operator-slice version by
    percent once the system is interacting. ``W_nn`` needs the same placement, for
    the same reason [explainer:sec:cutplacement].

    ``derivative`` returns ``dSigma/dzeta`` at ``zeta = 0`` instead. Each entry
    is an amplitude product times a sum of weights and the amplitudes do not
    move with the Laplace variable, so the derivative is the same expression
    with :func:`vertex_weight_dz` in place of :func:`vertex_weight` -- at the
    same branch and the same cut argument. It has to be built here too: taking
    it from the operator expression would leave the block and its derivative in
    two different conventions.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    basis
        The full pair basis; the coherent columns are its entries from
        ``n_populations`` on.
    derivative
        Return ``dSigma/dzeta`` at ``zeta = 0`` instead of ``Sigma``.

    Returns
    -------
    dict
        One matrix per transfer vector, each ``(n_states, n_coherences)``.
    """
    pairs = np.asarray(basis.pairs[basis.n_populations :], dtype=int)
    n_states = system.n_states
    ket_of, bra_of = pairs[:, 0], pairs[:, 1]
    transition = _creation_energies(system)

    blocks: dict[tuple[int, ...], np.ndarray] = {}

    def target(channel: int, transfer: int) -> np.ndarray:
        return _channel_block(
            blocks,
            system.n_channels,
            channel,
            transfer,
            (n_states, len(pairs)),
        )

    for channel in range(system.n_channels):
        # The creation matrix vanishes between states no creation connects, so
        # every sum over a virtual state below runs over *all* states and the
        # unreachable ones drop out. A sandwich term therefore lands only on
        # rows one creation (electron) or one annihilation (hole) away from
        # the coherence, and a same-side term only on the row that shares an
        # index with it, with no test on the charges.
        amplitude = system.scaled_amplitudes[channel]
        scaled = (transition - system.mu[channel]) / float(system.temperature[channel])
        # The four vertex weights, at every creation transition at once.
        weight = _weight_function(derivative, system.temperature[channel])
        ket_electron = weight(+1, +1, scaled)
        bra_electron = weight(-1, +1, scaled)
        ket_hole = weight(+1, -1, scaled)
        bra_hole = weight(-1, -1, scaled)

        # Sandwich terms [explainer:eq:Wdn_e], [eq:Wdn_h]: the arithmetic mean
        # of the two Fermi functions and the difference of the two principal
        # values, which is what the two branch signs produce. Row ``r``,
        # column ``(k, b)``, ``u_xy = (E_x - E_y - mu) / T`` and ``Phi(s, eta; u)``
        # the vertex weight (its ``d/dzeta`` with ``derivative``):
        #
        #   electron  A[r, k] conj(A[r, b]) [Phi(+1, +1; u_rk) + Phi(-1, +1; u_rb)]
        #   hole      A[b, r] conj(A[k, r]) [Phi(-1, -1; u_br) + Phi(+1, -1; u_kr)]
        electron = (
            amplitude[:, ket_of]
            * np.conj(amplitude[:, bra_of])
            * (ket_electron[:, ket_of] + bra_electron[:, bra_of])
        )
        target(channel, +1)[...] += electron

        hole = (
            amplitude[bra_of, :].T
            * np.conj(amplitude[ket_of, :].T)
            * (bra_hole[bra_of, :].T + ket_hole[ket_of, :].T)
        )
        target(channel, -1)[...] += hole

        # Same-side terms [explainer:eq:Wdn_sameside]: both vertices on one
        # side of rho through a virtual state ``v``, so the charge returns and
        # nothing is transferred. They survive only on the row that shares an
        # index with the coherence, and the sum over ``v`` is a matrix product
        # because the creation matrix is zero where ``v`` is unreachable.
        # Written with the index sum each product performs, because that is the
        # only way to check one by reading:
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
        on_ket = (amplitude * ket_electron).T @ np.conj(amplitude) + (
            np.conj(amplitude) * ket_hole
        ) @ amplitude.T

        # The row a same-side term lands on is the coherence's own bra (resp.
        # ket), so each column contributes to exactly one row -- and to a
        # *different* one for the two families, since a coherence has ket != bra.
        same_side = target(channel, 0)
        column = np.arange(len(pairs))
        np.subtract.at(same_side, (bra_of, column), on_bra[ket_of, bra_of])
        np.subtract.at(same_side, (ket_of, column), on_ket[ket_of, bra_of])
    return blocks


def coherence_block(
    system: System,
    basis: PairBasis,
    retained: np.ndarray | None = None,
    derivative: bool = False,
) -> dict[tuple[int, ...], np.ndarray]:
    """``Sigma_nn``: both indices coherences, per transfer [explainer:eq:Wnn].

    Built in components for the same reason as :func:`coherence_source`: the
    weight belongs at the cut, and a cut stands as ``|m><n|`` with one index
    moved by the vertex that acted and one untouched, so its argument pairs one
    *row* index with one *column* index. The operator expression can only dress
    an amplitude at its own transition energy, which is the Born-Markov
    placement, and the intermediate state of a two-vertex diagram has its two
    indices in different sectors -- outside the ``(d, n)`` basis -- so no
    product of left- and right-multiplications on this basis can carry it.

    The two placements agree identically wherever the untouched index is a
    population label, which is why ``W_dd`` and ``W_nd`` need no correction, and
    differ by the splitting of the untouched pair otherwise. On a
    non-interacting model they agree everywhere, the transition energies and the
    couplings pairing up, so only an interacting fixture with split sectors can
    tell them apart [explainer:sec:cutplacement].

    The assembly is structure first. Sector selection and the Kronecker deltas
    leave this block far sparser than it looks -- under one percent of its
    entries carry anything at seven modes -- so the channel loop iterates over
    the groups that can be nonzero, sandwich terms over pairs of sectors one
    creation apart and same-side terms over the spectator index the pair never
    touches, and vectorises inside each group. With charge sectors a creation
    goes from ``N`` to ``N + 1``; with parity sectors it goes from each parity
    to the other, so both ordered pairs are visited. Filling the block densely
    instead costs a factor twenty at seven modes and grows as the fourth power
    of the state count.

    ``retained`` holds the basis positions of the coherences the reduction will
    keep as variables, splitting them into slow ``s`` and fast ``f``. The Schur
    complement reads ``ss``, ``sf`` and ``fs`` but never ``ff``, whose resolvent
    is the bare ``L_0`` [explainer:eq:K2], so passing it skips that slice -- and
    with no coherence retained, the whole block. Leave it ``None`` to build
    everything, which is what an exact reduction (``bare_resolvent=False``)
    needs.

    ``derivative`` returns ``dSigma/dzeta`` at ``zeta = 0`` instead, built as
    in :func:`coherence_source`.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    basis
        The full pair basis.
    retained
        Basis positions of the coherences the reduction keeps, as above.
        ``None`` builds every slice.
    derivative
        Return ``dSigma/dzeta`` at ``zeta = 0`` instead of ``Sigma``.

    Returns
    -------
    dict
        One matrix per transfer vector, each ``(n_coherences, n_coherences)``.
    """
    sectors = system.sectors
    labels = np.asarray(sectors.labels)
    pairs = np.asarray(basis.pairs[basis.n_populations :], dtype=int)
    ket_of, bra_of = pairs[:, 0], pairs[:, 1]
    n_coherences = len(pairs)
    transition = _creation_energies(system)

    # The nonzero structure, enumerated once. Sector selection makes this block
    # very sparse -- below one percent of its entries at seven modes -- so the
    # groups are what the channel loop iterates over, and the vectorisation
    # happens inside each group rather than across the whole block.
    states_in: dict[int, list[int]] = {}
    for state, label in enumerate(labels):
        states_in.setdefault(int(label), []).append(state)
    states_of = {
        label: np.array(members, dtype=int) for label, members in states_in.items()
    }
    empty = np.empty(0, dtype=int)

    sector_of = labels[ket_of]
    rows_in: dict[int, list[int]] = {}
    sharing_bra: dict[int, list[int]] = {}
    sharing_ket: dict[int, list[int]] = {}
    for row in range(n_coherences):
        rows_in.setdefault(int(sector_of[row]), []).append(row)
        sharing_bra.setdefault(int(bra_of[row]), []).append(row)
        sharing_ket.setdefault(int(ket_of[row]), []).append(row)
    rows_of = {k: np.array(v, dtype=int) for k, v in rows_in.items()}
    bra_groups = {k: np.array(v, dtype=int) for k, v in sharing_bra.items()}
    ket_groups = {k: np.array(v, dtype=int) for k, v in sharing_ket.items()}

    if retained is None:
        slow = None
    else:
        slow = np.zeros(n_coherences, dtype=bool)
        slow[np.asarray(retained, dtype=int) - basis.n_populations] = True
        if not slow.any():
            # Every coherence is eliminated against a bare resolvent, so no
            # entry of this block is ever read. The caller zeroes the slice.
            return {}

    def split(group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(slow, fast)`` members of a group of coherence positions."""
        if slow is None:
            return group, empty
        marked = slow[group]
        return group[marked], group[~marked]

    blocks: dict[tuple[int, ...], np.ndarray] = {}

    def target(channel: int, transfer: int) -> np.ndarray:
        return _channel_block(
            blocks,
            system.n_channels,
            channel,
            transfer,
            (n_coherences, n_coherences),
        )

    for channel in range(system.n_channels):
        amplitude = system.scaled_amplitudes[channel]
        conjugate = np.conj(amplitude)
        scaled = (transition - system.mu[channel]) / float(system.temperature[channel])
        # Named by branch, not by side: the branch follows the vertex that acted
        # first and the argument follows the cut, and here those differ.
        weight = _weight_function(derivative, system.temperature[channel])
        electron_minus = weight(-1, +1, scaled)
        electron_plus = weight(+1, +1, scaled)
        hole_minus = weight(-1, -1, scaled)
        hole_plus = weight(+1, -1, scaled)

        # Sandwich terms. Nonzero only between coherences of sectors one
        # creation apart, so the loop is over those sector pairs and every
        # entry it writes is one the sector test would have kept. The ket
        # vertex moves a' -> a against the untouched bra b', the bra vertex
        # b' -> b against the untouched ket a'. With ``(a, b)`` one creation
        # above ``(a', b')`` and ``u_xy``, ``Phi`` as in coherence_source:
        #
        #   electron  [(a b), (a' b')] += A[a, a'] conj(A[b, b'])
        #                                 [Phi(-1, +1; u_ab') + Phi(+1, +1; u_ba')]
        #   hole      [(a' b'), (a b)] += conj(A[a, a']) A[b, b']
        #                                 [Phi(-1, -1; u_ba') + Phi(+1, -1; u_ab')]
        def sandwich(rows: np.ndarray, columns: np.ndarray) -> None:
            """Write the one entry pattern both families share on this pair."""
            if rows.size == 0 or columns.size == 0:
                return
            a, b = ket_of[rows], bra_of[rows]
            ap, bp = ket_of[columns], bra_of[columns]
            ket_ket, bra_bra = np.ix_(a, ap), np.ix_(b, bp)
            ket_bra, bra_ket = np.ix_(a, bp), np.ix_(b, ap)
            target(channel, +1)[np.ix_(rows, columns)] += (
                amplitude[ket_ket]
                * conjugate[bra_bra]
                * (electron_minus[ket_bra] + electron_plus[bra_ket])
            )
            target(channel, -1)[np.ix_(columns, rows)] += (
                conjugate[ket_ket].T
                * amplitude[bra_bra].T
                * (hole_minus[bra_ket].T + hole_plus[ket_bra].T)
            )

        for sector, columns in rows_of.items():
            rows = rows_of.get(sectors.above(sector))
            if rows is None:
                continue
            if slow is None:
                sandwich(rows, columns)
                continue
            # Everything but ``ff``: the slow rows against every column, then
            # the fast rows against the slow columns alone.
            slow_rows, fast_rows = split(rows)
            slow_columns, _ = split(columns)
            sandwich(slow_rows, columns)
            sandwich(fast_rows, slow_columns)

        # Same-side terms. Both vertices act on one side through a virtual
        # state, so the sector returns and the cut stands against the index
        # the pair never touches. Nonzero only where row and column share that
        # index, which groups the block by spectator: at fixed spectator the
        # sum over the virtual state is one small matrix product per family,
        # over the sectors one creation (electron) and one annihilation (hole)
        # away alone.
        same_side = target(channel, 0)

        def pair_sum(rows, columns, moving_of, minus, plus, above, below, spectator):
            """One spectator's contraction, for a chosen row and column set."""
            row_moving, column_moving = moving_of[rows], moving_of[columns]
            up_rows, up_columns = (
                np.ix_(above, row_moving),
                np.ix_(above, column_moving),
            )
            down_rows = np.ix_(row_moving, below)
            down_columns = np.ix_(column_moving, below)
            return (
                conjugate[up_rows] * minus[above, spectator][:, None]
            ).T @ amplitude[up_columns] + (
                amplitude[down_rows] * plus[spectator, below][None, :]
            ) @ conjugate[down_columns].T

        for sector, members in states_of.items():
            above = states_of.get(sectors.above(sector), empty)
            below = states_of.get(sectors.below(sector), empty)
            for spectator in members:
                for groups, moving_of, minus, plus, transpose in (
                    (bra_groups, ket_of, electron_minus, hole_minus, False),
                    (ket_groups, bra_of, electron_plus, hole_plus, True),
                ):
                    group = groups.get(int(spectator))
                    if group is None or sector_of[group[0]] != sector:
                        continue
                    if slow is None:
                        pieces = ((group, group),)
                    else:
                        # Everything but ``ff``, as above.
                        slow_members, fast_members = split(group)
                        pieces = ((slow_members, group), (fast_members, slow_members))
                    for rows, columns in pieces:
                        if rows.size == 0 or columns.size == 0:
                            continue
                        # The second family is built column-major, so its rows
                        # and columns swap before the transpose puts them back.
                        first, second = (
                            (columns, rows) if transpose else (rows, columns)
                        )
                        value = pair_sum(
                            first,
                            second,
                            moving_of,
                            minus,
                            plus,
                            above,
                            below,
                            spectator,
                        )
                        if transpose:
                            value = value.T
                        same_side[np.ix_(rows, columns)] -= value
    return blocks


def _compose(
    basis: PairBasis,
    population_columns: dict[tuple[int, ...], np.ndarray],
    source: dict[tuple[int, ...], np.ndarray],
    block: dict[tuple[int, ...], np.ndarray],
) -> dict[tuple[int, ...], np.ndarray]:
    """One matrix per transfer, laid out from three disjoint slices.

    ``population_columns`` is ``(size, n_populations)`` and covers ``dd`` and
    ``nd``; ``source`` is ``dn`` and ``block`` is ``nn``. A transfer missing
    from a source contributes nothing to that slice: ``nn`` is absent entirely
    when every coherence is eliminated, and the slice is then zero, which is
    what the bare resolvent expects.
    """
    composed: dict[tuple[int, ...], np.ndarray] = {}
    populations, coherences = basis.populations, basis.coherences
    for key in set(population_columns) | set(source) | set(block):
        full = np.zeros((basis.size, basis.size), dtype=complex)
        if key in population_columns:
            full[:, populations] = population_columns[key]
        if key in source:
            full[populations, coherences] = source[key]
        if key in block:
            full[coherences, coherences] = block[key]
        composed[key] = full
    return composed


def first_order_kernel(
    system: System,
    basis: PairBasis | None = None,
    retained: np.ndarray | None = None,
    placement: str = "cut",
    line_energy: bool = False,
    lead_resolved: bool = False,
    energy_counting: bool = False,
) -> Kernel:
    """The complete two-vertex kernel, transfer resolved, on the pair basis.

    Assembled from three sources into three disjoint slices, so nothing is
    computed to be overwritten. The operator expression below supplies the
    columns whose density-matrix element is a population -- ``dd`` and ``nd``,
    where dressing an amplitude at its own transition energy is the cut's
    energy too. The coherent columns are the two blocks it cannot carry, and
    :func:`coherence_source` and :func:`coherence_block` build them at the cut,
    for the kernel and for its Laplace derivative alike
    [explainer:sec:cutplacement].

    Every channel may carry its own temperature: each vertex reads its own
    lead's Fermi function and nothing here couples two channels, so unequal
    lead temperatures cost nothing at this order and need no approximation.

    ``placement`` chooses where a coherent column reads its Fermi weight, and
    the two choices are different kernels rather than one being an error
    [explainer:sec:cutplacement]:

    ``"cut"``
        the default, and real-time diagrammatics. The coherent columns come
        from :func:`coherence_source` and :func:`coherence_block`, built at the
        cut's energy.
    ``"vertex"``
        Bloch--Redfield. The operator expression is asked for every column
        instead of only the population ones, so each amplitude is dressed at
        its own transition energy throughout and no cut-built block is laid in.

    They agree exactly wherever the index the cut leaves untouched is a
    population label -- which is ``dd`` and ``nd``, and is the whole kernel
    when no same-sector pair is split -- and differ by that pair's splitting
    otherwise.

    Parameters
    ----------
    system
        The eigensystem and its channels. Each channel supplies its own
        ``mu`` and ``temperature``.
    basis
        The pair basis to build on. ``None`` builds the full one from the
        system's sectors; passing a population-only basis restricts the kernel
        to ``dd``.
    retained
        Basis positions of the coherences the reduction will keep, used to
        decide which coherence-indexed blocks are worth building. ``None``
        builds all of them. Ignored at the vertex placement, which has no
        separately built coherent columns.
    placement
        ``"cut"`` or ``"vertex"``; see above. Anything else raises
        ``ValueError``.
    line_energy
        Multiply each dressed vertex weight by that vertex's own transition
        energy, giving the **counting** kernel whose signed moment is the
        vertex placement's energy current
        (:func:`~qmeqng.observables.line_energy_current`) rather than a
        generator. Requires ``placement="vertex"``; the cut placement's energy
        weight is the pair-energy difference applied to the ordinary kernel,
        not a second kernel. The Laplace derivatives are left empty, since the
        noise would need the line's second moment as well.
    energy_counting
        Also assemble the device-energy counting field. At one line both vertices
        belong to the same channel, so the phase of every entry is the
        pair-energy difference ``eps_i - eps_j`` [explainer:eq:deviceenergytilt].
    lead_resolved
        Also retain the physical kernel from each channel separately. This is
        needed only by the stationary second-order energy-current identity and
        is off by default to avoid one extra dense matrix per channel.

    Returns
    -------
    Kernel
        Transfer-resolved blocks on ``basis``, with ``blocks[q]`` the part
        moving charge ``q`` per channel and ``derivatives`` holding
        ``dK_q/dzeta``, ``zeta = i z`` (empty when ``line_energy``).

    Raises
    ------
    ValueError
        If ``placement`` is not one of the two names, or if ``line_energy`` is
        asked for at the cut placement.
    """
    if placement not in ("cut", "vertex"):
        raise ValueError(f"placement must be 'cut' or 'vertex', not {placement!r}")
    if line_energy and placement != "vertex":
        raise ValueError(
            "line_energy is the vertex placement's energy weight. At the cut "
            "the line is pinned by the flanking resolvents instead, and its "
            "weight is the pair-energy difference of "
            "[explainer:eq:heatfirstweight], which observables.energy_current "
            "applies to the ordinary kernel."
        )
    if basis is None:
        basis = PairBasis.from_sectors(system.sectors)

    transition = _creation_energies(system)

    # Which columns this expression is asked for. At the cut placement it is
    # only the population ones, because those are the columns where dressing an
    # amplitude at its own transition energy *is* the cut's energy; the
    # coherent ones are laid in below. At the vertex placement it is all of
    # them, which is what makes that kernel Bloch--Redfield.
    sources = basis.populations if placement == "cut" else slice(0, basis.size)

    blocks: dict[tuple[int, ...], np.ndarray] = {}
    derivatives: dict[tuple[int, ...], np.ndarray] = {}

    def accumulate(transfer: int, channel: int, value: np.ndarray, *, dz: bool) -> None:
        key = [0] * system.n_channels
        key[channel] = transfer
        target = derivatives if dz else blocks
        vector = tuple(key)
        target[vector] = target.get(vector, 0.0) + value

    for channel in range(system.n_channels):
        amplitude = system.scaled_amplitudes[channel]
        temperature = float(system.temperature[channel])
        scaled = (transition - system.mu[channel]) / temperature
        conjugate = np.conj(amplitude).T

        for electron_hole, transfer in ((+1, +1), (-1, -1)):
            # A line-energy kernel is a counting object rather than a
            # generator: no Laplace derivative belongs on it, because the
            # non-Markovian term of the noise formula would need the second
            # moment as well and that is the open work of [explainer:sec:heat].
            for dz in (False,) if line_energy else (False, True):
                if dz:
                    ket = vertex_weight_dz(+1, electron_hole, scaled, temperature)
                    bra = vertex_weight_dz(-1, electron_hole, scaled, temperature)
                else:
                    ket = vertex_weight(+1, electron_hole, scaled)
                    bra = vertex_weight(-1, electron_hole, scaled)
                if line_energy:
                    # The whole vertex weight rides at one energy -- the delta
                    # pins the line there and the principal value is expanded
                    # about it -- so the first moment is that energy times the
                    # same weight. Polynomial division leaves a constant
                    # ``int f`` beside it [explainer:eq:mom1], carrying the
                    # bandwidth; it is branch-odd, cancels between the ket and
                    # bra factors of a term, and is why this is cutoff free.
                    # The assembled statement is
                    # [explainer:eq:heatvertexweight].
                    ket = transition * ket
                    bra = transition * bra
                # Each sandwich term is paired with the anticommutator half
                # built from the *same* two factors, M = R L. Trace
                # preservation only constrains the sum M + N, so a mismatched
                # pairing still conserves probability: the pairing is fixed by
                # an exact reference, not by a structural check. With
                # Xi = row_factor (s = -1) and Xi' = column_factor (s = +1):
                # moving = Xi rho V' + V rho Xi', decaying = -(V' Xi rho + rho Xi' V).
                if electron_hole == +1:
                    # Electron line: V = A raises the device charge and carries the
                    # transfer. The s = -1 branch weight (``bra``, a branch label
                    # here, not an index side) rides on the row factor.
                    row_factor = _dressed(amplitude, bra)
                    column_factor = _dressed_dagger(amplitude, ket)
                    moving = basis.superoperator(
                        row_factor, conjugate, sources
                    ) + basis.superoperator(amplitude, column_factor, sources)
                    decaying = -(
                        basis.left_multiply(conjugate @ row_factor, sources)
                        + basis.right_multiply(column_factor @ amplitude, sources)
                    )
                else:
                    # Hole line: the same four terms with V = A^dag.
                    row_factor = _dressed_dagger(amplitude, bra)
                    column_factor = _dressed(amplitude, ket)
                    moving = basis.superoperator(
                        row_factor, amplitude, sources
                    ) + basis.superoperator(conjugate, column_factor, sources)
                    decaying = -(
                        basis.left_multiply(amplitude @ row_factor, sources)
                        + basis.right_multiply(column_factor @ conjugate, sources)
                    )
                accumulate(transfer, channel, moving, dz=dz)
                accumulate(0, channel, decaying, dz=dz)

    if basis.n_coherences and placement == "cut":
        blocks = _compose(
            basis,
            blocks,
            coherence_source(system, basis),
            coherence_block(system, basis, retained),
        )
        derivatives = _compose(
            basis,
            derivatives,
            coherence_source(system, basis, derivative=True),
            coherence_block(system, basis, retained, derivative=True),
        )

    # The transfer-zero block holds same-side terms from every channel and
    # cannot be split after assembly, so the per-channel views re-evaluate
    # this inexpensive kernel with one channel's amplitudes at a time, which
    # keeps the coherence builders single-purpose.
    per_channel = []
    if lead_resolved or energy_counting:
        for channel in range(system.n_channels):
            amplitudes = np.zeros_like(system.amplitudes)
            amplitudes[channel] = system.amplitudes[channel]
            per_channel.append(
                first_order_kernel(
                    replace(system, amplitudes=amplitudes),
                    basis,
                    retained,
                    placement=placement,
                    line_energy=line_energy,
                )
            )

    lead_blocks = None
    if lead_resolved:
        lead_blocks = np.zeros(
            (system.n_channels, basis.size, basis.size), dtype=complex
        )
        for channel, isolated in enumerate(per_channel):
            lead_blocks[channel] = isolated.total

    energy_moments = None
    if energy_counting:
        energy_moments = EnergyMoments.zeros(system.n_channels, basis.size)
        pair = 0.5 * (
            system.energies[basis.pairs[:, 0]] + system.energies[basis.pairs[:, 1]]
        )
        difference = pair[:, None] - pair[None, :]
        # phi_c = eps_i - eps_j on entry i <- j of channel c's own kernel K^c:
        # first += phi K^c_q, charge_energy[c, c] += q_c phi K^c_q,
        # second[c, c] += phi^2 K^c_q, first_dz += phi dK^c_q/dzeta.
        for channel, isolated in enumerate(per_channel):
            for transfer, block in isolated.blocks.items():
                weighted = block * difference
                energy_moments.first[channel] += weighted
                energy_moments.charge_energy[channel, channel] += (
                    transfer[channel] * weighted
                )
                energy_moments.second[channel, channel] += weighted * difference
            for block in isolated.derivatives.values():
                energy_moments.first_dz[channel] += block * difference

    return Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=derivatives,
        n_channels=system.n_channels,
        lead_blocks=lead_blocks,
        energy_moments=energy_moments,
    )


# Pairs split by more than this many largest escape rates are left out of the
# estimate: a coherence driven at rate ~Gamma and detuned by dE settles at
# ~Gamma/dE of the populations, below any threshold worth reading.
_WEIGHT_REACH = 50.0

# Splittings below this, relative to the energy scale, are an exact degeneracy.
_EXACT_DEGENERACY = 256.0 * float(np.finfo(float).eps)


def dropped_coherence_weight(
    system: System,
    rates: np.ndarray,
    kept: np.ndarray,
) -> tuple[int, float]:
    """How large the coherences a closure drops would be, had they been kept.

    First-order RTD drops same-sector coherences outside its retained set,
    and the secular generator drops those between split states. Both closures
    assume the discarded coherences stay small. This measures that directly: the first-order kernel is solved
    with the dropped coherences near degeneracy *kept*, and the largest of them
    is reported relative to the largest population. That is zero for a
    coherence nothing drives, such as the spin coherence of a spin-conserving
    model, which a splitting alone would flag; of order ``Gamma / dE`` for a
    driven pair far from degeneracy; and of order one for a driven degenerate
    pair, where dropping it changes the answer outright. If keeping them leaves
    the stationary state non-unique, the weight is ``inf``: the closure has
    hidden a conserved quantity by discarding the coherence that shows it.

    Only coherences split by less than ``_WEIGHT_REACH`` times the largest
    escape rate, and driven by some channel, are built, so a model without near
    degeneracies pays nothing. If one of them is exactly degenerate, every
    coherence is kept instead, because a subset can break the symmetry that
    would reveal the non-unique state.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    rates
        ``(n_states,)`` escape rates.
    kept
        Positions, in ``PairBasis.from_sectors(system.sectors)``, of the
        coherences the closure keeps; every other coherence is dropped.

    Returns
    -------
    tuple
        ``(n_dropped, w)``.
    """
    basis = PairBasis.from_sectors(system.sectors)
    n_populations = basis.n_populations
    coherences = np.arange(n_populations, basis.size)
    dropped = np.setdiff1d(coherences, np.asarray(kept, dtype=int))
    rates = np.asarray(rates, dtype=float)
    largest = float(rates.max(initial=0.0))
    if dropped.size == 0 or largest == 0.0:
        return int(dropped.size), 0.0
    first, second = basis.pairs[dropped, 0], basis.pairs[dropped, 1]
    energies = system.energies
    near = np.abs(energies[first] - energies[second]) < _WEIGHT_REACH * largest
    # A coherence (a, b) is driven only if some channel connects a and b to a
    # common state k: one creation away, (C^dag C)_{ab}, or one annihilation
    # away, (C C^dag)_{ab}. The two routes carry different Fermi weights in the
    # kernel, so each is kept apart, and the modulus is taken per channel: two
    # routes, or two leads, can cancel in a plain sum exactly when the
    # coherence matters.
    creation = system.amplitudes
    overlap = np.abs(np.einsum("cka,ckb->cab", np.conj(creation), creation)).sum(
        axis=0
    ) + np.abs(np.einsum("cak,cbk->cab", creation, np.conj(creation))).sum(axis=0)
    scale = max(float(overlap.max(initial=0.0)), np.finfo(float).tiny)
    driven = overlap[first, second] > 1e-12 * scale
    candidates = dropped[near & driven]
    if candidates.size == 0:
        return int(dropped.size), 0.0
    # At an exact degeneracy the closure's answer rests on an arbitrary basis,
    # and a conserved quantity hidden there shows only when every coherence is
    # kept -- a subset breaks the symmetry that would make the state non-unique.
    exact = np.abs(
        energies[basis.pairs[candidates, 0]] - energies[basis.pairs[candidates, 1]]
    )
    if np.any(exact <= _EXACT_DEGENERACY * max(float(np.abs(energies).max()), 1.0)):
        candidates = coherences
    subset = np.concatenate([np.arange(n_populations), candidates])
    generator = (
        first_order_kernel(system, basis, candidates).total
        + basis.free_liouvillian(energies)
    )[np.ix_(subset, subset)]
    trace = np.zeros(subset.size)
    trace[:n_populations] = 1.0
    try:
        state = stationary_state(generator, trace)
    except StationaryStateError:
        return int(dropped.size), float("inf")
    populations = np.abs(state[:n_populations])
    return int(dropped.size), float(
        np.abs(state[n_populations:]).max() / populations.max()
    )
