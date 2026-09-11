"""The four-vertex population kernel, assembled over a diagram table.

The families come from :mod:`qmeqng.rtd.diagrams`, which derives them from the
rules; this module turns each family into rows of a table -- one row per
``(initial state, intermediate states, channel pair)`` -- evaluates the closed
forms over whole columns, and scatters the results into
:class:`~qmeqng.kernel.Kernel` blocks.

## What one row is worth

A row's diagram value is [explainer:eq:diagramvalue]

    v = 2 Re{ s A (pi/T) J(p_2; x, g, y) }

with ``s = (-1)^crossings`` the fermionic sign, ``A`` the product of the four
vertex amplitudes, ``J`` the nested or crossed closed form, and ``x, g, y`` the
three cut arguments. ``J`` is real, so only ``Re A`` survives: the imaginary
part cancels against the index-inverted diagram, which is what the factor of two
stands for.

## Where z enters, and why the derivative is imaginary

Each cut resolvent is ``1 / (z + i[dE_cut + sum eta omega])``. Factoring out the
``i`` shows that ``z`` shifts every cut energy by ``-i z``, so in the
dimensionless arguments the shift is ``-i z / T`` -- **uniform across all three
cuts**, which is exactly the tangent direction ``integrals.direct_with_shift``
seeds. Pairing the diagram with its index-inverted partner, whose Laplace
argument is ``-z*``, gives

    dv/dz = 2 i Im{ A dJ/dz } = -(2 i pi / T^2) s Re{A} dJhat/d delta

so the second-order contribution to ``dK/dz`` is **purely imaginary**. That is a
structural property worth asserting rather than discovering: a real part in it
means the orientation of the Laplace derivative has been taken as ``d/dz``
where the kernel wanted ``-i d/dz``, which is one of the three convention errors
this lineage has actually shipped (AGENTS.md, E7).

## Insertion

One value fills four kernel entries [explainer:eq:fourpartners]. The first
vertex's branch selects the **column** from the two states it joins, ``i`` for
``p_1 = +1`` and ``nu_1`` for ``p_1 = -1``; the last vertex's branch selects the
**row** from the two states *it* joins, and supplies the sign, ``+1`` for
``lambda_+`` and ``-1`` for ``lambda_-``. The alternating signs make every column
sum to zero identically -- no normalisation step, and a missing diagram shows up
immediately [explainer:eq:W2insert].

Which named states ``lambda_+`` and ``lambda_-`` are is *not* universal; it
depends on the branch word, and the note tabulates twelve cases. Here it is
derived, in ``DiagramFamily``, and the derivation reproduces all twelve.

Each of the four entries carries its own transfer vector, because flipping an
outer branch changes whether that line's two ends sit on the same side of the
density matrix, and hence whether it completed a transfer [explainer:eq:linetransfer].

## Order counting, and where it stops holding

Only the population-to-population block is assembled here. The argument for
that is the population-only one: with *every* same-charge coherence eliminated,
``Sigma_dn`` and ``Sigma_nd`` are needed at two vertices only -- their product
already costs ``Gamma^2`` -- and ``Sigma_nn`` sits inside the coherence
resolvent, where it costs a further power of ``Gamma`` and first appears at
``Gamma^3`` [explainer:eq:K2].

**That argument does not cover partial elimination, which is this package's
default.** It rests on the coherence resolvent having scale ``1/|E_a - E_b|``
with ``|E_a - E_b| >> Gamma``, and the retention criterion of
:mod:`qmeqng.reduce` *defines* the retained (slow) coherences as the ones for
which that is false. On the retained space ``d + s`` the generator is uniformly
``O(Gamma)``, so its pseudo-inverse is ``O(1/Gamma)`` in the ``ss`` block too,
and consistency at ``Gamma^2`` there needs ``Sigma^(2)_ds``, ``Sigma^(2)_sd``
and ``Sigma^(2)_ss`` -- four-vertex diagrams whose outer labels are coherences
rather than populations, which the insertion rule below does not cover. The
note states this explicitly [explainer:sec:partial]; this module does not yet
implement it, and ``ROADMAP.md`` WP5 owns the gap.

What *is* already right is the two-vertex ``Sigma^(1)_ss``: the first-order
kernel is built on the whole pair basis, and the reduction takes the retained
block out of it, so a retained coherence keeps its first-order self-energy --
the broadening that cuts off the near-degenerate divergence. Eliminating it
would leave the slow block with no damping at all.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from ..kernel import Kernel, PairBasis
from ..system import System
from . import diagrams, integrals, pole_integrals

# Amplitude products below this are dropped. It is a convergence parameter, not
# a convention: `tests/test_rtd_second_order.py` asserts that lowering it does
# not move an observable. The scale is the fourth power of an amplitude against
# the temperature squared, which is what the integrals divide by.
AMPLITUDE_FLOOR_SCALE = 1.0e-20

# Rows evaluated in one call to the closed forms. The whole point of the table
# is that this is large; see AGENTS.md on where the time goes.
OUTER_BRANCHES = ((+1, +1), (+1, -1), (-1, +1), (-1, -1))

# An imaginary part of the amplitude product this small, relative to the largest
# modulus, is roundoff from diagonalising a real Hamiltonian rather than a
# physical phase. Below it the pole expansion is skipped entirely, which is what
# makes a real-amplitude current cheap; the term it drops is proportionally as
# small as the threshold, so no observable can notice.
IMAGINARY_AMPLITUDE_FLOOR = 1.0e-14


@dataclass(frozen=True)
class DiagramRows:
    """One family's rows for one channel assignment, as parallel arrays."""

    family: diagrams.DiagramFamily
    channels: tuple[int, ...]
    states: np.ndarray          # (n_labels, n_rows) state index per label
    amplitude_real: np.ndarray  # (n_rows,) Re of the vertex product
    amplitude_imag: np.ndarray  # (n_rows,) Im of it; nonzero only with phases
    branch_middle: np.ndarray   # (n_rows,) p_2, broadcast for the integrals
    x: np.ndarray               # dimensionless cut arguments
    g: np.ndarray
    y: np.ndarray
    cut_energies: np.ndarray    # (3, n_rows) raw cut energies
    signed_mu: np.ndarray       # (2, n_rows) each line's mu times its eta

    @property
    def size(self) -> int:
        return int(self.amplitude_real.size)


def _label_states(
    family: diagrams.DiagramFamily,
    sectors: dict[int, np.ndarray],
    initial_charge: int,
) -> list[np.ndarray] | None:
    """State index arrays for every label, or ``None`` if a sector is empty."""
    result = []
    for offset in family.label_charge:
        states = sectors.get(initial_charge + offset)
        if states is None or states.size == 0:
            return None
        result.append(states)
    return result


def _rows_for(
    family: diagrams.DiagramFamily,
    system: System,
    channels: tuple[int, ...],
    sectors: dict[int, np.ndarray],
    amplitude_floor: float,
    pinned: dict[int, int] | None = None,
) -> DiagramRows | None:
    """Build one family's table rows for one channel assignment.

    ``pinned`` fixes some labels to a single state instead of summing them over
    their whole charge sector. The coherence-indexed blocks use it to pin their
    *outer* labels to the pairs the reduction is actually going to retain,
    which is the difference between summing over every same-charge pair and
    over the handful that survive -- two orders of magnitude on a four-mode
    device.
    """
    amplitudes = system.scaled_amplitudes
    energies = system.energies
    temperature = float(system.temperature[0])

    grids: list[np.ndarray] = []
    for charge in sorted(sectors):
        label_states = _label_states(family, sectors, charge)
        if label_states is None:
            continue
        if pinned:
            # A pinned label contributes one state, not its whole sector -- and
            # only if that state lives in the sector this initial charge puts
            # the label in. Otherwise this charge contributes nothing at all.
            consistent = True
            label_states = list(label_states)
            for label, state in pinned.items():
                if state not in label_states[label]:
                    consistent = False
                    break
                label_states[label] = np.array([state])
            if not consistent:
                continue
        mesh = np.meshgrid(*label_states, indexing="ij")
        grids.append(np.stack([block.ravel() for block in mesh]))
    if not grids:
        return None
    states = np.concatenate(grids, axis=1)

    # Rule 4 of diagrams.py: t where eta = +1, its conjugate where eta = -1,
    # indexed at the transition's (upper, lower) labels.
    product_amplitude = np.ones(states.shape[1], dtype=complex)
    for vertex in range(family.n_vertices):
        upper, lower = family.transition(vertex)
        channel = channels[family.line_of_vertex[vertex]]
        factor = amplitudes[channel][states[upper], states[lower]]
        if family.electron_hole[vertex] < 0:
            factor = np.conj(factor)
        product_amplitude = product_amplitude * factor

    keep = np.abs(product_amplitude) > amplitude_floor
    if not keep.any():
        return None
    states = states[:, keep]
    product_amplitude = product_amplitude[keep]

    # Rule 2: the cut energy is E_ket - E_bra for the pair standing at that cut.
    cut_energies = np.stack([
        energies[states[family.ket_label[cut]]]
        - energies[states[family.bra_label[cut]]]
        for cut in range(1, family.n_vertices)
    ])
    # The chemical-potential offset puts each line on its own lead's Fermi
    # surface; the signs are which lines cross which cut.
    signs = family.cut_mu_signs(len(channels))
    potentials = np.array([system.mu[channel] for channel in channels])
    offsets = signs @ potentials
    arguments = (cut_energies - offsets[:, None]) / temperature
    # Each line's chemical potential carrying its own electron-hole sign, which
    # is what the pole expansion takes. The sign is the eta of the line's
    # earlier vertex, the same one the cut offsets use.
    line_mu = np.array([
        family.electron_hole[family.matching[line][0]] * potentials[line]
        for line in range(len(family.matching))
    ])

    return DiagramRows(
        family=family,
        channels=channels,
        states=states,
        amplitude_real=np.real(product_amplitude),
        amplitude_imag=np.imag(product_amplitude),
        branch_middle=np.full(states.shape[1], float(family.branch[1])),
        y=arguments[0],
        g=arguments[1],
        x=arguments[2],
        cut_energies=cut_energies,
        signed_mu=np.broadcast_to(
            line_mu[:, None], (len(line_mu), states.shape[1])
        ).copy(),
    )


def _evaluate(rows: Sequence[DiagramRows], temperature: float, counting: bool):
    """Evaluate every row's diagram value and Laplace derivative.

    A diagram enters the kernel as ``2 Re{s A J}``, so with ``J = Re J + i Im J``

        value = 2 s [ Re(A) Re(J) - Im(A) Im(J) ]
        dvalue/dz = -2i s [ Re(A) d(Im J)/dE + Im(A) d(Re J)/dE ]

    ``Re J`` is the cutoff-free closed form; ``Im J`` needs the pole expansion.
    Two consequences for what gets computed:

    * ``Im(A)`` vanishes identically for real tunnelling amplitudes, so the
      current-only path with real amplitudes never touches the pole expansion --
      which is ~80% of a second-order point.
    * the derivative needs ``d(Im J)/dE`` whatever the amplitudes are, so
      counting always pays for it. Asking for counting when you only want a
      current is the one expensive mistake available here, and
      ``counting=False`` is how not to make it.
    """
    values: list[np.ndarray] = []
    derivatives: list[np.ndarray] = []
    for topology, closed_form, closed_form_with_shift, exchange in (
        (diagrams.DIRECT, integrals.direct, integrals.direct_with_shift, False),
        (diagrams.EXCHANGE, integrals.exchange, integrals.exchange_with_shift, True),
    ):
        selected = [row for row in rows if row.family.topology == topology]
        if not selected:
            values.append(np.zeros(0))
            derivatives.append(np.zeros(0))
            continue

        def stack(name):
            return np.concatenate([getattr(row, name) for row in selected])

        branch = stack("branch_middle")
        x, g, y = stack("x"), stack("g"), stack("y")
        signs = np.concatenate([
            np.full(row.size, float(row.family.sign)) for row in selected
        ])
        real = stack("amplitude_real")
        imaginary = stack("amplitude_imag")
        energies = np.concatenate(
            [row.cut_energies for row in selected], axis=1
        )
        line_mu = np.concatenate([row.signed_mu for row in selected], axis=1)
        scale = math.pi / temperature

        magnitude = np.abs(real).max(initial=0.0)
        phased = np.abs(imaginary).max(initial=0.0) > (
            IMAGINARY_AMPLITUDE_FLOOR * max(magnitude, np.finfo(float).tiny)
        )
        if not phased:
            # Roundoff, not physics: drop it so the product below is exactly
            # the real-amplitude expression.
            imaginary = np.zeros_like(imaginary)
        needs_poles = counting or phased
        if counting:
            closed, closed_shift = closed_form_with_shift(branch, x, g, y)
            pole, pole_shift = pole_integrals.imaginary_part_with_shift(
                exchange, branch, energies[0], energies[1], energies[2],
                temperature, line_mu[0], line_mu[1],
            )
        else:
            closed = closed_form(branch, x, g, y)
            closed_shift = None
            pole = (
                pole_integrals.imaginary_part(
                    exchange, branch, energies[0], energies[1], energies[2],
                    temperature, line_mu[0], line_mu[1],
                )
                if needs_poles
                else np.zeros_like(closed)
            )
            pole_shift = None

        values.append(
            2.0 * signs * (real * scale * closed - imaginary * pole)
        )
        if counting:
            derivatives.append(
                -2.0j * signs * (
                    real * pole_shift
                    + imaginary * scale * closed_shift / temperature
                )
            )
        else:
            derivatives.append(np.zeros_like(values[-1]))
    return values, derivatives


def population_block(
    system: System,
    basis: PairBasis,
    *,
    counting: bool = True,
    amplitude_floor: float,
    temperature: float,
) -> tuple[dict, dict]:
    """``Sigma^(2)_dd``: four vertices, a population in and a population out.

    Every diagram here starts on a population -- both density-matrix indices
    the same state -- wanders through up to three intermediate labels as the
    four vertices move one index at a time, and is required to land on a
    population again. That last requirement is what makes this the ``dd`` block
    and is imposed by the enumeration in :mod:`qmeqng.rtd.diagrams`, whose
    families all close onto a population [explainer:sec:W2def].

    Returns ``(values, derivatives)``, each keyed by transfer vector.
    """
    sectors = system.charge_sectors
    rows: list[DiagramRows] = []
    for family in diagrams.families(2):
        for channels in product(range(system.n_channels), repeat=2):
            built = _rows_for(
                family, system, channels, sectors, amplitude_floor
            )
            if built is not None:
                rows.append(built)

    values, derivatives = _evaluate(rows, temperature, counting)

    blocks: dict[tuple[int, ...], np.ndarray] = {}
    derivative_blocks: dict[tuple[int, ...], np.ndarray] = {}
    size = basis.size

    def target(store: dict, transfer: tuple[int, ...]) -> np.ndarray:
        if transfer not in store:
            store[transfer] = np.zeros((size, size), dtype=complex)
        return store[transfer]

    offsets = {diagrams.DIRECT: 0, diagrams.EXCHANGE: 0}
    grouped = {
        diagrams.DIRECT: [row for row in rows if row.family.topology == diagrams.DIRECT],
        diagrams.EXCHANGE: [
            row for row in rows if row.family.topology == diagrams.EXCHANGE
        ],
    }
    slot = {diagrams.DIRECT: 0, diagrams.EXCHANGE: 1}

    for topology, selected in grouped.items():
        value_block = values[slot[topology]]
        derivative_block = derivatives[slot[topology]]
        for row in selected:
            start = offsets[topology]
            stop = start + row.size
            offsets[topology] = stop
            value = value_block[start:stop]
            derivative = derivative_block[start:stop]
            family = row.family
            for outer in OUTER_BRANCHES:
                first_branch, last_branch = outer
                column_label = 0 if first_branch > 0 else 1
                row_label = family.row_plus if last_branch > 0 else family.row_minus
                sign = float(last_branch)
                # Populations occupy the first n_populations basis slots, so a
                # state index is its own position in the pair basis.
                columns = row.states[column_label]
                target_rows = row.states[row_label]
                transfer = [0] * system.n_channels
                for line in range(len(family.matching)):
                    transfer[row.channels[line]] += family.line_transfer(
                        line, outer
                    )
                key = tuple(transfer)
                np.add.at(
                    target(blocks, key), (target_rows, columns), sign * value
                )
                np.add.at(
                    target(derivative_blocks, key),
                    (target_rows, columns),
                    sign * derivative,
                )

    return blocks, derivative_blocks


def coherence_blocks(
    system: System,
    basis: PairBasis,
    *,
    retained: np.ndarray,
    counting: bool = True,
    amplitude_floor: float,
    temperature: float,
) -> tuple[dict, dict]:
    """``Sigma^(2)_ds``, ``Sigma^(2)_sd`` and ``Sigma^(2)_ss``, together.

    The three blocks a diagram reaches by *not* closing on a population at one
    end or the other [explainer:sec:partial]. Built in one pass because they
    are the same diagrams with the same integrals -- only the two outer labels
    differ, and :func:`qmeqng.rtd.diagrams.coherence_families` enumerates all
    three at once.

    ## ``s``, not ``n``

    ``retained`` is the set of coherence positions the reduction is going to
    keep, and the blocks are built **only on those**. That is what the note
    asks for -- ``s`` is the slow subset, not every coherence -- and it is also
    what makes this affordable. Each relaxed end adds a label, and a free label
    multiplies the row count by a whole charge sector; pinning the outer labels
    to the retained pairs instead turns ``(sector)^6`` into
    ``(pairs) x (sector)^4``. On a four-mode device the unpinned version
    enumerates 130 times the rows of the population block, which is minutes per
    point; pinned, it is comparable.

    Nothing is lost by it. The entries this skips are rows and columns the
    reduction eliminates, and an eliminated coherence reaches an observable
    only through the resolvent, where its second-order content is one power of
    ``Gamma`` beyond the truncation [explainer:eq:K2].

    ## Why this does not double count the population block

    A diagram that ends on a *fresh* label sums that label over its whole
    charge sector, and that sector contains the state the other side is
    standing on. When the two coincide, the diagram is literally the one
    :func:`population_block` already built -- same amplitudes, same cut
    energies. So the coinciding case is dropped here, at both ends. The four
    blocks then partition the kernel by whether each outer pair is diagonal,
    and no entry is written twice.
    """
    sectors = system.charge_sectors
    pairs = basis.pairs
    wanted = [
        (int(pairs[position][0]), int(pairs[position][1]))
        for position in np.atleast_1d(retained)
        if int(pairs[position][0]) != int(pairs[position][1])
    ]
    blocks: dict[tuple[int, ...], np.ndarray] = {}
    derivative_blocks: dict[tuple[int, ...], np.ndarray] = {}
    if not wanted:
        return blocks, derivative_blocks

    size = basis.size
    lookup = basis.index

    def target(store: dict, transfer: tuple[int, ...]) -> np.ndarray:
        if transfer not in store:
            store[transfer] = np.zeros((size, size), dtype=complex)
        return store[transfer]

    rows: list[tuple[DiagramRows, tuple[int, int], tuple[int, int]]] = []
    for family in diagrams.coherence_families(2):
        # The outer labels are pinned to retained pairs; an end that is not
        # coherent keeps its population label and is not pinned at all.
        row_choices = wanted if family.coherent_row else [None]
        column_choices = wanted if family.coherent_column else [None]
        for row_pair in row_choices:
            for column_pair in column_choices:
                pinned: dict[int, int] = {}
                if row_pair is not None:
                    pinned[family.row_ket] = row_pair[0]
                    pinned[family.row_bra] = row_pair[1]
                if column_pair is not None:
                    if pinned.get(family.column_ket, column_pair[0]) != column_pair[0]:
                        continue
                    if pinned.get(family.column_bra, column_pair[1]) != column_pair[1]:
                        continue
                    pinned[family.column_ket] = column_pair[0]
                    pinned[family.column_bra] = column_pair[1]
                for channels in product(range(system.n_channels), repeat=2):
                    built = _rows_for(
                        family, system, channels, sectors, amplitude_floor,
                        pinned,
                    )
                    if built is not None:
                        rows.append((built, row_pair, column_pair))

    if not rows:
        return blocks, derivative_blocks

    values, derivatives = _evaluate([row for row, _, _ in rows], temperature, counting)
    slot = {diagrams.DIRECT: 0, diagrams.EXCHANGE: 1}
    offsets = {diagrams.DIRECT: 0, diagrams.EXCHANGE: 0}
    for topology in (diagrams.DIRECT, diagrams.EXCHANGE):
        value_block = values[slot[topology]]
        derivative_block = derivatives[slot[topology]]
        for row, _, _ in (r for r in rows if r[0].family.topology == topology):
            start = offsets[topology]
            stop = start + row.size
            offsets[topology] = stop
            family = row.family

            row_ket = row.states[family.row_ket]
            row_bra = row.states[family.row_bra]
            column_ket = row.states[family.column_ket]
            column_bra = row.states[family.column_bra]

            # Drop the entries the population block already owns: a relaxed end
            # whose two labels landed on the same state is a closed diagram.
            keep = np.ones(row.size, dtype=bool)
            if family.coherent_row:
                keep &= row_ket != row_bra
            if family.coherent_column:
                keep &= column_ket != column_bra
            if not keep.any():
                continue

            positions = np.array([
                lookup[(int(a), int(b))]
                for a, b in zip(row_ket[keep], row_bra[keep])
            ])
            columns = np.array([
                lookup[(int(a), int(b))]
                for a, b in zip(column_ket[keep], column_bra[keep])
            ])

            transfer = [0] * system.n_channels
            for line in range(len(family.matching)):
                transfer[row.channels[line]] += family.line_transfer(
                    line, (family.branch[0], family.branch[-1])
                )
            key = tuple(transfer)
            sign = float(family.branch[-1])
            np.add.at(
                target(blocks, key), (positions, columns),
                sign * value_block[start:stop][keep],
            )
            if counting:
                np.add.at(
                    target(derivative_blocks, key), (positions, columns),
                    sign * derivative_block[start:stop][keep],
                )
    return blocks, derivative_blocks


def second_order_kernel(
    system: System,
    basis: PairBasis | None = None,
    *,
    counting: bool = True,
    amplitude_floor: float | None = None,
    retained: np.ndarray | None = None,
) -> Kernel:
    """The second-order self-energy, transfer resolved, with its derivative.

    Four blocks exist, and which of them are needed depends on what the
    reduction is going to do with the coherences:

    ==========  =====  ======  =====================================
    block       reads  writes  when it is needed
    ==========  =====  ======  =====================================
    ``dd``      d      d       always
    ``ds``      s      d       only when coherences are *retained*
    ``sd``      d      s       only when coherences are *retained*
    ``ss``      s      s       only when coherences are *retained*
    ==========  =====  ======  =====================================

    A coherence between two levels split by ``dE`` dephases in a time
    ``1/dE``. When that is short against the tunnelling time -- the ordinary
    case -- the coherence can be solved out algebraically and only ``dd``
    survives at this order, because the other three then reach an observable
    with an extra power of ``Gamma`` [explainer:eq:K2]. When the two levels are
    degenerate the coherence is no faster than a population, has to be kept as
    a variable, and the three coherence-indexed blocks come back at
    ``Gamma^2`` [explainer:sec:partial].

    ``dd`` is always assembled, by :func:`population_block`. The other three
    come from :func:`coherence_blocks`, and only for the coherence positions in
    ``retained`` -- the ones the reduction is going to keep as variables. Pass
    nothing and only ``dd`` is built.

    Requires equal channel temperatures: the closed forms rest on the Bose
    identity, which needs the two occupations to share an exponential scale
    [explainer:sec:reduction]. The replacement is derived in the note
    [explainer:sec:unequalT] and partly implemented in
    :mod:`qmeqng.rtd.unequal_temperature`; ``ROADMAP.md`` WP6 owns the rest.
    """
    if basis is None:
        basis = PairBasis.from_charges(system.charges)
    if not system.equal_temperatures:
        raise ValueError(
            "the four-vertex closed forms are equal-temperature; channel "
            f"temperatures are {system.temperature.tolist()}. Use "
            "qmeqng.rtd.unequal_temperature for a thermal bias."
        )
    temperature = float(system.temperature[0])
    if amplitude_floor is None:
        amplitude_floor = AMPLITUDE_FLOOR_SCALE * temperature**2

    # One named call per block, so that the assembly says what it is building.
    blocks, derivative_blocks = population_block(
        system, basis,
        counting=counting,
        amplitude_floor=amplitude_floor,
        temperature=temperature,
    )
    if retained is not None and len(np.atleast_1d(retained)):
        extra, extra_derivatives = coherence_blocks(
            system, basis,
            retained=retained,
            counting=counting,
            amplitude_floor=amplitude_floor,
            temperature=temperature,
        )
        for store, source in (
            (blocks, extra), (derivative_blocks, extra_derivatives),
        ):
            for key, block in source.items():
                if key in store:
                    store[key] = store[key] + block
                else:
                    store[key] = block

    return Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=derivative_blocks,
        n_channels=system.n_channels,
    )
