"""The four-vertex kernel blocks, assembled over a diagram table.

The families come from :mod:`qmeqng.rtd.diagrams`, which derives them from the
rules; this module turns each family into rows of a table -- one row per
``(initial state, intermediate states, channel pair)`` -- evaluates the closed
forms over whole columns, and scatters the results into
:class:`~qmeqng.kernel.Kernel` blocks.

## What one row is worth

A row's diagram value is [explainer:eq:diagramvalue]

    v = s A (pi/T) J(p_2; x, g, y)

with ``s = (-1)^crossings`` the fermionic sign, ``A`` the product of the four
vertex amplitudes, ``J`` the nested or crossed closed form, and ``x, g, y`` the
three cut arguments.

Every row stands for **two** diagrams. Inverting every electron-hole and
Keldysh index conjugates a diagram without moving any state label, and the
enumerations in :mod:`qmeqng.rtd.diagrams` keep only one of each such pair --
they fix line 0's orientation to ``eta = +1``, which inversion flips
[explainer:eq:labelset]. So the partner is *added* rather than enumerated, and
where it lands is what separates the blocks: on a population entry it returns
to the entry it came from and the pair collapses to ``2 Re v``, which is why
the population kernel is real and only ``Re A`` survives there
[explainer:eq:inversioncollapse]; on a coherence entry it lands on the
Hermitian-conjugate entry instead, and ``Im v`` is physical.
:func:`_add_with_inverse` owns the one rule both cases follow.

## Where z enters, and why the derivative is imaginary

Each cut resolvent is ``1 / (z + i[dE_cut + sum eta omega])``
``= -i / (dE_cut - zeta + sum eta omega)`` with ``zeta = i z`` the energy-like
Laplace variable, so ``zeta`` shifts every cut energy by ``-zeta`` --
**uniformly across all three cuts**, which is the tangent direction the
integrals are seeded with. The kernel stores ``d/dzeta = -i d/dz``
[explainer:eq:zorientation], which per diagram is ``d = -s A dJ/dE``. In
``zeta`` the index-inverted partner's argument is ``-zeta*``, so it contributes
``-conj(d)``, and on the population block the pair is

    d - conj(d) = -2 i s [Re{A} dJ''/dE + Im{A} dJ'/dE]

so the second-order contribution to ``dK/dzeta`` is **purely imaginary** there,
as the first-order one is. That is a structural property worth asserting
rather than discovering: a real part in it means the Laplace derivative has
been taken as ``d/dz`` where the kernel wanted ``-i d/dz``, an error whose
numbers otherwise look plausible [explainer:eq:zorientation].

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

## Order counting, and which blocks it asks for

The population-only argument is this: with *every* same-charge coherence
eliminated, ``Sigma_dn`` and ``Sigma_nd`` are needed at two vertices only --
their product already costs ``Gamma^2`` -- and ``Sigma_nn`` sits inside the
coherence resolvent, where it costs a further power of ``Gamma`` and first
appears at ``Gamma^3`` [explainer:eq:K2]. Under it :func:`population_block`
would be this module's whole job.

**It does not cover partial elimination, which is this package's default.** It
rests on the coherence resolvent having scale ``1/|E_a - E_b|`` with
``|E_a - E_b| >> Gamma``, and the retention criterion of :mod:`qmeqng.reduce`
*defines* the retained (slow) coherences as the ones for which that is false.
On the retained space ``d + s`` the generator is uniformly ``O(Gamma)``, so its
pseudo-inverse is ``O(1/Gamma)`` in the ``ss`` block too, and consistency at
``Gamma^2`` there needs ``Sigma^(2)_ds``, ``Sigma^(2)_sd`` and
``Sigma^(2)_ss`` -- four-vertex diagrams whose outer labels are coherences
rather than populations, which the insertion rule above does not cover
[explainer:sec:partial]. Those are :func:`coherence_blocks`, enumerated
separately and built only on the pairs the reduction is going to keep.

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

from ..kernel import EnergyMoments, Kernel, PairBasis
from .contact import contact_moments
from ..system import System, SystemError
from . import diagrams, integrals, unequal_integrals

# Amplitude products below this are dropped. It is a convergence parameter, not
# a convention: `tests/test_rtd_second_order.py` asserts that lowering it does
# not move an observable. The scale is the fourth power of an amplitude against
# the temperature squared, which is what the integrals divide by.
AMPLITUDE_FLOOR_SCALE = 1.0e-20

# ``(p_1, p_last)`` of the four-partner insertion: one evaluated population
# diagram fills the four entries these select [explainer:eq:fourpartners].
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
    states: np.ndarray  # (n_labels, n_rows) state index per label
    amplitude_real: np.ndarray  # (n_rows,) Re of the vertex product
    amplitude_imag: np.ndarray  # (n_rows,) Im of it; nonzero only with phases
    branch_middle: np.ndarray  # (n_rows,) p_2, broadcast for the integrals
    x: np.ndarray  # dimensionless cut arguments
    g: np.ndarray
    y: np.ndarray
    cut_energies: np.ndarray  # (3, n_rows) raw cut energies
    line_mu: np.ndarray  # (2, n_rows) each line's lead chemical potential
    line_temperature: np.ndarray  # (2, n_rows) each line's lead temperature
    line_electron_hole: np.ndarray  # (2, n_rows) eta of each line's opening vertex
    line_opening_branch: np.ndarray  # (2, n_rows) p of each line's opening vertex

    @property
    def size(self) -> int:
        """How many diagram rows the table holds.

        Returns
        -------
        int
            One row per diagram instance, not per family.
        """
        return int(self.amplitude_real.size)

    @property
    def signed_mu(self) -> np.ndarray:
        """``eta_l mu_l``, each line's chemical potential with its own sign.

        The combination the closed forms take. It is derived rather than
        stored because it is lossy: at ``mu = 0`` it forgets ``eta``.

        Returns
        -------
        numpy.ndarray
            ``(2, n_rows)``.
        """
        return self.line_electron_hole * self.line_mu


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
    temperature: float,
    pinned: dict[int, int] | None = None,
) -> DiagramRows | None:
    """Build one family's table rows for one channel assignment.

    ``temperature`` scales the dimensionless cut arguments ``x, g, y``, which
    only the equal-temperature closed forms consume. At a thermal bias those
    arguments have no meaning and the unequal-temperature path reads the raw
    cut energies and the per-line temperatures instead.

    ``pinned`` fixes some labels to a single state instead of summing them over
    their whole charge sector. The coherence-indexed blocks use it to pin their
    *outer* labels to the pairs the reduction is actually going to retain,
    which is the difference between summing over every same-charge pair and
    over the handful that survive -- two orders of magnitude on a four-mode
    device.
    """
    amplitudes = system.scaled_amplitudes
    energies = system.energies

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
    cut_energies = np.stack(
        [
            energies[states[family.ket_label[cut]]]
            - energies[states[family.bra_label[cut]]]
            for cut in range(1, family.n_vertices)
        ]
    )
    # The chemical-potential offset puts each line on its own lead's Fermi
    # surface; the signs are which lines cross which cut.
    signs = family.cut_mu_signs(len(channels))
    potentials = np.array([system.mu[channel] for channel in channels])
    offsets = signs @ potentials
    arguments = (cut_energies - offsets[:, None]) / temperature
    # Each line's own lead temperature. Equal to `temperature` for every line
    # unless the leads are thermally biased, which is the whole difference
    # between the two integral paths in `_evaluate`.
    line_temperature = np.array([system.temperature[channel] for channel in channels])
    # The line's opening vertex -- its earlier one -- fixes both its eta, the
    # sign the cut offsets use, and its occupation; see `line_integrals`.
    opening = [first for first, _ in family.matching]
    line_electron_hole = np.array(
        [family.electron_hole[vertex] for vertex in opening], dtype=float
    )
    line_opening_branch = np.array(
        [family.branch[vertex] for vertex in opening], dtype=float
    )

    def per_row(values: np.ndarray) -> np.ndarray:
        return np.broadcast_to(values[:, None], (len(values), states.shape[1])).copy()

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
        line_mu=per_row(potentials.astype(float)),
        line_temperature=per_row(line_temperature),
        line_electron_hole=per_row(line_electron_hole),
        line_opening_branch=per_row(line_opening_branch),
    )


def line_integrals(
    exchange: bool,
    energies: np.ndarray,
    electron_hole: np.ndarray,
    opening_branch: np.ndarray,
    mu: np.ndarray,
    temperature: np.ndarray,
    shift: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """``J`` of a column of diagrams, from what their lines are.

    The one place the lines of a diagram are turned into the arguments of
    :mod:`qmeqng.rtd.unequal_integrals`: the middle branch index is the branch
    of line 1's opening vertex, which at order 2 is vertex 1 in both
    topologies, and each chemical potential is signed by its line's ``eta``
    [explainer:eq:specialisation].

    ## Why the opening branch of line 0 is taken and not read

    A line's occupation is set by its opening vertex: ``f`` where
    ``p eta = +1`` there and ``1 - f`` where ``p eta = -1``, from the order in
    which its two lead operators meet the reservoir state. Tracing the vertex
    factors, the Jordan--Wigner parities and the Wick ordering through every
    order-2 family, the diagram's sign is ``(-1)^crossings p_last p_0``;
    ``(-1)^crossings`` is the family's :attr:`~diagrams.DiagramFamily.sign`,
    ``p_last`` is applied at insertion, and ``p_0`` is left here. Line 0 opens
    with ``eta = +1``, so ``p_0 F_0`` is ``f`` for ``p_0 = +1`` and ``-(1 - f)``
    for ``p_0 = -1``.

    Those differ by the line's bare ``1``, whose frequency integral vanishes on
    a wide band: the line enters every cut it crosses with the same sign, so
    all its poles lie in one half-plane. The continuum ``J`` is therefore
    independent of ``p_0``, which is what lets :func:`population_block` fill
    its ``p_0 = -1`` partners from the ``p_0 = +1`` value
    [explainer:eq:fourpartners]. On a lead with finitely many levels the sum
    replacing that integral does not vanish, and an evaluation there has to
    read ``opening_branch[0]``; it is passed for that reason.

    Parameters
    ----------
    exchange
        ``True`` for the crossed topology, ``False`` for the nested one.
    energies
        ``(3, n_rows)`` raw cut energies, ``E_ket - E_bra`` at each cut.
    electron_hole, opening_branch
        ``(2, n_rows)`` each: ``eta`` and ``p`` of each line's opening vertex.
    mu, temperature
        ``(2, n_rows)`` each: each line's lead chemical potential and
        temperature.
    shift
        Also return the derivative under a uniform shift of the cut energies.

    Returns
    -------
    tuple
        ``(J, dJ/dE)``, complex and ``(n_rows,)``, with ``J = J' + i J''``.
        The second is ``None`` unless ``shift``.
    """
    arguments = (
        exchange,
        opening_branch[1],
        energies[0],
        energies[1],
        energies[2],
        electron_hole[0] * mu[0],
        temperature[0],
        electron_hole[1] * mu[1],
        temperature[1],
    )
    if not shift:
        first, second = unequal_integrals.diagram_integrals(*arguments)
        return first + 1.0j * second, None
    first, first_shift, second, second_shift = (
        unequal_integrals.diagram_integrals_with_shift(*arguments)
    )
    return first + 1.0j * second, first_shift + 1.0j * second_shift


def _evaluate(
    rows: Sequence[DiagramRows],
    temperature: float,
    counting: bool,
    unequal: bool = False,
    coherent: bool = False,
):
    """Evaluate every row's diagram value and Laplace derivative.

    Returned bare, as ``v = s A J`` with ``J = J' + i J''``, *without* the
    index-inverted partner. Pairing is :func:`_add_with_inverse`'s job, because
    where the partner lands depends on the entry and only the caller knows it.

        value         = s (Re A + i Im A) (J' + i J'')
        dvalue/dzeta  = -s (Re A + i Im A) (dJ'/dE + i dJ''/dE)

    Summed with its partner at a population entry these reduce to the familiar
    ``2 s [Re(A) J' - Im(A) J'']`` and ``-2i s [Re(A) dJ''/dE + Im(A) dJ'/dE]``.

    At a population entry ``J''`` is multiplied by ``Im(A)``, which is exactly
    zero for a real Hamiltonian, and ``dJ''/dE`` is needed only when counting.
    At a **coherence** entry the partner lands in a different element, so
    ``v = s A (J' + i J'')`` keeps ``i s A J''`` even with real ``A``: it is
    the second-order shift of the coherences, and dropping it makes a real
    gauge disagree with every complex one ``[explainer:eq:inversioncollapse]``.
    ``coherent`` says the rows are coherence-indexed.

    **It is not wanted** -- population rows, real amplitudes, no counting --
    the equal-temperature closed forms of :mod:`qmeqng.rtd.integrals` evaluate
    ``J'`` alone and ``J''`` is never formed.

    **It is wanted** -- coherence rows, a flux, counting, or a thermal bias --
    :mod:`qmeqng.rtd.unequal_integrals` supplies both halves from one
    evaluation of ``M^-`` [explainer:eq:specialisation,
    explainer:eq:imagpart], cutoff free. At a thermal bias there is no choice;
    at one temperature it is simply the cheaper of the two, because the
    alternative is to evaluate ``J'`` and ``J''`` separately, and ``J''`` has
    no closed form outside that module.

    Measured on a 16-state, 4-channel point (``scripts/benchmark.py``), the
    quadrant that skips ``J''`` runs about eight times faster than routing it
    through ``M^-`` would; the other three run 1.2-1.4 times faster through
    ``M^-`` than through the pole expansion of
    :mod:`qmeqng.rtd.pole_integrals`.

    :mod:`qmeqng.rtd.pole_integrals` is on no production path. It is the
    *independent* evaluation of ``J''`` that grades [explainer:eq:imagpart] --
    up to the regularisation constant of [explainer:eq:polecutoff] -- in
    ``tests/test_rtd_unequal.py``, as :mod:`qmeqng.rtd.integrals` grades
    ``J'``. Why the derivative carries ``-s A`` is in the module docstring.
    """
    values: list[np.ndarray] = []
    derivatives: list[np.ndarray] = []
    for topology, closed_form, exchange in (
        (diagrams.DIRECT, integrals.direct, False),
        (diagrams.EXCHANGE, integrals.exchange, True),
    ):
        selected = [row for row in rows if row.family.topology == topology]
        if not selected:
            values.append(np.zeros(0))
            derivatives.append(np.zeros(0))
            continue

        def stack(name):
            return np.concatenate([getattr(row, name) for row in selected])

        def stack_lines(name):
            return np.concatenate([getattr(row, name) for row in selected], axis=1)

        signs = np.concatenate(
            [np.full(row.size, float(row.family.sign)) for row in selected]
        )
        real = stack("amplitude_real")
        imaginary = stack("amplitude_imag")

        magnitude = np.abs(real).max(initial=0.0)
        phased = np.abs(imaginary).max(initial=0.0) > (
            IMAGINARY_AMPLITUDE_FLOOR * max(magnitude, np.finfo(float).tiny)
        )
        if not phased:
            # Roundoff, not physics: drop it so the product below is exactly
            # the real-amplitude expression.
            imaginary = np.zeros_like(imaginary)

        # Which integral path. The thermal-bias closed form supplies J' and
        # J'' from a single evaluation of M^- [explainer:eq:specialisation,
        # explainer:eq:imagpart], so it is the cheaper route whenever J'' is
        # wanted at all. The equal-temperature closed forms win only when it is
        # not -- a real amplitude product and no counting -- and they win by a
        # lot there, because then they never evaluate it rather than evaluating
        # it and multiplying by zero. A thermal bias leaves no choice: the Bose
        # identity the closed forms rest on needs one exponential scale
        # [explainer:sec:dTbreaks].
        if unequal or counting or phased or coherent:
            integral, integral_shift = line_integrals(
                exchange,
                stack_lines("cut_energies"),
                stack_lines("line_electron_hole"),
                stack_lines("line_opening_branch"),
                stack_lines("line_mu"),
                stack_lines("line_temperature"),
                shift=counting,
            )
        else:
            integral = (math.pi / temperature) * closed_form(
                stack("branch_middle"), stack("x"), stack("g"), stack("y")
            ) + 0.0j
            integral_shift = None

        # v = s A J, and dv/dzeta = -s A dJ/dE because zeta shifts every cut
        # energy by -zeta.
        amplitude = signs * (real + 1.0j * imaginary)
        values.append(amplitude * integral)
        if counting:
            derivatives.append(-amplitude * integral_shift)
        else:
            derivatives.append(np.zeros_like(values[-1]))
    return values, derivatives


def _add_with_inverse(
    block: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    values: np.ndarray,
    mirror: np.ndarray,
    partner: int,
) -> None:
    """Scatter diagrams, and their index-inverted partners, into one block.

    Inverting every electron-hole and Keldysh index conjugates a diagram and
    sends the entry ``(a, b) <- (c, d)`` to ``(b, a) <- (d, c)``, which is
    ``mirror`` applied to each index [explainer:eq:inversionmap,
    explainer:eq:inversionpartner]. :mod:`qmeqng.rtd.diagrams` enumerates
    exactly one of each such pair -- both :func:`~qmeqng.rtd.diagrams.families`
    and :func:`~qmeqng.rtd.diagrams.coherence_families` fix line 0's
    orientation to ``eta = +1``, and inversion flips it -- so the partner is
    added here rather than found in the table.

    At a **population** entry the partner returns to the entry it came from,
    because ``a = b`` and ``c = d`` make ``mirror`` the identity there, and the
    pair collapses to a single real or imaginary number
    [explainer:eq:inversioncollapse]. At a **coherence** entry the two are
    different elements: writing the collapsed value to each of them instead
    puts the partner's value in the wrong element and discards ``Im v``; the
    kernel then fails to commute with the conjugation involution and the
    stationary state is not Hermitian.

    Callers use :func:`_add_value` or :func:`_add_derivative`, which name the
    two values ``partner`` takes.
    """
    rows = np.asarray(rows)
    columns = np.asarray(columns)
    own = (mirror[rows] == rows) & (mirror[columns] == columns)

    if own.any():
        # `v + partner conj(v)` is elementwise exactly `2 Re v` or `2i Im v`:
        # the cancelling component is `x + (-x)` on one IEEE addition. Adding
        # the two halves to the block separately would not be, because each
        # pass rounds its own partial sums, and the structural tests on the
        # population block assert an identically zero real or imaginary part.
        paired = values[own] + partner * np.conj(values[own])
        np.add.at(block, (rows[own], columns[own]), paired)

    split = ~own
    if split.any():
        np.add.at(block, (rows[split], columns[split]), values[split])
        np.add.at(
            block,
            (mirror[rows[split]], mirror[columns[split]]),
            partner * np.conj(values[split]),
        )


def _energy_phases(
    row: DiagramRows,
    energies: np.ndarray,
    n_channels: int,
    outer: tuple[int, int] | None = None,
) -> np.ndarray:
    """``phi_c`` of every row: half its channel-``c`` vertices' ``dE_v``.

    ``dE_v`` is the eigenenergy change of the index vertex ``v`` moves, from
    the label it held to the label it takes [explainer:eq:deviceenergytilt]. The
    four-partner insertion flips an outer vertex from one side of ``rho`` to
    the other, which moves the other index between the same two states, so it
    only flips the sign of that vertex's ``dE_v``; ``outer`` is ``(p_1,
    p_last)`` for the population block and ``None`` where the branch word is
    already explicit.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_channels, n_rows)``.
    """
    family = row.family
    phases = np.zeros((n_channels, row.size))
    last = family.n_vertices - 1
    for vertex in range(family.n_vertices):
        before = (
            family.ket_label[vertex]
            if family.branch[vertex] > 0
            else family.bra_label[vertex]
        )
        change = (
            energies[row.states[family.created[vertex]]] - energies[row.states[before]]
        )
        if outer is not None and vertex == 0:
            change = outer[0] * family.branch[0] * change
        if outer is not None and vertex == last:
            change = outer[1] * family.branch[-1] * change
        phases[row.channels[family.line_of_vertex[vertex]]] += 0.5 * change
    return phases


def _add_energy_moments(
    moments,
    rows,
    columns,
    weight,
    derivative,
    phases,
    transfer,
    mirror,
    counting,
) -> None:
    """Scatter one group of rows into :class:`~qmeqng.kernel.EnergyMoments`.

    The index-inverted partner carries the same phase: inversion moves the
    other index between the same states at every vertex.
    """
    n_channels = phases.shape[0]
    for c in range(n_channels):
        if not np.any(phases[c]):
            continue
        _add_value(moments.first[c], rows, columns, weight * phases[c], mirror)
        if counting:
            _add_derivative(
                moments.first_dz[c],
                rows,
                columns,
                derivative * phases[c],
                mirror,
            )
        for other in range(n_channels):
            if transfer[other]:
                _add_value(
                    moments.charge_energy[other, c],
                    rows,
                    columns,
                    weight * transfer[other] * phases[c],
                    mirror,
                )
            if np.any(phases[other]):
                _add_value(
                    moments.second[c, other],
                    rows,
                    columns,
                    weight * phases[c] * phases[other],
                    mirror,
                )


def _add_value(
    block: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    values: np.ndarray,
    mirror: np.ndarray,
) -> None:
    """Scatter diagram values. The index-inverted partner is ``+conj(v)``."""
    _add_with_inverse(block, rows, columns, values, mirror, +1)


def _add_derivative(
    block: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    values: np.ndarray,
    mirror: np.ndarray,
) -> None:
    """Scatter Laplace derivatives. The partner is ``-conj(v)``.

    The inverted diagram carries the energy-like Laplace argument ``-zeta*``,
    so the pair differentiates to ``d - conj(d)`` rather than ``d + conj(d)``
    in ``d/dzeta``, the derivative the kernel stores. On the
    population block that is purely imaginary, which is the structural
    property the module docstring asks to be asserted rather than discovered.
    """
    _add_with_inverse(block, rows, columns, values, mirror, -1)


def _evaluated_rows(
    rows: Sequence[DiagramRows],
    values: list[np.ndarray],
    derivatives: list[np.ndarray],
):
    """Each row with its slice of :func:`_evaluate`'s output.

    :func:`_evaluate` concatenates the direct rows, then the exchange rows, in
    the order given; this walks them in that same order.
    """
    for slot, topology in enumerate((diagrams.DIRECT, diagrams.EXCHANGE)):
        start = 0
        for row in rows:
            if row.family.topology != topology:
                continue
            stop = start + row.size
            yield row, values[slot][start:stop], derivatives[slot][start:stop]
            start = stop


def _transfer_key(
    row: DiagramRows, n_channels: int, outer: tuple[int, int]
) -> tuple[int, ...]:
    """The transfer vector of a row's diagram, with outer branches ``outer``.

    Each line adds what it moves to its own channel [explainer:eq:linetransfer].
    """
    transfer = [0] * n_channels
    for line in range(len(row.family.matching)):
        transfer[row.channels[line]] += row.family.line_transfer(line, outer)
    return tuple(transfer)


def _block(
    store: dict[tuple[int, ...], np.ndarray],
    transfer: tuple[int, ...],
    size: int,
) -> np.ndarray:
    """``store[transfer]``, created as a zero ``(size, size)`` block if absent."""
    if transfer not in store:
        store[transfer] = np.zeros((size, size), dtype=complex)
    return store[transfer]


def population_block(
    system: System,
    basis: PairBasis,
    *,
    counting: bool = True,
    amplitude_floor: float,
    temperature: float,
    unequal: bool = False,
    lead_blocks: np.ndarray | None = None,
    energy_moments=None,
) -> tuple[dict, dict]:
    """``Sigma^(2)_dd``: four vertices, a population in and a population out.

    Every diagram here starts on a population -- both density-matrix indices
    the same state -- wanders through up to three intermediate labels as the
    four vertices move one index at a time, and is required to land on a
    population again. That last requirement is what makes this the ``dd`` block
    and is imposed by the enumeration in :mod:`qmeqng.rtd.diagrams`, whose
    families all close onto a population [explainer:sec:W2def].

    Returns ``(values, derivatives)``, each keyed by transfer vector.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    basis
        The pair basis to build on.
    counting
        Also build the blocks the second cumulant needs.
    amplitude_floor
        Drop diagram rows whose amplitude product falls below this.
    temperature
        The scale of the dimensionless cut arguments of the equal-temperature
        closed forms; unused at a thermal bias, where each line carries its own.
    unequal
        Route to :mod:`qmeqng.rtd.unequal_integrals`.
    lead_blocks
        ``(n_channels, size, size)``, accumulated in place: the kernel resolved
        by the channel of its leftmost vertex, or ``None`` to skip it.
    energy_moments
        :class:`~qmeqng.kernel.EnergyMoments` accumulated in place, or ``None``
        to skip the device-energy counting field.

    Returns
    -------
    tuple of dict
        ``(blocks, derivatives)``, each transfer vector to its matrix.
    """
    sectors = system.charge_sectors
    rows: list[DiagramRows] = []
    for family in diagrams.families(2):
        for channels in product(range(system.n_channels), repeat=2):
            built = _rows_for(
                family,
                system,
                channels,
                sectors,
                amplitude_floor,
                temperature,
            )
            if built is not None:
                rows.append(built)

    values, derivatives = _evaluate(rows, temperature, counting, unequal)

    blocks: dict[tuple[int, ...], np.ndarray] = {}
    derivative_blocks: dict[tuple[int, ...], np.ndarray] = {}
    size = basis.size
    mirror = basis.conjugate_permutation
    for row, value, derivative in _evaluated_rows(rows, values, derivatives):
        family = row.family
        # Four-partner insertion: [lambda_(p_last), i if p_1 = +1 else nu_1]
        # gains p_last (v + conj v) = p_last 2 Re v in block q(p_1, p_last),
        # and its derivative p_last (d - conj d) = p_last 2i Im d.
        for outer in OUTER_BRANCHES:
            first_branch, last_branch = outer
            column_label = 0 if first_branch > 0 else 1
            row_label = family.row_plus if last_branch > 0 else family.row_minus
            sign = float(last_branch)
            # Populations occupy the first n_populations basis slots, so a
            # state index is its own position in the pair basis.
            columns = row.states[column_label]
            target_rows = row.states[row_label]
            transfer = _transfer_key(row, system.n_channels, outer)
            _add_value(
                _block(blocks, transfer, size),
                target_rows,
                columns,
                sign * value,
                mirror,
            )
            if lead_blocks is not None:
                # Vertices are ordered from the initial (rightmost) to the
                # final (leftmost) one.  The latter assigns W_alpha in the
                # local-conservation current identity.
                lead = row.channels[family.line_of_vertex[-1]]
                _add_value(
                    lead_blocks[lead],
                    target_rows,
                    columns,
                    sign * value,
                    mirror,
                )
            _add_derivative(
                _block(derivative_blocks, transfer, size),
                target_rows,
                columns,
                sign * derivative,
                mirror,
            )
            if energy_moments is not None:
                _add_energy_moments(
                    energy_moments,
                    target_rows,
                    columns,
                    sign * value,
                    sign * derivative,
                    _energy_phases(row, system.energies, system.n_channels, outer),
                    transfer,
                    mirror,
                    counting,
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
    unequal: bool = False,
    lead_blocks: np.ndarray | None = None,
    energy_moments=None,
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

    ``retained`` must be closed under ``(a, b) -> (b, a)``, because
    :func:`_add_with_inverse` puts each diagram's index-inverted partner on the
    mirrored entry and only a closed set keeps that partner inside the block
    the reduction will read. :func:`qmeqng.reduce.retention_mask` gives one:
    it compares a splitting against a broadening, and both are symmetric in
    the pair.

    ## Why this does not double count the population block

    A diagram that ends on a *fresh* label sums that label over its whole
    charge sector, and that sector contains the state the other side is
    standing on. When the two coincide, the diagram is literally the one
    :func:`population_block` already built -- same amplitudes, same cut
    energies. So the coinciding case is dropped here, at both ends. The four
    blocks then partition the kernel by whether each outer pair is diagonal,
    and no entry is written twice.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    basis
        The pair basis to build on.
    retained
        Basis positions of the coherences the reduction keeps, which decides
        which slices are worth building.
    counting, amplitude_floor, temperature, unequal, lead_blocks, energy_moments
        As :func:`population_block`.

    Returns
    -------
    tuple of dict
        ``(blocks, derivatives)``, each transfer vector to its matrix.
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
    mirror = basis.conjugate_permutation

    rows: list[DiagramRows] = []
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
                        family,
                        system,
                        channels,
                        sectors,
                        amplitude_floor,
                        temperature,
                        pinned,
                    )
                    if built is not None:
                        rows.append(built)

    if not rows:
        return blocks, derivative_blocks

    values, derivatives = _evaluate(
        rows,
        temperature,
        counting,
        unequal,
        coherent=True,
    )
    for row, value, derivative in _evaluated_rows(rows, values, derivatives):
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

        positions = np.array(
            [lookup[(int(a), int(b))] for a, b in zip(row_ket[keep], row_bra[keep])]
        )
        columns = np.array(
            [
                lookup[(int(a), int(b))]
                for a, b in zip(column_ket[keep], column_bra[keep])
            ]
        )

        transfer = _transfer_key(
            row, system.n_channels, (family.branch[0], family.branch[-1])
        )
        sign = float(family.branch[-1])
        kept_value = sign * value[keep]
        kept_derivative = sign * derivative[keep]
        _add_value(
            _block(blocks, transfer, size),
            positions,
            columns,
            kept_value,
            mirror,
        )
        if lead_blocks is not None:
            lead = row.channels[family.line_of_vertex[-1]]
            _add_value(lead_blocks[lead], positions, columns, kept_value, mirror)
        if counting:
            _add_derivative(
                _block(derivative_blocks, transfer, size),
                positions,
                columns,
                kept_derivative,
                mirror,
            )
        if energy_moments is not None:
            _add_energy_moments(
                energy_moments,
                positions,
                columns,
                kept_value,
                kept_derivative,
                _energy_phases(row, system.energies, system.n_channels)[:, keep],
                transfer,
                mirror,
                counting,
            )
    return blocks, derivative_blocks


def second_order_kernel(
    system: System,
    basis: PairBasis | None = None,
    *,
    counting: bool = True,
    amplitude_floor: float | None = None,
    retained: np.ndarray | None = None,
    lead_resolved: bool = False,
    energy_counting: bool = False,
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

    Unequal lead temperatures are allowed. They force the
    :mod:`qmeqng.rtd.unequal_integrals` path, because the equal-temperature
    closed forms rest on the Bose identity, which needs the two occupations to
    share an exponential scale [explainer:sec:dTbreaks]. Counting and a
    physical tunnel phase take the same path at one temperature, for the
    reasons in :func:`_evaluate`.
    Nothing else about the assembly changes: the enumeration, the cut energies,
    the insertion and the bandwidth cancellation are all blind to a thermal bias
    [explainer:sec:dTsafe].

    Parameters
    ----------
    system
        The eigensystem and its channels.
    basis
        The pair basis to build on.
    counting
        Also build the blocks the second cumulant needs.
    amplitude_floor
        Drop diagram rows whose amplitude product falls below this.
    retained
        Basis positions of the coherences the reduction keeps.
    energy_counting
        Also assemble the device-energy counting field, as
        :class:`~qmeqng.kernel.EnergyMoments`, for energy and heat noise.
    lead_resolved
        Also retain the physical kernel resolved by its leftmost reservoir
        vertex. Needed by the stationary energy-current identity; off by
        default because it costs one dense matrix per channel.

    Returns
    -------
    Kernel
        Transfer-resolved blocks and their Laplace derivatives.
    """
    if basis is None:
        if system.charges is None:
            raise SystemError(
                "the RTD kernels need charge sectors, and this system's "
                "Hamiltonian does not conserve the particle number"
            )
        basis = PairBasis.from_charges(system.charges)
    unequal = not system.equal_temperatures
    # The equal-temperature path's one scale. At a thermal bias it sets only
    # the amplitude floor, and each line carries its own temperature instead.
    temperature = float(np.min(system.temperature))
    if amplitude_floor is None:
        amplitude_floor = AMPLITUDE_FLOOR_SCALE * temperature**2

    # One named call per block, so that the assembly says what it is building.
    lead_blocks = (
        np.zeros((system.n_channels, basis.size, basis.size), dtype=complex)
        if lead_resolved
        else None
    )
    energy_moments = (
        EnergyMoments.zeros(system.n_channels, basis.size) if energy_counting else None
    )
    blocks, derivative_blocks = population_block(
        system,
        basis,
        counting=counting,
        amplitude_floor=amplitude_floor,
        temperature=temperature,
        unequal=unequal,
        lead_blocks=lead_blocks,
        energy_moments=energy_moments,
    )
    if retained is not None and len(np.atleast_1d(retained)):
        extra, extra_derivatives = coherence_blocks(
            system,
            basis,
            retained=retained,
            counting=counting,
            amplitude_floor=amplitude_floor,
            temperature=temperature,
            unequal=unequal,
            lead_blocks=lead_blocks,
            energy_moments=energy_moments,
        )
        for store, source in (
            (blocks, extra),
            (derivative_blocks, extra_derivatives),
        ):
            for key, block in source.items():
                if key in store:
                    store[key] = store[key] + block
                else:
                    store[key] = block
    if energy_moments is not None:
        # The lead energy is the device energy delivered plus the contact
        # term [explainer:eq:energysplit]; the second is O(Gamma^2), vanishes
        # unless two channels share a level, and is built on the positions
        # the other second-order blocks are.
        kept = retained if retained is not None else np.array([], dtype=int)
        energy_moments = energy_moments + contact_moments(system, basis, kept)

    return Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=derivative_blocks,
        n_channels=system.n_channels,
        lead_blocks=lead_blocks,
        energy_moments=energy_moments,
    )
