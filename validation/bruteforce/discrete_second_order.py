"""This package's four-vertex diagrams, evaluated on a lead with finitely many modes.

The second-order companion of :mod:`validation.bruteforce.discrete`. The lead
integral of a four-vertex diagram enters the package at one function,
:func:`qmeqng.rtd.second_order.line_integrals`, which receives each line's
``eta``, the branch of its opening vertex, its ``mu`` and its ``T``. This module
replaces that one function by a sum over lead modes, so that the kernel can be
compared *exactly* against :meth:`.nz.FiniteLeadModel.self_energy` at order 4.
Everything else -- the enumeration, the state labels, the amplitude product,
``(-1)^crossings``, the insertion sign, the transfer vectors, the
index-inverted partner and the coherence-block scatter -- stays as the package
wrote it.

## The finite-mode integral

Rule (R3) at finite ``z``, with each line's frequency summed over the modes
instead of integrated:

    J = p_0 sum_{k_0, k_1} (T_0 w_k0) (T_1 w_k1) F_0(u_k0) F_1(u_k1)
        prod_{cuts c} [ z + i ( E_c - sum_l S[c, l] omega_l ) ]^-1

with ``omega_l = mu_l + T_l u_k``, ``S[c, l] = eta_l`` where line ``l``
crosses cut ``c`` and zero where it does not, and ``T_l w_k`` the energy-space
weight of a mode, which is the change of units ``discrete.lead_modes`` states
once. Two things differ from the continuum form, and both are why this
function has to be told more than ``signed_mu``:

* **The occupation follows the opening vertex.** ``F_l = f`` where ``p eta =
  +1`` at line ``l``'s opening vertex and ``1 - f`` where it is ``-1``. The
  continuum form picks ``F`` by ``eta`` alone, which is the same thing after
  reflecting the integration variable -- legitimate on an infinite symmetric
  measure, and wrong on this one.
* **``p_0`` is kept.** The diagram's sign is ``(-1)^crossings p_last p_0``; the
  package applies the first two, and in the continuum ``p_0`` drops out
  because ``-(1 - f)`` and ``f`` differ by a bare ``1`` whose integral closes in
  one half-plane. Here that sum is finite, so ``p_0`` and the occupation it
  selects are applied together. The derivation is in the docstring of
  ``line_integrals``.

The Laplace derivative is the literal one under a uniform shift of the cut
energies, ``dJ/dE = i dJ/dz``, which is the contract the package's shifted
integrals meet.

## The population block is enumerated, not inserted

:func:`~qmeqng.rtd.second_order.population_block` fills its ``p_0 = -1``
entries from the ``p_0 = +1`` value, the four-partner insertion
[explainer:eq:fourpartners]. That rests on the ``p_0`` independence above and
so holds in the continuum only; ``tests/test_rtd_second_order.py`` grades it
there against explicit enumeration. On a finite lead the two differ, so
:func:`enumerated_population_block` builds the ``dd`` block the way the
coherence blocks are already built -- every outer-branch word as its own
family, inserted once at its own row, column and sign -- from the package's own
``_rows_for``, ``_evaluate`` and ``_add_value``.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from itertools import product

import numpy as np

from qmeqng.kernel import Kernel, PairBasis
from qmeqng.rtd import diagrams, integrals, second_order
from qmeqng.system import System

from .discrete import DiscreteLead

_MATCHINGS = {False: ((0, 3), (1, 2)), True: ((0, 2), (1, 3))}


def _crossing_pattern(exchange: bool) -> np.ndarray:
    """``(n_cuts, n_lines)`` indicator of which line crosses which cut."""
    pattern = np.zeros((3, 2))
    for cut, lines in enumerate(diagrams.crossed_cuts(_MATCHINGS[exchange], 4)):
        pattern[cut, list(lines)] = 1.0
    return pattern


def line_integrals_on(lead: DiscreteLead, laplace: float, record: Counter):
    """The finite-mode replacement for ``second_order.line_integrals``.

    Parameters
    ----------
    lead
        The mode set, in units of each channel's own temperature.
    laplace
        ``z``, well above the mode spacing.
    record
        Incremented by the number of rows evaluated per topology, so that a
        test can assert which families contributed rather than assume it.

    Returns
    -------
    callable
        With the signature of ``second_order.line_integrals``.
    """
    positions = np.asarray(lead.positions, dtype=float)
    weights = np.asarray(lead.weights, dtype=float)
    filled = lead.filled()

    def evaluate(
        exchange,
        energies,
        electron_hole,
        opening_branch,
        mu,
        temperature,
        shift,
    ):
        record["exchange" if exchange else "direct"] += energies.shape[1]
        signs = _crossing_pattern(exchange)[:, :, None] * electron_hole[None]
        # (lines, rows, modes): each line's frequencies and weighted
        # occupations, the occupation chosen at the line's opening vertex.
        frequency = mu[:, :, None] + temperature[:, :, None] * positions
        direction = (opening_branch * electron_hole)[:, :, None]
        occupation = np.where(direction > 0, filled, 1.0 - filled)
        measure = temperature[:, :, None] * weights * occupation

        # (cuts, rows, modes_0, modes_1): the energy standing at each cut.
        standing = (
            energies[:, :, None, None]
            - signs[:, 0, :, None, None] * frequency[0][None, :, :, None]
            - signs[:, 1, :, None, None] * frequency[1][None, :, None, :]
        )
        resolvents = 1.0 / (laplace + 1j * standing)
        product_ = np.prod(resolvents, axis=0)
        joint = measure[0][:, :, None] * measure[1][:, None, :]
        outer_sign = opening_branch[0]
        value = outer_sign * np.einsum("rab,rab->r", joint, product_)
        if not shift:
            return value, None
        # d/dE of every factor under E_c -> E_c + delta at all three cuts.
        slope = (-1j * resolvents).sum(axis=0) * product_
        return value, outer_sign * np.einsum("rab,rab->r", joint, slope)

    return evaluate


def _no_continuum(*_args, **_kwargs):
    raise AssertionError(
        "an equal-temperature closed form was reached under the finite-mode "
        "substitution; pass counting=True so every row takes line_integrals"
    )


@contextmanager
def substituted(lead: DiscreteLead, laplace: float):
    """Run the second-order kernel against a finite-mode lead.

    Replaces ``second_order.line_integrals`` for the duration, and makes the
    equal-temperature closed forms raise: ``_evaluate`` takes them for real
    amplitudes without counting, and a continuum value leaking into a
    finite-mode kernel would be a silent disagreement rather than a failure.

    Yields
    ------
    collections.Counter
        Rows evaluated per topology.
    """
    record: Counter = Counter()
    saved = (second_order.line_integrals, integrals.direct, integrals.exchange)
    second_order.line_integrals = line_integrals_on(lead, laplace, record)
    integrals.direct = integrals.exchange = _no_continuum
    try:
        yield record
    finally:
        (
            second_order.line_integrals,
            integrals.direct,
            integrals.exchange,
        ) = saved


def _outer_branch_families() -> list[diagrams.DiagramFamily]:
    """Every closed order-2 family with its outer branches free."""
    result = []
    for family in diagrams.families(2):
        for first, last in product((+1, -1), repeat=2):
            branch = (first,) + family.branch[1:-1] + (last,)
            orientation = tuple(
                family.electron_hole[opening] for opening, _ in family.matching
            )
            result.append(
                diagrams._build_family(
                    2,
                    family.matching,
                    branch,
                    orientation,
                )
            )
    return result


def enumerated_population_block(
    system: System, basis: PairBasis, *, counting: bool = True
) -> tuple[dict, dict]:
    """``Sigma^(2)_dd`` with every outer-branch word evaluated on its own.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    basis
        The pair basis to build on.
    counting
        Also build the Laplace derivatives.

    Returns
    -------
    tuple of dict
        ``(blocks, derivatives)``, each transfer vector to its matrix, as
        :func:`~qmeqng.rtd.second_order.population_block` returns them.
    """
    temperature = float(np.min(system.temperature))
    floor = second_order.AMPLITUDE_FLOOR_SCALE * temperature**2
    rows = []
    for family in _outer_branch_families():
        for channels in product(range(system.n_channels), repeat=2):
            built = second_order._rows_for(
                family,
                system,
                channels,
                system.charge_sectors,
                floor,
                temperature,
            )
            if built is not None:
                rows.append(built)
    values, derivatives = second_order._evaluate(
        rows,
        temperature,
        counting,
        unequal=not system.equal_temperatures,
    )

    blocks: dict[tuple[int, ...], np.ndarray] = {}
    derivative_blocks: dict[tuple[int, ...], np.ndarray] = {}

    def target(store: dict, key: tuple[int, ...]) -> np.ndarray:
        if key not in store:
            store[key] = np.zeros((basis.size, basis.size), dtype=complex)
        return store[key]

    mirror = basis.conjugate_permutation
    for slot, topology in enumerate((diagrams.DIRECT, diagrams.EXCHANGE)):
        start = 0
        for row in (r for r in rows if r.family.topology == topology):
            window = slice(start, start + row.size)
            start += row.size
            family = row.family
            transfer = [0] * system.n_channels
            for line in range(len(family.matching)):
                transfer[row.channels[line]] += family.line_transfer(
                    line, (family.branch[0], family.branch[-1])
                )
            key = tuple(transfer)
            sign = float(family.branch[-1])
            targets = (row.states[family.row_ket], row.states[family.column_ket])
            second_order._add_value(
                target(blocks, key),
                *targets,
                sign * values[slot][window],
                mirror,
            )
            if counting:
                second_order._add_derivative(
                    target(derivative_blocks, key),
                    *targets,
                    sign * derivatives[slot][window],
                    mirror,
                )
    return blocks, derivative_blocks


def finite_mode_kernel(
    system: System, basis: PairBasis, lead: DiscreteLead, laplace: float
) -> tuple[Kernel, Counter]:
    """The package's second-order kernel on a finite lead, every coherence kept.

    The ``dd`` block is :func:`enumerated_population_block`; the three
    coherence-indexed blocks are the package's own
    :func:`~qmeqng.rtd.second_order.coherence_blocks`, which enumerate their
    outer branches already. Built with counting on, because that routes every
    row through ``line_integrals`` and builds the derivatives too.

    Returns
    -------
    tuple
        The kernel, and the rows evaluated per topology.
    """
    temperature = float(np.min(system.temperature))
    retained = np.arange(basis.n_populations, basis.size)
    with substituted(lead, laplace) as record:
        blocks, derivatives = enumerated_population_block(system, basis)
        extra, extra_derivatives = second_order.coherence_blocks(
            system,
            basis,
            retained=retained,
            counting=True,
            amplitude_floor=second_order.AMPLITUDE_FLOOR_SCALE * temperature**2,
            temperature=temperature,
            unequal=not system.equal_temperatures,
        )
    for store, source in ((blocks, extra), (derivatives, extra_derivatives)):
        for key, block in source.items():
            store[key] = store.get(key, 0.0) + block
    kernel = Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=derivatives,
        n_channels=system.n_channels,
    )
    return kernel, record
