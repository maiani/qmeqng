"""How a kernel depends on the *set* of channels it was built from.

A diagram at order ``X`` contracts ``X`` lead lines, and each line belongs to
one channel. So a diagram reads at most ``X`` distinct channels, and a kernel
truncated at order ``X`` is a sum of terms each of which sees only a small
subset of the reservoirs. Written as a Mobius residual over subsets ``S`` of
the channels,

    Delta(S) = sum_{T subset S} (-1)^(|S| - |T|) K(T),

where ``K(T)`` is the kernel of the same dot with only the channels ``T``
attached, the claims are

    Delta(S) = 0 whenever |S| > X,          K(all) = sum_S Delta(S),

and, separately, that each ``Delta(S)`` with ``|S| <= X`` is *not* zero. At
first order this collapses to plain additivity, ``K = sum_c K({c})``, with one
nonvanishing term per channel. At second order the pair terms are the genuine
cross-channel diagrams -- a line from one reservoir nested inside or crossed
with a line from another.

## Two claims, catching two different defects, and neither catches the other

**The residuals catch accumulation defects.** An implementation that loops over
channels into a shared array can drop one, add one twice, or assign where it
meant to add. Such a defect needs more than one channel to show itself, so a
single-channel build is free of it, and the sum of single-channel builds then
disagrees with the full one. This is invisible to the invariants in
``test_invariants.py``: the result is still a generator built from *some* set
of amplitudes, so its columns still sum to zero, it still preserves Hermiticity
and positivity, its currents still sum to zero, and it still carries the right
power of ``Gamma``. Reproducing that defect in
:func:`~qmeqng.lindblad.lamb_shift` fails four assertions here and none of the
75 in ``test_invariants.py``.

**The residuals do not catch omissions**, because a restricted build omits the
same diagrams and both sides of the reconstruction move together. Dropping
every cross-channel fourth-order diagram leaves ``Delta({c,c'}) = 0`` and the
reconstruction exact. What sees that is the second claim -- that those terms
are nonzero -- which is why it is asserted separately rather than left as an
obvious consequence.

Neither claim is a statement about the *values* of the blocks, and this file
should not be read as one: it constrains which reservoirs a term may read and
how many times it is counted, not what it evaluates to. The numbers are graded
against exact solutions in ``test_negf_orders.py`` and against closed forms in
``test_analytic_oracles.py``.

The residuals are exact rather than asymptotic: the same diagram rows are
evaluated by the same integrals either way, so the two sides agree to the last
bit and the tolerances below are roundoff on the block scale.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np
import pytest

import systems

from qmeqng import lindblad
from qmeqng.kernel import Kernel, PairBasis
from qmeqng.rtd.first_order import first_order_kernel
from qmeqng.rtd.second_order import second_order_kernel
from qmeqng.system import System

# A kernel's blocks or derivatives: transfer vector -> matrix. `Kernel` hands
# these out as a read-only Mapping, so the helpers accept that; they build and
# return plain dicts, which the GKLS test then adjusts in place.
Store = Mapping[tuple[int, ...], np.ndarray]
Blocks = dict[tuple[int, ...], np.ndarray]

# Weak enough that every method is inside its domain, matching the rest of the
# suite. Nothing here depends on it -- the identities are exact at any coupling
# -- but it keeps the reported residuals and magnitudes readable.
WEAK = 0.02

# Roundoff on the block scale. The second-order residual is looser than the
# first-order one because it is a signed sum over subsets rather than a single
# difference, so cancellation costs it a few digits.
EXACT = 1e-13
SIGNED = 1e-11

# A Mobius term counts as present if it reaches this fraction of the kernel it
# belongs to. Cross-channel cotunnelling is a small part of a fourth-order
# kernel but not a vanishing one; the margin between this and the roundoff
# floor above is four orders of magnitude, so the two claims cannot be
# satisfied by the same number.
PRESENT = 1e-7


def restrict(system: System, keep: Sequence[int]) -> System:
    """The same dot with only the channels ``keep`` attached.

    The eigenbasis is a property of ``H_dot`` alone, so slicing the per-channel
    arrays leaves the states, energies and charges bit-identical: the restricted
    kernel is built on the same basis as the full one and the blocks are
    directly comparable. A per-channel field added to :class:`System` has to be
    sliced here too, and its shape check will say so.
    """
    keep = list(keep)
    return replace(
        system,
        amplitudes=system.amplitudes[keep],
        mu=system.mu[keep],
        temperature=system.temperature[keep],
        channel_names=tuple(system.channel_names[c] for c in keep),
        couplings=None if system.couplings is None else system.couplings[keep],
    )


def embed(
    kernel: Kernel, keep: Sequence[int], n_channels: int
) -> tuple[Blocks, Blocks]:
    """Re-key a restricted kernel's transfer vectors into the full channel set.

    A kernel built on ``|keep|`` channels indexes its blocks by transfer
    vectors of that length. Scattering those entries back to their original
    positions, and zero elsewhere, is what makes the sums below well defined.
    """
    blocks: Blocks = {}
    derivatives: Blocks = {}
    for source, target in ((kernel.blocks, blocks), (kernel.derivatives, derivatives)):
        for transfer, block in source.items():
            full = [0] * n_channels
            for position, channel in enumerate(keep):
                full[channel] = transfer[position]
            key = tuple(full)
            target[key] = target.get(key, 0.0) + np.asarray(block)
    return blocks, derivatives


def combine(terms: Sequence[tuple[float, Store]]) -> Blocks:
    """``sum_i weight_i * store_i``, over the union of the transfer keys."""
    total: Blocks = {}
    for weight, store in terms:
        for transfer, block in store.items():
            total[transfer] = total.get(transfer, 0.0) + weight * block
    return total


def residual(left: Store, right: Store) -> float:
    """``max |left - right|`` over the union of the transfer keys."""
    worst = 0.0
    for transfer in set(left) | set(right):
        difference = np.asarray(left.get(transfer, 0.0)) - np.asarray(
            right.get(transfer, 0.0)
        )
        worst = max(worst, float(np.abs(difference).max(initial=0.0)))
    return worst


def magnitude(store: Store) -> float:
    """The largest entry of any block, as the scale a residual is read against."""
    return max(
        (float(np.abs(np.asarray(block)).max(initial=0.0)) for block in store.values()),
        default=0.0,
    )


Build = Callable[[System], Kernel]


def mobius(
    build: Build, system: System, subset: Sequence[int]
) -> tuple[Blocks, Blocks]:
    """``Delta(subset)``: the part of the kernel genuinely reading all of it."""
    order = len(subset)
    blocks: list[tuple[float, Store]] = []
    derivatives: list[tuple[float, Store]] = []
    for size in range(1, order + 1):
        sign = float((-1) ** (order - size))
        for part in itertools.combinations(subset, size):
            restricted = embed(build(restrict(system, part)), part, system.n_channels)
            blocks.append((sign, restricted[0]))
            derivatives.append((sign, restricted[1]))
    return combine(blocks), combine(derivatives)


@pytest.fixture(scope="module", params=["interacting", "phased"])
def system(request) -> System:
    """Four channels on an interacting dot, and three with a flux.

    The second is ``three_leads``: complex amplitudes, three unequal
    temperatures, and a third reservoir, without which no subset of size three
    exists and the second-order truncation claim could not be stated at all.
    """
    if request.param == "interacting":
        return systems.interacting_dot(scale=WEAK)
    return systems.three_leads().at(WEAK)


# -- accumulation: the reconstructions -----------------------------------


def test_the_lamb_shift_is_a_sum_over_its_channels(system):
    """``H_LS = sum_c H_LS^c``, in each of the three closures.

    The reservoirs enter the shift through separate intermediate-state sums
    with their own ``mu`` and ``T``, and nothing couples them at this order, so
    the shift of the whole device is the sum of the shifts of its parts. The
    shift is assembled by accumulating a value per channel into a shared
    matrix, which is exactly the shape that loses a term to an assignment.
    """
    for weight in ("secular", "arithmetic", "ule"):
        full = lindblad.lamb_shift(system, weight)
        parts = sum(
            lindblad.lamb_shift(restrict(system, [channel]), weight)
            for channel in range(system.n_channels)
        )
        worst = float(np.abs(full - parts).max())
        scale = max(float(np.abs(full).max()), 1e-300)
        assert worst < EXACT * scale, (
            f"the {weight!r} Lamb shift of the whole device is not the sum of "
            f"its channels' (residual {worst:.3e} on a scale of {scale:.3e})"
        )


def test_the_gkls_generator_is_its_free_part_plus_one_term_per_channel(system):
    """``L = L_0 + sum_c D_c``, with ``L_0`` counted once and not once per channel.

    The GKLS generator carries the coupling-independent ``-i[H_dot, .]``
    alongside the dissipators, and a restricted build carries it too, so the
    free Liouvillian is held out of the sum explicitly. Doing so is what makes
    this a statement about the dissipative part rather than about the channel
    count.
    """
    basis = PairBasis.from_charges(system.charges)
    free = basis.free_liouvillian(system.energies)
    zero = tuple([0] * system.n_channels)
    for secular in (False, True):

        def build(target: System) -> Kernel:
            return lindblad.gkls_kernel(
                target, basis, secular=secular, lamb_shift_weight="ule"
            )

        full = build(system)
        parts = combine(
            [
                (
                    1.0,
                    embed(
                        build(restrict(system, [channel])), [channel], system.n_channels
                    )[0],
                )
                for channel in range(system.n_channels)
            ]
        )
        # Each restricted build contributed one copy of L_0, so all but one of
        # them are spurious in the sum.
        parts[zero] = parts[zero] - (system.n_channels - 1) * free
        worst = residual(full.blocks, parts)
        scale = max(magnitude(full.blocks), 1e-300)
        assert worst < EXACT * scale, (
            f"the secular={secular} GKLS dissipator is not one term per "
            f"channel (residual {worst:.3e} on a scale of {scale:.3e})"
        )


def test_a_first_order_kernel_is_one_channel_at_a_time(system):
    """``K^(1) = sum_c K^(1)({c})``, blocks and Laplace derivatives alike.

    One contracted line, one channel: no first-order diagram reads two
    reservoirs, so the kernel is additive outright.
    """
    full = first_order_kernel(system)
    parts = [
        embed(
            first_order_kernel(restrict(system, [channel])),
            [channel],
            system.n_channels,
        )
        for channel in range(system.n_channels)
    ]
    for name, index in (("blocks", 0), ("derivatives", 1)):
        reference = getattr(full, name)
        summed = combine([(1.0, part[index]) for part in parts])
        worst = residual(reference, summed)
        scale = max(magnitude(reference), 1e-300)
        assert worst < EXACT * scale, (
            f"the first-order {name} are not the sum of the single-channel "
            f"builds (residual {worst:.3e} on a scale of {scale:.3e})"
        )


def test_a_second_order_kernel_is_its_channels_and_their_pairs(system):
    """``K^(2) = sum_c Delta({c}) + sum_{c<c'} Delta({c,c'})``.

    Two contracted lines, so a fourth-order diagram reads one channel or two.
    This says the one- and two-channel parts add up to the whole; that they are
    individually nonzero is the separate claim below, and this test would pass
    without it.
    """
    full = second_order_kernel(system)
    channels = range(system.n_channels)
    terms = [
        mobius(second_order_kernel, system, subset)
        for size in (1, 2)
        for subset in itertools.combinations(channels, size)
    ]
    for name, index in (("blocks", 0), ("derivatives", 1)):
        reference = getattr(full, name)
        summed = combine([(1.0, term[index]) for term in terms])
        worst = residual(reference, summed)
        scale = max(magnitude(reference), 1e-300)
        assert worst < SIGNED * scale, (
            f"the second-order {name} are not their one- and two-channel parts "
            f"(residual {worst:.3e} on a scale of {scale:.3e})"
        )


def test_no_second_order_diagram_reads_three_reservoirs(system):
    """``Delta(S) = 0`` for ``|S| = 3``: the expansion truncates where the order does.

    Two lines cannot reach three channels. A kernel that coupled three -- an
    intermediate sum taken over the wrong index set, say -- would still
    reconstruct, because the reconstruction above is fitted from subsets of
    size at most two and would simply absorb the excess.
    """
    scale = max(magnitude(second_order_kernel(system).blocks), 1e-300)
    for subset in itertools.combinations(range(system.n_channels), 3):
        blocks, derivatives = mobius(second_order_kernel, system, subset)
        for name, store in (("blocks", blocks), ("derivatives", derivatives)):
            assert magnitude(store) < SIGNED * scale, (
                f"channels {subset} have a genuine three-channel {name} term "
                f"at second order ({magnitude(store):.3e} on a scale of "
                f"{scale:.3e})"
            )


# -- omission: the terms that must be there ------------------------------


def test_every_channel_carries_a_first_order_term(system):
    """``Delta({c}) != 0`` for each channel.

    A reservoir that couples to the dot has golden-rule rates. Dropping one
    from the enumeration leaves a kernel that is still exactly additive over
    the remaining channels, so the reconstruction above cannot see it and this
    is what does.
    """
    scale = max(magnitude(first_order_kernel(system).blocks), 1e-300)
    for channel in range(system.n_channels):
        blocks, _ = embed(
            first_order_kernel(restrict(system, [channel])),
            [channel],
            system.n_channels,
        )
        assert magnitude(blocks) > PRESENT * scale, (
            f"channel {system.channel_names[channel]!r} contributes nothing at "
            f"first order ({magnitude(blocks):.3e} on a scale of {scale:.3e})"
        )


def test_every_channel_pair_carries_a_cross_channel_term(system):
    """``Delta({c,c'}) != 0`` for each pair: the two lines may come from different leads.

    A fourth-order diagram whose two lines belong to different reservoirs is
    ordinary cross-lead cotunnelling, and every pair of coupled channels has
    some. Restricting the line pairs to one channel -- implementing only the
    same-lead diagrams -- leaves every reconstruction in this file exact and
    every structural invariant intact, and is caught here alone.
    """
    scale = max(magnitude(second_order_kernel(system).blocks), 1e-300)
    for pair in itertools.combinations(range(system.n_channels), 2):
        blocks, _ = mobius(second_order_kernel, system, pair)
        names = tuple(system.channel_names[c] for c in pair)
        assert magnitude(blocks) > PRESENT * scale, (
            f"channels {names} have no cross-channel second-order term "
            f"({magnitude(blocks):.3e} on a scale of {scale:.3e})"
        )
