"""Enumerating real-time diagrams from the rules, at any order.

The diagram set is **data**, not a control-flow trace. This module derives it
from the rules of [explainer:sec:rules] alone -- there is no transcribed table of
blocks -- and returns it as arrays with one row per diagram, so that the
integrals can be evaluated over whole columns and the enumeration itself can be
printed, diffed and asserted against an independent count.

## What labels a diagram

At order ``X`` there are ``2X`` vertices in superoperator (time) order: vertex 1
acts first on the initial density matrix, vertex ``2X`` last. Each vertex carries

* a **branch** ``p = +1`` (acting from the left of ``rho``, the ket side) or
  ``-1`` (from the right, the bra side);
* an **electron--hole** index ``eta = +1`` (creates a device electron) or ``-1``;
* the **channel** of the line it belongs to.

``X`` lines pair the vertices, each line joining two vertices of the same channel
and opposite ``eta``. The outer branches are fixed, ``p_1 = p_{2X} = +1``, and
``eta_1 = +1``; flipping them is the four-partner insertion
[explainer:eq:fourpartners], and inverting every index at once conjugates the
whole diagram, which is recovered by taking twice the real part
[explainer:eq:labelset].

## The five derived rules, each of which was a bug at some point

Everything else follows, and this module is where each rule is written exactly
once:

1. **State labels.** The pair starts at ``(i, i)``. Vertex ``k`` moves the ket if
   ``p_k = +1`` and the bra otherwise, and the moved index takes the fresh label
   ``nu_k``. The final vertex must return the pair to a population, so the
   population it lands on is whatever label the *other* side was holding.

2. **Cut energies.** The energy at cut ``k`` is ``E_ket - E_bra`` for the pair
   at that cut, and nothing simpler. It equals ``E_{nu_k} - E_i`` only when every
   vertex so far has been on the ket branch; [explainer:eq:cutenergies] states
   that special case as though it were general, and 8 of the 12 order-2 blocks
   violate it. This was one of the three silent errors in this lineage.

3. **Charges.** The moved index changes charge by ``p_k eta_k``. That single
   product reproduces the whole 12-row charge table of
   [explainer:sec:W2def] -- the sectors of ``nu_2``, ``nu_3`` and of the row
   pair -- with no table.

4. **Amplitudes.** A vertex contributes ``t^c_{upper, lower}`` when
   ``eta_k = +1`` and its complex conjugate when ``eta_k = -1``, where ``upper``
   and ``lower`` are the two states of its transition ordered by charge. The
   two-part rule in [explainer:sec:W2def] -- conjugate if the charge falls, then
   conjugate again if ``p = -1`` -- collapses to exactly this, because the two
   conditions coincide unless ``eta = -1``.

5. **Transfer.** A line with electron--hole index ``eta`` joining vertices with
   branches ``p`` and ``p'`` in vertex order transfers ``q = eta (p - p') / 2``
   electrons in its channel [explainer:eq:linetransfer]. Both vertices on the
   same branch means a virtual excursion and no net transfer; opposite branches
   means one electron, with the sign the line's direction gives it.

## Irreducibility

A cut between vertices ``k`` and ``k+1`` is crossed by line ``(a, b)`` when
``a <= k < b``. Rule (R5) discards any diagram with an uncrossed internal cut,
because those are the reducible ones the ``Q`` projectors already remove
[explainer:sec:rules]. At order 2 that kills the matching ``(1,2)(3,4)`` and
leaves two families, nested and crossed, which is why solvers have exactly two
integral families and not three.

The counts this produces -- 16 families at order 2, 640 at order 3, 37888 at
order 4 -- are asserted in ``tests/test_rtd_diagrams.py``. The order-2 count was
checked independently against the block table before that table was deleted.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

DIRECT = "direct"
EXCHANGE = "exchange"


def perfect_matchings(n_vertices: int) -> list[tuple[tuple[int, int], ...]]:
    """Every pairing of ``0 .. n_vertices-1`` into unordered pairs.

    Returned with each pair ordered and the list of pairs sorted by first
    element, so a matching has one canonical spelling.

    Parameters
    ----------
    n_vertices
        An even count.

    Returns
    -------
    list of tuple
        Each matching as a sorted tuple of ordered pairs.
    """
    if n_vertices % 2:
        raise ValueError("a diagram has an even number of vertices")
    if n_vertices == 0:
        return [()]
    first, *rest = range(n_vertices)
    matchings = []
    for index, partner in enumerate(rest):
        remaining = rest[:index] + rest[index + 1:]
        relabel = {position: vertex for position, vertex in enumerate(remaining)}
        for sub in perfect_matchings(len(remaining)):
            matchings.append(
                ((first, partner),)
                + tuple(
                    tuple(sorted((relabel[a], relabel[b]))) for a, b in sub
                )
            )
    return [tuple(sorted(matching)) for matching in matchings]


def crossing_number(matching: tuple[tuple[int, int], ...]) -> int:
    """How many pairs of lines cross, which is the fermionic sign exponent.

    Parameters
    ----------
    matching
        A matching from :func:`perfect_matchings`.

    Returns
    -------
    int
        How many pairs of lines cross.
    """
    return sum(
        1
        for index, (a, b) in enumerate(matching)
        for c, d in matching[index + 1:]
        if a < c < b < d or c < a < d < b
    )


def crossed_cuts(
    matching: tuple[tuple[int, int], ...], n_vertices: int
) -> tuple[tuple[int, ...], ...]:
    """For each internal cut, the indices of the lines crossing it.

    Cut ``k`` (``k = 1 .. n_vertices-1``) sits between vertices ``k-1`` and
    ``k`` in zero-based numbering, and line ``(a, b)`` crosses it when
    ``a < k <= b``.

    Parameters
    ----------
    matching
        A matching from :func:`perfect_matchings`.
    n_vertices
        The vertex count the matching was built for.

    Returns
    -------
    tuple of tuple
        One entry per internal cut, holding the indices of the lines that
        cross it.
    """
    return tuple(
        tuple(
            line
            for line, (a, b) in enumerate(matching)
            if a < cut <= b
        )
        for cut in range(1, n_vertices)
    )


def is_irreducible(
    matching: tuple[tuple[int, int], ...], n_vertices: int
) -> bool:
    """Rule (R5): every internal cut must be crossed by at least one line.

    Parameters
    ----------
    matching
        A matching from :func:`perfect_matchings`.
    n_vertices
        The vertex count the matching was built for.

    Returns
    -------
    bool
        ``True`` when every internal cut is crossed.
    """
    return all(crossed_cuts(matching, n_vertices))


@dataclass(frozen=True)
class DiagramFamily:
    """One diagram class: a matching, a branch word and a line orientation.

    Everything a family needs is derived once, here, and then applies to every
    choice of channels and states that fits it. Attributes are all in
    **zero-based vertex order**; labels are integers, ``0`` meaning the initial
    state ``i`` and ``k`` meaning ``nu_k``.
    """

    order: int
    matching: tuple[tuple[int, int], ...]
    branch: tuple[int, ...]
    electron_hole: tuple[int, ...]
    line_of_vertex: tuple[int, ...]
    crossings: int
    ket_label: tuple[int, ...]
    bra_label: tuple[int, ...]
    label_charge: tuple[int, ...]
    row_plus: int
    row_minus: int
    lines_at_cut: tuple[tuple[int, ...], ...]
    # Which labels the diagram starts and finishes on. For the population block
    # the column is one label used twice and the row is likewise; the
    # coherence-indexed blocks are exactly the cases where they differ.
    column_ket: int = 0
    column_bra: int = 0
    row_ket: int = 0
    row_bra: int = 0
    coherent_column: bool = False
    coherent_row: bool = False
    # The label each vertex's moved index lands on. Not ``vertex + 1``: a
    # coherence column starts with two labels, so the fresh ones begin at 2,
    # and the last vertex either closes onto a standing label or opens a new
    # one.
    created: tuple[int, ...] = ()

    @property
    def n_vertices(self) -> int:
        """How many vertices this family's diagrams carry.

        Returns
        -------
        int
            Twice the order.
        """
        return 2 * self.order

    @property
    def topology(self) -> str:
        """``direct`` for nested lines, ``exchange`` for crossed.

        Only meaningful at order 2, where there are exactly two irreducible
        matchings and they carry the two closed-form integral families.

        Returns
        -------
        str
            ``"direct"`` or ``"exchange"``; meaningful at order two only.
        """
        if self.order != 2:
            raise ValueError("the direct/exchange naming exists only at order 2")
        return DIRECT if self.crossings == 0 else EXCHANGE

    @property
    def sign(self) -> int:
        """``(-1)^crossings``: the fermionic sign of rule (R6).

        Returns
        -------
        int
            ``+1`` or ``-1``.
        """
        return -1 if self.crossings % 2 else 1

    def transition(self, vertex: int) -> tuple[int, int]:
        """``(upper, lower)`` labels of a vertex's transition, by charge.

        The vertex moves one side from the label it held to the label it takes,
        which is :attr:`created`. For a closed diagram the last vertex's label
        is the one the other side is already standing on; for an open one it is
        a fresh label and the diagram ends on a coherence.

        Parameters
        ----------
        vertex
            Which vertex, in diagram order from zero.

        Returns
        -------
        tuple of int
            ``(upper, lower)`` state labels of that vertex's transition.
        """
        before_ket = self.ket_label[vertex]
        before_bra = self.bra_label[vertex]
        after = self.created[vertex]
        before = before_ket if self.branch[vertex] > 0 else before_bra
        rises = self.branch[vertex] * self.electron_hole[vertex] > 0
        return (after, before) if rises else (before, after)

    def line_transfer(self, line: int, outer_branch: tuple[int, int]) -> int:
        """Electrons this line moves, given the two outer branch choices.

        ``outer_branch`` is ``(p_1, p_last)``, the pair the four-partner
        insertion runs over. Rule 5 of the module docstring.

        Parameters
        ----------
        line
            Which line, by index into the matching.
        outer_branch
            ``(p_1, p_last)``, the pair the four-partner insertion runs over.

        Returns
        -------
        int
            Electrons the line moves: ``+1``, ``-1`` or ``0``.
        """
        first, second = self.matching[line]
        branches = list(self.branch)
        branches[0] = outer_branch[0]
        branches[-1] = outer_branch[1]
        return (
            self.electron_hole[first] * (branches[first] - branches[second])
        ) // 2

    def cut_mu_signs(self, line_count: int) -> np.ndarray:
        """``(n_cuts, n_lines)`` matrix of ``eta_l`` where line ``l`` crosses.

        The chemical-potential offset at a cut is
        ``sum_{l crossing} eta_l mu_{c_l}`` -- the shift that puts each line's
        integration variable on its own lead's Fermi surface
        [explainer:sec:rules]. At order 2 this reproduces
        [explainer:eq:cutsdirect] and [explainer:eq:cutsexchange] without
        writing either down.

        Parameters
        ----------
        line_count
            How many lines the family carries.

        Returns
        -------
        numpy.ndarray
            ``(n_cuts, n_lines)``; ``eta_l`` where line ``l`` crosses that cut and
            zero where it does not.
        """
        signs = np.zeros((self.n_vertices - 1, line_count), dtype=int)
        for cut, lines in enumerate(self.lines_at_cut):
            for line in lines:
                signs[cut, line] = self.electron_hole[self.matching[line][0]]
        return signs


def _build_family(
    order: int,
    matching: tuple[tuple[int, int], ...],
    branch: tuple[int, ...],
    line_orientation: tuple[int, ...],
    *,
    coherent_column: bool = False,
    coherent_row: bool = False,
) -> DiagramFamily:
    """Derive a family's labels and charges from its defining words.

    The two flags decide what the diagram is allowed to start and finish on,
    and they are the whole difference between the population block and the
    three coherence-indexed ones [explainer:sec:partial].

    ``coherent_column``
        The pair the diagram starts from. ``False`` starts it on a population,
        both indices on label 0. ``True`` gives the two sides *separate*
        starting labels, 0 and 1, which is what a coherence is.
    ``coherent_row``
        What the last vertex is allowed to do. ``False`` requires it to move
        its index onto the label the other side already holds, so the diagram
        lands on a population -- that requirement is what makes the ordinary
        block ``dd``. ``True`` lets it take a fresh label instead, leaving the
        two sides on different states, which is a coherence.
    """
    n_vertices = 2 * order
    line_of_vertex = [0] * n_vertices
    for line, (first, second) in enumerate(matching):
        line_of_vertex[first] = line
        line_of_vertex[second] = line

    # Rule: paired vertices carry opposite eta. The orientation word gives the
    # eta of each line's earlier vertex; line 0 is fixed to +1 by convention.
    electron_hole = [0] * n_vertices
    for line, (first, second) in enumerate(matching):
        electron_hole[first] = line_orientation[line]
        electron_hole[second] = -line_orientation[line]

    # Rule 1: label bookkeeping. Entry k is the pair standing at cut k. Entry 0
    # is the initial pair -- (i, i) on one label for a population column, or
    # (i, j) on two separate labels for a coherence column.
    ket_label = [0]
    bra_label = [1 if coherent_column else 0]
    # Rule 3: charge of the moved index changes by p * eta. Both members of the
    # initial pair sit in the same charge sector, whether or not they are the
    # same state.
    label_charge = [0, 0] if coherent_column else [0]
    created: list[int] = []
    for vertex in range(n_vertices - 1):
        fresh = len(label_charge)
        created.append(fresh)
        step = branch[vertex] * electron_hole[vertex]
        if branch[vertex] > 0:
            source = label_charge[ket_label[-1]]
            ket_label.append(fresh)
            bra_label.append(bra_label[-1])
        else:
            source = label_charge[bra_label[-1]]
            bra_label.append(fresh)
            ket_label.append(ket_label[-1])
        label_charge.append(source + step)

    # Rule 1, at the end. The last vertex moves one side. Landing it on the
    # label the other side already holds terminates the diagram on a
    # population; letting it take a fresh label leaves a coherence.
    moved_is_ket = branch[-1] > 0
    standing = bra_label[-1] if moved_is_ket else ket_label[-1]
    if coherent_row:
        final = len(label_charge)
        source = label_charge[ket_label[-1] if moved_is_ket else bra_label[-1]]
        label_charge.append(source + branch[-1] * electron_hole[-1])
    else:
        final = standing
    created.append(final)
    row_ket, row_bra = (final, standing) if moved_is_ket else (standing, final)

    # The four-partner insertion's two choices [explainer:eq:fourpartners],
    # meaningful only for a population row, where the diagram closes.
    row_plus, row_minus = (
        (standing, ket_label[-1]) if moved_is_ket
        else (standing, bra_label[-1])
    )

    return DiagramFamily(
        order=order,
        matching=matching,
        branch=branch,
        electron_hole=tuple(electron_hole),
        line_of_vertex=tuple(line_of_vertex),
        crossings=crossing_number(matching),
        ket_label=tuple(ket_label),
        bra_label=tuple(bra_label),
        label_charge=tuple(label_charge),
        row_plus=row_plus,
        row_minus=row_minus,
        column_ket=0,
        column_bra=1 if coherent_column else 0,
        row_ket=row_ket,
        row_bra=row_bra,
        coherent_column=coherent_column,
        coherent_row=coherent_row,
        created=tuple(created),
        lines_at_cut=crossed_cuts(matching, n_vertices),
    )


@lru_cache(maxsize=8)
def families(order: int) -> tuple[DiagramFamily, ...]:
    """Every irreducible diagram family at the given order.

    The outer branches are fixed to ``+1`` and line 0's orientation to ``+1``,
    per [explainer:eq:labelset]; the free words are the inner branches and the
    remaining line orientations, together with the matching.

    Parameters
    ----------
    order
        The diagram order; ``order`` vertices pairs is ``2 * order``.

    Returns
    -------
    tuple of DiagramFamily
        Every irreducible family, outer branches fixed.
    """
    if order < 1:
        raise ValueError("the RTD order is at least 1")
    n_vertices = 2 * order
    result = []
    for matching in perfect_matchings(n_vertices):
        if not is_irreducible(matching, n_vertices):
            continue
        inner_branches = product((+1, -1), repeat=n_vertices - 2)
        orientations = product((+1, -1), repeat=order - 1)
        for inner, rest in product(inner_branches, orientations):
            branch = (+1,) + inner + (+1,)
            line_orientation = (+1,) + rest
            result.append(
                _build_family(order, matching, branch, line_orientation)
            )
    return tuple(result)


@lru_cache(maxsize=8)
def coherence_families(order: int) -> tuple[DiagramFamily, ...]:
    """Families whose row, column, or both, is a coherence.

    These are the diagrams ``families`` deliberately does not generate: it
    closes every diagram onto a population, which is what makes it the ``dd``
    block. The three others [explainer:sec:partial] are the same rules with
    that closure relaxed at one end or both.

    Two differences from :func:`families`, and the second is the important one.

    The outer branches are **free** here rather than fixed to ``+1``. For the
    population block they can be fixed because flipping them maps a diagram
    onto another of the same magnitude, so one evaluated integral fills four
    kernel entries [explainer:eq:fourpartners] -- and the note says in so many
    words that this insertion rule does not cover coherence outer labels. It
    does not have to: enumerating the four branch words explicitly is
    *provably* the same thing for the population block, checked to 1e-19 in
    ``tests/test_rtd_diagrams.py``, so the shortcut is bypassed here rather
    than re-derived.

    The cost is a factor of four in the number of families, which is why the
    population block keeps the shortcut and only these blocks pay for it.

    Parameters
    ----------
    order
        The diagram order.

    Returns
    -------
    tuple of DiagramFamily
        The families whose row, column or both is a coherence.
    """
    if order < 1:
        raise ValueError("the RTD order is at least 1")
    n_vertices = 2 * order
    result = []
    for matching in perfect_matchings(n_vertices):
        if not is_irreducible(matching, n_vertices):
            continue
        for branch in product((+1, -1), repeat=n_vertices):
            for rest in product((+1, -1), repeat=order - 1):
                for coherent_column, coherent_row in (
                    (True, False), (False, True), (True, True),
                ):
                    result.append(
                        _build_family(
                            order, matching, branch, (+1,) + rest,
                            coherent_column=coherent_column,
                            coherent_row=coherent_row,
                        )
                    )
    return tuple(result)


def family_count(order: int) -> int:
    """How many irreducible families the rules give at this order.

    Cheap enough to call on orders whose families would not fit in memory, and
    it is the number ``tests/test_rtd_diagrams.py`` pins.

    Parameters
    ----------
    order
        The diagram order.

    Returns
    -------
    int
        How many irreducible families the rules give, without building them.
    """
    n_vertices = 2 * order
    irreducible = sum(
        1
        for matching in perfect_matchings(n_vertices)
        if is_irreducible(matching, n_vertices)
    )
    return irreducible * 2 ** (n_vertices - 2) * 2 ** (order - 1)
