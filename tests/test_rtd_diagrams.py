"""The enumeration, against the block table it replaces.

The twelve-row charge table of [explainer:sec:W2def] used to be transcribed by
hand; here it is derived from the rules, so the table becomes a test rather than
an input. Every row of it is checked, including the row-pair labels the note
spells out for only two of the twelve blocks.
"""
from __future__ import annotations

import pytest

from qmeqng.rtd import diagrams

# [explainer:sec:W2def], as charge offsets from N_i:
#   (eta_2, p_2, p_3, topology) -> (N_nu2, N_nu3, N_lambda+, N_lambda-)
BLOCK_TABLE = {
    (+1, +1, +1, "direct"): (2, 1, 0, 1),
    (+1, +1, +1, "exchange"): (2, 1, 0, 1),
    (+1, +1, -1, "direct"): (2, 1, 1, 2),
    (+1, +1, -1, "exchange"): (2, 1, 1, 2),
    (+1, -1, +1, "direct"): (-1, 0, -1, 0),
    (+1, -1, +1, "exchange"): (-1, 0, -1, 0),
    (+1, -1, -1, "direct"): (-1, 0, 0, 1),
    (+1, -1, -1, "exchange"): (-1, 0, 0, 1),
    (-1, +1, +1, "direct"): (0, 1, 0, 1),
    (-1, +1, +1, "exchange"): (0, -1, 0, -1),
    (-1, +1, -1, "direct"): (0, -1, -1, 0),
    (-1, +1, -1, "exchange"): (0, 1, 1, 0),
    (-1, -1, +1, "direct"): (1, 2, 1, 2),
    (-1, -1, +1, "exchange"): (1, 0, 1, 0),
    (-1, -1, -1, "direct"): (1, 0, 0, 1),
    (-1, -1, -1, "exchange"): (1, 2, 2, 1),
}

# The row-pair labels, which the note gives for only two blocks. They turn out
# to depend on the branch word alone: 0 = i, k = nu_k.
ROW_LABELS = {(+1, +1): (0, 3), (+1, -1): (3, 2), (-1, +1): (2, 3), (-1, -1): (3, 1)}


def test_matching_counts_are_the_double_factorial():
    for vertices, expected in ((2, 1), (4, 3), (6, 15), (8, 105)):
        assert len(diagrams.perfect_matchings(vertices)) == expected


def test_only_two_of_the_three_order_two_matchings_are_irreducible():
    """The reducible one leaves the middle cut uncrossed, which is why solvers
    have a nested and a crossed family and not three."""
    matchings = diagrams.perfect_matchings(4)
    irreducible = [m for m in matchings if diagrams.is_irreducible(m, 4)]
    assert len(irreducible) == 2
    assert ((0, 1), (2, 3)) in matchings
    assert not diagrams.is_irreducible(((0, 1), (2, 3)), 4)


def test_crossing_number_distinguishes_nested_from_crossed():
    assert diagrams.crossing_number(((0, 3), (1, 2))) == 0
    assert diagrams.crossing_number(((0, 2), (1, 3))) == 1


@pytest.mark.parametrize(
    ("order", "expected"), [(1, 1), (2, 16), (3, 640), (4, 37888)]
)
def test_family_counts(order, expected):
    """Order 2's count was checked independently against the block table before
    that table was deleted; the others follow from the same predicate."""
    assert diagrams.family_count(order) == expected


def test_order_two_families_reproduce_the_block_table():
    families = diagrams.families(2)
    assert len(families) == len(BLOCK_TABLE)
    seen = set()
    for family in families:
        key = (
            family.electron_hole[1],
            family.branch[1],
            family.branch[2],
            family.topology,
        )
        assert key not in seen, "families must be distinct"
        seen.add(key)
        assert family.label_charge[1] == 1, "nu_1 is always one charge up"
        got = (
            family.label_charge[2],
            family.label_charge[3],
            family.label_charge[family.row_plus],
            family.label_charge[family.row_minus],
        )
        assert got == BLOCK_TABLE[key], f"block {key}"
    assert seen == set(BLOCK_TABLE)


def test_row_labels_depend_only_on_the_branch_word():
    for family in diagrams.families(2):
        expected = ROW_LABELS[(family.branch[1], family.branch[2])]
        assert (family.row_plus, family.row_minus) == expected


def test_first_order_has_one_family_with_one_cut():
    (family,) = diagrams.families(1)
    assert family.n_vertices == 2
    assert family.matching == ((0, 1),)
    assert family.electron_hole == (+1, -1), "paired vertices have opposite eta"
    assert family.lines_at_cut == ((0,),), "the single cut must be crossed"
    assert family.sign == 1


def test_paired_vertices_share_a_line_and_oppose_in_eta():
    for family in diagrams.families(2):
        for line, (first, second) in enumerate(family.matching):
            assert family.line_of_vertex[first] == line
            assert family.line_of_vertex[second] == line
            assert (
                family.electron_hole[first] == -family.electron_hole[second]
            )


def test_outer_branches_and_the_first_line_are_fixed_by_convention():
    for family in diagrams.families(2):
        assert family.branch[0] == +1 and family.branch[-1] == +1
        assert family.electron_hole[0] == +1


def test_cut_mu_signs_reproduce_the_published_referencing():
    """[explainer:eq:cutsdirect] and [explainer:eq:cutsexchange]: the nested
    family measures both outer cuts from mu_1, the crossed one from mu_1 and
    eta_2 mu_2."""
    for family in diagrams.families(2):
        signs = family.cut_mu_signs(2)
        eta2 = family.electron_hole[1]
        assert signs[0].tolist() == [1, 0], "cut 1 sees the first line only"
        assert signs[1].tolist() == [1, eta2], "cut 2 sees both"
        if family.topology == diagrams.DIRECT:
            assert signs[2].tolist() == [1, 0]
        else:
            assert signs[2].tolist() == [0, eta2]


def test_line_transfer_is_zero_when_both_ends_share_a_branch():
    """A line whose two vertices sit on the same side of the density matrix is a
    virtual excursion: the electron left and came back [explainer:eq:linetransfer]."""
    for family in diagrams.families(2):
        for line in range(len(family.matching)):
            for outer in ((+1, +1), (+1, -1), (-1, +1), (-1, -1)):
                branches = list(family.branch)
                branches[0], branches[-1] = outer
                first, second = family.matching[line]
                transfer = family.line_transfer(line, outer)
                if branches[first] == branches[second]:
                    assert transfer == 0
                else:
                    assert abs(transfer) == 1


def test_transition_labels_are_charge_adjacent():
    for family in diagrams.families(2):
        for vertex in range(family.n_vertices):
            upper, lower = family.transition(vertex)
            assert (
                family.label_charge[upper] - family.label_charge[lower] == 1
            ), "a vertex joins two charge-adjacent labels, upper first"


def test_topology_naming_is_refused_above_order_two():
    (family,) = diagrams.families(1)
    with pytest.raises(ValueError, match="only at order 2"):
        family.topology


def test_order_zero_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        diagrams.families(0)
