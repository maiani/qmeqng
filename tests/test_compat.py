"""How :mod:`qmeqng.compat` reads QmeQ's input forms, without QmeQ installed.

``tests/test_qmeq_crosscheck.py`` grades the conversion against QmeQ itself and
skips where QmeQ is absent. What is checked here needs no QmeQ, because it is a
statement about QmeQ's input rule rather than about its numbers: a ``list`` is
rows and an ``ndarray`` is a dense matrix, told apart by type
(``qdot.make_hsingle_dict``, ``leadstun.make_tleads_dict``), and a dense
``hsingle`` under ``herm_hs`` is read from its upper triangle. Reading an array
by its shape instead once misread a dense three-mode ``hsingle`` as three
``[i, j, value]`` rows, with no error.
"""

from __future__ import annotations

import numpy as np
import pytest

from qmeqng.compat import CompatError, system_from_qmeq

HSINGLE = {(0, 0): -0.4, (1, 1): 0.2, (2, 2): 0.8, (0, 1): 0.3j, (1, 2): -0.2 + 0.1j}
TLEADS = {(0, 0): 0.15, (0, 1): 0.04j, (1, 1): 0.12, (1, 2): -0.09j}
SHARED = dict(nsingle=3, nleads=2, mulst=[0.4, -0.4], tlst=[0.5, 0.7])


def spectrum(system):
    return np.sort(system.energies)


def test_a_dense_hsingle_is_the_matrix_and_its_lower_triangle_is_ignored():
    """Three modes, so the array has three columns and could pass for rows."""
    dense = np.array(
        [
            [-0.4, 0.3j, 0.0],
            [123.0, 0.2, -0.2 + 0.1j],
            [456.0, 789.0, 0.8],
        ]
    )
    from_dict = system_from_qmeq(hsingle=HSINGLE, tleads=TLEADS, **SHARED)
    from_array = system_from_qmeq(hsingle=dense, tleads=TLEADS, **SHARED)
    np.testing.assert_allclose(spectrum(from_array), spectrum(from_dict), atol=1e-13)


def test_without_herm_hs_a_dense_hsingle_is_read_whole():
    matrix = np.array(
        [
            [-0.4, 0.3j, 0.0],
            [-0.3j, 0.2, -0.2 + 0.1j],
            [0.0, -0.2 - 0.1j, 0.8],
        ]
    )
    whole = system_from_qmeq(hsingle=matrix, tleads=TLEADS, herm_hs=False, **SHARED)
    reference = system_from_qmeq(hsingle=HSINGLE, tleads=TLEADS, **SHARED)
    np.testing.assert_allclose(spectrum(whole), spectrum(reference), atol=1e-13)


def test_a_list_of_rows_and_a_dense_tleads_agree_with_the_dict():
    rows = [[lead, mode, value] for (lead, mode), value in TLEADS.items()]
    dense = np.zeros((2, 3), dtype=complex)
    for (lead, mode), value in TLEADS.items():
        dense[lead, mode] = value
    reference = system_from_qmeq(hsingle=HSINGLE, tleads=TLEADS, **SHARED)
    for form in (rows, dense):
        other = system_from_qmeq(hsingle=HSINGLE, tleads=form, **SHARED)
        np.testing.assert_allclose(
            np.abs(other.amplitudes), np.abs(reference.amplitudes), atol=1e-13
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("hsingle", {(0, 3): 0.1}),
        ("tleads", {(0, 5): 0.1}),
    ],
)
def test_an_index_outside_the_modes_is_refused_by_name(field, value):
    arguments = dict(hsingle=HSINGLE, tleads=TLEADS, **SHARED)
    arguments[field] = value
    with pytest.raises(CompatError, match=field):
        system_from_qmeq(**arguments)
