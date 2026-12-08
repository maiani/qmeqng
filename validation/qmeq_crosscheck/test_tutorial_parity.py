"""The tutorials' models, solved by QmeQ as well, and asserted equal.

The tutorials teach this package and do not import QmeQ; the comparison lives
here, where AGENTS.md puts cross-validation: author-side, never imported by
``src``. Asserted rather than printed, and tight -- these are the same
approximations written twice, so they agree to machine precision rather than
approximately.

Amplitude conventions: QmeQ's ``tleads`` entry ``t`` and this package's
``coupling`` entry ``g`` are related by ``g = sqrt(2 pi) t``. Nothing else
converts; there is no bandwidth here because these kernels are cutoff free.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng

qmeq = pytest.importorskip("qmeq", reason="author-side cross-check")

# The single orbital of examples/01_first_transport_calculation.ipynb.
GATE, FIELD, CHARGING = 0.0, 0.0, 20.0
BIAS, TEMPERATURE, GAMMA = 0.5, 1.0, 0.5

# A spinless serial double dot at strong coupling.
DD_CHARGING, DD_BIAS, DD_TEMPERATURE, DD_GAMMA = 5.0, 0.5, 2.0, 1.0


def _single_orbital_ng():
    dot = ng.Hubbard(
        sites=("d",), spinful=True, energy=GATE, zeeman=FIELD, charging=CHARGING
    )
    leads = ng.biased(
        [
            ng.Lead(
                side,
                mu=0.0,
                temperature=TEMPERATURE,
                coupling={"d": np.sqrt(GAMMA)},
                spinful=True,
            )
            for side in ("L", "R")
        ],
        bias=BIAS,
    )
    return dot.wire(leads), ng.counters_of(leads)


def _single_orbital_qmeq(kerntype):
    amplitude = np.sqrt(GAMMA / (2.0 * np.pi))
    builder = qmeq.Builder(
        nsingle=2,
        hsingle={(0, 0): GATE + FIELD / 2, (1, 1): GATE - FIELD / 2},
        coulomb={(0, 1, 1, 0): CHARGING},
        nleads=4,
        tleads={
            (0, 0): amplitude,
            (1, 0): amplitude,
            (2, 1): amplitude,
            (3, 1): amplitude,
        },
        mulst={0: BIAS / 2, 1: -BIAS / 2, 2: BIAS / 2, 3: -BIAS / 2},
        tlst={index: TEMPERATURE for index in range(4)},
        dband=1.0e5,
        kerntype=kerntype,
        itype=1,
    )
    builder.solve()
    # QmeQ's channel order here is (L up, R up, L down, R down).
    return float(builder.current[0] + builder.current[2])


@pytest.mark.parametrize(
    "theirs,ours", [("pyPauli", "RTD1"), ("pyRedfield", "Redfield")]
)
def test_the_first_tutorial_agrees_with_qmeq(theirs, ours):
    """Same approximation, written twice, in different conventions."""
    system, counters = _single_orbital_ng()
    mine = ng.solve(system, ours, counting=False, counters=counters).current["I_L"]
    assert mine == pytest.approx(_single_orbital_qmeq(theirs), rel=1e-12)


def test_qmeq_1vN_coincides_on_a_model_with_no_coherence():
    """``1vN`` is a third approximation and pairs with neither of ours.

    On a single orbital at zero field there is no same-charge coherence for
    the three to differ over, so it lands on the same number. That is a
    property of this model, which is why it is a separate test saying so
    rather than a row in the table above.
    """
    system, counters = _single_orbital_ng()
    mine = ng.solve(system, "Redfield", counting=False, counters=counters).current[
        "I_L"
    ]
    assert mine == pytest.approx(_single_orbital_qmeq("py1vN"), rel=1e-12)


@pytest.mark.parametrize("gate,hopping", [(0.0, 2.0), (-2.5, 1.0), (2.5, 4.0)])
def test_the_spinless_double_dot_tutorial_agrees_with_qmeq(gate, hopping):
    dot = ng.Hubbard(
        sites=("l", "r"),
        energy=gate,
        hopping={("l", "r"): hopping},
        interaction={("l", "r"): DD_CHARGING},
        spinful=False,
    )
    leads = ng.biased(
        [
            ng.Lead(
                "L",
                mu=0.0,
                temperature=DD_TEMPERATURE,
                coupling={"l": np.sqrt(DD_GAMMA)},
                spinful=False,
            ),
            ng.Lead(
                "R",
                mu=0.0,
                temperature=DD_TEMPERATURE,
                coupling={"r": np.sqrt(DD_GAMMA)},
                spinful=False,
            ),
        ],
        bias=DD_BIAS,
    )
    mine = ng.solve(
        dot.wire(leads),
        ng.RTD(order=1, coherences="eliminate"),
        counting=False,
        counters=ng.counters_of(leads),
    ).current["I_L"]

    builder = qmeq.Builder(
        nsingle=2,
        hsingle={(0, 0): gate, (1, 1): gate, (0, 1): hopping},
        coulomb={(0, 1, 1, 0): DD_CHARGING},
        nleads=2,
        tleads={
            (0, 0): np.sqrt(DD_GAMMA / (2.0 * np.pi)),
            (1, 1): np.sqrt(DD_GAMMA / (2.0 * np.pi)),
        },
        mulst={0: DD_BIAS / 2, 1: -DD_BIAS / 2},
        tlst={0: DD_TEMPERATURE, 1: DD_TEMPERATURE},
        dband=1.0e5,
        kerntype="pyPauli",
        itype=1,
    )
    builder.solve()
    assert mine == pytest.approx(float(builder.current[0]), rel=1e-12)
