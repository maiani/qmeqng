"""Energy and heat currents against QmeQ's first-order kernels.

The exact reference in ``qmeqng.negf`` grades the *order* of the error and
reaches only non-interacting models. This grades the transcription, at machine
precision, and reaches interacting ones: QmeQ's ``pyPauli`` and ``pyLindblad``
compute the same first-order energy current from an independently written
derivation in a different convention, so agreement here is not a tolerance but
an identity.

The flux case is the one worth having. QmeQ's own second-order kernel fills the
energy current with NaN when any tunnel amplitude is complex, which is the
limitation [explainer:sec:heatfirst] predicts for the integrated line energy.
At first order the line energy is pinned and nothing asked the amplitudes to be
real, so this package computes it and QmeQ's *first-order* kernels agree.
"""

from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng.fockspace import FockSpace
from qmeqng.system import Channel, System

qmeq = pytest.importorskip("qmeq", reason="author-side cross-check")

LEVELS = (0.20, -0.35)
HOP, CHARGING, BIAS, TEMP = 0.28, 3.0, 1.1, 0.25
REAL = ({"a": 0.31, "b": 0.17}, {"a": 0.13, "b": 0.27})
FLUX = (
    {"a": 0.31 + 0j, "b": 0.17 * np.exp(0.8j)},
    {"a": 0.13 * np.exp(-0.5j), "b": 0.27 + 0j},
)


def _ours(couplings, method, energy=True):
    space = FockSpace(["a", "b"])
    hamiltonian = (
        LEVELS[0] * space.n("a")
        + LEVELS[1] * space.n("b")
        + HOP * space.transfer("a", "b")
        + HOP * space.transfer("b", "a")
        + CHARGING * space.n("a") * space.n("b")
    )
    channels = [
        Channel("L", mu=+0.5 * BIAS, temperature=TEMP, coupling=couplings[0]),
        Channel("R", mu=-0.5 * BIAS, temperature=TEMP, coupling=couplings[1]),
    ]
    system = System.from_hamiltonian(space, hamiltonian, channels)
    return ng.solve(system, method, counting=False, energy=energy)


def _theirs(couplings, kerntype):
    scale = 1.0 / np.sqrt(2.0 * np.pi)
    extra = {"principal_part": "omit"} if "indblad" in kerntype else {}
    builder = qmeq.Builder(
        nsingle=2,
        hsingle={(0, 0): LEVELS[0], (1, 1): LEVELS[1], (0, 1): HOP},
        coulomb={(0, 1, 1, 0): CHARGING},
        nleads=2,
        tleads={
            (0, 0): couplings[0]["a"] * scale,
            (0, 1): couplings[0]["b"] * scale,
            (1, 0): couplings[1]["a"] * scale,
            (1, 1): couplings[1]["b"] * scale,
        },
        mulst={0: 0.5 * BIAS, 1: -0.5 * BIAS},
        tlst={0: TEMP, 1: TEMP},
        dband=1.0e5,
        kerntype=kerntype,
        itype=1,
        **extra,
    )
    builder.solve()
    return builder


@pytest.mark.qmeq
@pytest.mark.parametrize("couplings,label", [(REAL, "real"), (FLUX, "flux")])
# Only pairs that are the *same* approximation. QmeQ's ``pyLindblad`` is the
# nonsecular square-root construction, so it pairs with ``ULE`` and not with
# ``Davies``: the secular generator differs from it already in the charge
# current, and QmeQ has no secular Lindblad to put opposite it.
@pytest.mark.parametrize(
    "method,kerntype",
    [
        (ng.ULE(lamb_shift="none"), "pyLindblad"),
        ("RTD1", "pyPauli"),
        # The vertex placement's own pairing, and the one that grades the weight
        # derived for it: ``pyRedfield`` reads its Fermi factor at each amplitude
        # too, so its energy current is the same quantity, from an independent
        # derivation. It is the only external check on that weight -- the cut's
        # oracles cannot see it, because the two placements agree wherever they
        # can be compared without a split same-charge pair.
        (ng.Redfield(), "pyRedfield"),
    ],
)
def test_the_energy_and_heat_currents_match_qmeq(couplings, label, method, kerntype):
    ours = _ours(couplings, method)
    theirs = _theirs(couplings, kerntype)
    for index, name in enumerate(("L", "R")):
        assert ours.current[name] == pytest.approx(
            float(theirs.current[index]), rel=1e-9, abs=1e-14
        )
        assert ours.energy_current[name] == pytest.approx(
            float(theirs.energy_current[index]), rel=1e-9, abs=1e-14
        )
        assert ours.heat_current[name] == pytest.approx(
            float(theirs.heat_current[index]), rel=1e-9, abs=1e-14
        )


@pytest.mark.qmeq
def test_the_second_order_energy_and_heat_currents_match_qmeqs_rtd():
    """``RTD2`` against ``pyRTD``, with real amplitudes, where QmeQ has one.

    The same approximation from two derivations: this package's energy
    current from its definition, the device term plus the contact term
    [explainer:eq:contactcomplex], and QmeQ's from its ``WE1``/``WE2``
    kernels. Both levels couple to both leads, so the contact term is
    present, and QmeQ's band is wide enough that its cutoff dependence is
    below roundoff: the two agree to machine precision.
    """
    ours = _ours(REAL, "RTD2")
    theirs = _theirs(REAL, "pyRTD")
    for index, name in enumerate(("L", "R")):
        for quantity in ("current", "energy_current", "heat_current"):
            assert getattr(ours, quantity)[name] == pytest.approx(
                float(getattr(theirs, quantity)[index]), rel=1e-12, abs=1e-15
            ), quantity


@pytest.mark.qmeq
def test_qmeq_second_order_refuses_the_flux_that_first_order_admits():
    """The limitation this package's first order does not share.

    Recorded as a test rather than a remark because it is the reason the
    first-order path is worth having separately, and because a future QmeQ that
    lifts it should make this fail rather than pass silently.
    """
    builder = _theirs(FLUX, "pyRTD")
    assert np.isnan(builder.energy_current).all()
    assert np.isfinite(builder.current).all()

    ours = _ours(FLUX, "RTD1")
    assert np.isfinite(list(ours.energy_current.values())).all()


# The weak-coupling tail only. The energy gap passes through a near
# cancellation around full coupling -- it is 4.70e-7 at scale 1 and 4.19e-7 at
# scale 0.5, barely moving -- so a fit that includes those points measures the
# cancellation rather than the order. Down here the per-halving exponent is
# 1.85, 1.93, 1.97: an asymptote, which is what the claim is about.
@pytest.mark.qmeq
@pytest.mark.parametrize("couplings,label", [(REAL, "real"), (FLUX, "flux")])
def test_the_two_redfields_are_now_the_same_kernel(couplings, label):
    """``Redfield`` is the vertex placement, and so is QmeQ's ``pyRedfield``.

    Two independently written implementations of one approximation, in
    different conventions, so the charge currents agree to machine precision
    rather than approximately.

    Energy is not compared here. The weight is placement-specific, and only the
    cut placement's is derived in this package -- ``solve(..., energy=True)``
    refuses for Redfield rather than reusing it, and
    ``tests/test_energy_transport.py`` covers that.
    """
    ours = _ours(couplings, "Redfield", energy=False)
    theirs = _theirs(couplings, "pyRedfield")
    for index, name in enumerate(("L", "R")):
        assert ours.current[name] == pytest.approx(
            float(theirs.current[index]), rel=1e-12, abs=1e-15
        )


@pytest.mark.qmeq
def test_the_two_placements_agree_only_where_no_pair_is_split():
    """What separates the two first-order kernels, measured.

    With the one-electron pair unsplit the cut and vertex placements are the
    same kernel. Split it and they part. Both sides keep their coherences, so
    what is varied is the placement and nothing else. Both remain first-order
    closures, so the disagreement is inside their common error bar -- it is a
    choice of approximation, not an error in either.
    """
    from qmeqng.fockspace import FockSpace
    from qmeqng.system import Channel, System

    def currents(splitting):
        space = FockSpace(["a", "b"])
        hamiltonian = (
            +0.5 * splitting * space.n("a")
            - 0.5 * splitting * space.n("b")
            + CHARGING * space.n("a") * space.n("b")
        )
        channels = [
            Channel("L", mu=+0.5 * BIAS, temperature=TEMP, coupling=REAL[0]),
            Channel("R", mu=-0.5 * BIAS, temperature=TEMP, coupling=REAL[1]),
        ]
        system = System.from_hamiltonian(space, hamiltonian, channels)
        # The cut side must keep its coherences too, or this measures
        # retention rather than placement: plain ``RTD1`` eliminates them at
        # first order, which is a different method and not the comparison.
        cut = ng.RTD(order=1, coherences="keep")
        return (
            ng.solve(system, cut, counting=False).current["L"],
            ng.solve(system, "Redfield", counting=False).current["L"],
        )

    cut, vertex = currents(0.0)
    assert abs(cut - vertex) < 1e-14, (cut, vertex)

    cut, vertex = currents(0.2)
    assert abs(cut - vertex) > 1e-4, (cut, vertex)


# Three leads and a flux, which is what makes a first-order current odd in the
# flux at all; the amplitude convention differs between the packages and is
# anchored below rather than assumed.
FLUX_LEVELS = (0.35, -0.22)
FLUX_HOP = 0.18 + 0.11j
FLUX_COUPLING = np.array([[0.9, 0.35], [0.4, 1.0], [0.55, 0.7]], dtype=complex)
FLUX_COUPLING[0, 1] *= np.exp(0.7j)
FLUX_COUPLING[1, 0] *= np.exp(-0.4j)
FLUX_COUPLING[2, 1] *= np.exp(1.3j)
FLUX_MU = (0.6, -0.6, 0.15)
FLUX_TEMPERATURE = (0.40, 0.65, 0.95)


def _three_lead_ours(scale, method, *, reversed_):
    from qmeqng.fockspace import FockSpace as Space

    space = Space(["a", "b"])
    hop = np.conj(FLUX_HOP) if reversed_ else FLUX_HOP
    amplitude = np.sqrt(scale) * (
        np.conj(FLUX_COUPLING) if reversed_ else FLUX_COUPLING
    )
    hamiltonian = (
        FLUX_LEVELS[0] * space.n("a")
        + FLUX_LEVELS[1] * space.n("b")
        + hop * space.transfer("a", "b")
        + np.conj(hop) * space.transfer("b", "a")
    )
    channels = [
        Channel(
            f"c{lead}",
            mu=FLUX_MU[lead],
            temperature=FLUX_TEMPERATURE[lead],
            coupling={"a": amplitude[lead, 0], "b": amplitude[lead, 1]},
        )
        for lead in range(3)
    ]
    system = System.from_hamiltonian(space, hamiltonian, channels)
    return ng.solve(system, method, counting=False).current["c0"]


def _three_lead_theirs(scale, kerntype, *, reversed_):
    # QmeQ's ``tleads`` entry is the **conjugate** of this package's amplitude.
    # With real amplitudes, or with two leads, no rate sees the difference --
    # ``pyPauli`` reproduces ``Davies`` to 4e-16 under either choice. Here it is
    # 13% of the current, and the choice is fixed by the sign of the flux-odd
    # part against ``qmeqng.negf``, which is the only phase-sensitive
    # anchor available.
    hop = FLUX_HOP if reversed_ else np.conj(FLUX_HOP)
    amplitude = np.sqrt(scale) * (
        np.conj(FLUX_COUPLING) if reversed_ else FLUX_COUPLING
    )
    extra = {"principal_part": "omit"} if "indblad" in kerntype else {}
    builder = qmeq.Builder(
        nsingle=2,
        hsingle={(0, 0): FLUX_LEVELS[0], (1, 1): FLUX_LEVELS[1], (0, 1): hop},
        coulomb={},
        nleads=3,
        tleads={
            (lead, mode): amplitude[lead, mode] / np.sqrt(2.0 * np.pi)
            for lead in range(3)
            for mode in range(2)
        },
        mulst=dict(enumerate(FLUX_MU)),
        tlst=dict(enumerate(FLUX_TEMPERATURE)),
        dband=1.0e5,
        kerntype=kerntype,
        itype=1,
        **extra,
    )
    builder.solve()
    return float(builder.current[0])


@pytest.mark.qmeq
@pytest.mark.parametrize("scale", [0.08, 0.02])
def test_the_flux_odd_current_matches_qmeqs_own_lindblad(scale):
    """The one measurement that separates the method from this transcription.

    A first-order Lindblad gives a flux-odd current about half again the exact
    one, and that overshoot is the method's: QmeQ's ``pyLindblad`` is the same
    square-root construction written independently in a different convention,
    and it lands on the same number to machine precision. An implementation
    defect could not survive that; only the closure could.

    ``pyPauli`` against ``Davies`` is the control that fixes the amplitude
    convention's magnitude, and is *not* enough to fix its phase -- it agrees
    under either conjugation, which is why the sign is anchored elsewhere.
    """
    ours = _three_lead_ours(
        scale, ng.ULE(lamb_shift="none"), reversed_=False
    ) - _three_lead_ours(scale, ng.ULE(lamb_shift="none"), reversed_=True)
    theirs = _three_lead_theirs(
        scale, "pyLindblad", reversed_=False
    ) - _three_lead_theirs(scale, "pyLindblad", reversed_=True)
    assert abs(ours) > 1e-6, "a zero would satisfy this vacuously"
    assert ours == pytest.approx(theirs, rel=1e-10)

    secular = _three_lead_ours(scale, ng.Davies(lamb_shift="none"), reversed_=False)
    assert secular == pytest.approx(
        _three_lead_theirs(scale, "pyPauli", reversed_=False), rel=1e-12
    )
