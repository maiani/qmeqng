"""Energy and heat currents against QmeQ's first-order kernels.

The exact reference in ``validation/negf`` grades the *order* of the error and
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
FLUX = ({"a": 0.31 + 0j, "b": 0.17 * np.exp(0.8j)},
        {"a": 0.13 * np.exp(-0.5j), "b": 0.27 + 0j})


def _ours(couplings, method):
    space = FockSpace(["a", "b"])
    hamiltonian = (
        LEVELS[0] * space.n("a") + LEVELS[1] * space.n("b")
        + HOP * space.transfer("a", "b") + HOP * space.transfer("b", "a")
        + CHARGING * space.n("a") * space.n("b")
    )
    channels = [
        Channel("L", mu=+0.5 * BIAS, temperature=TEMP, coupling=couplings[0]),
        Channel("R", mu=-0.5 * BIAS, temperature=TEMP, coupling=couplings[1]),
    ]
    system = System.from_hamiltonian(space, hamiltonian, channels)
    return ng.solve(system, method, counting=False, energy=True)


def _theirs(couplings, kerntype):
    scale = 1.0 / np.sqrt(2.0 * np.pi)
    extra = {"principal_part": "omit"} if "indblad" in kerntype else {}
    builder = qmeq.Builder(
        nsingle=2,
        hsingle={(0, 0): LEVELS[0], (1, 1): LEVELS[1], (0, 1): HOP},
        coulomb={(0, 1, 1, 0): CHARGING}, nleads=2,
        tleads={(0, 0): couplings[0]["a"] * scale,
                (0, 1): couplings[0]["b"] * scale,
                (1, 0): couplings[1]["a"] * scale,
                (1, 1): couplings[1]["b"] * scale},
        mulst={0: 0.5 * BIAS, 1: -0.5 * BIAS},
        tlst={0: TEMP, 1: TEMP}, dband=1.0e5,
        kerntype=kerntype, itype=1, **extra,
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
    [(ng.ULE(lamb_shift="none"), "pyLindblad"),
     ("RTD1", "pyPauli")],
)
def test_the_energy_and_heat_currents_match_qmeq(
    couplings, label, method, kerntype
):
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
SCALES = (0.25, 0.125, 0.0625, 0.03125)


def _scaled(couplings, scale):
    root = np.sqrt(scale)
    return tuple({key: value * root for key, value in side.items()}
                 for side in couplings)


@pytest.mark.qmeq
@pytest.mark.parametrize("couplings,label", [(REAL, "real"), (FLUX, "flux")])
def test_the_two_redfields_differ_at_second_order_not_at_machine_precision(
    couplings, label
):
    """``Redfield`` and QmeQ's ``pyRedfield`` are *not* the same kernel here.

    On a model with no same-charge coherences they agree to machine precision,
    which is what the tutorial parity test asserts and what the examples README
    used to claim in general. On this one -- two levels, hopping, interaction,
    so the one-electron sector carries a coherence -- they disagree by about a
    percent, and no ``itype`` closes it: 0 and 1 land at 0.01844924 and 2 and 3
    at 0.01832358, against 0.01860277 here.

    That is not a defect in either. Both are first-order closures, and they are
    entitled to differ at ``Gamma^2``; the disagreement carries exponent 2.0
    beside a current carrying 1.0, so it sits inside their common error bar.
    Asserting the exponent is the only honest form of this check -- a tolerance
    would either pass vacuously or fail for the wrong reason.

    Note the fit window, and see ``SCALES``: the energy gap is not a clean
    power at full coupling, and reading an order off the whole range there
    would give 1.46 and mean nothing.
    """
    currents, gaps, energies, energy_gaps = [], [], [], []
    for scale in SCALES:
        scaled = _scaled(couplings, scale)
        ours = _ours(scaled, "Redfield")
        theirs = _theirs(scaled, "pyRedfield")
        currents.append(abs(ours.current["L"]))
        gaps.append(abs(ours.current["L"] - float(theirs.current[0])))
        energies.append(abs(ours.energy_current["L"]))
        energy_gaps.append(abs(
            ours.energy_current["L"] - float(theirs.energy_current[0])
        ))

    def exponent(values):
        return float(np.polyfit(np.log(SCALES), np.log(values), 1)[0])

    assert exponent(currents) == pytest.approx(1.0, abs=0.05)
    assert exponent(energies) == pytest.approx(1.0, abs=0.05)
    assert exponent(gaps) == pytest.approx(2.0, abs=0.15)
    assert exponent(energy_gaps) == pytest.approx(2.0, abs=0.15)
