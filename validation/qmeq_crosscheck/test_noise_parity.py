"""Charge noise against QmeQ's counting, where the two compute the same thing.

QmeQ counts particles only, so energy and heat cumulants have no QmeQ
counterpart; they are graded against ``qmeqng.negf`` and the
fluctuation--dissipation theorem in ``tests/test_energy_noise.py``. For the
charge noise there are three relations, each asserted as what it is:

* the Lindblad pairs, ``Davies``/``pyPauli`` and ``ULE``/``pyLindblad``, are
  the same Markovian generator, and their covariance matrices are identical;
* ``RTD1``/``pyPauli`` and ``Redfield``/``pyRedfield`` share the generator
  and differ by the memory term ``B_X`` -- the Laplace derivative of the
  kernel -- which this package includes and QmeQ's first-order counting
  omits [explainer:eq:noiseimpl]. Without it the covariances are identical;
  with it they part at ``O(Gamma^2)``, inside both methods' common error;
* ``RTD2``/``pyRTDnoise`` agree in the wide-band limit at matched coherence
  reduction, including the Laplace derivative of the second-order kernel.

The model is the interacting double dot of ``test_energy_parity.py``, with
and without a tunnel phase.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import qmeqng as ng
from qmeqng import observables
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
NAMES = ("L", "R")


def _system(couplings, scale):
    space = FockSpace(["a", "b"])
    hamiltonian = (
        LEVELS[0] * space.n("a")
        + LEVELS[1] * space.n("b")
        + HOP * space.transfer("a", "b")
        + HOP * space.transfer("b", "a")
        + CHARGING * space.n("a") * space.n("b")
    )
    channels = [
        Channel(
            name,
            mu=mu,
            temperature=TEMP,
            coupling={mode: np.sqrt(scale) * value for mode, value in coupling.items()},
        )
        for name, mu, coupling in zip(NAMES, (0.5 * BIAS, -0.5 * BIAS), couplings)
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


def _covariance(result):
    return np.array([[result.noise[(a, b)] for b in NAMES] for a in NAMES])


def _theirs(couplings, kerntype, scale, bandwidth=1e5):
    """QmeQ's covariance matrix; ``t = g / sqrt(2 pi)``, unconjugated."""
    factor = np.sqrt(scale / (2.0 * np.pi))
    extra = {"principal_part": "omit"} if "indblad" in kerntype else {}
    builder = qmeq.Builder(
        nsingle=2,
        hsingle={(0, 0): LEVELS[0], (1, 1): LEVELS[1], (0, 1): HOP},
        coulomb={(0, 1, 1, 0): CHARGING},
        nleads=2,
        tleads={
            (lead, mode): couplings[lead][name] * factor
            for lead in range(2)
            for mode, name in enumerate("ab")
        },
        mulst={0: 0.5 * BIAS, 1: -0.5 * BIAS},
        tlst={0: TEMP, 1: TEMP},
        dband=bandwidth,
        kerntype=kerntype,
        itype=1,
        countingleads=[0, 1],
        **extra,
    )
    builder.solve()
    return np.asarray(builder.current_noise_matrix).real


def _relative(ours, theirs):
    return float(np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs)))


@pytest.mark.qmeq
@pytest.mark.parametrize("couplings", [REAL, FLUX], ids=["real", "flux"])
@pytest.mark.parametrize(
    "method,kerntype",
    [
        (ng.Davies(lamb_shift="none"), "pyPauli"),
        (ng.ULE(lamb_shift="none"), "pyLindblad"),
    ],
    ids=["davies", "ule"],
)
def test_the_lindblad_noise_matches_qmeq(couplings, method, kerntype):
    """The same Markovian generator, so the same covariance matrix."""
    ours = _covariance(ng.solve(_system(couplings, 1.0), method))
    assert _relative(ours, _theirs(couplings, kerntype, 1.0)) < 1e-12


@pytest.mark.qmeq
@pytest.mark.parametrize("couplings", [REAL, FLUX], ids=["real", "flux"])
@pytest.mark.parametrize(
    "method,kerntype",
    [("RTD1", "pyPauli"), ("Redfield", "pyRedfield")],
    ids=["rtd1", "redfield"],
)
def test_the_first_order_noise_differs_from_qmeq_by_the_memory_term(
    couplings, method, kerntype, monkeypatch
):
    """Identical without ``B_X``; apart by ``O(Gamma^2)`` with it.

    The Markovian part is recomputed from the kernel the solve used, with its
    Laplace derivative set to zero, and matches QmeQ to machine precision. The
    full covariance does not, and the gap falls as ``Gamma^2`` -- relative
    order one -- so it is the memory term and nothing else.
    """
    captured = {}
    original = observables.cumulants

    def spy(kernel, generator, state, weights):
        captured.update(kernel=kernel, generator=generator, state=state)
        return original(kernel, generator, state, weights)

    monkeypatch.setattr(observables, "cumulants", spy)
    gaps = []
    scales = (1.0, 0.25)
    for scale in scales:
        full = _covariance(ng.solve(_system(couplings, scale), method))
        theirs = _theirs(couplings, kerntype, scale)
        kernel = captured["kernel"]
        markovian = replace(
            kernel,
            derivatives={
                transfer: np.zeros_like(block)
                for transfer, block in kernel.derivatives.items()
            },
        )
        _, without = original(
            markovian,
            captured["generator"],
            captured["state"],
            np.eye(len(NAMES)),
        )
        assert _relative(without, theirs) < 1e-12
        gaps.append(_relative(full, theirs))
    assert gaps[0] > 1e-2
    order = np.log(gaps[0] / gaps[1]) / np.log(scales[0] / scales[1])
    assert 0.9 < order < 1.2, order


@pytest.mark.qmeq
@pytest.mark.parametrize("scale", [0.25, 0.0625])
def test_second_order_noise_matches_qmeq_in_the_wide_band_limit(scale):
    """The real-amplitude kernels agree directly. A flux probes the bandwidth cutoff."""
    method = ng.RTD(order=2, coherences="eliminate")
    real = _covariance(ng.solve(_system(REAL, scale), method))
    assert _relative(real, _theirs(REAL, "pyRTDnoise", scale)) < 2e-12

    flux = _covariance(ng.solve(_system(FLUX, scale), method))
    gaps = [
        _relative(flux, _theirs(FLUX, "pyRTDnoise", scale, band)) for band in (1e5, 1e7)
    ]
    # Allow exact agreement as well as a converged finite-band reference.
    assert gaps[1] < max(2e-12, 0.05 * gaps[0])
    assert gaps[1] < 1e-9
