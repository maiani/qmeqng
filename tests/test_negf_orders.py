"""Every method graded against an exact reference, by convergence order.

The ``"NEGF"`` method solves the non-interacting problem exactly, to all orders
in the coupling, from the Levitov--Lesovik--Klich determinant, on plain arrays
read off the same ``System`` the kernels see (:mod:`qmeqng.negf`,
:mod:`qmeqng.noninteracting`). So at ``U = 0`` there is a true answer, and a
method that claims to be correct through ``Gamma^X`` must have a residual that
vanishes as ``Gamma^(X+1)``. Going through ``ng.solve`` also grades the
adapter: an orientation error in reading the couplings off the ``System`` is a
time reversal, and the fluxed cases below would converge to the wrong answer.

This is the test that decides physics questions in this package. Three
conventions were settled by it and by nothing else:

* which of the two vertices in a sandwich term the *row* index belongs to.
  Getting it backwards leaves every structural invariant intact -- trace
  preservation, Hermiticity, the golden rule, the coherence-diagonal rule -- and
  the RTD2 current wrong at ``O(Gamma^2)``.
* that ``2 Re{A J}`` needs ``Im J`` once the amplitudes carry a phase. Without
  it the order drops from 3 to 2 for a fluxed dot and not otherwise.
* the factor relating the stored ``dK/dz`` to the true Laplace derivative,
  which is invisible in every current and in the zero-bias noise.

Orders are fitted in the log--log sense over a coupling range chosen so that
``Gamma / T`` is small at every point; the fit is reported in the failure
message because a number just outside the window is a different story from a
number one whole order out.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from systems import degenerate_pair, rotate_modes, single_level, two_levels

pytestmark = pytest.mark.negf

# Weak enough that Gamma / T <= 0.16 at the strongest point, so the asymptotic
# order is the one being measured rather than the onset of it.
SCALES = np.array([0.08, 0.04, 0.02, 0.01, 0.005, 0.0025])


# The exact reference depends only on the model and the coupling, and every
# method below is graded against the same few, so each is solved once.
_EXACT: dict[tuple, ng.Result] = {}


def _exact(model, scale, counting) -> ng.Result:
    key = (
        model.single_particle.tobytes(), model.coupling.tobytes(),
        model.mu.tobytes(), np.asarray(model.temperature).tobytes(),
        float(scale), counting,
    )
    if key not in _EXACT:
        _EXACT[key] = ng.solve(model.at(scale), "NEGF", counting=counting)
    return _EXACT[key]


def exact_current(model, scale) -> float:
    return _exact(model, scale, counting=False).current["c0"]


def exact_cumulants(model, scale) -> tuple[float, float]:
    result = _exact(model, scale, counting=True)
    return result.current["c0"], result.noise[("c0", "c0")]


def fitted_order(errors: np.ndarray, scales: np.ndarray = SCALES) -> float:
    return float(np.polyfit(np.log(scales), np.log(errors), 1)[0])


def residuals(model, method, quantity="current", scales=SCALES) -> np.ndarray:
    values = []
    for scale in scales:
        result = ng.solve(
            model.at(scale), method, counting=(quantity == "noise")
        )
        if quantity == "current":
            values.append(abs(result.current["c0"] - exact_current(model, scale)))
        else:
            _, noise = exact_cumulants(model, scale)
            values.append(abs(result.noise[("c0", "c0")] - noise))
    return np.array(values)


# -- first-order methods: the current is right at Gamma, so the error is Gamma^2
@pytest.mark.parametrize(
    "method",
    [ng.RTD(order=1), ng.Davies(), ng.ULE(), ng.Redfield()],
    ids=["rtd1", "davies", "ule", "redfield"],
)
def test_first_order_methods_are_second_order_accurate(method):
    errors = residuals(two_levels(phases=True), method)
    order = fitted_order(errors)
    assert 1.85 < order < 2.20, f"order {order:.2f} from {errors}"


# -- second order: the whole point is that the residual gains an order --------
def test_second_order_gains_an_order_on_a_single_level():
    """No coherences exist here, so this isolates the four-vertex block."""
    model = single_level()
    first = residuals(model, ng.RTD(order=1))
    second = residuals(model, ng.RTD(order=2))
    assert 1.85 < fitted_order(first) < 2.20
    order = fitted_order(second)
    assert 2.75 < order < 3.30, f"order {order:.2f} from {second}"
    assert np.all(second < first), "order 2 must improve on order 1 pointwise"


def test_second_order_gains_an_order_with_coherences_present():
    """Two hybridised levels: the coherence blocks and their elimination enter,
    and this is the configuration in which a swapped row index is visible."""
    second = residuals(two_levels(phases=False), ng.RTD(order=2))
    order = fitted_order(second)
    assert 2.75 < order < 3.30, f"order {order:.2f} from {second}"


def test_second_order_gains_an_order_with_a_tunnel_phase():
    """With ``Im A != 0`` the pole expansion is what keeps the order at 3.

    The residual crosses zero at the strongest couplings here, which a log fit
    cannot see, so the order is fitted on the tail.
    """
    second = residuals(two_levels(phases=True), ng.RTD(order=2))
    order = fitted_order(second[2:], SCALES[2:])
    assert 2.60 < order < 3.30, f"order {order:.2f} from {second}"


@pytest.mark.parametrize(
    "coherences", ["eliminate", "auto", "keep"]
)
def test_every_reduction_reaches_third_order(coherences):
    """The three reductions are one block set reduced differently, so they must
    all inherit the order; if one does not, its resolvent is wrong."""
    errors = residuals(
        two_levels(phases=False), ng.RTD(order=2, coherences=coherences)
    )
    order = fitted_order(errors)
    assert 2.70 < order < 3.30, f"{coherences}: order {order:.2f} from {errors}"


# -- noise --------------------------------------------------------------------
def test_first_order_noise_is_second_order_accurate():
    errors = residuals(two_levels(phases=False), ng.RTD(order=1), "noise")
    order = fitted_order(errors)
    assert 1.85 < order < 2.20, f"order {order:.2f} from {errors}"


@pytest.mark.parametrize("phases", [False, True], ids=["real", "phases"])
def test_the_second_cumulant_gains_an_order_too(phases):
    """The noise reaches ``O(Gamma^3)``, like the current.

    For most of this package's life it did not -- it converged as roughly
    ``Gamma^2`` while the current reached ``Gamma^3`` -- and the gap was
    recorded here as a measured bound with a missing term behind it. There was
    a missing term, and it was not in the second cumulant at all: ``Sigma_dn``
    carried the wrong relative sign between its two principal values
    (``docs/derivations.md`` §1.2). That error contributes *exactly zero* to
    the current and ``O(Gamma^2)`` to the noise [explainer:sec:orderleak], so
    it presented as a defect in the noise formula and was none.

    Which is why this test is parametrised over the tunnel phase and asserted
    on both reduction modes below: the cheapest way to catch a return of that
    class of bug is to require the two cumulants to converge at the *same*
    order, since a trace-preserving kernel error separates them.
    """
    model = two_levels(phases=phases)
    first = residuals(model, ng.RTD(order=1), "noise")
    second = residuals(model, ng.RTD(order=2), "noise")
    assert np.all(second < first)
    order = fitted_order(second)
    assert 2.70 < order < 3.30, f"order {order:.2f} from {second}"


@pytest.mark.parametrize("mode", ["auto", "keep", "eliminate"])
def test_the_two_cumulants_converge_at_the_same_order(mode):
    """A trace-preserving kernel error separates them; nothing else does."""
    model = two_levels(phases=False)
    method = ng.RTD(order=2, coherences=mode)
    current = fitted_order(residuals(model, method, "current"))
    noise = fitted_order(residuals(model, method, "noise"))
    assert abs(current - noise) < 0.35, f"{current:.2f} vs {noise:.2f}"


def test_johnson_nyquist_holds_at_zero_bias():
    """``S = 2 T G`` with ``G`` the numerically differentiated conductance.

    Independent of the reference solver, and it ties the noise to the current
    through fluctuation--dissipation -- but it cannot see the memory term, which
    is proportional to the current and so vanishes here.
    """
    model = two_levels(phases=True, bias=0.0)
    scale = 0.02
    noise = ng.solve(model.at(scale), ng.RTD(order=1)).noise[("c0", "c0")]
    step = 1e-4
    conductances = []
    for sign in (+1.0, -1.0):
        biased = two_levels(phases=True, bias=sign * step)
        conductances.append(
            ng.solve(
                biased.at(scale), ng.RTD(order=1), counting=False
            ).current["c0"]
        )
    conductance = (conductances[0] - conductances[1]) / (2.0 * step)
    predicted = 2.0 * model.temperature[0] * conductance
    assert noise == pytest.approx(predicted, rel=1e-6)


def test_current_is_conserved_at_both_orders():
    model = two_levels(phases=True)
    for order in (1, 2):
        result = ng.solve(model.at(0.04), ng.RTD(order=order), counting=False)
        total = result.current["c0"] + result.current["c1"]
        assert abs(total) < 1e-12 * abs(result.current["c0"])


def test_the_noise_covariance_is_symmetric_and_sums_to_zero():
    """At zero frequency the charge is conserved, so the covariance of the two
    lead currents must cancel row by row."""
    result = ng.solve(two_levels(phases=True).at(0.04), ng.RTD(order=2))
    covariance = result.noise_array
    assert np.allclose(covariance, covariance.T, atol=1e-14)
    assert np.abs(covariance.sum(axis=0)).max() < 1e-10 * np.abs(covariance).max()


# -- degeneracy: the case the coherence-indexed blocks exist for -------------

@pytest.mark.parametrize("phases", [False, True], ids=["real", "phases"])
@pytest.mark.parametrize("mode", ["auto", "keep"])
@pytest.mark.parametrize(
    "quantity", ["current", "noise"], ids=["current", "noise"]
)
def test_second_order_gains_an_order_on_exactly_degenerate_levels(
    mode, quantity, phases,
):
    """The case a population-only second-order kernel cannot reach.

    With the coherence retained, ``Sigma^(2)_dd`` alone leaves the residual at
    ``Gamma^2.4`` -- measurably short of the ``Gamma^3`` the same kernel
    delivers when the levels are split, because the blocks that feed the
    retained coherence are missing. With ``Sigma^(2)_ds``, ``Sigma^(2)_sd`` and
    ``Sigma^(2)_ss`` it reaches ``Gamma^3``.

    Exact degeneracy rather than near degeneracy on purpose: a fixed small
    splitting stops counting as slow once ``Gamma`` drops below it, so the
    coherence would be eliminated at the weak end of the sweep and the test
    would grade a different approximation at each point.

    ``phases`` is what grades the *pairing* of those blocks rather than merely
    their presence. With real couplings the vertex product is real, ``Im v``
    vanishes, and a kernel that collapses a diagram and its index-inverted
    partner to ``2 Re v`` on a coherence entry -- wrong, because the partner
    belongs at ``(b, a) <- (d, c)`` [explainer:eq:inversionpartner] -- still
    reaches order 3. With a phase it does not, in either cumulant.

    Both cumulants, because they are not equally sensitive and which one bites
    depends on the operating point: at the particle-hole symmetric point
    ``gate = 0`` the collapsed form still gives the right *current* and only
    the noise falls short. ``degenerate_pair`` is gated away from that point
    for exactly this reason, and the two are asserted together for the reason
    ``test_the_two_cumulants_converge_at_the_same_order`` gives.
    """
    model = degenerate_pair(0.0, phases=phases)
    method = ng.RTD(order=2, coherences=mode)
    errors = residuals(model, method, quantity)
    order = fitted_order(errors)
    assert 2.70 < order < 3.30, f"order {order:.2f} from {errors}"


def test_eliminating_an_exactly_degenerate_coherence_raises():
    """The alternative to keeping it is not an approximation, it is a divide
    by zero -- and it says so rather than returning a number."""
    from qmeqng.reduce import ReductionError

    with pytest.raises(ReductionError, match="too degenerate"):
        ng.solve(
            degenerate_pair(0.0).at(0.02),
            ng.RTD(order=2, coherences="eliminate"),
            counting=False,
        )


@pytest.mark.parametrize(
    "angle, phase", [(0.4, 0.9), (1.1, -0.3)], ids=["turn", "turn-more"]
)
def test_a_degenerate_subspace_may_be_rotated_freely(angle, phase):
    """Grades the same blocks, and needs no reference solver at all.

    Rotating within a degenerate subspace leaves the Hamiltonian untouched, so
    it only relabels the modes and no current may move. That makes this a check
    against a *symmetry* rather than against an identity the kernel is built to
    satisfy, which is the distinction Sec. 16 of the note is built on.

    A kernel that discards ``Im v`` on the coherence blocks is not covariant
    under it and the current drifts by ~2%, against 4e-15 here and 2e-16 for
    the exact reference.
    """
    model = degenerate_pair(0.0, phases=True)
    turned = rotate_modes(model, angle, phase)
    method = ng.RTD(order=2, coherences="keep")
    for scale in (0.08, 0.02):
        base = ng.solve(model.at(scale), method, counting=False).current["c0"]
        spun = ng.solve(turned.at(scale), method, counting=False).current["c0"]
        assert abs(spun - base) < 1e-12 * abs(base), (
            f"scale {scale}: {base:.12e} vs {spun:.12e}"
        )
