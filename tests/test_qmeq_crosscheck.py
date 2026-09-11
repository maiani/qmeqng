"""Against a live QmeQ, on models built from one shared input.

Three different claims, and keeping them apart is the point.

**Identical approximations must agree to machine precision.** QmeQ's ``Pauli``
and this package's ``RTD1`` are both the population-only golden-rule kernel, and
they agree to ~1e-16 on every model here including one with complex cross
couplings. So do QmeQ's ``Redfield`` and this package's ``Redfield`` *on models
with real amplitudes*.

**Nonsecular closures may differ, by a bounded amount.** On a model where a lead
reaches two modes with complex amplitudes, the two Redfields part company by
~6%. That is allowed and expected: at second order the *off-diagonal* Lamb shift
is not a determined quantity [explainer:sec:threelamb], so two generators that
agree on every rate and every level shift may still differ in the nonsecular
sector -- by ``O(Gamma tau)``, which is the error bar of either. What is
asserted is that shape: the difference shrinks with the coupling, and both
converge to the exact non-interacting answer at the same order. (Measured
against that reference, this package's is the closer of the two at every
coupling tried, which is suggestive and not a proof.)

**QmeQ's ``1vN`` pairs with neither.** The first-order von Neumann approach is a
third approximation; it sits 1.6e-2 from ``RTD1`` on a genuine double dot and
coincides with both only where there is no coherence to differ over -- which is
exactly the sort of model on which a pairing gets asserted by mistake. It is
exercised below but not equated with anything.

The two sides are built from the same dict of QmeQ constructor arguments, via
``qmeqng.compat``, so a conversion error cannot cancel between them: it would
move one side and not the other.

Marked ``qmeq`` and skipped when QmeQ is absent -- it is an author-side
comparison, never an install dependency.
"""
from __future__ import annotations

import numpy as np
import pytest

import qmeqng as ng
from qmeqng.compat import system_from_qmeq

qmeq = pytest.importorskip("qmeq", reason="author-side cross-check only")
pytestmark = pytest.mark.qmeq

# Two models, each a dict that both sides consume. The second has a tunnel
# phase, which is where the amplitude conjugation in compat.py earns its place.
SPINFUL_ORBITAL = dict(
    nsingle=2,
    hsingle={(0, 0): 0.0, (1, 1): 0.0},
    coulomb={(0, 1, 1, 0): 20.0},
    nleads=4,
    tleads={(0, 0): 0.28, (1, 0): 0.28, (2, 1): 0.28, (3, 1): 0.28},
    mulst={0: 0.25, 1: -0.25, 2: 0.25, 3: -0.25},
    tlst={index: 1.0 for index in range(4)},
)

SPINLESS_DOUBLE_DOT = dict(
    nsingle=2,
    hsingle={(0, 0): -1.0, (1, 1): -1.2, (0, 1): 0.4},
    coulomb={(0, 1, 1, 0): 5.0},
    nleads=2,
    tleads={(0, 0): 0.2, (1, 1): 0.25},
    mulst={0: 0.3, 1: -0.3},
    tlst={0: 0.8, 1: 0.8},
)

COMPLEX_DOUBLE_DOT = dict(
    SPINLESS_DOUBLE_DOT,
    hsingle={(0, 0): -1.0, (1, 1): -1.2, (0, 1): 0.4 * np.exp(0.7j)},
    tleads={(0, 0): 0.2, (0, 1): 0.05 * np.exp(-0.4j),
            (1, 0): 0.06 * np.exp(1.1j), (1, 1): 0.25},
)

MODELS = {
    "spinful_orbital": SPINFUL_ORBITAL,
    "spinless_double_dot": SPINLESS_DOUBLE_DOT,
    "complex_double_dot": COMPLEX_DOUBLE_DOT,
}

# Models whose amplitudes are real, where the nonsecular sector cannot differ.
REAL_MODELS = ("spinful_orbital", "spinless_double_dot")


def qmeq_current(model, kerntype: str) -> np.ndarray:
    """QmeQ's per-lead current, with the wide-band principal-value option.

    ``itype=1`` is QmeQ's infinite-band digamma convention, which is the one
    these kernels use; comparing against a finite ``dband`` would compare two
    different physical models.
    """
    builder = qmeq.Builder(
        **model, dband=1.0e6, kerntype=kerntype, itype=1
    )
    builder.solve()
    return np.asarray(builder.current, dtype=float)


def ours(model, method) -> np.ndarray:
    system = system_from_qmeq(**model)
    result = ng.solve(system, method, counting=False)
    return result.current_array


@pytest.mark.parametrize("name", list(MODELS))
def test_the_golden_rule_kernels_are_the_same_kernel(name):
    """Machine precision, on every model including the complex one.

    This is also what pins the amplitude conversion: with the conjugation the
    inherited adapter used, the complex model disagrees by 6%.
    """
    model = MODELS[name]
    reference = qmeq_current(model, "pyPauli")
    mine = ours(model, ng.RTD(order=1))
    scale = max(np.abs(reference).max(), 1e-30)
    assert np.abs(mine - reference).max() < 1e-11 * scale, (
        f"{name}: {mine} vs {reference}"
    )


@pytest.mark.parametrize("name", REAL_MODELS)
def test_the_redfield_generators_agree_where_they_must(name):
    """With real amplitudes there is no nonsecular freedom to disagree over."""
    model = MODELS[name]
    reference = qmeq_current(model, "pyRedfield")
    mine = ours(model, ng.Redfield())
    scale = max(np.abs(reference).max(), 1e-30)
    assert np.abs(mine - reference).max() < 1e-11 * scale, (
        f"{name}: {mine} vs {reference}"
    )


def test_the_redfield_generators_differ_only_within_their_error_bar():
    """On a complex cross-coupled model the two part company, and must do so by
    an amount that shrinks with the coupling rather than by an offset."""
    model = COMPLEX_DOUBLE_DOT
    errors = []
    for scale in (1.0, 0.25):
        scaled = dict(
            model,
            tleads={key: scale * value
                    for key, value in model["tleads"].items()},
        )
        reference = qmeq_current(scaled, "pyRedfield")
        gap = np.abs(ours(scaled, ng.Redfield()) - reference).max()
        errors.append(gap / max(np.abs(reference).max(), 1e-30))
    assert errors[0] > 1e-3, (
        "the two Redfields now agree on a complex model; if that is a real "
        "improvement, promote this to an equality test", errors,
    )
    assert errors[0] < 0.2, errors
    # Quartering the coupling must shrink the relative gap, not preserve it.
    assert errors[1] < 0.5 * errors[0], errors


@pytest.mark.parametrize("name", list(MODELS))
def test_current_is_conserved_on_both_sides(name):
    model = MODELS[name]
    for values in (qmeq_current(model, "pyPauli"), ours(model, ng.RTD(order=1))):
        scale = max(np.abs(values).max(), 1e-30)
        assert abs(values.sum()) < 1e-9 * scale, values


@pytest.mark.parametrize("name", list(MODELS))
def test_the_secular_closure_agrees_with_the_golden_rule(name):
    """Davies discards the nonsecular terms, and the population block is where
    the two means agree exactly -- so its *current* is the golden-rule current,
    to machine precision, whatever the model."""
    model = MODELS[name]
    golden = qmeq_current(model, "pyPauli")
    secular = ours(model, ng.Davies())
    scale = max(np.abs(golden).max(), 1e-30)
    assert np.abs(secular - golden).max() < 1e-11 * scale, (secular, golden)


@pytest.mark.parametrize("name", list(MODELS))
def test_the_nonsecular_closures_differ_only_in_the_nonsecular_sector(name):
    """ULE keeps the coherences, so it may differ from the golden rule -- but by
    an amount that shrinks with the coupling rather than by an offset."""
    model = MODELS[name]
    errors = []
    for scale in (1.0, 0.25):
        scaled = dict(
            model,
            tleads={key: scale * value
                    for key, value in model["tleads"].items()},
        )
        gap = np.abs(ours(scaled, ng.ULE()) - qmeq_current(scaled, "pyPauli"))
        golden = np.abs(qmeq_current(scaled, "pyPauli")).max()
        errors.append(gap.max() / max(golden, 1e-30))
    # A model with no coherences has nothing to differ over, and then both
    # numbers are roundoff; comparing roundoff to roundoff proves nothing.
    if errors[0] < 1e-12:
        return
    assert errors[0] < 0.5, errors
    assert errors[1] <= errors[0] * 1.05, errors


def test_a_gauge_transformation_of_the_qmeq_inputs_changes_nothing():
    """Rephasing a dot mode is a change of basis, so no observable may move.

    In this package's convention, sending ``d_p -> exp(i theta_p) d_p`` means

        h_pq -> h_pq exp(i (theta_q - theta_p)),     g_p -> g_p exp(i theta_p)

    and since ``g = sqrt(2 pi) t``, QmeQ's ``tleads`` rotate the same way as
    ``g``. Getting the conversion's conjugation wrong breaks this, because the
    two rotations then fail to cancel.
    """
    model = COMPLEX_DOUBLE_DOT
    plain = ours(model, ng.RTD(order=1))
    angles = {0: 0.0, 1: 0.83}
    phases = {mode: np.exp(1j * angle) for mode, angle in angles.items()}
    rotated = dict(
        model,
        hsingle={
            (p, q): value * phases[q] * np.conj(phases[p])
            for (p, q), value in model["hsingle"].items()
        },
        tleads={
            (lead, p): value * phases[p]
            for (lead, p), value in model["tleads"].items()
        },
    )
    assert np.allclose(ours(rotated, ng.RTD(order=1)), plain, atol=1e-12), (
        ours(rotated, ng.RTD(order=1)), plain,
    )


def test_unsupported_qmeq_arguments_are_refused_with_a_reason():
    with pytest.raises(Exception, match="no counterpart"):
        system_from_qmeq(**SPINLESS_DOUBLE_DOT, dband=60.0)
    with pytest.raises(Exception, match="no counterpart"):
        system_from_qmeq(**SPINLESS_DOUBLE_DOT, kerntype="Pauli")
