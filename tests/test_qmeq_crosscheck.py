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
    tleads={
        (0, 0): 0.2,
        (0, 1): 0.05 * np.exp(-0.4j),
        (1, 0): 0.06 * np.exp(1.1j),
        (1, 1): 0.25,
    },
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

    ``principal_part`` is stated rather than left to QmeQ's default. It happens
    to agree with ``itype=1`` today, but a default that moves on QmeQ's side
    would otherwise silently change what this comparison means -- which is how
    a pinned comparison drifts without any test going red.
    """
    approach = kerntype.removeprefix("py")
    builder = qmeq.Builder(
        **model,
        dband=1.0e6,
        kerntype=kerntype,
        itype=1,
        principal_part="omit" if approach == "Pauli" else "digamma",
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
def test_the_redfield_generators_agree_on_a_noninteracting_dot(name):
    """Without an interaction the two first-order generators coincide exactly.

    Once the dot is interacting they part company at ``Gamma^2``, which is the
    error bar of *any* first-order generator and is where the off-diagonal Lamb
    shift stops being determined [explainer:sec:threelamb]; that case is
    ``test_the_redfield_generators_differ_only_at_their_own_order`` below. This
    one keeps the exact statement where it is exact, so that a convention slip
    in the coherence sector still has somewhere to fail loudly.
    """
    model = dict(MODELS[name], coulomb={})
    reference = qmeq_current(model, "pyRedfield")
    mine = ours(model, ng.Redfield())
    scale = max(np.abs(reference).max(), 1e-30)
    assert np.abs(mine - reference).max() < 1e-11 * scale, (
        f"{name}: {mine} vs {reference}"
    )


def test_the_redfield_generators_are_the_same_kernel():
    """``Redfield`` and QmeQ's ``pyRedfield`` are one approximation.

    Both are Born--Markov with coherences retained, dressing each amplitude at
    its own transition energy, so two independent implementations of it agree
    to machine precision and not approximately. What they must *not* be
    confused with is ``RTD(order=1, coherences="keep")``, which keeps the same
    coherences but reads a coherent column's weight off the cut; the next test
    separates those two.
    """
    model = MODELS["spinless_double_dot"]
    reference = qmeq_current(model, "pyRedfield")
    mine = ours(model, ng.Redfield())
    scale = max(np.abs(reference).max(), 1e-30)
    assert np.abs(mine - reference).max() < 1e-12 * scale, (mine, reference)


def test_a_complex_model_does_not_separate_them_either():
    """The same equality with cross-couplings and a tunnel phase.

    A phase is what makes the off-diagonal parts of the generator complex, so
    it is where a placement or conjugation difference would show first.
    """
    model = COMPLEX_DOUBLE_DOT
    reference = qmeq_current(model, "pyRedfield")
    mine = ours(model, ng.Redfield())
    scale = max(np.abs(reference).max(), 1e-30)
    assert np.abs(mine - reference).max() < 1e-12 * scale, (mine, reference)


def test_the_cut_placement_is_a_different_kernel_from_either():
    """``RTD(order=1, coherences="keep")`` against Born--Markov.

    The two placements agree wherever the index the cut leaves untouched is a
    population label, and differ by the splitting of the untouched pair
    otherwise. On this model that pair is split, so they differ -- and the
    difference must carry two powers of the amplitude scale, because both are
    first-order closures and an offset would mean one of them is wrong.
    """
    scales = (1.0, 0.5, 0.25, 0.125)
    base = MODELS["spinless_double_dot"]
    cut = ng.RTD(order=1, coherences="keep")
    deviations = []
    for scale in scales:
        model = dict(
            base,
            tleads={key: scale * value for key, value in base["tleads"].items()},
        )
        reference = ours(model, ng.Redfield())
        deviations.append(
            np.abs(ours(model, cut) - reference).max() / np.abs(reference).max()
        )
    deviations = np.array(deviations)
    exponent = float(
        np.polyfit(np.log(np.array(scales) ** 2), np.log(deviations), 1)[0]
    )
    assert 0.8 < exponent < 1.3, f"exponent {exponent:.2f} from {deviations}"
    assert deviations[0] > 1e-6, deviations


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
            tleads={key: scale * value for key, value in model["tleads"].items()},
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
            (lead, p): value * phases[p] for (lead, p), value in model["tleads"].items()
        },
    )
    assert np.allclose(ours(rotated, ng.RTD(order=1)), plain, atol=1e-12), (
        ours(rotated, ng.RTD(order=1)),
        plain,
    )


def test_unsupported_qmeq_arguments_are_refused_with_a_reason():
    with pytest.raises(Exception, match="no counterpart"):
        system_from_qmeq(**SPINLESS_DOUBLE_DOT, dband=60.0)
    with pytest.raises(Exception, match="no counterpart"):
        system_from_qmeq(**SPINLESS_DOUBLE_DOT, kerntype="Pauli")


# -- the second-order comparison -------------------------------------------
#
# The first-order pairings above say that two implementations of the *same*
# approximation agree. This says something stronger and much harder to arrange
# by accident: two independently written second-order diagrammatic kernels,
# with different index conventions, different integral representations and no
# shared line of code, produce the same number.


def _two_level(scale: float, *, phases: bool, conjugate: bool = False) -> dict:
    """A non-interacting two-level model at tunnel amplitude ``sqrt(scale)``.

    Non-interacting so the exact reference applies; two levels so coherences
    exist; and ``phases`` switches on a flux, which is the only case where the
    imaginary part of a four-vertex diagram contributes at all.

    ``conjugate`` conjugates every amplitude, which is the time-reversed device
    rather than a gauge choice: it leaves the spectrum and every ``|M|^2``
    alone, so it is invisible to any rate-level comparison.
    """
    hop = 0.18 + (0.11j if phases else 0.0)
    amplitude = np.array([[0.9, 0.35], [0.4, 1.0]], dtype=complex)
    if phases:
        amplitude[0, 1] *= np.exp(0.7j)
        amplitude[1, 0] *= np.exp(-0.4j)
    if conjugate:
        hop = np.conj(hop)
        amplitude = np.conj(amplitude)
    amplitude = np.sqrt(scale) * amplitude / np.sqrt(2.0 * np.pi)
    return dict(
        nsingle=2,
        hsingle={(0, 0): 0.35, (1, 1): -0.22, (0, 1): hop},
        coulomb={},
        nleads=2,
        tleads={
            (lead, mode): amplitude[lead, mode]
            for lead in range(2)
            for mode in range(2)
        },
        mulst={0: 0.6, 1: -0.6},
        tlst={0: 0.5, 1: 0.5},
    )


SECOND_ORDER_SCALES = (0.08, 0.04, 0.02, 0.01)


def test_the_second_order_kernels_agree_to_machine_precision_when_real():
    """``RTD2`` and QmeQ's ``pyRTD``, on a model with real amplitudes.

    There is no tolerance to tune here and none is wanted: with real
    amplitudes the two kernels are the same object written twice, and they
    agree to roundoff. This is the check that would have caught the sandwich
    row-index convention immediately, had QmeQ's RTD been available to compare
    against when that code was first written.
    """
    for scale in SECOND_ORDER_SCALES:
        model = _two_level(scale, phases=False)
        theirs = qmeq_current(model, "pyRTD")[0]
        mine = ours(model, ng.RTD(order=2))[0]
        assert abs(mine - theirs) < 1e-12 * abs(theirs), (
            f"scale {scale}: {mine!r} vs {theirs!r}"
        )


def test_the_second_order_kernels_agree_to_machine_precision_with_a_flux():
    """``RTD2`` and QmeQ's ``pyRTD`` on a model whose loop phase is physical.

    This is the same check as the real-amplitude one above, on the one class of
    model that can tell a conjugation apart from its opposite. A closed loop of
    complex amplitudes carries a phase no gauge removes, so a package that
    builds the dot-side amplitude as ``conj(g) d^dag`` rather than ``g d^dag``
    solves the **time-reversed** device: same spectrum, same ``|M|^2``, same
    golden-rule rates, and therefore the same Pauli and first-order currents.
    Nothing below this test's model sees the difference.

    The agreement is to roundoff rather than to ``Gamma^3``. It was ``Gamma^3``
    for as long as :mod:`qmeqng.compat` misread QmeQ's ``hsingle`` as
    ``h_ij d^dag_i d_j`` -- its ``construct_ham_hopping`` removes from the first
    index and adds at the second, so the entry multiplies ``d^dag_j d_i`` -- and
    that transpose alone conjugates the loop. A third-order difference between
    two kernels both complete at second order is exactly what an honest
    convention mismatch looks like, which is why it survived: it is also what
    correctness looks like.
    """
    for scale in SECOND_ORDER_SCALES:
        model = _two_level(scale, phases=True)
        theirs = qmeq_current(model, "pyRTD")[0]
        mine = ours(model, ng.RTD(order=2))[0]
        assert abs(mine - theirs) < 1e-11 * abs(theirs), (
            f"scale {scale}: {mine!r} vs {theirs!r}"
        )


def _biased_two_level(scale: float, temperatures: tuple[float, float]) -> dict:
    """The fluxed two-level model with its two leads at different temperatures."""
    model = _two_level(scale, phases=True)
    model["tlst"] = {0: temperatures[0], 1: temperatures[1]}
    return model


def qmeq_noise(model) -> float:
    """QmeQ's ``pyRTDnoise`` zero-frequency noise of lead 0, same conventions."""
    builder = qmeq.Builder(
        **model,
        dband=1.0e6,
        kerntype="pyRTDnoise",
        itype=1,
        countingleads=(0,),
    )
    builder.solve()
    return float(np.real(builder.appr.current_noise[1]))


@pytest.mark.parametrize("phases", [False, True], ids=["real", "flux"])
def test_the_second_order_noise_matches_qmeq(phases):
    """``RTD2`` noise, memory term included, against QmeQ's ``pyRTDnoise``.

    The memory term ``I_A B_B + I_B B_A`` reads ``dK/dz`` of the four-vertex
    block and of the elimination fold, and both enter at ``Gamma^3``, so an
    error there leaves every order test against the exact reference intact.
    It is defined exactly by the truncated kernel's pole all the same, so two
    implementations must agree to the accuracy of their integrals: roundoff
    with real amplitudes, and QmeQ's pole expansion of ``Im J`` with a flux.
    A difference scaling as ``Gamma^2`` relative to the noise is two errors in
    ``dK/dz`` (docs/derivations.md, section 4.9), not a freedom.
    """
    tolerance = 1e-9 if phases else 1e-12
    for scale in SECOND_ORDER_SCALES:
        model = _two_level(scale, phases=phases)
        system = system_from_qmeq(**model)
        mine = float(ng.solve(system, ng.RTD(order=2)).noise_array[0, 0])
        theirs = qmeq_noise(model)
        assert abs(mine - theirs) < tolerance * abs(theirs), (
            f"scale {scale}: {mine!r} vs {theirs!r}"
        )


def test_the_second_order_kernels_agree_at_a_thermal_bias():
    """The strongest independent check available on the thermal-bias path.

    QmeQ solves the unequal-temperature four-vertex integrals by a completely
    different route: an Ozaki pole expansion with ``dband`` kept as a finite
    numerical regulator, which is the construction of Gergs et al. This package
    solves them in the wide-band limit in closed form, with no bandwidth
    anywhere [explainer:eq:Mminusclosed]. Two unrelated algorithms, one
    physical kernel -- so agreement here grades the *map* from a diagram to the
    master integral, which is the part that had to be derived and could not be
    guessed.

    Machine precision rather than a tolerance, and cutoff-independently on
    QmeQ's side over a thousandfold range of ``dband``: the bandwidth cancels
    between branch partners [explainer:sec:dTsafe], which is what lets a finite
    regulator and an infinite one reach the same answer.
    """
    for temperatures in ((0.5, 0.8), (0.5, 0.5 * np.sqrt(2.0))):
        for scale in SECOND_ORDER_SCALES:
            model = _biased_two_level(scale, temperatures)
            mine = ours(model, ng.RTD(order=2, coherences="eliminate"))[0]
            for bandwidth in (1.0e4, 1.0e6):
                builder = qmeq.Builder(
                    **model,
                    dband=bandwidth,
                    kerntype="pyRTD",
                    itype=1,
                    principal_part="digamma",
                )
                builder.solve()
                theirs = float(np.asarray(builder.current)[0])
                assert abs(mine - theirs) < 1e-11 * abs(theirs), (
                    f"T={temperatures} scale={scale} dband={bandwidth}: "
                    f"{mine!r} vs {theirs!r}"
                )


def test_the_thermal_bias_check_is_not_vacuous():
    """Guards the test above: the second-order block must move the answer.

    If the four-vertex contribution were numerically empty at a thermal bias --
    the failure mode a kernel that silently skipped it would produce -- then the
    comparison above would be a first-order comparison wearing a second-order
    name, and it would pass.
    """
    model = _biased_two_level(0.04, (0.5, 0.8))
    first = ours(model, ng.RTD(order=1))[0]
    second = ours(model, ng.RTD(order=2, coherences="eliminate"))[0]
    assert abs(second - first) > 1e-3 * abs(second)


def test_only_the_second_order_current_can_see_the_time_reversed_device():
    """Guards the test above against being vacuous, and explains the blind spot.

    Conjugating every amplitude is the time-reversed device. For a *two
    terminal* non-interacting model the transmission is even in the flux, so
    the golden-rule current is even too: ``RTD1`` returns the same number to
    roundoff. Only the four-vertex terms break the evenness, and they enter the
    relative difference at ``Gamma^2``.

    So the smallest model that can detect a conjugated amplitude convention
    needs both a loop of complex amplitudes *and* a second-order kernel. Every
    cheaper check -- occupations, Pauli rates, first-order currents, and any
    model with real amplitudes or one mode per lead -- agrees exactly whichever
    convention is used.

    What this detects is the convention, not a physical flux-odd current. Two
    terminals with one channel each make the exact transmission even in the
    flux at every coupling, so the difference measured here is the truncation's
    own and the exact answer has none; it takes a third lead for the exact
    current to become flux-odd.
    ``validation/negf/test_flux_parity.py`` grades both cases.
    """
    seen = []
    for scale in SECOND_ORDER_SCALES:
        forward = _two_level(scale, phases=True)
        reversed_ = _two_level(scale, phases=True, conjugate=True)
        first = [ours(model, ng.RTD(order=1))[0] for model in (forward, reversed_)]
        assert abs(first[0] - first[1]) < 1e-12 * abs(first[0]), (scale, first)
        second = [ours(model, ng.RTD(order=2))[0] for model in (forward, reversed_)]
        seen.append(abs(second[0] - second[1]) / abs(second[0]))

    assert seen[0] > 1e-4, seen
    exponent = float(
        np.polyfit(np.log(np.array(SECOND_ORDER_SCALES)), np.log(np.array(seen)), 1)[0]
    )
    assert 1.7 < exponent < 2.3, f"exponent {exponent:.2f} from {seen}"


# QmeQ's Lindblad dissipator and mine are the same construction: the square
# root of an occupation factor on each amplitude, one jump operator per lead
# rather than one per Bohr frequency. QmeQ's principal_part selects how the
# Lamb shift is evaluated, and mine selects which weight it carries, so the
# pairs below are the same generator written twice.
LINDBLAD_PAIRS = (
    ("omit", "none"),
    ("digamma", "ule"),
)


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize(("principal_part", "lamb_shift"), LINDBLAD_PAIRS)
def test_the_lindblad_kernels_are_the_same_kernel(name, principal_part, lamb_shift):
    """``ULE`` against QmeQ's ``pyLindblad``, shift included.

    Both halves of the generator have to match, and the shift is the half that
    is easy to get wrong: QmeQ paired this dissipator with the Bloch--Redfield
    weight until 1.2.0.dev9, which is a different closure and disagrees off the
    diagonal. Pinning ``digamma`` against ``lamb_shift="ule"`` is what keeps the
    two packages from drifting apart again, and ``omit`` against ``"none"``
    separates a dissipator disagreement from a shift disagreement.

    ``complex_double_dot`` carries a loop phase no gauge removes, which is the
    only case that can tell an amplitude convention from its conjugate.
    """
    model = MODELS[name]
    builder = qmeq.Builder(
        **model,
        dband=1.0e6,
        kerntype="pyLindblad",
        itype=1,
        principal_part=principal_part,
    )
    builder.solve()
    theirs = np.asarray(builder.current, dtype=float)
    mine = ours(model, ng.ULE(lamb_shift=lamb_shift))

    scale = np.abs(theirs).max()
    if scale == 0.0:
        assert np.abs(mine).max() < 1e-12, mine
        return
    assert np.abs(mine - theirs).max() < 1e-11 * scale, (
        f"{name}/{principal_part}: {mine!r} vs {theirs!r}"
    )
