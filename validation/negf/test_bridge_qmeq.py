"""Convention bridge between the independent NEGF oracle and public QmeQ input.

The NEGF core remains independent of QmeQ. These tests are deliberately kept
in a separate module because their narrower job is to prove that
``model_from_qmeq`` translates QmeQ's public conventions without sharing any
Builder or approach implementation.
"""

import numpy as np

import qmeq

from .negf_solver import cumulants, current_analytic, model_from_qmeq


def test_adapter_converts_qmeq_tunnelling_amplitudes_and_phases():
    tleads = np.array([
        [0.11 + 0.07j, -0.03j],
        [0.04 - 0.02j, 0.09],
    ])
    model = model_from_qmeq(
        nsingle=2,
        hsingle=np.diag([-0.3, 0.4]),
        nleads=2,
        tleads=tleads,
        mulst=[0.5, -0.5],
        tlst=[1.0, 1.0],
    )

    # The conversion is normalisation only, g = sqrt(2*pi)*t, and the
    # broadening vector is A = conj(g). This test restates the convention; what
    # *fixes* it is agreement with QmeQ itself, in
    # test_qmeq_conversion_converges_to_the_golden_rule below -- an assertion
    # like this one cannot tell a convention from its conjugate, which is how
    # the conjugated version survived.
    expected_couplings = np.sqrt(2.0 * np.pi) * tleads.T
    np.testing.assert_allclose(model.couplings, expected_couplings)
    np.testing.assert_allclose(
        model.amplitude_matrix(), expected_couplings.conj()
    )
    np.testing.assert_allclose(
        model.width_matrix(),
        expected_couplings.conj() @ expected_couplings.conj().conj().T,
    )


def test_qmeq_conversion_converges_to_the_golden_rule():
    """What actually pins ``g = sqrt(2 pi) t``, conjugation included.

    At zero interaction this solver is exact, so QmeQ's golden-rule current must
    approach it as ``O(Gamma^2)``. A conjugation error flips the phase of any
    loop a single lead closes across two dot modes, which changes the current at
    leading order -- so the wrong convention does not converge at all. The model
    below is the smallest one that can tell: two modes, complex hopping, and
    each lead reaching *both* modes with complex amplitudes.

    With each lead touching one mode, or with real amplitudes, both conventions
    agree and this test is blind. That is why it is written with cross
    couplings.
    """
    hopping = 0.4 * np.exp(0.7j)
    unit = {
        (0, 0): 0.2, (0, 1): 0.05 * np.exp(-0.4j),
        (1, 0): 0.06 * np.exp(1.1j), (1, 1): 0.25,
    }
    hsingle = {(0, 0): -1.0, (1, 1): -1.2, (0, 1): hopping}
    mulst, tlst = {0: 0.3, 1: -0.3}, {0: 0.8, 1: 0.8}

    errors = []
    for scale in (1.0, 0.5, 0.25, 0.125):
        tleads = {key: scale * value for key, value in unit.items()}
        builder = qmeq.Builder(
            nsingle=2, hsingle=hsingle, coulomb={}, nleads=2, tleads=tleads,
            mulst=mulst, tlst=tlst, dband=1.0e6, kerntype="pyPauli", itype=1,
        )
        builder.solve()
        golden = float(np.asarray(builder.current)[0])
        model = model_from_qmeq(
            nsingle=2, hsingle=hsingle, nleads=2, tleads=tleads,
            mulst=mulst, tlst=tlst,
        )
        exact = float(current_analytic(model, np.array([1.0, 0.0])))
        errors.append(abs(golden - exact) / abs(golden))

    assert errors[0] < 0.2, errors
    # Halving the coupling must quarter the relative error, near enough. The
    # conjugated convention gives a flat ~0.19 instead.
    for previous, following in zip(errors, errors[1:]):
        assert following < 0.6 * previous, errors
    assert errors[-1] < 1e-3, errors


def test_adapter_negf_matches_qmeq_rtdnoise_for_a_resonant_level():
    gamma_left, gamma_right = 0.05, 0.05
    tleads = {
        (0, 0): np.sqrt(gamma_left / (2.0 * np.pi)),
        (1, 0): np.sqrt(gamma_right / (2.0 * np.pi)),
    }
    shared = dict(
        nsingle=1,
        hsingle={(0, 0): 0.0},
        nleads=2,
        tleads=tleads,
        mulst={0: 20.0, 1: -20.0},
        tlst={0: 1.0, 1: 1.0},
    )

    reference = model_from_qmeq(**shared)
    exact = cumulants(reference, np.array([1.0, 0.0]), order=2)

    system = qmeq.Builder(
        **shared,
        dband={0: 1e4, 1: 1e4},
        kerntype="pyRTDnoise",
        countingleads=(0,),
        off_diag_corrections=False,
    )
    system.solve()

    np.testing.assert_allclose(
        system.current_noise[0].real, exact[1].real, rtol=1e-4, atol=0.0
    )
    np.testing.assert_allclose(
        system.current_noise[1].real, exact[2].real, rtol=1e-2, atol=0.0
    )
