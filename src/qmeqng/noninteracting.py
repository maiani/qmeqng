"""The ``"NEGF"`` method: a problem solved exactly, when it is non-interacting.

:mod:`qmeqng.negf` and :mod:`qmeqng.nambu` are the exact solutions, on plain
arrays. This module is the one place that connects them to the package. It
takes the single-particle model from a :class:`~qmeqng.problem.Problem`, whose
terms it is, or reads it off a :class:`~qmeqng.system.System`; refuses one that
is not non-interacting; and returns the same :class:`~qmeqng.result.Result`
every other method does. A convention error in the conversion would be shared
by every use of ``"NEGF"`` as a reference, so it is kept here, small, and
graded on its own in ``tests/test_negf_method.py``.

A problem is solved with no Fock space: its one-body matrix and channel
couplings are the model. The result carries the single-particle correlations,
which fix the Gaussian state at any size, and forms the many-body density
matrix from them only when it is read (:class:`~qmeqng.result.StationaryState`).

## Reading the model off a system

The decision is made on the ``System``, not on how it was built, so a
Hamiltonian written directly as an operator expression is covered too. A
``System`` keeps its many-body eigenvectors in the Fock basis and its channel
creation amplitudes ``C^c`` in the eigenbasis; the Fock basis depends only on
the mode count, so an unnamed :class:`~qmeqng.fockspace.FockSpace` of that size
reproduces it, and in it

    h_jk = <1_j| H |1_k> - <0| H |0> delta_jk,      g_cj = <1_j| C^c |0>,

with ``|1_j> = d_j^dagger |0>``. ``g_cj`` is the coefficient of ``d_j^dagger``
in the channel's creation operator, the same amplitude a
:class:`~qmeqng.system.Channel` was given, and the level-width matrix of the
core is ``Gamma_c = g_c g_c^dagger`` in both conventions -- which is what
``tests/test_negf_orders.py`` pins when every approximate kernel converges to
this one on a fluxed model.

A system is non-interacting exactly when ``H`` equals ``<0|H|0> + sum h_jk
d_j^dagger d_k`` and every ``C^c`` equals ``sum_j g_cj d_j^dagger``, as
operators. Comparing the operators rather than the spectra is the stricter test:
an interacting Hamiltonian can share the spectrum of a quadratic one. The
quadratic part is the *normal-ordered* one, so ``U (n - 1)^2`` counts as
interacting and its one-body shift is not read as part of ``h``.

## The density matrix

The stationary state of a quadratic device is Gaussian, so it is fixed by the
correlation matrix ``N_jk = <d_k^dagger d_j>`` of
:func:`qmeqng.negf.correlation_matrix`. In the natural orbitals
``b = U^dagger d``, with ``N = U diag(n) U^dagger``,

    rho = prod_k [ (1 - n_k) + (2 n_k - 1) b_k^dagger b_k ],

a product of commuting factors, rotated into the system's eigenbasis.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.linalg import schur

from . import nambu, negf, observables
from .compat import system_from_qmeq
from .fockspace import FockSpace
from .kernel import PairBasis
from .observables import StationaryStateError
from .reduce import escape_rates
from .problem import Problem, quadratic_operator
from .result import Result, StationaryState
from .rtd.first_order import first_order_kernel
from .system import System

if TYPE_CHECKING:  # pragma: no cover - imported for annotations only
    from .methods import NEGF

# Relative size, against the Hamiltonian's or the amplitude's own norm, of a
# residual that still counts as zero. The residuals are differences of matrices
# built from one eigendecomposition, so they are roundoff when the system is
# quadratic and of the order of the interaction when it is not.
QUADRATIC_TOLERANCE = 1.0e-10


class InteractingSystemError(ValueError):
    """Raised by :func:`single_particle_model` for a system it cannot solve."""


def _fock_basis(system: System) -> tuple[FockSpace, np.ndarray]:
    """The unnamed Fock space of the system's modes, and its eigenvectors in it."""
    vectors = system.eigenvectors
    if vectors is None:
        raise InteractingSystemError(
            "NEGF reads the single-particle model off the Fock-basis "
            "eigenvectors, and this system was built from arrays; build it "
            "with System.from_hamiltonian"
        )
    dimension = vectors.shape[0]
    n_modes = dimension.bit_length() - 1
    if dimension != 1 << n_modes:
        raise InteractingSystemError(
            f"the Fock basis has dimension {dimension}, not a power of two"
        )
    return FockSpace([str(mode) for mode in range(n_modes)]), vectors


def _relative(residual: np.ndarray, reference: np.ndarray) -> float:
    scale = max(float(np.linalg.norm(reference, ord=2)), np.finfo(float).tiny)
    return float(np.linalg.norm(residual, ord=2)) / scale


def _quadratic_parts(
    system: System,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``h``, the coupling columns ``g_c`` and the pairing ``Delta``, or an error.

    ``Delta[j, k] = <0| d_k d_j H |0>`` for ``j < k``, the coefficient of
    ``d^dag_j d^dag_k``; ``None`` when the Hamiltonian conserves the charge.
    """
    space, vectors = _fock_basis(system)
    hamiltonian = (vectors * system.energies) @ vectors.conj().T
    creation = [space.cdag(mode).matrix for mode in space.modes]
    vacuum = space.basis_index([])
    single = [space.basis_index([mode]) for mode in space.modes]

    offset = float(np.real(hamiltonian[vacuum, vacuum]))
    h = hamiltonian[np.ix_(single, single)] - offset * np.eye(space.n_modes)
    pairing = None
    if not system.conserves_charge:
        pairing = np.zeros((space.n_modes, space.n_modes), dtype=complex)
        for j in range(space.n_modes):
            for k in range(j + 1, space.n_modes):
                pair = (creation[j] @ creation[k])[:, vacuum]
                pairing[j, k] = np.vdot(pair, hamiltonian[:, vacuum])
                pairing[k, j] = -pairing[j, k]
    h = 0.5 * (h + h.conj().T)
    quadratic = quadratic_operator(space, h, offset, pairing).matrix
    interaction = _relative(hamiltonian - quadratic, hamiltonian)
    if interaction > QUADRATIC_TOLERANCE:
        raise InteractingSystemError(
            "NEGF is exact only for a non-interacting system, and this "
            "Hamiltonian differs from its normal-ordered quadratic part by "
            f"{interaction:.2e} of its norm"
        )

    couplings = np.zeros((space.n_modes, system.n_channels), dtype=complex)
    for channel in range(system.n_channels):
        amplitude = vectors @ system.amplitudes[channel] @ vectors.conj().T
        g = amplitude[single, vacuum]
        one_body = sum(g[j] * creation[j] for j in range(space.n_modes))
        residual = _relative(amplitude - one_body, amplitude)
        if residual > QUADRATIC_TOLERANCE:
            raise InteractingSystemError(
                f"channel {system.channel_names[channel]!r} does not couple "
                "through a single-particle amplitude (residual "
                f"{residual:.2e}), so the leads are not quadratic"
            )
        couplings[:, channel] = g
    return h, couplings, pairing


def _single_particle(
    source: System | Problem,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``h``, the coupling columns and the device pairing: held by a problem,
    read off a system."""
    if isinstance(source, Problem):
        if not source.quadratic:
            raise InteractingSystemError(
                "NEGF is exact only for a non-interacting problem, and this one "
                f"has {len(source.two_body)} two-body terms"
            )
        return source.one_body, source.couplings.T, source.device_pairing
    return _quadratic_parts(source)


def single_particle_model(source: System | Problem) -> negf.NoninteractingModel:
    """The exact solver's model of a problem or system, or an error saying why not.

    Parameters
    ----------
    source
        A :class:`~qmeqng.problem.Problem`, whose terms are the model, or a
        system built with :meth:`System.from_hamiltonian`, whose Fock basis
        the model is read from.

    Returns
    -------
    negf.NoninteractingModel
        ``h``, the coupling columns ``g_c``, and each channel's ``mu`` and
        ``T``, with one lead per channel.

    Raises
    ------
    InteractingSystemError
        If the Hamiltonian is not the vacuum energy plus a quadratic form, if
        a channel's amplitude is not a single-particle operator, if a system
        has no Fock basis, or if a channel or the device is paired: this model
        has no anomalous terms, and :func:`nambu_model` is the one that does.
    """
    if source.pairing is not None:
        raise InteractingSystemError(
            "the channels are paired by a superconducting gap, and this "
            "single-particle model has no anomalous self-energy; it would "
            "solve them as normal channels"
        )
    if not source.conserves_charge:
        raise InteractingSystemError(
            "the device Hamiltonian pairs electrons, and this single-particle "
            "model has no pairing term; nambu_model reads it"
        )
    h, couplings, _ = _single_particle(source)
    return negf.NoninteractingModel(
        hamiltonian=h,
        couplings=couplings,
        mu=np.asarray(source.mu, dtype=float),
        temperature=np.asarray(source.temperature, dtype=float),
        lead_of_channel=np.arange(source.n_channels),
    )


def nambu_model(source: System | Problem) -> nambu.NambuModel:
    """The Nambu model of a problem or system with pairing.

    Energies are measured from the paired channels' common chemical
    potential ``mu_S``: ``h - mu_S``, and ``mu - mu_S`` on every channel.
    That is the frame in which each gap's phase is defined, and in which the
    stationary state is stationary; a number-conserving observable does not
    see the shift. A pairing term on the device is static in the frame its
    Hamiltonian is written in, so it fixes ``mu_S = 0``, and a paired channel
    at another potential is refused. Without pairing it is the normal model
    in Nambu form, with ``mu_S = 0``.

    Parameters
    ----------
    source
        As :func:`single_particle_model`.

    Returns
    -------
    nambu.NambuModel
        With the source's ``pairing`` and ``band_offset``.

    Raises
    ------
    InteractingSystemError
        As :func:`single_particle_model`, for the device and the amplitudes.
    nambu.UnsupportedModelError
        If the paired channels sit at more than one chemical potential, or at
        one other than zero beside a paired device, or a channel is paired with
        more than one partner.
    """
    h, couplings, device_pairing = _single_particle(source)
    mu = np.asarray(source.mu, dtype=float)
    m = source.n_channels
    if source.pairing is None:
        return nambu.NambuModel(
            hamiltonian=h,
            couplings=couplings,
            mu=mu,
            temperature=np.asarray(source.temperature, dtype=float),
            pairing=np.zeros((m, m), dtype=complex),
            band_offset=np.zeros(m),
            device_pairing=device_pairing,
        )
    pairing = np.asarray(source.pairing, dtype=complex)
    potentials = np.unique(mu[np.any(pairing != 0.0, axis=1)])
    if potentials.size != 1:
        raise nambu.UnsupportedModelError(
            f"superconducting reservoirs sit at chemical potentials "
            f"{potentials.tolist()}, and a stationary state needs one"
        )
    reference = float(potentials[0])
    if device_pairing is not None and reference != 0.0:
        raise nambu.UnsupportedModelError(
            "the device pairing is static in the frame its Hamiltonian is "
            "written in, a superconductor at mu = 0, and a superconducting "
            f"channel at mu = {reference} winds against it: there is no "
            "stationary state"
        )
    return nambu.NambuModel(
        hamiltonian=h - reference * np.eye(h.shape[0]),
        couplings=couplings,
        mu=mu - reference,
        temperature=np.asarray(source.temperature, dtype=float),
        pairing=pairing,
        band_offset=np.asarray(source.band_offset, dtype=float),
        device_pairing=device_pairing,
    )


def model_from_qmeq(*args: Any, **kwargs: Any) -> negf.NoninteractingModel:
    """The exact solver's model of a QmeQ-style definition.

    :func:`qmeqng.compat.system_from_qmeq` followed by
    :func:`single_particle_model`, so the QmeQ conversion -- ``g = sqrt(2 pi)
    t`` with no conjugation, and the transpose in ``hsingle`` -- exists once,
    in :mod:`qmeqng.compat`, for the kernels and for this solver alike.

    Parameters
    ----------
    *args, **kwargs
        As :func:`qmeqng.compat.system_from_qmeq`.

    Returns
    -------
    negf.NoninteractingModel
        One channel per QmeQ lead.

    Raises
    ------
    InteractingSystemError
        If ``coulomb`` has a non-zero entry, or anything else makes the model
        interacting.
    """
    return single_particle_model(system_from_qmeq(*args, **kwargs))


def density_matrix(system: System, correlation: np.ndarray) -> np.ndarray:
    """The Gaussian state with correlation ``N_jk = <d_k^dagger d_j>``.

    Parameters
    ----------
    system
        Supplies the Fock basis and the eigenbasis to rotate into.
    correlation
        ``(n_modes, n_modes)`` Hermitian, eigenvalues in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Complex, ``(n_states, n_states)``, in the system's eigenbasis.
    """
    space, vectors = _fock_basis(system)
    occupations, orbitals = np.linalg.eigh(correlation)
    occupations = np.clip(occupations, 0.0, 1.0)
    annihilation = [space.c(mode).matrix for mode in space.modes]
    state = np.eye(space.dim, dtype=complex)
    for k, occupation in enumerate(occupations):
        # b_k = sum_j conj(U_jk) d_j, so that <b_k^dag b_l> = n_k delta_kl.
        lowering = sum(
            np.conj(orbitals[j, k]) * annihilation[j] for j in range(space.n_modes)
        )
        number = lowering.conj().T @ lowering
        state = state @ (
            (1.0 - occupation) * np.eye(space.dim) + (2.0 * occupation - 1.0) * number
        )
    density = vectors.conj().T @ state @ vectors
    return 0.5 * (density + density.conj().T)


def gaussian_state(system: System, correlation: np.ndarray) -> np.ndarray:
    """The Gaussian state with the Nambu correlation ``C``, pairing included.

    ``C[A, B] = <Psi_B^dag Psi_A>`` fixes the Majorana covariance
    ``Gamma_ab = (i/2) <[gamma_a, gamma_b]>``
    (:func:`qmeqng.nambu.majorana_covariance`), which is real and
    antisymmetric. An orthogonal ``O`` brings it to ``2 x 2`` blocks
    ``[[0, l_k], [-l_k, 0]]`` (the real Schur form of a normal matrix), and in
    the rotated Majoranas ``gamma' = O^T gamma``

        rho = 2^-n prod_k (1 + i l_k gamma'_{2k} gamma'_{2k+1}),

    a product of commuting factors [explainer:eq:gaussianstate]. A zero
    ``l_k`` is a factor of one, so degenerate and half-filled modes need no
    choice of basis. Without pairing it is :func:`density_matrix`.

    Parameters
    ----------
    system
        Supplies the Fock basis and the eigenbasis to rotate into.
    correlation
        ``(2 n_modes, 2 n_modes)`` Hermitian, with the doubling's symmetry.

    Returns
    -------
    numpy.ndarray
        Complex, ``(n_states, n_states)``, in the system's eigenbasis.
    """
    space, vectors = _fock_basis(system)
    form, orthogonal = schur(nambu.majorana_covariance(correlation), output="real")
    majorana = []
    for mode in space.modes:
        lowering = space.c(mode).matrix
        majorana += [
            lowering + lowering.conj().T,
            1.0j * (lowering.conj().T - lowering),
        ]
    identity = np.eye(space.dim, dtype=complex)
    state = identity.copy()
    index = 0
    while index < 2 * space.n_modes - 1:
        if form[index + 1, index] == 0.0:
            index += 1
            continue
        strength = np.clip(
            0.5 * (form[index, index + 1] - form[index + 1, index]), -1.0, 1.0
        )
        first, second = (
            sum(orthogonal[a, column] * majorana[a] for a in range(2 * space.n_modes))
            for column in (index, index + 1)
        )
        state = state @ (identity + 1.0j * strength * first @ second)
        index += 2
    density = vectors.conj().T @ state @ vectors / 2**space.n_modes
    return 0.5 * (density + density.conj().T)


def _paired_counters(
    system: System | Problem,
    weights: np.ndarray,
) -> np.ndarray:
    """Each counter as weights on the normal channels alone.

    For a number-conserving device, zero-frequency lead transfers sum to zero.
    A counter weighting every paired channel by the same
    ``k`` is ``w_normal - k`` on the normal channels. A counter that tells the
    paired channels apart -- one superconductor of two, or one spin of a
    superconductor -- needs the quasiparticle and pair channels counted
    separately, which :mod:`qmeqng.nambu` does not do.
    """
    if system.pairing is None:
        return weights
    paired = np.any(np.asarray(system.pairing) != 0.0, axis=1)
    names = [
        name for name, flag in zip(system.channel_names, paired, strict=True) if flag
    ]
    on_paired = weights[:, paired]
    if not system.conserves_charge and np.any(on_paired != 0):
        raise nambu.UnsupportedModelError(
            "device pairing exchanges charge with the condensate, so counting "
            "superconducting lead transfers by charge conservation is unavailable. "
            "Count normal channels only, or use counting=False for mean currents."
        )
    uneven = np.ptp(on_paired, axis=1) != 0.0
    if np.any(uneven):
        raise nambu.UnsupportedModelError(
            f"a counter weights the superconducting channels {names} unequally "
            f"({on_paired[np.flatnonzero(uneven)[0]].tolist()}), and only their "
            "total is countable here, through charge conservation; count that "
            "total, as counters_of(leads, spin=False) does for one "
            "superconductor, or pass counting=False for the currents alone"
        )
    return weights[:, ~paired] - on_paired[:, :1]


def _state(
    source: System | Problem,
    correlation: np.ndarray,
    anomalous: np.ndarray | None,
) -> StationaryState:
    """The Gaussian state, with its density matrix formed on first read."""

    def form(system: System) -> tuple[np.ndarray, np.ndarray | None]:
        n = correlation.shape[0]
        if anomalous is None:
            density = density_matrix(system, correlation)
        else:
            doubled = np.block(
                [
                    [correlation, anomalous],
                    [anomalous.conj().T, np.eye(n) - correlation.T],
                ]
            )
            density = gaussian_state(system, doubled)
        # The first-order rates, a property of the system rather than of the
        # method, so the field means the same thing in every Result. A paired
        # channel's rate is set by its gap, and a first-order kernel that read
        # it as a normal lead would report a rate that does not exist, so a
        # paired system has none.
        if system.pairing is not None:
            return density, None
        basis = PairBasis.from_sectors(system.sectors)
        populations = PairBasis(
            pairs=basis.pairs[: basis.n_populations],
            n_populations=basis.n_populations,
        )
        return density, escape_rates(first_order_kernel(system, populations).total)

    if isinstance(source, Problem):
        return StationaryState(
            problem=source,
            correlation=correlation,
            anomalous=anomalous,
            form=form,
        )
    return StationaryState(
        system=source,
        correlation=correlation,
        anomalous=anomalous,
        form=form,
    )


def _coherence_count(n_modes: int, parity: bool) -> int:
    """Coherences within the sectors of ``n`` modes, ordered pairs.

    ``binom(2n, n) - 2^n`` within charge sectors, and ``2^(2n-1) - 2^n``
    within the two parity sectors of ``2^(n-1)`` states each.
    """
    if parity:
        return 2 ** (2 * n_modes - 1) - 2**n_modes
    return math.comb(2 * n_modes, n_modes) - 2**n_modes


def _solve_paired(
    source: System | Problem,
    method: NEGF,
    counters: tuple[tuple[str, ...], np.ndarray],
    counting: bool,
    energy: bool,
    cumulant_order: int | None,
) -> Result:
    """:func:`solve_negf` with superconducting channels, or a paired device."""
    if energy:
        raise nambu.UnsupportedModelError(
            "energy and heat currents with pairing, in a lead or on the "
            "device, are not implemented"
        )
    model = nambu_model(source)
    names, weights = counters
    # Refused before the solve, which is the expensive part.
    normal_weights = (
        _paired_counters(source, weights)
        if counting or cumulant_order is not None
        else None
    )
    try:
        channel_currents, correlation = nambu.stationary(model)
    except negf.NonUniqueStateError as error:
        raise StationaryStateError(str(error)) from error

    covariance = cumulant_array = None
    if normal_weights is not None:
        if counting:
            channel_covariance = nambu.normal_covariance(model)
            covariance = normal_weights @ channel_covariance @ normal_weights.T
        if cumulant_order is not None:
            cumulant_array = np.array(
                [
                    np.real(nambu.cumulants(model, row, order=cumulant_order)[1:])
                    if row.size
                    else np.zeros(cumulant_order)
                    for row in normal_weights
                ]
            )
    n = model.nstates
    return Result(
        cumulant_array=cumulant_array,
        method=method.name,
        state=_state(source, correlation[:n, :n], correlation[:n, n:]),
        counters=names,
        current_array=weights @ channel_currents,
        noise_array=covariance,
        # The state is exact, so every same-parity coherence is in it.
        retained_coherences=_coherence_count(n, parity=True),
        weak_coupling=False,
    )


def solve_negf(
    source: System | Problem,
    method: NEGF,
    counters: tuple[tuple[str, ...], np.ndarray],
    counting: bool,
    energy: bool,
    cumulant_order: int | None = None,
) -> Result:
    """Currents, cumulants, heat and the stationary state, exactly.

    Everything is computed per channel -- the currents ``I_c``, the energy
    currents ``E_c`` and the covariance ``S_cc'`` -- and a counter ``w`` is then
    ``w @ I`` and ``w @ S @ w``. The second cumulant is bilinear in the
    weights, so no counter needs an integral of its own.

    A :class:`~qmeqng.problem.Problem` is solved from its single-particle
    terms, with no Fock space; the result's density matrix is formed from the
    correlations when it is read.

    Parameters
    ----------
    source
        A non-interacting problem, or a system built from a Hamiltonian.
    method
        The :class:`~qmeqng.methods.NEGF` instance, for its name.
    counters
        ``(names, weights)``, with ``weights`` ``(n_counters, n_channels)``.
    counting
        Also compute the covariance.
    energy
        Also compute the energy and heat currents.

    Returns
    -------
    Result
        With ``weak_coupling=False``: the result is exact in ``Gamma``, so
        the weak-coupling screen of :mod:`qmeqng.diagnostics` does not apply.

    Raises
    ------
    StationaryStateError
        If a mode couples to no channel, so that its occupation, and with it
        the stationary state, is not fixed by the leads.
    """
    if source.pairing is not None or not source.conserves_charge:
        return _solve_paired(
            source,
            method,
            counters,
            counting,
            energy,
            cumulant_order,
        )
    model = single_particle_model(source)
    names, weights = counters
    n = source.n_channels

    try:
        channel_currents, channel_energies = negf.channel_currents(model)
    except negf.NonUniqueStateError as error:
        # The same condition every other method reports this way.
        raise StationaryStateError(str(error)) from error
    currents = weights @ channel_currents

    # One quadrature on the channel basis, (N_c) or (N_c, E_c); every counter
    # is a linear map of it, since the covariance is bilinear.
    channel_covariance = None
    covariance = None
    if counting:
        channel_covariance = negf.channel_covariance(model, energy=energy)
        covariance = weights @ channel_covariance[:n, :n] @ weights.T

    energies = heats = None
    if energy:
        channel_heats = channel_energies - source.mu * channel_currents
        energies = weights @ channel_energies
        heats = weights @ channel_heats

    cumulant_array = None
    if cumulant_order is not None:
        cumulant_array = np.array(
            [
                np.real(negf.cumulants(model, row, order=cumulant_order)[1:])
                for row in weights
            ]
        )
    energy_covariance = None
    if energy and counting:
        pairs = observables.energy_counters(weights, source.mu)
        # (a, b) acts on (N, E) as a . N + b . E, since a heat counter's -w mu
        # multiplies the signed transfer and w the energy it carried.
        linear = np.array([np.concatenate([a, b]) for a, b in pairs])
        energy_covariance = linear @ channel_covariance @ linear.T
    return Result(
        energy_covariance_array=energy_covariance,
        cumulant_array=cumulant_array,
        method=method.name,
        state=_state(source, negf.correlation_matrix(model), None),
        counters=names,
        current_array=currents,
        noise_array=covariance,
        # The state is exact, so every same-charge coherence is in it.
        retained_coherences=_coherence_count(model.nstates, parity=False),
        energy_array=energies,
        heat_array=heats,
        weak_coupling=False,
    )
