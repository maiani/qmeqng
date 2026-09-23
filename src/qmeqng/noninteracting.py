"""The ``"NEGF"`` method: a ``System`` solved exactly, when it is non-interacting.

:mod:`qmeqng.negf` is the exact scattering solution, on plain arrays. This
module is the one place that connects it to the package. It reads the
single-particle model off a :class:`~qmeqng.system.System`, refuses a system
that is not non-interacting, and returns the same
:class:`~qmeqng.result.Result` every other method does. A convention error in
the conversion would be shared by every use of ``"NEGF"`` as a reference, so it
is kept here, small, and graded on its own in ``tests/test_negf_method.py``.

## Reading the model off the system

The decision is made on the ``System``, not on how it was built, so a
Hamiltonian written directly as an operator expression is covered too. A
``System`` keeps its many-body eigenvectors in the Fock basis and its channel
amplitudes ``M^c`` in the eigenbasis; the Fock basis depends only on the mode
count, so an unnamed :class:`~qmeqng.fockspace.FockSpace` of that size
reproduces it, and in it

    h_jk = <1_j| H |1_k> - <0| H |0> delta_jk,      g_cj = <1_j| M^c |0>,

with ``|1_j> = d_j^dagger |0>``. ``g_cj`` is the coefficient of ``d_j^dagger``
in the channel's raising part, the same amplitude a
:class:`~qmeqng.system.Channel` was given, and the level-width matrix of the
core is ``Gamma_c = g_c g_c^dagger`` in both conventions -- which is what
``tests/test_negf_orders.py`` pins when every approximate kernel converges to
this one on a fluxed model.

A system is non-interacting exactly when ``H`` equals ``<0|H|0> + sum h_jk
d_j^dagger d_k`` and every ``M^c`` equals ``sum_j g_cj d_j^dagger + h.c.``, as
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

from typing import TYPE_CHECKING, Any

import numpy as np

from . import negf, observables
from .compat import system_from_qmeq
from .fockspace import FockSpace
from .kernel import PairBasis
from .observables import StationaryStateError
from .reduce import escape_rates
from .result import Result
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


def _space_of(system: System) -> FockSpace:
    if system.eigenvectors is None:
        raise InteractingSystemError(
            "NEGF reads the single-particle model off the Fock-basis "
            "eigenvectors, and this system was built from arrays; build it "
            "with System.from_hamiltonian"
        )
    dimension = system.eigenvectors.shape[0]
    n_modes = dimension.bit_length() - 1
    if dimension != 1 << n_modes:
        raise InteractingSystemError(
            f"the Fock basis has dimension {dimension}, not a power of two"
        )
    return FockSpace([str(mode) for mode in range(n_modes)])


def _relative(residual: np.ndarray, reference: np.ndarray) -> float:
    scale = max(float(np.linalg.norm(reference, ord=2)), np.finfo(float).tiny)
    return float(np.linalg.norm(residual, ord=2)) / scale


def single_particle_model(system: System) -> negf.NoninteractingModel:
    """The exact solver's model of a system, or an error saying why not.

    Parameters
    ----------
    system
        Built with :meth:`System.from_hamiltonian`, so that its Fock basis is
        known.

    Returns
    -------
    negf.NoninteractingModel
        ``h``, the coupling columns ``g_c``, and each channel's ``mu`` and
        ``T``, with one lead per channel.

    Raises
    ------
    InteractingSystemError
        If the system has no Fock basis, if its Hamiltonian is not the
        vacuum energy plus a quadratic form, if a channel's amplitude is
        not a single-particle operator, or if a channel is paired: this model
        has no anomalous self-energy and would drop the gap.
    """
    if system.pairing is not None:
        raise InteractingSystemError(
            "the channels are paired by a superconducting gap, and this "
            "single-particle model has no anomalous self-energy; it would "
            "solve them as normal channels"
        )
    space = _space_of(system)
    vectors = system.eigenvectors
    hamiltonian = (vectors * system.energies) @ vectors.conj().T
    creation = [space.cdag(mode).matrix for mode in space.modes]
    vacuum = space.basis_index([])
    single = [space.basis_index([mode]) for mode in space.modes]

    offset = float(np.real(hamiltonian[vacuum, vacuum]))
    h = hamiltonian[np.ix_(single, single)] - offset * np.eye(space.n_modes)
    quadratic = offset * np.eye(space.dim) + sum(
        h[j, k] * creation[j] @ creation[k].conj().T
        for j in range(space.n_modes)
        for k in range(space.n_modes)
    )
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
        raising = sum(g[j] * creation[j] for j in range(space.n_modes))
        one_body = raising + raising.conj().T
        residual = _relative(amplitude - one_body, amplitude)
        if residual > QUADRATIC_TOLERANCE:
            raise InteractingSystemError(
                f"channel {system.channel_names[channel]!r} does not couple "
                "through a single-particle amplitude (residual "
                f"{residual:.2e}), so the leads are not quadratic"
            )
        couplings[:, channel] = g

    return negf.NoninteractingModel(
        hamiltonian=0.5 * (h + h.conj().T),
        couplings=couplings,
        mu=np.asarray(system.mu, dtype=float),
        temperature=np.asarray(system.temperature, dtype=float),
        lead_of_channel=np.arange(system.n_channels),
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
    space = _space_of(system)
    occupations, orbitals = np.linalg.eigh(correlation)
    occupations = np.clip(occupations, 0.0, 1.0)
    annihilation = [space.c(mode).matrix for mode in space.modes]
    state = np.eye(space.dim, dtype=complex)
    for k, occupation in enumerate(occupations):
        # b_k = sum_j conj(U_jk) d_j, so that <b_k^dag b_l> = n_k delta_kl.
        lowering = sum(
            np.conj(orbitals[j, k]) * annihilation[j]
            for j in range(space.n_modes)
        )
        number = lowering.conj().T @ lowering
        state = state @ (
            (1.0 - occupation) * np.eye(space.dim) + (2.0 * occupation - 1.0) * number
        )
    vectors = system.eigenvectors
    density = vectors.conj().T @ state @ vectors
    return 0.5 * (density + density.conj().T)


def solve_negf(
    system: System,
    method: NEGF,
    counters: tuple[tuple[str, ...], np.ndarray],
    counting: bool,
    energy: bool,
    cumulant_order: int | None = None,
) -> Result:
    """Currents, cumulants, heat and the density matrix, exactly.

    Everything is computed per channel -- the currents ``I_c``, the energy
    currents ``E_c`` and the covariance ``S_cc'`` -- and a counter ``w`` is then
    ``w @ I`` and ``w @ S @ w``. The second cumulant is bilinear in the
    weights, so no counter needs an integral of its own.

    Parameters
    ----------
    system
        A non-interacting system built from a Hamiltonian.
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
    model = single_particle_model(system)
    names, weights = counters
    n = system.n_channels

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
        channel_heats = channel_energies - system.mu * channel_currents
        energies = weights @ channel_energies
        heats = weights @ channel_heats

    basis = PairBasis.from_charges(system.charges)
    populations = PairBasis(
        pairs=basis.pairs[:basis.n_populations],
        n_populations=basis.n_populations,
    )
    cumulant_array = None
    if cumulant_order is not None:
        cumulant_array = np.array([
            np.real(negf.cumulants(model, row, order=cumulant_order)[1:])
            for row in weights
        ])
    energy_covariance = None
    if energy and counting:
        pairs = observables.energy_counters(weights, system.mu)
        # (a, b) acts on (N, E) as a . N + b . E, since a heat counter's -w mu
        # multiplies the signed transfer and w the energy it carried.
        linear = np.array([np.concatenate([a, b]) for a, b in pairs])
        energy_covariance = linear @ channel_covariance @ linear.T
    return Result(
        energy_covariance_array=energy_covariance,
        cumulant_array=cumulant_array,
        method=method.name,
        system=system,
        density=density_matrix(system, negf.correlation_matrix(model)),
        counters=names,
        current_array=currents,
        noise_array=covariance,
        # The state is exact, so every same-charge coherence is in it.
        retained_coherences=basis.n_coherences,
        # The first-order rates, which are a property of the system rather
        # than of the method; kept so that the field means the same thing in
        # every Result.
        escape_rates=escape_rates(first_order_kernel(system, populations).total),
        energy_array=energies,
        heat_array=heats,
        weak_coupling=False,
    )
