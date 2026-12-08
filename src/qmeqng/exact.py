"""The exact single-particle quantities of a non-interacting problem, at an energy.

:func:`qmeqng.solve` with ``"NEGF"`` returns what a stationary state gives --
currents, noise, correlations. These are the energy-resolved quantities behind
them, which a spectroscopy or a zero-temperature conductance reads directly:
the retarded Green's function and the scattering matrix of the normal
channels, both in the doubled (Nambu) form of :mod:`qmeqng.nambu`, so that a
superconducting lead needs nothing special and a normal problem is the same
call with empty anomalous blocks.

They take a :class:`~qmeqng.problem.Problem`, whose single-particle terms they
use directly, at any size, or a :class:`~qmeqng.system.System` built from a
Hamiltonian, from which the terms are read. Energies are measured from the
superconductors' chemical potential, and from zero without superconductors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import nambu, noninteracting
from .methods import MethodError
from .problem import Problem
from .system import System

ChannelSet = str | Sequence[str]

# The distance above the real axis, relative to the model's largest energy, at
# which to regularize an exactly singular Green function.
# A mode that couples to no normal channel has a real pole, where ``G^r`` is
# not invertible without it; nothing that couples to a channel sees it.
RETARDED_OFFSET = 1.0e-12

KINDS = {"ee": (0, 0), "he": (1, 0), "eh": (0, 1), "hh": (1, 1)}


def _model(source: Problem | System) -> nambu.NambuModel:
    try:
        return noninteracting.nambu_model(source)
    except (
        noninteracting.InteractingSystemError,
        nambu.UnsupportedModelError,
    ) as error:
        raise MethodError(str(error)) from error


def _retarded(
    model: nambu.NambuModel, energies: np.ndarray, *, include_bound_poles: bool
) -> np.ndarray:
    """Invert on the real axis. A bound pole carries no scattering amplitude."""
    inverse = model.inverse_retarded(energies, real_axis=True)
    left, singular, right_h = np.linalg.svd(inverse)
    right = right_h.conj().swapaxes(-1, -2)
    # The residual Mv of a bound mode is zero up to the rounding error
    # in that product. Use |M| |v|, since a remote level can have an energy
    # many orders of magnitude larger than the width of a coupled mode.
    local_scale = np.linalg.norm(np.abs(inverse) @ np.abs(right), axis=-2)
    resolved = singular > np.finfo(float).eps * inverse.shape[-1] * local_scale
    reciprocals = np.divide(1, singular, out=np.zeros_like(singular), where=resolved)
    green = (right * reciprocals[:, None, :]) @ left.conj().swapaxes(-1, -2)
    if include_bound_poles and np.any(~resolved):
        # The continuum self-energy has zero damping along each bound mode.
        # Regularize only that projector when the Green function is requested.
        offset = RETARDED_OFFSET * max(model.scales(), default=1.0)
        green += (right * (~resolved)[:, None, :]) @ right_h / (1j * offset)
    return green


def greens_function(
    source: Problem | System,
    energies: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """The retarded Green's function ``G^r(E)`` of the device, exactly.

    ``G^r(E) = [E + i0 - H - Sigma^r(E)]^{-1}`` in the doubled basis
    ``(d_1 .. d_n, d_1^dag .. d_n^dag)`` over the problem's modes, with the
    self-energy of every channel, BCS leads included
    [explainer:eq:bcslocal]. The local density of states of mode ``j`` is
    ``-Im G[:, j, j] / pi``; the hole block ``G[:, n + j, n + j]`` is the same
    at ``-E``.

    Parameters
    ----------
    source
        A non-interacting problem or system.
    energies
        Real energies.

    Returns
    -------
    numpy.ndarray
        Complex, ``(len(energies), 2 n_modes, 2 n_modes)``.

    Raises
    ------
    MethodError
        If the problem is interacting, or its superconductors sit at more
        than one chemical potential.
    """
    model = _model(source)
    return _retarded(
        model,
        np.atleast_1d(np.asarray(energies, dtype=float)),
        include_bound_poles=True,
    )


def scattering_matrix(
    source: Problem | System,
    energies: Sequence[float] | np.ndarray,
) -> ScatteringMatrix:
    """The scattering matrix of the normal channels, exactly.

    ``S(E) = 1 - i A^dag G^r(E) A`` on the particle and hole components of the
    normal channels [explainer:eq:nambufcs]. Inside every gap it is unitary;
    above one, the quasiparticles the superconductors absorb are missing from
    it, and :meth:`ScatteringMatrix.absorption` is how much.

    Parameters
    ----------
    source
        A non-interacting problem or system.
    energies
        Real energies.

    Returns
    -------
    ScatteringMatrix
        Over every energy at once.

    Raises
    ------
    MethodError
        As :func:`greens_function`.
    """
    model = _model(source)
    energies = np.atleast_1d(np.asarray(energies, dtype=float))
    unpaired = np.flatnonzero(~model.paired)
    index = np.concatenate([unpaired, unpaired + model.nchannels])
    amplitudes = model.amplitude_matrix()[:, index]
    retarded = _retarded(model, energies, include_bound_poles=False)
    matrix = np.eye(index.size) - 1.0j * (amplitudes.conj().T @ retarded @ amplitudes)
    return ScatteringMatrix(
        energies=energies,
        channels=tuple(source.channel_names[c] for c in unpaired),
        matrix=matrix,
    )


@dataclass(frozen=True)
class ScatteringMatrix:
    """``S(E)`` over the normal channels, particles first, then holes.

    ``matrix[k, out, in]``. A channel set is a channel name, a sequence of
    names, or anything with ``channel_names``, such as a
    :class:`~qmeqng.leads.Lead`. A ``kind`` names the outgoing component,
    then the incoming one: ``"ee"`` is normal transmission or reflection,
    ``"he"`` an electron that leaves as a hole -- Andreev reflection within
    one lead, crossed Andreev reflection between two.

    Attributes
    ----------
    energies
        ``(K,)``.
    channels
        The normal channels, in the order of each block.
    matrix
        Complex, ``(K, 2k, 2k)`` for ``k`` normal channels.
    """

    energies: np.ndarray
    channels: tuple[str, ...]
    matrix: np.ndarray

    def _indices(self, channels: ChannelSet) -> list[int]:
        names = getattr(channels, "channel_names", channels)
        names = [names] if isinstance(names, str) else list(names)
        unknown = [name for name in names if name not in self.channels]
        if unknown:
            raise ValueError(
                f"{unknown} are not normal channels; these are {list(self.channels)}"
            )
        return [self.channels.index(name) for name in names]

    def block(self, to: ChannelSet, from_: ChannelSet, kind: str = "ee") -> np.ndarray:
        """The amplitudes from ``from_`` to ``to`` of one kind.

        Parameters
        ----------
        to, from_
            Channel sets.
        kind
            ``"ee"``, ``"he"``, ``"eh"`` or ``"hh"``: outgoing, then incoming.

        Returns
        -------
        numpy.ndarray
            Complex, ``(K, len(to), len(from_))``.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {sorted(KINDS)}, got {kind!r}")
        outgoing, incoming = KINDS[kind]
        k = len(self.channels)
        rows = [i + outgoing * k for i in self._indices(to)]
        columns = [j + incoming * k for j in self._indices(from_)]
        return self.matrix[:, rows][:, :, columns]

    def probability(
        self, to: ChannelSet, from_: ChannelSet, kind: str = "ee"
    ) -> np.ndarray:
        """``sum |S|^2`` over the channels of ``to`` and ``from_``.

        Parameters
        ----------
        to, from_
            Channel sets.
        kind
            As for :meth:`block`.

        Returns
        -------
        numpy.ndarray
            Real, ``(K,)``.
        """
        return np.sum(np.abs(self.block(to, from_, kind)) ** 2, axis=(1, 2))

    def conductance(self, to: ChannelSet, from_: ChannelSet) -> np.ndarray:
        """``dI_to / dV_from`` at zero temperature, in units of ``e^2/h``.

        ``G = N delta - T^ee + T^he`` at ``E = eV_from``, with ``I_to`` the
        particle current into the device from ``to``, the package's sign, and
        ``N`` the number of channels shared by ``to`` and ``from_``. An
        electron from ``from_`` that leaves through ``to`` as an electron
        takes charge out of the device there; one that leaves as a hole
        brings a second electron in with it. So the nonlocal conductance is
        negative where elastic cotunnelling wins and positive where crossed
        Andreev reflection does.

        Parameters
        ----------
        to, from_
            Channel sets.

        Returns
        -------
        numpy.ndarray
            Real, ``(K,)``.
        """
        shared = len(set(self._indices(to)) & set(self._indices(from_)))
        return (
            shared
            - self.probability(to, from_, "ee")
            + self.probability(to, from_, "he")
        )

    def absorption(self, from_: ChannelSet) -> np.ndarray:
        """The probability that an electron from ``from_`` enters a superconductor.

        What is missing from the unitarity of ``S``: zero inside every gap,
        the quasiparticle transmission above one.

        Parameters
        ----------
        from_
            A channel set.

        Returns
        -------
        numpy.ndarray
            Real, ``(K,)``.
        """
        everything = list(self.channels)
        return (
            len(self._indices(from_))
            - self.probability(everything, from_, "ee")
            - self.probability(everything, from_, "he")
        )
