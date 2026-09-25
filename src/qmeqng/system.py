"""The contract every kernel consumes: an eigensystem plus named channels.

One type, :class:`System`, and two ways to get one. Constructing it from arrays
keeps the kernels testable without any model at all -- a two-state system with
one channel is a valid ``System`` and is how the first-order block is checked
against the golden rule. Constructing it from a Hamiltonian is the ergonomic
path, and is what :mod:`qmeqng.hubbard` builds on -- the high-level
layer produces one of these and is never in the path of the physics.

Conventions fixed here, and asserted in ``tests/test_system.py``:

* **State order.** By charge, ascending; within a charge sector, by energy,
  ascending. There is exactly one ordering in this package. Nothing selects a
  different one, and no approach gets its own.
* **Eigenvector phase.** The first component whose modulus exceeds
  ``PHASE_TOLERANCE`` is made real and positive. Without this the amplitudes
  carry an arbitrary phase per state, which cancels from every observable but
  makes two runs of the same calculation differ in the kernel blocks -- and
  therefore makes a regression test on a block impossible.
* **Amplitude normalisation.** ``System.amplitudes`` holds, per channel, the
  matrix of the dressed creation operator ``D_c^dag`` [explainer:eq:Dc] in the
  eigenbasis,

      C^c_{ba} = <b| D_c^dag |a> = sum_p g_{c,p} <b| d^dag_p |a>,

  and only that: the annihilation matrix is its adjoint ``C^dag``, which the
  kernels form. Whether a vertex creates or annihilates is fixed by which of
  the two it carries, never read off a charge difference. In this charge-ordered
  basis ``C^c_{ba}`` vanishes unless ``N_b = N_a + 1``, which
  :attr:`System.creation_support` records. **No conjugation**: a
  channel's ``coupling`` entry ``g`` is the amplitude for an electron to enter
  the device, so it is the coefficient of ``d^dag`` and the tunnelling Hamiltonian
  it belongs to is ``sum_p conj(g_p) c^dag_c d_p + h.c.``. Writing ``g`` on the
  lead operator instead conjugates every amplitude, which maps the model to its
  **time reverse** -- same spectrum, same ``|C|^2``, same golden-rule rates,
  opposite flux -- so the choice is invisible until an observable feels a loop
  phase. The kernels work internally with ``t = C / sqrt(2 pi)``, which is the
  normalisation the
  published diagram rules are written in [explainer:eq:trescale]; the
  conversion happens once, where the diagrams are evaluated, and never here.
* **Pairing.** A :class:`SuperconductingChannel` is one BCS reservoir whose two
  components ``a, b`` share ``mu`` and ``T``. In the frame rotating at ``mu``,
  with a flat normal band [explainer:eq:HBCS],

      H_S = sum_{k, c} (omega_k + epsilon_c) c^dag_{ck} c_{ck}
            - sum_k (Delta c^dag_{a,k} c^dag_{b,-k} + h.c.),

  the BCS mean field, with ``Delta = g sum_k <c_{b,-k} c_{a,k}>`` for an
  attraction ``g > 0``. That sign is the one under which a large gap leaves
  ``-(Gamma / 2) e^{i phi} d^dag_a d^dag_b + h.c.`` on the device
  [explainer:eq:largegap]. It is stored as ``pairing[a, b] = Delta = -pairing[b, a]`` and
  ``band_offset[a] = +h/2 = -band_offset[b]``. The antisymmetric form is the
  only one with content: ``c^dag_a c^dag_b = -c^dag_b c^dag_a``, so a
  symmetric part would multiply zero. The arrays admit more than a
  ``SuperconductingChannel`` builds -- any antisymmetric pairing among the
  channels of one reservoir, several orbitals for instance -- for the methods
  that can read it. The phase of ``Delta`` is defined in the frame of its
  reservoir's ``mu``, so two superconductors at different ``mu`` have a phase
  difference that winds in time: the AC Josephson effect. That is described
  here, and refused by every stationary method.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .fockspace import FockSpace, Operator

# A component below this is not used to fix an eigenvector's phase: dividing by
# it would amplify roundoff into the phase itself.
PHASE_TOLERANCE = 256.0 * float(np.finfo(np.float64).eps)

# Hermiticity and charge-conservation slack, relative to the operator norm.
STRUCTURE_TOLERANCE = 256.0 * float(np.finfo(np.float64).eps)

SQRT_TWO_PI = float(np.sqrt(2.0 * np.pi))


class SystemError(ValueError):
    """Raised when a system cannot satisfy the contract above."""


class DegenerateSubspaceWarning(UserWarning):
    """Raised when a charge sector has states closer than the phase tolerance.

    Not an error. Eigenvectors inside a numerically degenerate subspace are an
    arbitrary basis of it, so individual kernel blocks are then arbitrary too --
    but any observable computed with those coherences *retained* is not. The
    warning marks the results as basis-dependent unless the coherences of that
    subspace are kept; see ``reduce.py``.
    """


@dataclass(frozen=True, slots=True)
class Channel:
    """One independent reservoir species and its device coupling.

    A channel is a set of lead modes whose occupations are statistically
    independent of every other channel's: ``<c^dag_{c k} c_{c' k'}>`` is
    diagonal in ``(c, k)``. For a spinful two-terminal device that is four
    channels, not two, because spin-up and spin-down electrons in the same lead
    neither interfere nor share a Fermi function. Nothing in this package knows
    the word "spin"; a channel is just a name with a temperature.

    Parameters
    ----------
    name
        Used to key every result. Must be unique within a system.
    mu, temperature
        Chemical potential and temperature of this reservoir. Temperatures may
        differ between channels; see ``rtd/integrals.py`` for what that costs.
    coupling
        ``{mode name: g_p}``, the single-particle tunnelling amplitude between
        this channel and each device mode. Complex, and the phases matter: a
        closed loop of them is a flux and is gauge-invariant.
    """

    name: str
    mu: float
    temperature: float
    coupling: Mapping[str, complex]

    def __post_init__(self) -> None:
        if not self.name:
            raise SystemError("a channel needs a name")
        if not (self.temperature > 0.0) or not np.isfinite(self.temperature):
            raise SystemError(
                f"channel {self.name!r} needs a positive and finite "
                f"temperature, got {self.temperature!r}"
            )
        if not np.isfinite(self.mu):
            raise SystemError(f"channel {self.name!r} has a non-finite mu")
        if not self.coupling:
            raise SystemError(f"channel {self.name!r} couples to no mode")

    def amplitude_vector(self, space: FockSpace) -> np.ndarray:
        """``g_p`` as a dense vector over the space's modes.

        Parameters
        ----------
        modes
            The mode names, in the order the vector should follow --
            normally ``space.modes``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(len(modes),)``; zero where this channel names no
            coupling.
        """
        vector = np.zeros(space.n_modes, dtype=complex)
        for mode, value in self.coupling.items():
            vector[space.position(mode)] = complex(value)
        return vector


@dataclass(frozen=True, slots=True)
class SuperconductingChannel:
    """One BCS reservoir: a channel with two components tied by a gap.

    A channel in the sense of :class:`Channel` -- a set of lead modes whose
    correlations are independent of every other channel's -- but with two
    components rather than one, because the gap correlates them: an electron
    added to the first component and one removed from the second differ by a
    Cooper pair, which the condensate absorbs. The Hamiltonian and its storage
    are the "Pairing" convention of this module. Each component couples to the
    device exactly as a :class:`Channel` does, ``g`` on ``d^dag``.

    Nothing here knows the word "spin". For a spinful lead the components are
    the two spin projections along the reservoir's own field, and
    :class:`~qmeqng.leads.Lead` builds them; the singlet gap is invariant under
    a spin rotation of determinant one, so it keeps its phase in that frame.

    Parameters
    ----------
    names
        The two components' names. Results and counters are keyed by them, as
        by a :class:`Channel`'s name.
    mu, temperature
        Shared by both components, because they are one reservoir.
    coupling
        ``({mode: g_p}, {mode: g_p})``: each component's amplitude to each
        device mode, as in :attr:`Channel.coupling`.
    delta
        The gap ``Delta = |Delta| e^{i phi}``, entering the reservoir as
        ``-Delta c^dag_{a,k} c^dag_{b,-k} + h.c.`` (the "Pairing" convention of
        this module). Zero leaves two ordinary channels.
    zeeman
        The splitting ``h`` between the components' bands: ``+h/2`` on the
        first, ``-h/2`` on the second. Refused without a gap, because a rigid
        shift of a flat band has no edge to move and changes nothing.
    """

    names: tuple[str, str]
    mu: float
    temperature: float
    coupling: tuple[Mapping[str, complex], Mapping[str, complex]]
    delta: complex = 0.0
    zeeman: float = 0.0

    def __post_init__(self) -> None:
        if len(self.names) != 2 or len(self.coupling) != 2:
            raise SystemError(
                "a superconducting channel has exactly two components, each "
                f"with a name and a coupling; got names {self.names!r} and "
                f"{len(self.coupling)} couplings"
            )
        if self.names[0] == self.names[1]:
            raise SystemError(
                f"the two components need distinct names, got {self.names!r}"
            )
        if not np.isfinite(self.delta):
            raise SystemError(f"the gap must be finite, got {self.delta!r}")
        if np.iscomplexobj(self.zeeman) or not np.isfinite(self.zeeman):
            raise SystemError(
                f"the Zeeman splitting must be real and finite, got {self.zeeman!r}"
            )
        if self.zeeman != 0.0 and self.delta == 0.0:
            raise SystemError(
                f"{self.names!r} has a Zeeman splitting and no gap. A flat band "
                "shifted rigidly has no edge to move, so the splitting would "
                "change nothing; a spin-polarised normal lead needs "
                "spin-dependent couplings instead"
            )
        self.channels()

    def channels(self) -> tuple[Channel, Channel]:
        """The two components as channels, which is how the kernels see them.

        Returns
        -------
        tuple of Channel
            One per component, sharing this reservoir's ``mu`` and temperature.
        """
        first, second = (
            Channel(name, self.mu, self.temperature, dict(coupling))
            for name, coupling in zip(self.names, self.coupling, strict=True)
        )
        return first, second


@dataclass(frozen=True, slots=True)
class System:
    """An eigensystem plus its channels: the input to every kernel.

    Attributes
    ----------
    energies
        ``(n_states,)`` many-body eigenenergies, ordered by charge then energy.
    charges
        ``(n_states,)`` integer particle number of each state.
    amplitudes
        ``(n_channels, n_states, n_states)`` creation amplitudes
        ``C^c_{ba} = <b| D_c^dag |a>`` in the eigenbasis, zero outside
        :attr:`creation_support`; see the module docstring.
    mu, temperature
        ``(n_channels,)`` each.
    channel_names
        One name per channel, in the order of the arrays.
    eigenvectors
        ``(dim, n_states)`` columns in the Fock basis, when the system came from
        a Hamiltonian; ``None`` when it was built from arrays. Needed only to
        evaluate an operator given in the Fock basis.
    couplings
        ``(n_channels, n_modes)`` single-particle amplitudes ``g_{c,p}``, when
        known.  The stationary RTD2 energy-current contact term needs their
        inter-channel overlaps; ordinary kernels do not.
    pairing
        ``(n_channels, n_channels)`` antisymmetric gaps, ``pairing[a, b] =
        Delta`` for the components ``(a, b)`` of a superconducting channel;
        see the module docstring. ``None`` when no channel is paired, and never
        an all-zero array, so ``pairing is None`` is the whole test for a
        normal system.
    band_offset
        ``(n_channels,)`` real band offsets ``epsilon_c``: opposite on the two
        components of a pair, zero elsewhere. ``None`` exactly when
        ``pairing`` is.
    """

    energies: np.ndarray
    charges: np.ndarray
    amplitudes: np.ndarray
    mu: np.ndarray
    temperature: np.ndarray
    channel_names: tuple[str, ...]
    eigenvectors: np.ndarray | None = field(default=None)
    couplings: np.ndarray | None = field(default=None)
    pairing: np.ndarray | None = field(default=None)
    band_offset: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        n_states = self.energies.shape[0]
        n_channels = len(self.channel_names)
        expected = {
            "charges": (n_states,),
            "amplitudes": (n_channels, n_states, n_states),
            "mu": (n_channels,),
            "temperature": (n_channels,),
        }
        for name, shape in expected.items():
            actual = np.asarray(getattr(self, name)).shape
            if actual != shape:
                raise SystemError(f"{name} must have shape {shape}, got {actual}")
        if self.couplings is not None:
            couplings = np.asarray(self.couplings)
            if couplings.ndim != 2 or couplings.shape[0] != n_channels:
                raise SystemError(
                    "couplings must have shape (n_channels, n_modes), got "
                    f"{couplings.shape}"
                )
            if not np.all(np.isfinite(couplings)):
                raise SystemError("single-particle couplings must be finite")
        if n_channels == 0:
            raise SystemError(
                "a system needs at least one channel; with none the generator "
                "is zero and every state is stationary"
            )
        if len(set(self.channel_names)) != n_channels:
            raise SystemError("channel names must be unique")
        # Positive *and* finite. `inf > 0` passes an ordinary positivity test,
        # and an infinite temperature then produces a current of 1e-18 -- a
        # number a caller would read as a physical result rather than as an
        # input that was never checked.
        if not np.all(np.isfinite(self.temperature)) or np.any(
            self.temperature <= 0.0
        ):
            raise SystemError(
                "every channel temperature must be positive and finite, got "
                f"{np.asarray(self.temperature).tolist()}"
            )
        if not np.all(np.isfinite(self.mu)):
            raise SystemError(
                f"chemical potentials must be finite, got "
                f"{np.asarray(self.mu).tolist()}"
            )
        if not np.all(np.isfinite(self.energies)):
            raise SystemError("energies must be finite")
        _check_state_order(self.energies, self.charges)

        # Every diagram rule reads an amplitude as a creation. An entry outside
        # the creation support is not one and would be silently misread: a
        # lowering entry is the adjoint the kernels form themselves, and any
        # other entry changes the charge by other than one.
        difference = self.charges[:, None] - self.charges[None, :]
        outside = np.abs(self.amplitudes[:, ~self.creation_support])
        if outside.size and outside.max() > 0.0:
            lowering = np.abs(self.amplitudes[:, difference == -1])
            if lowering.size and lowering.max() > 0.0:
                raise SystemError(
                    "amplitudes hold a lowering entry: store only the creation "
                    "part C^c_{ba} = <b| D_c^dag |a>, nonzero for N_b = N_a + 1; "
                    "its adjoint is formed where a diagram needs it"
                )
            forbidden = ~self.creation_support & (difference != -1)
            raise SystemError(
                "amplitudes connect states whose charges differ by "
                f"{sorted(set(np.abs(difference[forbidden]).ravel().tolist()))}, "
                "but a tunnelling amplitude changes the charge by exactly one"
            )
        _check_pairing(self)

    # -- shape and lookup --------------------------------------------------
    @property
    def n_states(self) -> int:
        """Dimension of the eigenbasis.

        Returns
        -------
        int
            The Fock space's dimension.
        """
        return int(self.energies.shape[0])

    @property
    def n_channels(self) -> int:
        """How many counted lead channels the system carries.

        Returns
        -------
        int
            One per :class:`Channel` given.
        """
        return len(self.channel_names)

    @property
    def superconducting(self) -> bool:
        """Whether any channel is paired by a superconducting gap.

        Returns
        -------
        bool
            ``True`` exactly when :attr:`pairing` is not ``None``.
        """
        return self.pairing is not None

    @property
    def creation_support(self) -> np.ndarray:
        """Where a creation amplitude may be nonzero: ``N_b = N_a + 1``.

        The one statement of which state pairs a single creation connects.
        The constructor checks :attr:`amplitudes` against it, and the jump
        operators of :mod:`qmeqng.lindblad` are laid out on it; the RTD
        kernels need it nowhere, because the amplitudes vanish off it.

        Returns
        -------
        numpy.ndarray
            Boolean ``(n_states, n_states)``, indexed ``[b, a]`` like
            :attr:`amplitudes`.
        """
        return self.charges[:, None] == self.charges[None, :] + 1

    @property
    def charge_sectors(self) -> dict[int, np.ndarray]:
        """``{N: state indices}`` for the charges that occur.

        Returns
        -------
        dict
            Charge to the integer array of eigenstate indices carrying it,
            ascending in charge and, within a sector, in energy.
        """
        return {
            int(charge): np.flatnonzero(self.charges == charge)
            for charge in range(int(self.charges.min()), int(self.charges.max()) + 1)
        }

    def channel(self, name: str) -> int:
        """Index of a named channel.

        Parameters
        ----------
        name
            A name from :attr:`channel_names`.

        Returns
        -------
        int
            Its position in the channel-ordered arrays.

        Raises
        ------
        KeyError
            If no channel carries that name.
        """
        try:
            return self.channel_names.index(name)
        except ValueError:
            raise SystemError(
                f"unknown channel {name!r}; this system has "
                f"{list(self.channel_names)}"
            ) from None

    @property
    def equal_temperatures(self) -> bool:
        """Whether every channel shares one temperature.

        Returns
        -------
        bool
            ``True`` when the equal-temperature closed forms apply, which
            is what routes a second-order kernel away from
            :mod:`qmeqng.rtd.unequal_integrals`.
        """
        return bool(np.all(self.temperature == self.temperature[0]))

    @property
    def scaled_amplitudes(self) -> np.ndarray:
        """``t = C / sqrt(2 pi)``, the diagram-rule normalisation.

        Every kernel reads this rather than rescaling ``C`` itself, so the
        factor appears exactly once in the package [explainer:eq:trescale].

        Returns
        -------
        numpy.ndarray
            Complex, ``(n_channels, n_states, n_states)``.
        """
        return self.amplitudes / SQRT_TWO_PI

    def with_coupling_scale(self, scale: float) -> System:
        """The same device with every level width multiplied by ``scale``.

        A level width is quadratic in a tunnelling amplitude, ``Gamma ~ |C|^2``,
        so the amplitudes pick up ``sqrt(scale)`` and the rates pick up
        ``scale``. Nothing else moves: the Hamiltonian, and with it the
        eigenbasis, the energies and the charges, is untouched, and so are the
        reservoirs' ``mu`` and ``T``. That is what lets a kernel be rescaled
        rather than rebuilt across a coupling sweep
        [:func:`~qmeqng.sweep.solve_coupling_sweep`]. A field added to this
        class that is also an amplitude has to be scaled here too.

        Parameters
        ----------
        scale
            Non-negative multiplier on every level width.

        Returns
        -------
        System
            A new system; this one is unchanged.

        Raises
        ------
        SystemError
            If ``scale`` is negative or not finite.
        """
        if not np.isfinite(scale) or scale < 0.0:
            raise SystemError(
                f"a coupling scale must be finite and non-negative, "
                f"got {scale!r}"
            )
        amplitude_scale = float(np.sqrt(scale))
        couplings = (
            None
            if self.couplings is None
            else amplitude_scale * self.couplings
        )
        return replace(
            self,
            amplitudes=amplitude_scale * self.amplitudes,
            couplings=couplings,
        )

    @property
    def scaled_couplings(self) -> np.ndarray | None:
        """``g / sqrt(2 pi)`` in the diagram-rule normalisation.

        The contact contribution to the second-order energy current contains
        both a many-body tunnelling matrix element and the single-particle
        coupling from which it was made.  Keeping the latter explicitly avoids
        attempting an inverse many-body transformation, which is not unique.

        Returns
        -------
        numpy.ndarray or None
            Complex, ``(n_channels, n_modes)``, or ``None`` for an array-built
            system that did not supply the microscopic couplings.
        """
        if self.couplings is None:
            return None
        return np.asarray(self.couplings, dtype=complex) / SQRT_TWO_PI

    # -- construction from a model ----------------------------------------
    @classmethod
    def from_hamiltonian(
        cls,
        space: FockSpace,
        hamiltonian: Operator | np.ndarray,
        channels: Sequence[Channel | SuperconductingChannel],
    ) -> System:
        """Diagonalise ``hamiltonian`` by charge sector and rotate the channels.

        ``hamiltonian`` must be Hermitian and commute with the total number
        operator; both are checked, because the whole block structure below
        depends on them and a violation shows up as an inexplicable kernel
        rather than as an error. The device stays number conserving with a
        superconducting lead: the gap lives in the reservoir.

        Parameters
        ----------
        space
            The Fock space the operator and the couplings are written on.
        hamiltonian
            The device Hamiltonian, as an
            :class:`~qmeqng.fockspace.Operator` or a dense
            matrix on that space.
        channels
            One :class:`Channel` per counted lead channel, or a
            :class:`SuperconductingChannel`, which contributes its two
            components as consecutive channels and fills :attr:`pairing` and
            :attr:`band_offset` when its gap is nonzero.

        Returns
        -------
        System
            Eigenbasis system: energies ascending within each charge
            sector, amplitudes rotated to match.

        Raises
        ------
        SystemError
            If ``hamiltonian`` is not Hermitian, or does not commute with
            the total number operator, or the paired channels break the
            conditions of :attr:`pairing`.

        Warns
        -----
        DegenerateSubspaceWarning
            When a charge sector has eigenvalues too close to resolve the
            eigenvectors, which makes coherence-indexed blocks basis
            dependent unless those coherences are retained.
        """
        matrix = (
            hamiltonian.matrix if isinstance(hamiltonian, Operator)
            else np.asarray(hamiltonian, dtype=complex)
        )
        if matrix.shape != (space.dim, space.dim):
            raise SystemError(
                f"hamiltonian must be {(space.dim, space.dim)}, got {matrix.shape}"
            )
        if not np.all(np.isfinite(matrix)):
            raise SystemError("hamiltonian must be finite")

        scale = max(float(np.linalg.norm(matrix, ord=2)), float(np.finfo(float).tiny))
        asymmetry = float(np.linalg.norm(matrix - matrix.conj().T, ord=2))
        if asymmetry > STRUCTURE_TOLERANCE * scale:
            raise SystemError(f"hamiltonian is not Hermitian: error {asymmetry:.3e}")
        matrix = 0.5 * (matrix + matrix.conj().T)

        number = space.number.matrix
        leakage = float(np.linalg.norm(matrix @ number - number @ matrix, ord=2))
        if leakage > STRUCTURE_TOLERANCE * scale * space.n_modes:
            raise SystemError(
                f"hamiltonian does not conserve particle number: error {leakage:.3e}"
            )

        channels, pairing, band_offset = _flatten_channels(channels)
        energies, vectors, charges = _diagonalise_by_sector(space, matrix)
        creation = [
            vectors.conj().T @ space.cdag(mode).matrix @ vectors
            for mode in space.modes
        ]

        # The eigenvectors are block diagonal in the charge, so each rotated
        # creator is exactly zero off its N -> N + 1 blocks: no mask is needed
        # to make the result satisfy the creation-support check.
        amplitudes = np.zeros(
            (len(channels), energies.size, energies.size), dtype=complex
        )
        for index, channel in enumerate(channels):
            weights = channel.amplitude_vector(space)
            for mode, weight in enumerate(weights):
                if weight != 0.0:
                    amplitudes[index] += weight * creation[mode]

        return cls(
            energies=energies,
            charges=charges,
            amplitudes=amplitudes,
            mu=np.array([channel.mu for channel in channels], dtype=float),
            temperature=np.array(
                [channel.temperature for channel in channels], dtype=float
            ),
            channel_names=tuple(channel.name for channel in channels),
            eigenvectors=vectors,
            couplings=np.asarray([
                channel.amplitude_vector(space) for channel in channels
            ], dtype=complex).reshape(len(channels), space.n_modes),
            pairing=pairing,
            band_offset=band_offset,
        )

    # -- observables -------------------------------------------------------
    def in_eigenbasis(self, operator: Operator | np.ndarray) -> np.ndarray:
        """Rotate a Fock-basis operator into the eigenbasis.

        Parameters
        ----------
        operator
            An :class:`~qmeqng.fockspace.Operator` or a dense matrix on the
            Fock basis this system was diagonalised from.

        Returns
        -------
        numpy.ndarray
            Complex, ``(n_states, n_states)``, in the eigenbasis.
        """
        if self.eigenvectors is None:
            raise SystemError(
                "this system was built from arrays, so it has no Fock basis to "
                "rotate from; supply the operator in the eigenbasis instead"
            )
        matrix = (
            operator.matrix if isinstance(operator, Operator)
            else np.asarray(operator, dtype=complex)
        )
        return self.eigenvectors.conj().T @ matrix @ self.eigenvectors


def _flatten_channels(
    entries: Sequence[Channel | SuperconductingChannel],
) -> tuple[list[Channel], np.ndarray | None, np.ndarray | None]:
    """Components as channels, and the pairing arrays when any gap is nonzero."""
    channels: list[Channel] = []
    pairs: list[tuple[int, complex, float]] = []
    for entry in entries:
        if isinstance(entry, SuperconductingChannel):
            if entry.delta != 0.0:
                pairs.append((len(channels), complex(entry.delta), float(entry.zeeman)))
            channels.extend(entry.channels())
        else:
            channels.append(entry)
    if not pairs:
        return channels, None, None
    pairing = np.zeros((len(channels), len(channels)), dtype=complex)
    band_offset = np.zeros(len(channels), dtype=float)
    for first, delta, zeeman in pairs:
        pairing[first, first + 1] = delta
        pairing[first + 1, first] = -delta
        band_offset[first] = 0.5 * zeeman
        band_offset[first + 1] = -0.5 * zeeman
    return channels, pairing, band_offset


def _check_pairing(system: System) -> None:
    """What ``pairing`` must satisfy to describe superconducting reservoirs.

    Only what is ill posed is refused: a gap that is not finite, a symmetric
    part that multiplies zero, pairing between channels that are not one
    reservoir, and a band offset that a flat normal band cannot feel. What is
    well defined but beyond the methods here -- several partners per channel,
    reservoirs at different ``mu`` -- is accepted, and each method refuses what
    it cannot solve.
    """
    pairing, band_offset = system.pairing, system.band_offset
    if pairing is None:
        if band_offset is not None:
            raise SystemError(
                "band offsets without pairing: a flat normal band shifted "
                "rigidly changes nothing, so band_offset is defined only for "
                "paired channels"
            )
        return
    n_channels = system.n_channels
    pairing = np.asarray(pairing)
    if pairing.shape != (n_channels, n_channels):
        raise SystemError(
            f"pairing must have shape {(n_channels, n_channels)}, got {pairing.shape}"
        )
    if not np.all(np.isfinite(pairing)):
        raise SystemError("gaps must be finite")
    scale = float(np.abs(pairing).max(initial=0.0))
    if scale == 0.0:
        raise SystemError(
            "an all-zero pairing is a normal system; pass None, which is what "
            "every method tests to tell the two apart"
        )
    if np.abs(pairing + pairing.T).max() > STRUCTURE_TOLERANCE * scale:
        raise SystemError(
            "pairing must be antisymmetric: c^dag_a c^dag_b = -c^dag_b c^dag_a, "
            "so a symmetric part multiplies zero and cannot be meant"
        )
    names = system.channel_names
    for first, second in zip(*np.nonzero(pairing), strict=True):
        if (
            system.mu[first] != system.mu[second]
            or system.temperature[first] != system.temperature[second]
        ):
            raise SystemError(
                f"channels {names[first]!r} and {names[second]!r} are paired "
                "but do not share mu and temperature, so they are not one "
                "reservoir"
            )
    if band_offset is None:
        raise SystemError("paired channels need band_offset, zero if unsplit")
    band_offset = np.asarray(band_offset)
    if (
        band_offset.shape != (n_channels,)
        or np.iscomplexobj(band_offset)
        or not np.all(np.isfinite(band_offset))
    ):
        raise SystemError(
            f"band_offset must be real, finite and of shape {(n_channels,)}"
        )
    unpaired = ~np.any(pairing != 0.0, axis=1)
    if np.any(band_offset[unpaired] != 0.0):
        channel = int(np.flatnonzero(unpaired & (band_offset != 0.0))[0])
        raise SystemError(
            f"channel {names[channel]!r} is unpaired and has a band offset, "
            "which a flat normal band cannot feel"
        )


def _check_state_order(energies: np.ndarray, charges: np.ndarray) -> None:
    """The one state order in this package: by charge, then by energy.

    ``from_hamiltonian`` produces it; the array constructor has to be told,
    because a hand-built system is exactly where it can be violated. Enforcing
    it here rather than only documenting it is the difference between a kernel
    test that fails and a kernel test that quietly passes on a basis nothing
    else in the package would ever produce.
    """
    charges = np.asarray(charges)
    if charges.dtype.kind not in "iu" or charges.min(initial=0) < 0:
        raise SystemError(
            "charges must be non-negative integers -- they are a particle "
            f"number -- got dtype {charges.dtype} with minimum "
            f"{charges.min(initial=0)}"
        )
    if np.any(np.diff(charges) < 0):
        raise SystemError(
            f"states must be ordered by charge, got {charges.tolist()}"
        )
    energies = np.asarray(energies, dtype=float)
    for charge in np.unique(charges):
        within = energies[charges == charge]
        if np.any(np.diff(within) < 0.0):
            raise SystemError(
                f"within charge sector {int(charge)} the energies must ascend, "
                f"got {within.tolist()}"
            )


def _fix_phase(vector: np.ndarray) -> np.ndarray:
    """Make the first significant component real and positive."""
    significant = np.flatnonzero(np.abs(vector) > PHASE_TOLERANCE)
    if significant.size == 0:
        raise SystemError("a normalised eigenvector has no significant component")
    pivot = int(significant[0])
    rotated = vector * np.exp(-1j * np.angle(vector[pivot]))
    if rotated[pivot].real < 0.0:
        rotated = -rotated
    rotated[pivot] = complex(abs(rotated[pivot]), 0.0)
    return rotated


def _diagonalise_by_sector(
    space: FockSpace, matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigen-decompose within each charge sector, in the canonical order."""
    energies: list[float] = []
    columns: list[np.ndarray] = []
    charges: list[int] = []

    # The resolution below which two eigenvalues are indistinguishable is set by
    # the scale of the *whole* Hamiltonian, not of the sector: a sector that
    # happens to be proportional to the identity has norm zero and would
    # otherwise report an absurd resolution.
    global_scale = max(
        float(np.linalg.norm(matrix, ord=2)), float(np.finfo(float).tiny)
    )
    for charge, indices in space.sectors().items():
        if indices.size == 0:
            continue
        block = matrix[np.ix_(indices, indices)]
        sector_energies, sector_vectors = np.linalg.eigh(block)
        resolution = PHASE_TOLERANCE * global_scale
        if sector_energies.size > 1:
            closest = float(np.min(np.diff(sector_energies)))
            if closest < resolution:
                warnings.warn(
                    f"charge sector {charge} has eigenvalues {closest:.3e} apart, "
                    f"below the {resolution:.3e} at which eigenvectors are "
                    "resolved; blocks involving that subspace are basis "
                    "dependent unless its coherences are retained",
                    DegenerateSubspaceWarning,
                    stacklevel=4,
                )
        for column, energy in enumerate(sector_energies):
            vector = np.zeros(space.dim, dtype=complex)
            vector[indices] = _fix_phase(sector_vectors[:, column])
            columns.append(vector)
            energies.append(float(energy))
            charges.append(int(charge))

    vectors = np.column_stack(columns)
    unitarity = float(
        np.linalg.norm(vectors.conj().T @ vectors - np.eye(space.dim), ord=2)
    )
    if unitarity > 16.0 * PHASE_TOLERANCE:
        raise SystemError(f"the eigenbasis is not unitary: error {unitarity:.3e}")
    return (
        np.asarray(energies, dtype=float),
        vectors,
        np.asarray(charges, dtype=int),
    )
