"""What is to be solved: a device Hamiltonian as terms, and the channels it is wired to.

A :class:`Problem` states a transport problem without choosing how to solve it.
Defining one allocates nothing that grows with the Fock space, so a problem of
any size can be written down, inspected and handed to a method. The Hamiltonian
is kept as terms over named modes,

    H = offset + sum_pq h_pq d^dag_p d_q + sum_(pqrs) V_pqrs d^dag_p d^dag_q d_r d_s,

and the channels as the :class:`~qmeqng.system.Channel` and
:class:`~qmeqng.system.SuperconductingChannel` objects that name the modes they
couple to, in the amplitude convention of :mod:`qmeqng.system`.

Each method builds what it needs from it, and a size limit is met there, not
here:

* the kernel methods need the many-body eigenbasis, :meth:`Problem.system`.
  Its memory is estimated before anything is allocated, and a problem too
  large for the dense Fock matrices raises
  :class:`~qmeqng.kernel.BasisTooLargeError` at that point;
* ``"NEGF"`` needs the single-particle matrices the problem already holds, so
  it builds no Fock space, and a result forms the many-body density matrix only
  when it is read.

:meth:`~qmeqng.hubbard.Hubbard.wire` returns one of these. A
:class:`~qmeqng.system.System` is the other input :func:`qmeqng.solve` accepts:
an eigensystem that is already built, from a Fock-space operator or from
arrays.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from .fockspace import FockSpace, FockSpaceError, Operator
from .kernel import BasisTooLargeError
from .system import (
    STRUCTURE_TOLERANCE,
    Channel,
    SuperconductingChannel,
    System,
    SystemError,
    _check_pairing,
    _flatten_channels,
)

# The dense Fock-space matrices System.from_hamiltonian holds at once: the
# Hamiltonian, the number operator, the eigenvectors, one annihilator and one
# rotated creator per mode, and one amplitude matrix per channel, each
# 4^n complex numbers. Past this many bytes the eigensystem is refused before
# it is built.
MAX_FOCK_BYTES = 4 * 2**30

Quartet = tuple[str, str, str, str]


def fock_bytes(n_modes: int, n_channels: int) -> int:
    """What building the many-body eigensystem would allocate, in bytes.

    Parameters
    ----------
    n_modes, n_channels
        The problem's size.

    Returns
    -------
    int
        ``(2 n_modes + n_channels + 4) 4^n_modes`` complex numbers.
    """
    return (2 * n_modes + n_channels + 4) * 4**n_modes * 16


@dataclass(frozen=True, eq=False)
class Problem:
    """A device Hamiltonian as terms, and its channels: the input to a solve.

    Parameters
    ----------
    modes
        The device's single-particle modes, by name. Their order is the
        Jordan--Wigner order of the Fock space a kernel method builds.
    one_body
        ``(n, n)`` Hermitian ``h`` with ``H_1 = sum_pq h[p, q] d^dag_p d_q``.
    channels
        :class:`~qmeqng.system.Channel` or
        :class:`~qmeqng.system.SuperconductingChannel` entries, whose
        couplings name modes of this problem.
    two_body
        ``{(p, q, r, s): V}`` for ``V d^dag_p d^dag_q d_r d_s``, by mode name.
        A density--density ``V n_p n_q`` is ``(p, q, q, p): V``. The sum must
        be Hermitian, and it is checked. Empty for a non-interacting problem.
    offset
        A constant energy.

    Raises
    ------
    SystemError
        If a mode is repeated, ``h`` is not Hermitian or not finite, a
        two-body term names an unknown mode or vanishes identically, the
        two-body sum is not Hermitian, a channel couples to an unknown mode,
        or the channels break the conditions of
        :attr:`~qmeqng.system.System.pairing`.
    """

    modes: tuple[str, ...]
    one_body: np.ndarray
    channels: tuple[Channel | SuperconductingChannel, ...]
    two_body: Mapping[Quartet, complex] = field(default_factory=dict)
    offset: float = 0.0

    def __post_init__(self) -> None:
        modes = tuple(str(mode) for mode in self.modes)
        if not modes:
            raise SystemError("a problem needs at least one mode")
        if len(set(modes)) != len(modes):
            repeated = sorted({mode for mode in modes if modes.count(mode) > 1})
            raise SystemError(f"mode names must be unique; repeated: {repeated}")
        object.__setattr__(self, "modes", modes)

        h = np.asarray(self.one_body, dtype=complex)
        if h.shape != (len(modes), len(modes)):
            raise SystemError(
                f"one_body must be {(len(modes), len(modes))}, got {h.shape}"
            )
        if not np.all(np.isfinite(h)):
            raise SystemError("one_body must be finite")
        scale = max(float(np.abs(h).max(initial=0.0)), 1.0)
        if np.abs(h - h.conj().T).max(initial=0.0) > STRUCTURE_TOLERANCE * scale:
            raise SystemError("one_body must be Hermitian")
        object.__setattr__(self, "one_body", 0.5 * (h + h.conj().T))

        if not np.isfinite(self.offset):
            raise SystemError(f"offset must be finite, got {self.offset!r}")
        object.__setattr__(self, "two_body", _canonical_two_body(self.two_body, modes))

        channels = tuple(self.channels)
        object.__setattr__(self, "channels", channels)
        flat, pairing, band_offset = _flatten_channels(channels)
        if not flat:
            raise SystemError(
                "a problem needs at least one channel; with none the generator "
                "is zero and every state is stationary"
            )
        names = tuple(channel.name for channel in flat)
        if len(set(names)) != len(names):
            raise SystemError(f"channel names must be unique, got {list(names)}")
        space = FockSpace(modes)
        try:
            couplings = np.array([channel.amplitude_vector(space) for channel in flat])
        except FockSpaceError as error:
            raise SystemError(f"a channel couples to an unknown mode: {error}") from None
        temperature = np.array([channel.temperature for channel in flat], dtype=float)
        if not np.all(np.isfinite(temperature)) or np.any(temperature <= 0.0):
            raise SystemError(
                "every channel temperature must be positive and finite, got "
                f"{temperature.tolist()}"
            )
        object.__setattr__(self, "_flat", tuple(flat))
        object.__setattr__(self, "channel_names", names)
        object.__setattr__(self, "mu", np.array([c.mu for c in flat], dtype=float))
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "couplings", couplings.reshape(len(flat), len(modes)))
        object.__setattr__(self, "pairing", pairing)
        object.__setattr__(self, "band_offset", band_offset)
        _check_pairing(self)

    # -- shape and lookup --------------------------------------------------
    @property
    def n_modes(self) -> int:
        """The number of single-particle modes."""
        return len(self.modes)

    @property
    def n_channels(self) -> int:
        """The number of channels, a superconductor's two components included."""
        return len(self.channel_names)

    @property
    def superconducting(self) -> bool:
        """Whether any channel is paired by a superconducting gap."""
        return self.pairing is not None

    @property
    def conserves_charge(self) -> bool:
        """Whether the Hamiltonian conserves the particle number.

        Always ``True``: the terms a problem holds, ``h_pq d^dag_p d_q`` and
        ``V d^dag d^dag d d``, each conserve it.
        """
        return True

    @property
    def quadratic(self) -> bool:
        """Whether the Hamiltonian has no two-body term, so ``"NEGF"`` is exact."""
        return not self.two_body

    def channel(self, name: str) -> int:
        """Index of a named channel.

        Parameters
        ----------
        name
            A name from :attr:`channel_names`.

        Returns
        -------
        int
            Its position in every per-channel array.

        Raises
        ------
        SystemError
            If there is no such channel.
        """
        try:
            return self.channel_names.index(name)
        except ValueError:
            raise SystemError(
                f"unknown channel {name!r}; this problem has {list(self.channel_names)}"
            ) from None

    def fock_bytes(self) -> int:
        """What :meth:`system` would allocate, in bytes; see :func:`fock_bytes`."""
        return fock_bytes(self.n_modes, self.n_channels)

    # -- the many-body representation -------------------------------------
    def space(self) -> FockSpace:
        """The Fock space on :attr:`modes`. Its operators are built when used."""
        return FockSpace(self.modes)

    def hamiltonian(self, space: FockSpace | None = None) -> Operator:
        """``H`` as a dense operator on the Fock space.

        Parameters
        ----------
        space
            A space on exactly :attr:`modes`; :meth:`space` by default.

        Returns
        -------
        Operator
            ``H``.

        Raises
        ------
        SystemError
            If ``space`` has other modes.
        """
        space = space or self.space()
        if tuple(space.modes) != self.modes:
            raise SystemError(
                f"the space has modes {list(space.modes)}, and this problem "
                f"{list(self.modes)}"
            )
        return terms_operator(space, self.one_body, self.two_body, self.offset)

    def system(self) -> System:
        """The many-body eigensystem the kernel methods consume.

        Built once and kept. This is the step whose memory grows as ``4^n``,
        and it is refused before anything is allocated when
        :meth:`fock_bytes` exceeds :data:`MAX_FOCK_BYTES`.

        Returns
        -------
        System
            From :meth:`~qmeqng.system.System.from_hamiltonian`.

        Raises
        ------
        BasisTooLargeError
            If the dense Fock-space matrices would not fit.
        """
        return self._system

    @cached_property
    def _system(self) -> System:
        needed = self.fock_bytes()
        if needed > MAX_FOCK_BYTES:
            raise BasisTooLargeError(
                f"{self.n_modes} modes span a Fock space of dimension "
                f"2^{self.n_modes}, and its dense many-body eigensystem would "
                f"need {needed / 2**30:.1f} GiB (the limit is "
                f"{MAX_FOCK_BYTES / 2**30:.0f} GiB, MAX_FOCK_BYTES in "
                "qmeqng.problem). A non-interacting problem of this size is "
                "solved without it by \"NEGF\"."
            )
        space = self.space()
        return System.from_hamiltonian(space, self.hamiltonian(space), self.channels)

    # -- variations --------------------------------------------------------
    def with_coupling_scale(self, scale: float) -> Problem:
        """The same problem with every level width multiplied by ``scale``.

        The amplitudes pick up ``sqrt(scale)``; the Hamiltonian and the
        reservoirs are untouched, as in
        :meth:`~qmeqng.system.System.with_coupling_scale`.

        Parameters
        ----------
        scale
            Non-negative multiplier on every level width.

        Returns
        -------
        Problem
            A new problem.

        Raises
        ------
        SystemError
            If ``scale`` is negative or not finite.
        """
        if not np.isfinite(scale) or scale < 0.0:
            raise SystemError(
                f"a coupling scale must be finite and non-negative, got {scale!r}"
            )
        root = float(np.sqrt(scale))

        def scaled(coupling: Mapping[str, complex]) -> dict[str, complex]:
            return {mode: root * complex(value) for mode, value in coupling.items()}

        channels = []
        for entry in self.channels:
            if isinstance(entry, SuperconductingChannel):
                channels.append(replace(
                    entry, coupling=tuple(scaled(part) for part in entry.coupling),
                ))
            else:
                channels.append(replace(entry, coupling=scaled(entry.coupling)))
        return replace(self, channels=tuple(channels))

    def __repr__(self) -> str:
        return (
            f"Problem({self.n_modes} modes, {self.n_channels} channels"
            f"{', superconducting' if self.superconducting else ''}"
            f"{', interacting' if not self.quadratic else ''})"
        )


def terms_operator(
    space: FockSpace, one_body: np.ndarray,
    two_body: Mapping[Quartet, complex], offset: float = 0.0,
) -> Operator:
    """``offset + sum h_pq d^dag_p d_q + sum V_pqrs d^dag_p d^dag_q d_r d_s``.

    Parameters
    ----------
    space
        The Fock space; ``one_body`` is indexed in its mode order.
    one_body
        ``(n, n)`` matrix ``h``.
    two_body
        ``{(p, q, r, s): V}`` by mode name.
    offset
        A constant.

    Returns
    -------
    Operator
        The dense operator.
    """
    creation = [space.cdag(mode).matrix for mode in space.modes]
    annihilation = [matrix.conj().T for matrix in creation]
    matrix = offset * np.eye(space.dim, dtype=complex)
    for p, q in zip(*np.nonzero(one_body), strict=True):
        matrix = matrix + one_body[p, q] * (creation[p] @ annihilation[q])
    for (p, q, r, s), value in two_body.items():
        matrix = matrix + value * (
            creation[space.position(p)] @ creation[space.position(q)]
            @ annihilation[space.position(r)] @ annihilation[space.position(s)]
        )
    return Operator(space, matrix)


def _canonical_two_body(
    terms: Mapping[Quartet, complex], modes: Sequence[str],
) -> dict[Quartet, complex]:
    """The two-body terms with ``p < q`` and ``r < s``, merged and checked.

    ``d^dag_p d^dag_q = -d^dag_q d^dag_p`` and ``d_r d_s = -d_s d_r``, so each
    term has one canonical form with a sign. The Hermitian conjugate of
    ``V d^dag_p d^dag_q d_r d_s`` is ``conj(V) d^dag_s d^dag_r d_q d_p``, whose
    canonical form is ``(r, s, p, q)`` with ``conj(V)``: the two reorderings
    cancel. So the sum is Hermitian exactly when ``V[(p, q), (r, s)] =
    conj(V[(r, s), (p, q)])`` in canonical form.
    """
    position = {mode: index for index, mode in enumerate(modes)}
    canonical: dict[Quartet, complex] = {}
    for key, value in terms.items():
        if len(key) != 4:
            raise SystemError(f"a two-body term is keyed by four modes, got {key!r}")
        unknown = [mode for mode in key if mode not in position]
        if unknown:
            raise SystemError(f"two-body term {key!r} names unknown modes {unknown}")
        value = complex(value)
        if not np.isfinite(value):
            raise SystemError(f"two-body term {key!r} is not finite")
        p, q, r, s = key
        if p == q or r == s:
            raise SystemError(
                f"two-body term {key!r} repeats a mode among its creators or "
                "its annihilators, so it vanishes identically"
            )
        sign = 1.0
        if position[p] > position[q]:
            p, q, sign = q, p, -sign
        if position[r] > position[s]:
            r, s, sign = s, r, -sign
        canonical[(p, q, r, s)] = canonical.get((p, q, r, s), 0.0) + sign * value
    canonical = {key: value for key, value in canonical.items() if value != 0.0}
    scale = max((abs(value) for value in canonical.values()), default=1.0)
    for (p, q, r, s), value in canonical.items():
        partner = canonical.get((r, s, p, q), 0.0)
        if abs(value - np.conj(partner)) > STRUCTURE_TOLERANCE * max(scale, 1.0):
            raise SystemError(
                f"the two-body terms are not Hermitian: {(p, q, r, s)!r} has "
                f"{value!r} and its partner {(r, s, p, q)!r} has {partner!r}"
            )
    return canonical
