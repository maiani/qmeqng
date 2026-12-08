"""What is to be solved: a device Hamiltonian as terms, and the channels it is wired to.

A :class:`Problem` states a transport problem without choosing how to solve it.
Defining one allocates nothing that grows with the Fock space, so a problem of
any size can be written down, inspected and handed to a method. The Hamiltonian
is kept as terms over the named modes of a
:class:`~qmeqng.fockspace.SingleParticleBasis`,

    H = offset + sum_pq h_pq d^dag_p d_q
               + (1/2) sum_pq (Delta_pq d^dag_p d^dag_q + h.c.)
               + sum_(pqrs) V_pqrs d^dag_p d^dag_q d_r d_s,

a quadratic part and an interaction. The quadratic part is a matrix on the
single-particle basis, :meth:`Problem.single_particle_hamiltonian`. The
interaction and the total are operators on the Fock space,
:meth:`Problem.interaction_hamiltonian` and :meth:`Problem.hamiltonian`. The
pairing ``Delta`` is induced, the static term a superconductor leaves on the
device; it is not a mean-field decoupling of ``V``, which would count the
interaction twice. It is static in the frame ``H`` is written in, which is the
frame of a superconductor at ``mu = 0``, so every chemical potential is measured
from there.

The channels are kept as the :class:`~qmeqng.system.Channel` and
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

from .fockspace import (
    FockSpace,
    FockSpaceError,
    Operator,
    SingleParticleBasis,
    bdg_hamiltonian,
)
from .kernel import BasisTooLargeError
from .system import (
    STRUCTURE_TOLERANCE,
    Channel,
    SuperconductingChannel,
    System,
    SystemError,
    _check_pairing,
    _resolve_channels,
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
    device_pairing
        ``(n, n)`` antisymmetric ``Delta`` with
        ``H_Delta = (1/2) sum_pq (Delta[p, q] d^dag_p d^dag_q + h.c.)``, or
        ``None``. An all-zero matrix is ``None``. It breaks the particle number
        and keeps the parity, so the kernel methods solve the problem in parity
        sectors; see :class:`~qmeqng.system.Sectors`.

    Raises
    ------
    SystemError
        If a mode is repeated, ``h`` is not Hermitian or not finite, the
        pairing is not antisymmetric or not finite, the offset is not finite, a
        two-body term names an unknown mode or vanishes identically, the
        two-body sum is not Hermitian, there is no channel, a channel name
        repeats, a channel couples to an unknown mode, or the channels break
        the conditions of :attr:`~qmeqng.system.System.pairing`.
    """

    modes: tuple[str, ...]
    one_body: np.ndarray
    channels: tuple[Channel | SuperconductingChannel, ...]
    two_body: Mapping[Quartet, complex] = field(default_factory=dict)
    offset: float = 0.0
    device_pairing: np.ndarray | None = None

    # Derived from the fields above by __post_init__.
    basis: SingleParticleBasis = field(init=False, repr=False)
    channel_names: tuple[str, ...] = field(init=False, repr=False)
    mu: np.ndarray = field(init=False, repr=False)
    temperature: np.ndarray = field(init=False, repr=False)
    couplings: np.ndarray = field(init=False, repr=False)
    pairing: np.ndarray | None = field(init=False, repr=False)
    band_offset: np.ndarray | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            basis = SingleParticleBasis(self.modes)
        except FockSpaceError as error:
            raise SystemError(str(error)) from None
        modes = basis.modes
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "modes", modes)

        h = _checked_square(self.one_body, len(modes), "one_body")
        if _breaks_structure(h - h.conj().T, h):
            raise SystemError("one_body must be Hermitian")
        object.__setattr__(self, "one_body", 0.5 * (h + h.conj().T))
        object.__setattr__(
            self,
            "device_pairing",
            _checked_pairing(self.device_pairing, len(modes)),
        )

        if not np.isfinite(self.offset):
            raise SystemError(f"offset must be finite, got {self.offset!r}")
        object.__setattr__(self, "two_body", _canonical_two_body(self.two_body, modes))

        channels = tuple(self.channels)
        object.__setattr__(self, "channels", channels)
        # Each Channel has checked its own mu and temperature.
        try:
            resolved = _resolve_channels(channels, FockSpace(basis))
        except FockSpaceError as error:
            raise SystemError(
                f"a channel couples to an unknown mode: {error}"
            ) from None
        object.__setattr__(self, "channel_names", resolved.names)
        object.__setattr__(self, "mu", resolved.mu)
        object.__setattr__(self, "temperature", resolved.temperature)
        object.__setattr__(self, "couplings", resolved.couplings)
        object.__setattr__(self, "pairing", resolved.pairing)
        object.__setattr__(self, "band_offset", resolved.band_offset)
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

        ``True`` exactly when :attr:`device_pairing` is ``None``: ``h`` and
        ``V`` each conserve it, and the pairing does not.
        """
        return self.device_pairing is None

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

    # -- the Hamiltonian, in the single-particle and the Fock basis -------
    def single_particle_hamiltonian(self) -> np.ndarray:
        """The quadratic part, as a matrix on the single-particle basis.

        ``[[h, Delta], [Delta^dag, -h^T]]`` on the Nambu doubling of
        :attr:`basis`, particles then holes, with
        ``offset + H_1 + H_Delta = offset + (1/2) Psi^dag H Psi + (1/2) tr h``
        (:func:`~qmeqng.fockspace.bdg_hamiltonian`). Without pairing its
        particle block is :attr:`one_body`. Nothing grows with the Fock space.

        Returns
        -------
        numpy.ndarray
            Complex Hermitian, ``(2n, 2n)``.
        """
        return bdg_hamiltonian(self.one_body, self.device_pairing)

    def interaction_hamiltonian(self, space: FockSpace | None = None) -> Operator:
        """The interaction ``sum V_pqrs d^dag_p d^dag_q d_r d_s`` on the Fock space.

        Parameters
        ----------
        space
            A space on exactly :attr:`modes`; :meth:`space` by default.

        Returns
        -------
        Operator
            Zero for a non-interacting problem.

        Raises
        ------
        SystemError
            If ``space`` has other modes.
        """
        return interaction_operator(self._checked_space(space), self.two_body)

    def hamiltonian(self, space: FockSpace | None = None) -> Operator:
        """The whole ``H`` on the Fock space: offset, quadratic part, interaction.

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
        return terms_operator(
            self._checked_space(space),
            self.one_body,
            self.two_body,
            self.offset,
            self.device_pairing,
        )

    def space(self) -> FockSpace:
        """The Fock space on :attr:`basis`. Its operators are built when used."""
        return FockSpace(self.basis)

    def _checked_space(self, space: FockSpace | None) -> FockSpace:
        if space is None:
            space = self.space()
        if tuple(space.modes) != self.modes:
            raise SystemError(
                f"the space has modes {list(space.modes)}, and this problem "
                f"{list(self.modes)}"
            )
        return space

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
                'solved without it by "NEGF".'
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
                channels.append(
                    replace(
                        entry,
                        coupling=tuple(scaled(part) for part in entry.coupling),
                    )
                )
            else:
                channels.append(replace(entry, coupling=scaled(entry.coupling)))
        return replace(self, channels=tuple(channels))

    def __repr__(self) -> str:
        return (
            f"Problem({self.n_modes} modes, {self.n_channels} channels"
            f"{', superconducting' if self.superconducting else ''}"
            f"{', paired' if not self.conserves_charge else ''}"
            f"{', interacting' if not self.quadratic else ''})"
        )


def quadratic_operator(
    space: FockSpace,
    one_body: np.ndarray,
    offset: float = 0.0,
    pairing: np.ndarray | None = None,
) -> Operator:
    """``offset + sum h_pq d^dag_p d_q + (1/2) sum (Delta_pq d^dag_p d^dag_q + h.c.)``.

    The Fock-space form of :func:`~qmeqng.fockspace.bdg_hamiltonian`.

    Parameters
    ----------
    space
        The Fock space; ``one_body`` and ``pairing`` are indexed in its mode
        order.
    one_body
        ``(n, n)`` matrix ``h``.
    offset
        A constant.
    pairing
        ``(n, n)`` antisymmetric ``Delta``, or ``None``.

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
    if pairing is not None:
        # (1/2) sum_pq Delta_pq d^dag_p d^dag_q = sum_{p<q} Delta_pq d^dag_p d^dag_q
        # for an antisymmetric Delta, and the conjugate term is its adjoint.
        pairs = np.zeros((space.dim, space.dim), dtype=complex)
        for p, q in zip(*np.nonzero(np.triu(pairing, k=1)), strict=True):
            pairs = pairs + pairing[p, q] * (creation[p] @ creation[q])
        matrix = matrix + pairs + pairs.conj().T
    return Operator(space, matrix)


def interaction_operator(
    space: FockSpace,
    two_body: Mapping[Quartet, complex],
) -> Operator:
    """``sum V_pqrs d^dag_p d^dag_q d_r d_s``, by mode name.

    Parameters
    ----------
    space
        The Fock space the modes are named on.
    two_body
        ``{(p, q, r, s): V}``.

    Returns
    -------
    Operator
        The dense operator; zero when there are no terms.
    """
    zero = np.zeros((space.dim, space.dim), dtype=complex)
    return Operator(space, _add_interaction(zero, space, two_body))


def _add_interaction(
    matrix: np.ndarray,
    space: FockSpace,
    two_body: Mapping[Quartet, complex],
) -> np.ndarray:
    """``matrix`` plus each two-body term in turn, in the order they are held."""
    creation = [space.cdag(mode).matrix for mode in space.modes]
    annihilation = [creator.conj().T for creator in creation]
    for (p, q, r, s), value in two_body.items():
        matrix = matrix + value * (
            creation[space.position(p)]
            @ creation[space.position(q)]
            @ annihilation[space.position(r)]
            @ annihilation[space.position(s)]
        )
    return matrix


def terms_operator(
    space: FockSpace,
    one_body: np.ndarray,
    two_body: Mapping[Quartet, complex],
    offset: float = 0.0,
    pairing: np.ndarray | None = None,
) -> Operator:
    """The whole Hamiltonian: :func:`quadratic_operator` plus :func:`interaction_operator`.

    Parameters
    ----------
    space
        The Fock space; the matrices are indexed in its mode order.
    one_body
        ``(n, n)`` matrix ``h``.
    two_body
        ``{(p, q, r, s): V}`` by mode name.
    offset
        A constant.
    pairing
        ``(n, n)`` antisymmetric ``Delta``, or ``None``.

    Returns
    -------
    Operator
        The dense operator.
    """
    # The interaction is added onto the quadratic matrix term by term, not as
    # a second matrix, so the sum is formed in one order whatever builds it.
    quadratic = quadratic_operator(space, one_body, offset, pairing).matrix
    return Operator(space, _add_interaction(quadratic, space, two_body))


def _checked_pairing(pairing: np.ndarray | None, n_modes: int) -> np.ndarray | None:
    """The antisymmetric pairing, or ``None`` for none or an all-zero one."""
    if pairing is None:
        return None
    delta = _checked_square(pairing, n_modes, "device_pairing")
    if _breaks_structure(delta + delta.T, delta):
        raise SystemError(
            "device_pairing must be antisymmetric: d^dag_p d^dag_q = "
            "-d^dag_q d^dag_p, so a symmetric part multiplies zero"
        )
    if not np.any(delta):
        return None
    return 0.5 * (delta - delta.T)


def _checked_square(value: np.ndarray, n_modes: int, name: str) -> np.ndarray:
    """``value`` as a finite complex ``(n_modes, n_modes)`` matrix."""
    matrix = np.asarray(value, dtype=complex)
    if matrix.shape != (n_modes, n_modes):
        raise SystemError(f"{name} must be {(n_modes, n_modes)}, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise SystemError(f"{name} must be finite")
    return matrix


def _breaks_structure(defect: np.ndarray, matrix: np.ndarray) -> bool:
    """Whether ``defect`` exceeds roundoff on ``matrix``'s scale, one at least."""
    scale = max(float(np.abs(matrix).max(initial=0.0)), 1.0)
    return float(np.abs(defect).max(initial=0.0)) > STRUCTURE_TOLERANCE * scale


def _canonical_two_body(
    terms: Mapping[Quartet, complex],
    modes: Sequence[str],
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
