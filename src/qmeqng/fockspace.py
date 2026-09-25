"""Fermionic Fock space over named single-particle modes.

Two of the package's three bases live here. :class:`SingleParticleBasis` is the
named modes in one order: the rows of every single-particle matrix, and, in
its Nambu doubling, of the Bogoliubov--de Gennes matrix
(:func:`bdg_hamiltonian`). :class:`FockSpace` is the many-body basis built on
it. The third, the pairs ``(a, b)`` of eigenstates a density matrix is stored
on, is :class:`~qmeqng.kernel.PairBasis`.

This is the only place in the package that knows how a many-body basis state is
laid out in memory, and the only place a Jordan--Wigner string is written. Every
layer above it sees an eigensystem, not a Fock space.

Modes are **named**, not numbered. Every silent error in this lineage has been a
convention error (see AGENTS.md), and an index whose meaning lives in the
caller's head is the cheapest way to make one. ``space.n("1up")`` cannot be
confused with ``space.n("2up")``; ``NUM[1]`` and ``NUM[2]`` can.

Conventions, fixed here once and asserted in ``tests/test_fockspace.py``:

* **Basis order.** A basis state is a bit pattern over ``dim = 2**n_modes``
  indices in which mode ``p`` occupies bit ``n_modes - 1 - p``, so mode 0 is the
  *most* significant bit. State 0 is empty, state ``dim - 1`` is full.
* **Jordan--Wigner.** ``c_p = Z (x) ... (x) Z (x) a (x) I (x) ... (x) I`` with
  ``p`` factors of ``Z = diag(1, -1)`` and ``a = [[0, 1], [0, 0]]``. This gives
  ``{c_p, c_q^dag} = delta_pq`` and ``{c_p, c_q} = 0`` exactly, in floating
  point, not to a tolerance.
* **Charge and parity.** ``N = sum_p n_p``, eigenvalues ``0 .. n_modes``, and
  the charge of a basis state is its bit population count; its parity is that
  count mod 2. A Hamiltonian with ``[H, N] = 0`` is block diagonal over
  ``sectors("charge")``. One that pairs electrons conserves only the parity
  ``(-1)^N`` and is block diagonal over ``sectors("parity")``, two blocks.

The Fock space is dense, and so is everything above it. The binding constraint
is not this module but the density-matrix basis: the same-charge pairs number
``binom(2n, n)``, so a kernel is a dense matrix of side 70 at four modes, 3432 at
seven, and 12870 at eight -- 2.6 GB. The same-parity pairs a pairing term needs
number ``2^(2n - 1)``: 128 at four modes, 8192 at seven. See
``MAX_BASIS_SIZE`` in :mod:`qmeqng.kernel`, which turns that wall into an error
rather than an OOM kill. It is a real limit of the whole design: these kernels
diagonalise the device exactly.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from functools import cached_property

import numpy as np

_ANNIHILATE = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
_PARITY = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_IDENTITY2 = np.eye(2, dtype=complex)


class FockSpaceError(ValueError):
    """Raised for a mode name or operator that does not fit the space."""


class SingleParticleBasis:
    """The single-particle basis: named modes, in one order.

    Every single-particle matrix is indexed in this order: the one-body ``h``,
    the pairing ``Delta``, a channel's coupling vector. It is also the
    Jordan--Wigner order of the :class:`FockSpace` built on it. Its Nambu
    doubling is ``Psi = (d_1 .. d_n, d_1^dag .. d_n^dag)``, particles then
    holes, the basis of :func:`bdg_hamiltonian`.

    Parameters
    ----------
    modes
        Mode names. They must be unique; they are the only way to address a
        mode.

    Raises
    ------
    FockSpaceError
        If there is no mode, or a name repeats.
    """

    __slots__ = ("modes", "_position")

    def __init__(self, modes: Iterable[str]) -> None:
        names = tuple(str(name) for name in modes)
        if not names:
            raise FockSpaceError("a single-particle basis needs at least one mode")
        if len(set(names)) != len(names):
            duplicates = sorted({n for n in names if names.count(n) > 1})
            raise FockSpaceError(f"mode names must be unique; repeated: {duplicates}")
        self.modes = names
        self._position = {name: index for index, name in enumerate(names)}

    @property
    def n_modes(self) -> int:
        """How many modes the basis holds."""
        return len(self.modes)

    def __len__(self) -> int:
        return len(self.modes)

    def __iter__(self):
        return iter(self.modes)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SingleParticleBasis) and other.modes == self.modes

    def __hash__(self) -> int:
        return hash(self.modes)

    def __repr__(self) -> str:
        return f"SingleParticleBasis({list(self.modes)!r})"

    def position(self, mode: str) -> int:
        """The index of a named mode.

        Parameters
        ----------
        mode
            A name from :attr:`modes`.

        Returns
        -------
        int
            Its row in every single-particle matrix, and its Jordan--Wigner
            position.

        Raises
        ------
        FockSpaceError
            If the basis has no such mode.
        """
        try:
            return self._position[mode]
        except KeyError:
            raise FockSpaceError(
                f"unknown mode {mode!r}; the modes are {list(self.modes)}"
            ) from None

    def matrix(self, terms: Mapping[tuple[str, str], complex]) -> np.ndarray:
        """An ``(n, n)`` matrix from entries named by mode pairs.

        Only the entries given are set: a Hermitian ``h`` needs both ``(a, b)``
        and ``(b, a)``, and an antisymmetric pairing ``(a, b)`` and ``(b, a)``
        with opposite signs.

        Parameters
        ----------
        terms
            ``(row mode, column mode)`` to the entry.

        Returns
        -------
        numpy.ndarray
            Complex, ``(n_modes, n_modes)``.

        Raises
        ------
        FockSpaceError
            If a name is not a mode of this basis.
        """
        matrix = np.zeros((self.n_modes, self.n_modes), dtype=complex)
        for (row, column), value in terms.items():
            matrix[self.position(row), self.position(column)] += complex(value)
        return matrix


def bdg_hamiltonian(
    one_body: np.ndarray, pairing: np.ndarray | None = None
) -> np.ndarray:
    """``H = [[h, Delta], [Delta^dag, -h^T]]`` on the Nambu doubling [explainer:eq:bdg].

    The quadratic part of a Hamiltonian in the single-particle basis. With
    ``Psi`` the doubling of :class:`SingleParticleBasis`,

        sum_pq h_pq d^dag_p d_q + (1/2) sum_pq (Delta_pq d^dag_p d^dag_q + h.c.)
            = (1/2) Psi^dag H Psi + (1/2) tr h,

    for Hermitian ``h`` and antisymmetric ``Delta``. Without pairing the two
    blocks decouple, and the particle block is ``h``.

    Parameters
    ----------
    one_body
        ``(n, n)`` Hermitian ``h``.
    pairing
        ``(n, n)`` antisymmetric ``Delta``, or ``None`` for none.

    Returns
    -------
    numpy.ndarray
        Complex Hermitian, ``(2n, 2n)``.
    """
    h = np.asarray(one_body, dtype=complex)
    delta = np.zeros_like(h) if pairing is None else np.asarray(pairing, dtype=complex)
    return np.block([[h, delta], [delta.conj().T, -h.T]])


class Operator:
    """A linear operator on one :class:`FockSpace`, held as a dense matrix.

    Supports ``+``, ``-``, unary ``-``, scalar ``*``, and operator ``*``, where
    operator ``*`` is the **matrix product** -- ``space.n("a") * space.n("b")``
    is ``n_a n_b``, not an elementwise product. ``@`` is accepted as a synonym
    for readers who prefer to see the composition spelled out.
    """

    __slots__ = ("space", "matrix")

    def __init__(self, space: FockSpace, matrix: np.ndarray) -> None:
        matrix = np.asarray(matrix, dtype=complex)
        if matrix.shape != (space.dim, space.dim):
            raise FockSpaceError(
                f"operator must be {(space.dim, space.dim)}, got {matrix.shape}"
            )
        self.space = space
        self.matrix = matrix

    def _same_space(self, other: Operator) -> None:
        if other.space is not self.space:
            raise FockSpaceError("operators belong to different Fock spaces")

    def __add__(self, other: Operator | complex) -> Operator:
        if isinstance(other, Operator):
            self._same_space(other)
            return Operator(self.space, self.matrix + other.matrix)
        return Operator(self.space, self.matrix + other * np.eye(self.space.dim))

    __radd__ = __add__

    def __neg__(self) -> Operator:
        return Operator(self.space, -self.matrix)

    def __sub__(self, other: Operator | complex) -> Operator:
        return self + (-other if isinstance(other, Operator) else -other)   

    def __rsub__(self, other: Operator | complex) -> Operator:
        return (-self) + other

    def __mul__(self, other: Operator | complex) -> Operator:
        if isinstance(other, Operator):
            self._same_space(other)
            return Operator(self.space, self.matrix @ other.matrix)
        return Operator(self.space, self.matrix * other)

    def __rmul__(self, other: complex) -> Operator:
        return Operator(self.space, other * self.matrix)

    __matmul__ = __mul__

    def dag(self) -> Operator:
        """Hermitian conjugate.

        Returns
        -------
        Operator
            ``A^dag`` on the same space.
        """
        return Operator(self.space, self.matrix.conj().T)

    @property
    def is_hermitian(self) -> bool:
        """Whether the matrix equals its own conjugate transpose.

        Returns
        -------
        bool
            Compared against a tolerance scaled by the largest entry.
        """
        scale = max(float(np.abs(self.matrix).max()), np.finfo(float).tiny)
        return bool(
            np.abs(self.matrix - self.matrix.conj().T).max()
            <= 256.0 * np.finfo(float).eps * scale
        )

    def __repr__(self) -> str:
        kind = "hermitian" if self.is_hermitian else "general"
        return f"Operator({self.space.dim}x{self.space.dim}, {kind})"


class FockSpace:
    """Fermionic Fock space over a single-particle basis.

    Parameters
    ----------
    modes
        A :class:`SingleParticleBasis`, or the mode names to build one from, in
        the order that fixes the Jordan--Wigner string. Names must be unique;
        they are the only way to address a mode.

    Examples
    --------
    >>> space = FockSpace(["up", "dn"])
    >>> space.dim
    4
    >>> bool(np.allclose((space.n("up") * space.n("dn")).matrix.trace(), 1.0))
    True
    """

    def __init__(self, modes: Iterable[str] | SingleParticleBasis) -> None:
        self.basis = (
            modes if isinstance(modes, SingleParticleBasis)
            else SingleParticleBasis(modes)
        )
        self.modes = self.basis.modes
        self.dim = 1 << len(self.modes)

    @property
    def n_modes(self) -> int:
        """Number of modes the space is built on.

        Returns
        -------
        int
            The Jordan--Wigner register length; the dimension is ``2 ** n_modes``.
        """
        return len(self.modes)

    def __repr__(self) -> str:
        return f"FockSpace({list(self.modes)!r})"

    def position(self, mode: str) -> int:
        """The Jordan--Wigner position of a named mode.

        Parameters
        ----------
        mode
            A name from :attr:`modes`.

        Returns
        -------
        int
            Its bit position in the occupation layout.

        Raises
        ------
        FockSpaceError
            If the space has no such mode.
        """
        return self.basis.position(mode)

    # -- operators ---------------------------------------------------------
    @cached_property
    def _annihilators(self) -> tuple[np.ndarray, ...]:
        """``c_p`` for every mode, built once per space."""
        operators = []
        for position in range(self.n_modes):
            factors = [
                _PARITY if q < position else
                _ANNIHILATE if q == position else
                _IDENTITY2
                for q in range(self.n_modes)
            ]
            matrix = factors[0]
            for factor in factors[1:]:
                matrix = np.kron(matrix, factor)
            operators.append(matrix)
        return tuple(operators)

    def c(self, mode: str) -> Operator:
        """Annihilation operator of one mode.

        Parameters
        ----------
        mode
            A name from :attr:`modes`.

        Returns
        -------
        Operator
            ``c_mode``, with the Jordan--Wigner string attached.
        """
        return Operator(self, self._annihilators[self.position(mode)])

    def cdag(self, mode: str) -> Operator:
        """Creation operator of one mode.

        Parameters
        ----------
        mode
            A name from :attr:`modes`.

        Returns
        -------
        Operator
            ``c^dag_mode``, with the Jordan--Wigner string attached.
        """
        return Operator(self, self._annihilators[self.position(mode)].conj().T)

    def n(self, mode: str) -> Operator:
        """Number operator of one mode, ``c^dag c``.

        Parameters
        ----------
        mode
            A name from :attr:`modes`.

        Returns
        -------
        Operator
            Diagonal, with eigenvalues zero and one.
        """
        annihilator = self._annihilators[self.position(mode)]
        return Operator(self, annihilator.conj().T @ annihilator)

    def transfer(self, to_mode: str, from_mode: str) -> Operator:
        """``c^dag_to c_from``: the one-way hop, not Hermitian.

        Parameters
        ----------
        to_mode, from_mode
            Names from :attr:`modes`.

        Returns
        -------
        Operator
            ``c^dag_to c_from``. Add the conjugate term yourself if a Hermitian
            Hamiltonian is wanted.
        """
        return self.cdag(to_mode) * self.c(from_mode)

    def hop(self, first: str, second: str) -> Operator:
        """``c^dag_first c_second + c^dag_second c_first``: the Hermitian hop.

        A complex hopping amplitude multiplies :meth:`transfer` instead, and the
        conjugate must then be added by hand -- ``t * transfer(a, b) +
        conj(t) * transfer(b, a)`` -- because ``t * hop(a, b)`` would not be
        Hermitian and the mistake is otherwise invisible.

        Parameters
        ----------
        first, second
            Names from :attr:`modes`.

        Returns
        -------
        Operator
            Hermitian by construction.
        """
        return self.transfer(first, second) + self.transfer(second, first)

    @property
    def identity(self) -> Operator:
        """The identity on this space.

        Returns
        -------
        Operator
            ``(dim, dim)``.
        """
        return Operator(self, np.eye(self.dim))

    @property
    def zero(self) -> Operator:
        """The zero operator on this space.

        Returns
        -------
        Operator
            ``(dim, dim)``.
        """
        return Operator(self, np.zeros((self.dim, self.dim)))

    @cached_property
    def number(self) -> Operator:
        """Total particle number ``N = sum_p n_p``.

        Returns
        -------
        Operator
            Diagonal, with the particle number of each basis state.
        """
        total = np.zeros((self.dim, self.dim), dtype=complex)
        for annihilator in self._annihilators:
            total += annihilator.conj().T @ annihilator
        return Operator(self, total)

    def operator(self, matrix: np.ndarray) -> Operator:
        """Wrap a dense matrix already written in this space's basis.

        Parameters
        ----------
        matrix
            ``(dim, dim)``, already in this space's basis.

        Returns
        -------
        Operator
            The same matrix, wrapped.

        Raises
        ------
        FockSpaceError
            If the shape does not match the space.
        """
        return Operator(self, matrix)

    # -- basis and charge structure ----------------------------------------
    @cached_property
    def basis_charges(self) -> np.ndarray:
        """Particle number of every Fock basis state, ``(dim,)`` int.

        Returns
        -------
        numpy.ndarray
            Integer, ``(dim,)``.
        """
        return np.array(
            [state.bit_count() for state in range(self.dim)], dtype=int
        )

    def basis_index(self, occupied: Iterable[str]) -> int:
        """Fock basis index of the state with exactly ``occupied`` filled.

        The inverse of the bit layout documented in the module docstring; use it
        rather than rebuilding ``1 << p`` at a call site.

        Parameters
        ----------
        occupied
            The mode names that are filled; everything else is empty.

        Returns
        -------
        int
            The basis index of that occupation.

        Raises
        ------
        FockSpaceError
            If a name is not a mode of this space.
        """
        index = 0
        for mode in occupied:
            index |= 1 << (self.n_modes - 1 - self.position(mode))
        return index

    def sectors(self, symmetry: str = "charge") -> dict[int, np.ndarray]:
        """Basis indices grouped by particle number, or by parity.

        Parameters
        ----------
        symmetry
            ``"charge"``: ``{N: indices}`` for ``N = 0 .. n_modes``.
            ``"parity"``: ``{0: even indices, 1: odd indices}``.

        Returns
        -------
        dict
            Label to the integer array of basis indices carrying it, ascending.

        Raises
        ------
        FockSpaceError
            If ``symmetry`` is neither name.
        """
        if symmetry == "charge":
            labels, count = self.basis_charges, self.n_modes + 1
        elif symmetry == "parity":
            labels, count = self.basis_charges % 2, 2
        else:
            raise FockSpaceError(
                f"symmetry must be 'charge' or 'parity', not {symmetry!r}"
            )
        return {
            int(label): np.flatnonzero(labels == label) for label in range(count)
        }

    # -- convenience for the common single-particle + Coulomb form ---------
    def quadratic(self, terms: Mapping[tuple[str, str], complex]) -> Operator:
        """``sum_{pq} h_pq c^dag_p c_q`` from a mapping of mode-name pairs.

        Only the entries given are used and no Hermitian partner is added: a
        term is exactly what was asked for. Diagonal entries are on-site
        energies; write both ``(a, b)`` and ``(b, a)`` for a hop, or use
        :meth:`hop` for the real symmetric case.

        Parameters
        ----------
        terms
            ``(to_mode, from_mode)`` to ``h_pq``. Only the entries given are used.

        Returns
        -------
        Operator
            ``sum_pq h_pq c^dag_p c_q``, Hermitian only if ``terms`` is.
        """
        total = np.zeros((self.dim, self.dim), dtype=complex)
        for (to_mode, from_mode), value in terms.items():
            if value == 0.0:
                continue
            total += complex(value) * (
                self._annihilators[self.position(to_mode)].conj().T
                @ self._annihilators[self.position(from_mode)]
            )
        return Operator(self, total)

    def density_density(
        self, terms: Mapping[tuple[str, str], float]
    ) -> Operator:
        """``sum U_pq n_p n_q`` from a mapping of mode-name pairs.

        Each pair is counted once, in the order given, so ``{("1up", "1dn"): U}``
        is the usual intra-orbital charging term and there is no factor of two
        to remember.

        Parameters
        ----------
        terms
            ``(mode, mode)`` to ``U_pq``. Each pair is counted once, in the order
            given.

        Returns
        -------
        Operator
            ``sum U_pq n_p n_q``, diagonal.
        """
        total = np.zeros((self.dim, self.dim), dtype=complex)
        for (first, second), value in terms.items():
            if value == 0.0:
                continue
            total += float(value) * (
                self.n(first).matrix @ self.n(second).matrix
            )
        return Operator(self, total)


SPIN_LABELS: tuple[str, str] = ("up", "dn")

Site = Hashable


def mode_name(site: Site, spin: str | None = None) -> str:
    """``"<site>.<spin>"``, or ``"<site>"`` for a spinless site.

    ``str`` spells the site, so a site may be any hashable label -- a name, an
    integer, a lattice coordinate -- and a model and the leads that couple to it
    cannot disagree about how its modes are spelled.

    Parameters
    ----------
    site
        The site label.
    spin
        The spin label, or ``None`` for a spinless site.

    Returns
    -------
    str
        The mode name.
    """
    return str(site) if spin is None else f"{site}.{spin}"


def spin_orbital_names(
    orbitals: Sequence[Site], spins: Sequence[str] = SPIN_LABELS
) -> tuple[str, ...]:
    """``("1.up", "1.dn", "2.up", ...)``: spin-orbital names, orbital-major.

    A naming helper, not a physics choice -- but a shared one, so that a model
    and the channels that couple to it cannot disagree about how a spin-orbital
    is spelled. Each name is :func:`mode_name`'s.

    Parameters
    ----------
    orbitals
        The orbital labels, in the order they should appear.
    spins
        The spin labels, varying fastest.

    Returns
    -------
    tuple of str
        ``"<orbital>.<spin>"``, orbital-major.
    """
    return tuple(mode_name(orbital, spin) for orbital in orbitals for spin in spins)
