"""The Nakajima--Zwanzig self-energy of a dot coupled to *finitely many* lead modes.

Nothing here is a diagram. The dot and a handful of lead modes are put into one
Fock space, the Liouvillian is written down as a matrix, the projectors ``P``
and ``Q`` are applied literally, and the resolvent is inverted. That makes it an
independent statement of what the kernel *is*, against which an implementation
that sums diagrams can be checked -- including its fermionic signs, its Keldysh
branch ordering, its cut energies, its transfer vectors and its coherence
blocks, at finite interaction and with counting fields, before any continuum
limit is taken.

This is the check that ``validation/negf`` cannot be. That reference is exact to
all orders in the coupling and computes cumulants, but only at ``U = 0``. The
construction here is exact at any ``U``, because it diagonalises nothing and
approximates nothing; what it gives up is the continuum, and with it the
wide-band limit and the thermodynamic one. So the two are complementary: one
certifies the numbers of a non-interacting dot, the other certifies the
*assembly* of an interacting kernel.

## The definitions, verbatim

With ``rho`` a density operator on dot-and-leads, and ``rho_L`` the product of
the reservoirs' grand-canonical states,

    L_0 rho    = -i [H_dot + H_leads, rho]
    P rho      = rho_L tr_leads rho,        Q = 1 - P
    L_T(chi)   = -i [H_T(chi/2) rho - rho H_T(-chi/2)]
    Sigma(chi, z) = P L_T Q [z - Q (L_0 + L_T) Q]^-1 Q L_T P

Expanding the resolvent in ``L_T`` gives the irreducible self-energy order by
order, which is :meth:`FiniteLeadModel.self_energy`. Resumming it instead gives
the exact generator, which is :meth:`FiniteLeadModel.exact_generator`, and the
two are related by the ``lambda`` expansion that ``test_bruteforce_nz.py`` uses
to check each against the other.

``P L_T P = 0`` because ``H_T`` changes the lead particle number and ``rho_L``
is diagonal in it. That is what lets the outermost ``Q`` be dropped next to the
outer vertices, and it is asserted rather than assumed.

## Conventions, which are the point of the exercise

* ``e = hbar = k_B = 1``.
* **Jordan--Wigner order: every dot mode before every lead mode.** So a dot
  operator embeds as ``kron(A_dot, identity_leads)`` with no string, which is
  the only reason the dot operators can be supplied as matrices on the dot
  space alone. Reversing the order silently inserts a parity string and is
  exactly the class of error this module exists to catch, so
  :func:`annihilation_operators` builds the string explicitly and the test
  suite checks the anticommutators rather than trusting it.
* **The tunnelling Hamiltonian is** ``H_T = sum_{c,k,p} conj(g_{c,p}) a_{ck}^dag d_p
  + h.c.``, so ``g`` is the amplitude for an electron to *enter* the dot and is
  the coefficient of ``d^dag``. This is the convention of
  :mod:`qmeqng.system`, stated there at length, and getting it backwards maps
  the model to its time reverse: same spectrum, same rates, opposite flux.
* **Counting.** ``X_A = -sum_{c,k} u_c a_{ck}^dag a_{ck}`` counts electrons in
  the reservoirs with weights ``u``, and ``H_T(eta) = e^{i eta X_A} H_T
  e^{-i eta X_A}`` tilts the tunnelling Hamiltonian. An electron entering the
  dot from channel ``c`` therefore carries ``e^{+i eta u_c}``.
* Currents are **positive into the dot**.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def annihilation_operators(n_modes: int) -> list[np.ndarray]:
    """Fermionic annihilation operators on a Fock space of ``n_modes`` modes.

    Built from the occupation-number basis with an explicit Jordan--Wigner
    string, so the anticommutators are a property of the construction and not of
    a convention written in a comment. Basis state ``s`` has mode ``p`` occupied
    when bit ``n_modes - 1 - p`` of ``s`` is set, so mode 0 is the most
    significant bit and the string of ``d_p`` runs over the modes before it.

    Parameters
    ----------
    n_modes
        Number of single-particle modes.

    Returns
    -------
    list
        ``n_modes`` real arrays of shape ``(2**n_modes, 2**n_modes)``.
    """
    dimension = 1 << n_modes
    operators = []
    for mode in range(n_modes):
        matrix = np.zeros((dimension, dimension))
        bit = 1 << (n_modes - 1 - mode)
        for state in range(dimension):
            if not state & bit:
                continue
            # The Jordan-Wigner sign counts the occupied modes before this one.
            preceding = sum(
                1 for earlier in range(mode)
                if state & (1 << (n_modes - 1 - earlier))
            )
            matrix[state & ~bit, state] = (-1.0) ** preceding
        operators.append(matrix)
    return operators


@dataclass(frozen=True)
class LeadMode:
    """One discrete reservoir level.

    Attributes
    ----------
    channel
        Index of the channel it belongs to; channels are independent, so the
        counting weight and the occupation are read per channel.
    energy
        Its single-particle energy.
    occupation
        ``<a^dag a>`` in the reservoir state, i.e. the Fermi function at this
        energy. Supplied rather than computed, so that a test can set an
        arbitrary occupation and see whether anything secretly assumes a
        thermal one.
    coupling
        ``(n_dot_modes,)`` complex ``g_p``: the amplitude for an electron in
        this mode to enter dot mode ``p``.
    """

    channel: int
    energy: float
    occupation: float
    coupling: np.ndarray


@dataclass
class FiniteLeadModel:
    """A dot plus finitely many lead modes, as one exactly solvable Liouvillian.

    Parameters
    ----------
    dot_hamiltonian
        ``(2**n_dot, 2**n_dot)`` Hermitian, on the dot Fock space, in the
        occupation-number basis :func:`annihilation_operators` uses.
    n_dot_modes
        How many dot modes that space has.
    modes
        The lead levels.
    weights
        ``(n_channels,)`` counting weights ``u_c``. Defaults to one per channel
        being counted with weight 1.
    """

    dot_hamiltonian: np.ndarray
    n_dot_modes: int
    modes: list[LeadMode]
    weights: np.ndarray | None = None

    dot_dimension: int = field(init=False)
    dimension: int = field(init=False)

    def __post_init__(self) -> None:
        self.dot_dimension = 1 << self.n_dot_modes
        n_total = self.n_dot_modes + len(self.modes)
        self.dimension = 1 << n_total
        if self.dot_hamiltonian.shape != (self.dot_dimension,) * 2:
            raise ValueError(
                f"dot Hamiltonian is {self.dot_hamiltonian.shape}, expected "
                f"{(self.dot_dimension,) * 2} for {self.n_dot_modes} modes"
            )
        operators = annihilation_operators(n_total)
        self._dot = operators[: self.n_dot_modes]
        self._lead = operators[self.n_dot_modes:]
        n_channels = 1 + max((mode.channel for mode in self.modes), default=0)
        if self.weights is None:
            self.weights = np.ones(n_channels)
        self.n_channels = n_channels

        lead_hamiltonian = sum(
            mode.energy * self._lead[index].T @ self._lead[index]
            for index, mode in enumerate(self.modes)
        )
        identity_leads = np.eye(self.dimension // self.dot_dimension)
        self._free = (
            np.kron(self.dot_hamiltonian, identity_leads) + lead_hamiltonian
        )
        # The reservoirs' state: a product of independent mode occupations, and
        # diagonal, which is what makes `P L_T P = 0`.
        lead_state = np.array([[1.0]])
        for mode in self.modes:
            lead_state = np.kron(
                lead_state, np.diag([1.0 - mode.occupation, mode.occupation])
            )
        self._lead_state = lead_state
        self._free_eigensystem = np.linalg.eigh(self._free)

    def tunnelling(self, tilt: float = 0.0) -> np.ndarray:
        """``H_T(tilt)``: the tilted tunnelling Hamiltonian.

        Parameters
        ----------
        tilt
            ``eta`` in ``H_T(eta) = e^{i eta X_A} H_T e^{-i eta X_A}``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(dimension, dimension)``, Hermitian at ``tilt = 0``.
        """
        total = np.zeros((self.dimension, self.dimension), dtype=complex)
        for index, mode in enumerate(self.modes):
            phase = np.exp(1j * tilt * float(self.weights[mode.channel]))
            # `g` is the coefficient of `d^dag`, so the electron-entering
            # term carries it unconjugated. Writing conj(g) here instead maps
            # the model to its time reverse: same spectrum, same |g|^2, same
            # rates, opposite flux, and no real-amplitude test can see it.
            entering = sum(
                mode.coupling[p] * self._dot[p].T
                for p in range(self.n_dot_modes)
            ) @ self._lead[index]
            total += phase * entering + np.conj(phase) * entering.conj().T
        return total

    # -- superoperators, on row-major vec(rho) -----------------------------

    def resolvent(self, operator: np.ndarray, laplace: complex) -> np.ndarray:
        """``(z - L_0)^-1`` applied to ``operator``.

        Diagonal in the eigenbasis of ``H_0``, where ``L_0`` has eigenvalues
        ``-i(E_a - E_b)``, so the inversion is a division.

        Parameters
        ----------
        operator
            ``(dimension, dimension)`` on the whole dot-and-lead space.
        laplace
            ``z``.

        Returns
        -------
        numpy.ndarray
            Complex, the same shape.
        """
        values, vectors = self._free_eigensystem
        rotated = vectors.conj().T @ operator @ vectors
        return vectors @ (
            rotated / (laplace + 1j * (values[:, None] - values[None, :]))
        ) @ vectors.conj().T

    def tunnelling_liouvillian(
        self, operator: np.ndarray, counting: float = 0.0
    ) -> np.ndarray:
        """``L_T(chi)`` applied to ``operator``: ``-i[H_T(chi/2) X - X H_T(-chi/2)]``."""
        return -1j * (
            self.tunnelling(counting / 2.0) @ operator
            - operator @ self.tunnelling(-counting / 2.0)
        )

    def project(self, operator: np.ndarray) -> np.ndarray:
        """``P``: trace out the leads and restore the reservoir state."""
        return np.kron(self.trace_leads(operator), self._lead_state)

    def trace_leads(self, operator: np.ndarray) -> np.ndarray:
        """``tr_leads``, leaving a dot operator."""
        n_lead = self.dimension // self.dot_dimension
        blocked = operator.reshape(
            self.dot_dimension, n_lead, self.dot_dimension, n_lead
        )
        return np.einsum("albl->ab", blocked)

    # -- the two things this module exists to produce ----------------------

    def self_energy(
        self, order: int, laplace: complex, counting: float = 0.0
    ) -> np.ndarray:
        """``Sigma^(order)``: the irreducible self-energy at that order in ``H_T``.

        ``order`` counts *vertices*, so 2 is the golden-rule order and 4 is the
        one RTD2 adds. The construction is the definition read left to right:
        a vertex, a free resolvent, then alternately a vertex with the reducible
        part projected out and another resolvent, and a final vertex before the
        leads are traced away.

        The ``Q`` next to the outer vertices is dropped because ``P L_T P = 0``;
        :func:`~validation.bruteforce.nz.FiniteLeadModel.reducible_vertex_norm`
        is what says that is allowed.

        Parameters
        ----------
        order
            Even, and at least 2.
        laplace
            ``z``. Must have ``Re z > 0`` for the expansion to converge, and the
            discrete spectrum means it cannot be taken to zero: a finite mode
            set has a level spacing and ``z`` has to stay well above it.
        counting
            ``chi``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(dot_dimension**2, dot_dimension**2)``, acting on
            row-major ``vec(rho)`` of the *dot* density matrix.

        Raises
        ------
        ValueError
            If ``order`` is odd or below 2.
        """
        if order < 2 or order % 2:
            raise ValueError(f"order must be even and at least 2, got {order}")
        size = self.dot_dimension**2
        result = np.zeros((size, size), dtype=complex)
        for column in range(size):
            ket, bra = divmod(column, self.dot_dimension)
            dot = np.zeros((self.dot_dimension,) * 2, dtype=complex)
            dot[ket, bra] = 1.0
            # P rho: the dot element, times the reservoirs' own state.
            state = np.kron(dot, self._lead_state)
            # Sigma = P L_T [G Q L_T]^(order-1) P, with the outer Q dropped.
            state = self.tunnelling_liouvillian(state, counting)
            for _ in range(order - 2):
                state = self.resolvent(state, laplace)
                state = state - self.project(state)
                state = self.tunnelling_liouvillian(state, counting)
            state = self.resolvent(state, laplace)
            state = self.tunnelling_liouvillian(state, counting)
            result[:, column] = self.trace_leads(state).reshape(-1)
        return result

    def reducible_vertex_norm(self) -> float:
        """``max |P L_T P|``, which the irreducibility argument needs to be zero.

        Returns
        -------
        float
            Should be zero to roundoff.
        """
        worst = 0.0
        for column in range(self.dot_dimension**2):
            ket, bra = divmod(column, self.dot_dimension)
            dot = np.zeros((self.dot_dimension,) * 2, dtype=complex)
            dot[ket, bra] = 1.0
            state = self.project(np.kron(dot, self._lead_state))
            state = self.project(self.tunnelling_liouvillian(state))
            worst = max(worst, float(np.abs(state).max()))
        return worst

    def exact_generator(
        self, laplace: complex, counting: float = 0.0, coupling: float = 1.0
    ) -> np.ndarray:
        """``P L_0 P + Sigma(chi, z)``, resummed to all orders in ``H_T``.

        Obtained by inverting the *full* Liouvillian on the whole dot-and-lead
        space and reading off the dot block, then undoing the resolvent:

            R(z) = P [z - L]^-1 P,      W(z) = z - R(z)^-1.

        ``coupling`` scales ``H_T``, which is what makes an order-by-order
        comparison against :meth:`self_energy` possible: fitting ``W`` in powers
        of it separates the orders without any diagram ever being named.

        Parameters
        ----------
        laplace
            ``z``, with ``Re z > 0``.
        counting
            ``chi``.
        coupling
            Multiplies ``H_T``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(dot_dimension**2, dot_dimension**2)``.
        """
        identity = sp.identity(self.dimension, format="csr")
        free = sp.csr_matrix(self._free)
        forward = sp.csr_matrix(coupling * self.tunnelling(counting / 2.0))
        backward = sp.csr_matrix(coupling * self.tunnelling(-counting / 2.0))
        liouvillian = -1j * (
            sp.kron(free, identity) - sp.kron(identity, free.T)
        ) - 1j * (
            sp.kron(forward, identity) - sp.kron(identity, backward.T)
        )
        shifted = (
            laplace * sp.identity(self.dimension**2) - liouvillian
        ).tocsc()
        factorised = spla.splu(shifted)
        size = self.dot_dimension**2
        resolvent = np.zeros((size, size), dtype=complex)
        for column in range(size):
            ket, bra = divmod(column, self.dot_dimension)
            dot = np.zeros((self.dot_dimension,) * 2, dtype=complex)
            dot[ket, bra] = 1.0
            state = np.kron(dot, self._lead_state).reshape(-1)
            solved = factorised.solve(state)
            resolvent[:, column] = self.trace_leads(
                solved.reshape(self.dimension, self.dimension)
            ).reshape(-1)
        return laplace * np.eye(size) - np.linalg.inv(resolvent)
