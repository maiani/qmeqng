"""The index layout of the density matrix, and the transfer-resolved kernel.

Two ideas, and the whole package rests on them.

**One basis for populations and coherences.** :class:`PairBasis` enumerates the
same-sector index pairs ``(a, b)``, populations first. A kernel is then one
square matrix on that basis, and the population-only kernel is a *slice* of it,
not a different object. Order 3 and partial elimination both need the
coherence-to-coherence block, and on this layout it is one more slice rather
than a new type [explainer:eq:K2].

Superselection is built in: pairs from two sectors are absent, because the
generator cannot populate them and carrying them costs accuracy in the
stationary solve without buying any physics. The sector is the charge for a
number-conserving device with normal channels, and the parity once anything
pairs electrons, whose coherences between ``N`` and ``N + 2`` carry the pair
amplitude and must stay (:class:`~qmeqng.system.Sectors`).

**Counting is resolved, not differentiated.** A diagram transfers a definite
number of electrons in each channel, so the exact tilted kernel is a finite sum
[explainer:eq:tilt]

    W(chi, z) = sum_q exp(i q . chi) K_q(z)

over integer transfer vectors ``q``. :class:`Kernel` stores that sum as a
dictionary keyed by ``q``. Every counting quantity is then an exact moment of
those blocks -- currents are first moments, noise involves second moments -- with
no counting field to differentiate numerically and no separate counting
assembly to keep in step with the physical one. The physical kernel is
``sum_q K_q``, which is not a second calculation but the same blocks added up,
so the two cannot drift apart.

``z`` enters only through ``dK_q/dz`` at ``z = 0``, which is all the pole
expansion of Sec. [explainer:sec:poleexpansion] needs; the derivatives are
analytic, never finite differences [explainer:eq:cohdz]. They are stored as
``dK_q/dzeta = -i dK_q/dz`` with ``zeta = i z``; the true ``dK_q/dz`` is
:data:`~qmeqng.observables.LAPLACE_ORIENTATION` times the stored array.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .system import Sectors

TransferVector = tuple[int, ...]

# Largest pair basis this package will build. Every kernel is a dense matrix on
# this basis, so the memory is 16 * size^2 bytes -- and the basis grows as
# binom(2n, n) same-charge pairs in the number of modes n, or 2^(2n - 1)
# same-parity pairs, which is brutal:
#
#     modes    states   charge pairs   dense kernel   parity pairs   dense kernel
#         4        16             70        0.00 GB            128        0.00 GB
#         6        64            924        0.01 GB           2048        0.07 GB
#         7       128           3432        0.19 GB           8192        1.07 GB
#         8       256          12870        2.65 GB          32768       17.18 GB
#         9       512          48620       37.82 GB         131072      274.88 GB
#
# So seven modes is comfortable with charge sectors and six with parity
# sectors. The ceiling is here so that crossing it raises instead of inviting
# the OOM killer to end the process with no diagnosis. Raise it deliberately if
# you have the memory.
MAX_BASIS_SIZE = 6000


class BasisTooLargeError(ValueError):
    """Raised when the pair basis would need more memory than is sensible."""


# ``slots`` is deliberately off on both dataclasses here: they cache derived
# arrays with ``functools.cached_property``, which needs a ``__dict__``.
@dataclass(frozen=True)
class PairBasis:
    """Same-sector density-matrix elements, populations first.

    Attributes
    ----------
    pairs
        ``(n_pairs, 2)`` state indices. ``pairs[:n_populations]`` are the
        diagonal entries ``(a, a)`` in state order; the rest are the ordered
        off-diagonal pairs, so ``(a, b)`` and ``(b, a)`` are both present.
    n_populations
        Number of states, hence the size of the ``d`` block.

    Both members of each Hermitian pair are stored. That is a 2x redundancy in
    memory and none in cost -- the linear algebra here is microseconds against
    seconds of integrals -- and it buys two things: every block formula is
    written once with no stored-orientation convention to violate, and
    ``rho[b, a] == conj(rho[a, b])`` becomes an assertion the solver can make
    on its own output.
    """

    pairs: np.ndarray
    n_populations: int

    @classmethod
    def from_charges(cls, charges: np.ndarray) -> PairBasis:
        """The layout of a number-conserving system: same-charge pairs.

        Parameters
        ----------
        charges
            ``(n_states,)``; the particle number of each eigenstate.

        Returns
        -------
        PairBasis
            Populations first, then the same-charge coherences.

        Raises
        ------
        BasisTooLargeError
            If the pair basis would exceed the size this package will build.
        """
        return cls.from_sectors(Sectors("charge", np.asarray(charges, dtype=int)))

    @classmethod
    def from_sectors(cls, sectors: Sectors) -> PairBasis:
        """Build the layout: every pair of states within one sector.

        Parameters
        ----------
        sectors
            The sector of each eigenstate, as
            :attr:`~qmeqng.system.System.sectors` gives it.

        Returns
        -------
        PairBasis
            Populations first, then the same-sector coherences.

        Raises
        ------
        BasisTooLargeError
            If the pair basis would exceed the size this package will build.
        """
        labels = np.asarray(sectors.labels, dtype=int)
        n_states = labels.size
        diagonal = [(state, state) for state in range(n_states)]
        off_diagonal = [
            (first, second)
            for first in range(n_states)
            for second in range(n_states)
            if first != second and labels[first] == labels[second]
        ]
        size = len(diagonal) + len(off_diagonal)
        if size > MAX_BASIS_SIZE:
            growth = "binom(2n, n)" if sectors.symmetry == "charge" else "2^(2n - 1)"
            raise BasisTooLargeError(
                f"{n_states} states give {size} same-{sectors.symmetry} pairs, "
                f"so each kernel would be {16 * size**2 / 1e9:.1f} GB. The limit "
                f"is {MAX_BASIS_SIZE} pairs; see MAX_BASIS_SIZE in qmeqng.kernel "
                "for the size table and raise it if you have the memory. The "
                f"basis grows as {growth} in the number of modes, so this is a "
                "wall and not a slope."
            )
        return cls(
            pairs=np.array(diagonal + off_diagonal, dtype=int).reshape(-1, 2),
            n_populations=n_states,
        )

    @property
    def size(self) -> int:
        """Number of entries in the layout.

        Returns
        -------
        int
            Populations plus retained coherences.
        """
        return int(self.pairs.shape[0])

    @property
    def n_coherences(self) -> int:
        """Number of coherence entries.

        Returns
        -------
        int
            ``size - n_populations``.
        """
        return self.size - self.n_populations

    @property
    def populations(self) -> slice:
        """The ``d`` block: a slice, because populations come first.

        Returns
        -------
        slice
            The leading block of the layout.
        """
        return slice(0, self.n_populations)

    @property
    def coherences(self) -> slice:
        """The ``n`` block.

        Returns
        -------
        slice
            The trailing block of the layout.
        """
        return slice(self.n_populations, self.size)

    @cached_property
    def index(self) -> dict[tuple[int, int], int]:
        """``(a, b) -> position``.

        Returns
        -------
        dict
            ``(ket, bra)`` state-index pair to its position in the layout.
        """
        return {
            (int(first), int(second)): position
            for position, (first, second) in enumerate(self.pairs)
        }

    @cached_property
    def conjugate_permutation(self) -> np.ndarray:
        """Position of ``(b, a)`` for the pair at each position.

        ``rho[perm] == conj(rho)`` for any Hermitian density matrix in this
        layout, which is how Hermiticity is asserted without unpacking.

        Returns
        -------
        numpy.ndarray
            Integer, ``(size,)``.
        """
        lookup = self.index
        return np.array(
            [lookup[(int(second), int(first))] for first, second in self.pairs],
            dtype=int,
        )

    def free_liouvillian(self, energies: np.ndarray) -> np.ndarray:
        """``L_0`` on this basis: the diagonal ``-i (E_a - E_b)``.

        The kernels in this package assemble the **self-energy** ``Sigma(z)``,
        not the generator. The generator is ``L_0 + Sigma``, and on the pair
        basis ``L_0 rho = -i [H, rho]`` is diagonal with entries
        ``-i (E_a - E_b)`` [explainer:eq:L0]. It vanishes identically on the
        population block, which is why a population-only solver can forget it
        and why forgetting it in the presence of coherences is a mistake that
        shows up as a stationary state independent of the coupling: ``Sigma``
        alone is homogeneous of degree one in ``Gamma``, so its null space does
        not move, whereas the physical coherences are suppressed as
        ``Gamma / dE`` by exactly this term.

        Its inverse on the coherence block is the bare resolvent that the exact
        elimination uses, ``[z - L_0]^-1 -> -i / (E_a - E_b)`` as ``z -> 0``
        [explainer:eq:bareres].

        Parameters
        ----------
        energies
            ``(n_states,)``; the eigenenergies.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, size)``, diagonal on this basis.
        """
        energies = np.asarray(energies, dtype=float)
        gaps = energies[self.pairs[:, 0]] - energies[self.pairs[:, 1]]
        return np.diag(-1j * gaps)

    def superoperator(
        self,
        left: np.ndarray,
        right: np.ndarray,
        columns: np.ndarray | slice | None = None,
    ) -> np.ndarray:
        """Matrix of ``rho -> left @ rho @ right`` on this basis.

        ``(L rho R)_{b1 b2} = sum L_{b1 a1} rho_{a1 a2} R_{a2 b2}``, so the
        matrix element from pair ``(a1, a2)`` to pair ``(b1, b2)`` is
        ``L[b1, a1] * R[a2, b2]``. Written as one outer product rather than a
        loop, which is both shorter and the only form that vectorises.

        ``columns`` restricts the result to those source pairs, giving a
        ``(size, len(columns))`` slice of the same matrix. A caller that is
        going to overwrite the other columns should not pay for them: the
        basis grows as ``binom(2n, n)`` and this product is its square.

        Parameters
        ----------
        left, right
            ``(n_states, n_states)``; the two multiplying matrices.
        columns
            Which columns to build, as a slice or an index array. ``None`` builds
            all of them.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, n_columns)``.
        """
        source = self.pairs if columns is None else self.pairs[columns]
        rows_left = self.pairs[:, 0][:, None]
        rows_right = self.pairs[:, 1][:, None]
        columns_left = source[:, 0][None, :]
        columns_right = source[:, 1][None, :]
        return left[rows_left, columns_left] * right[columns_right, rows_right]

    def left_multiply(
        self, matrix: np.ndarray, columns: np.ndarray | slice | None = None
    ) -> np.ndarray:
        """Matrix of ``rho -> matrix @ rho``.

        Parameters
        ----------
        matrix
            ``(n_states, n_states)``.
        columns
            Which columns to build; ``None`` builds all of them.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, n_columns)``.
        """
        return self.superoperator(
            matrix, np.eye(matrix.shape[0], dtype=complex), columns
        )

    def right_multiply(
        self, matrix: np.ndarray, columns: np.ndarray | slice | None = None
    ) -> np.ndarray:
        """Matrix of ``rho -> rho @ matrix``.

        Parameters
        ----------
        matrix
            ``(n_states, n_states)``.
        columns
            Which columns to build; ``None`` builds all of them.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, n_columns)``.
        """
        return self.superoperator(
            np.eye(matrix.shape[0], dtype=complex), matrix, columns
        )

    def pack(self, density: np.ndarray) -> np.ndarray:
        """Read a density matrix into this layout.

        Parameters
        ----------
        density
            ``(n_states, n_states)``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size,)``. Entries this layout does not carry are dropped.
        """
        return density[self.pairs[:, 0], self.pairs[:, 1]]

    def unpack(self, vector: np.ndarray, n_states: int) -> np.ndarray:
        """Write a vector in this layout back into a density matrix.

        Parameters
        ----------
        vector
            ``(size,)``.
        n_states
            The dimension to write back into.

        Returns
        -------
        numpy.ndarray
            Complex, ``(n_states, n_states)``; positions absent from the layout are
            left at zero.
        """
        density = np.zeros((n_states, n_states), dtype=complex)
        density[self.pairs[:, 0], self.pairs[:, 1]] = vector
        return density


@dataclass(frozen=True)
class EnergyMoments:
    """The device-energy counting field of a kernel, to second order.

    Counting the device energy a channel delivers tilts each of its vertices by
    ``exp(i lambda dE_v / 2)``, with ``dE_v`` the eigenenergy change of the
    index that vertex moves [explainer:eq:deviceenergytilt]. The phase of a
    diagram in channel ``c`` is therefore ``phi_c``, half the sum of its
    channel-``c`` vertices' ``dE_v``, and these arrays are the kernel weighted
    by it -- the counted analogue of the transfer blocks, which weight by
    ``q`` instead. No integration variable enters, so none of them carries a
    bandwidth.

    Attributes
    ----------
    first
        ``(n_channels, size, size)``: ``sum phi_c K``.
    first_dz
        ``(n_channels, size, size)``: ``sum phi_c dK/dzeta``, the stored
        orientation ``-i d/dz``.
    charge_energy
        ``(n_channels, n_channels, size, size)``: ``[c, c'] = sum q_c phi_c' K``.
    second
        ``(n_channels, n_channels, size, size)``: ``sum phi_c phi_c' K``.
    contact_dz_trace
        Optional ``(n_channels, size)`` traced contact first-moment derivative,
        in the same stored orientation as ``first_dz``. Only its trace is
        needed for the second cumulant; it is not a full superoperator.
    """

    first: np.ndarray
    first_dz: np.ndarray
    charge_energy: np.ndarray
    second: np.ndarray
    contact_dz_trace: np.ndarray | None = None

    @classmethod
    def zeros(cls, n_channels: int, size: int) -> EnergyMoments:
        """Empty moments on a basis of ``size``.

        Parameters
        ----------
        n_channels, size
            The shape.

        Returns
        -------
        EnergyMoments
            All zero.
        """
        first = np.zeros((n_channels, size, size), dtype=complex)
        second = np.zeros((n_channels, n_channels, size, size), dtype=complex)
        return cls(first, first.copy(), second, second.copy())

    def __add__(self, other: EnergyMoments) -> EnergyMoments:
        contact = self.contact_dz_trace
        if other.contact_dz_trace is not None:
            contact = (
                other.contact_dz_trace.copy()
                if contact is None
                else contact + other.contact_dz_trace
            )
        elif contact is not None:
            contact = contact.copy()
        return EnergyMoments(
            self.first + other.first,
            self.first_dz + other.first_dz,
            self.charge_energy + other.charge_energy,
            self.second + other.second,
            contact,
        )

    def scaled(self, factor: float) -> EnergyMoments:
        """Every moment multiplied by ``factor``.

        Parameters
        ----------
        factor
            The multiplier.

        Returns
        -------
        EnergyMoments
            A new set of moments.
        """
        return EnergyMoments(
            factor * self.first,
            factor * self.first_dz,
            factor * self.charge_energy,
            factor * self.second,
            None if self.contact_dz_trace is None else factor * self.contact_dz_trace,
        )

    def restricted(self, positions: np.ndarray) -> EnergyMoments:
        """The retained-by-retained block of every moment.

        Parameters
        ----------
        positions
            Basis positions to keep.

        Returns
        -------
        EnergyMoments
            Copies on the smaller basis.
        """
        inner = np.ix_(positions, positions)
        return EnergyMoments(
            self.first[:, inner[0], inner[1]],
            self.first_dz[:, inner[0], inner[1]],
            self.charge_energy[:, :, inner[0], inner[1]],
            self.second[:, :, inner[0], inner[1]],
            None
            if self.contact_dz_trace is None
            else self.contact_dz_trace[:, positions].copy(),
        )


@dataclass(frozen=True)
class Kernel:
    """A memory kernel resolved by how many electrons each channel transferred.

    Attributes
    ----------
    basis
        The pair layout the matrices are written on.
    blocks
        ``{q: K_q}`` at ``z = 0``, with ``q`` an integer transfer per channel.
        Absent keys are zero blocks. ``q = (0, 0, ...)`` holds everything that
        transfers nothing, which is where the anticommutator halves live.
    derivatives
        ``{q: dK_q/dzeta}`` at ``z = 0``, same keys: the stored orientation
        ``-i dK_q/dz``, ``zeta = i z``.
    n_channels
        Length of every transfer vector.
    lead_blocks
        Optional ``(n_channels, size, size)`` decomposition by the reservoir
        of the leftmost tunnelling vertex.  It is assembled only for the RTD2
        stationary energy current; counting statistics do not need it.
    energy_moments
        Optional :class:`EnergyMoments`: the device-energy counting field, for
        energy and heat noise. Assembled only when asked for.
    """

    basis: PairBasis
    blocks: Mapping[TransferVector, np.ndarray]
    derivatives: Mapping[TransferVector, np.ndarray]
    n_channels: int
    lead_blocks: np.ndarray | None = None
    energy_moments: EnergyMoments | None = None

    @classmethod
    def zeros(cls, basis: PairBasis, n_channels: int) -> Kernel:
        """An all-zero kernel on one basis.

        Parameters
        ----------
        basis
            The layout to build on.
        n_channels
            How many channels the transfer vectors count.

        Returns
        -------
        Kernel
            With no blocks and no derivatives.
        """
        return cls(basis=basis, blocks={}, derivatives={}, n_channels=n_channels)

    def __add__(self, other: Kernel) -> Kernel:
        if other.basis is not self.basis and other.basis.size != self.basis.size:
            raise ValueError("kernels are written on different bases")
        blocks = dict(self.blocks)
        derivatives = dict(self.derivatives)
        for transfer, block in other.blocks.items():
            blocks[transfer] = blocks.get(transfer, 0.0) + block
        for transfer, block in other.derivatives.items():
            derivatives[transfer] = derivatives.get(transfer, 0.0) + block
        lead_blocks = None
        if self.lead_blocks is not None and other.lead_blocks is not None:
            lead_blocks = self.lead_blocks + other.lead_blocks
        energy_moments = None
        if self.energy_moments is not None and other.energy_moments is not None:
            energy_moments = self.energy_moments + other.energy_moments
        return Kernel(
            basis=self.basis,
            blocks=blocks,
            derivatives=derivatives,
            n_channels=self.n_channels,
            lead_blocks=lead_blocks,
            energy_moments=energy_moments,
        )

    def scaled(self, factor: float) -> Kernel:
        """Every block and derivative multiplied by ``factor``.

        A kernel assembled from diagrams of one order in the lead coupling is
        homogeneous in that coupling, so a sweep over coupling strengths can
        build it once and rescale rather than rebuild
        [:func:`~qmeqng.sweep.solve_coupling_sweep`]. The factor multiplies the
        blocks and their Laplace derivatives alike, because ``z`` is not a
        coupling and differentiating commutes with the rescaling.

        Every field that is proportional to the coupling is carried across:
        the blocks, their derivatives, the lead decomposition and the energy
        moments. A field added to this class has to be listed here too, or the
        rescaled kernel leaves it at its default.

        Parameters
        ----------
        factor
            The multiplier.

        Returns
        -------
        Kernel
            A new kernel on the same basis; this one is unchanged.
        """
        return Kernel(
            basis=self.basis,
            blocks={q: factor * block for q, block in self.blocks.items()},
            derivatives={q: factor * block for q, block in self.derivatives.items()},
            n_channels=self.n_channels,
            lead_blocks=(
                None if self.lead_blocks is None else factor * self.lead_blocks
            ),
            energy_moments=(
                None
                if self.energy_moments is None
                else self.energy_moments.scaled(factor)
            ),
        )

    @cached_property
    def total(self) -> np.ndarray:
        """``sum_q K_q``: the physical kernel, at zero counting field.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, size)``.
        """
        return self._weighted_sum(self.blocks, lambda transfer: 1.0)

    @cached_property
    def total_derivative(self) -> np.ndarray:
        """``sum_q dK_q/dzeta``, in the stored orientation ``-i d/dz``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, size)``; all zero for a memoryless generator.
        """
        return self._weighted_sum(self.derivatives, lambda transfer: 1.0)

    def _weighted_sum(
        self,
        source: Mapping[TransferVector, np.ndarray],
        weight: Callable[[TransferVector], complex],
    ) -> np.ndarray:
        """``sum_q weight(q) source[q]``, skipping the transfers weighted zero."""
        total = np.zeros((self.basis.size, self.basis.size), dtype=complex)
        for transfer, block in source.items():
            factor = weight(transfer)
            if factor != 0.0:
                total += factor * block
        return total

    def moment(self, weights: np.ndarray, *, derivative: bool = False) -> np.ndarray:
        """``sum_q (weights . q) K_q``: the first counting moment.

        With ``weights`` an indicator on one channel this is that channel's
        current kernel; with ``+-1/2`` on a spin pair it is the spin-current
        kernel. There is no privileged set of counted quantities
        [explainer:eq:kweight].

        Parameters
        ----------
        weights
            ``(n_channels,)``; the channel weighting of the counted quantity.
        derivative
            Take the moment of the stored ``dK_q/dzeta`` instead of of ``K_q``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, size)``.
        """
        source = self.derivatives if derivative else self.blocks
        return self._weighted_sum(
            source, lambda transfer: float(np.dot(weights, transfer))
        )

    def unsigned_moment(self, weights: np.ndarray) -> np.ndarray:
        """``sum_q (weights . |q|) K_q``: the energy-counting selector.

        Energy counting weights a transfer by the energy it carried, and that
        weight already reverses when the initial and final states are exchanged
        [explainer:eq:heatfirstweight]. The charge weight is a constant
        ``+-1``, so it has to carry the direction itself; signing the blocks
        here as well would count the direction twice, and the result would not
        be conserved. Hence ``|q|``: this selects the transfers that used the
        weighted channels, without orienting them.

        Parameters
        ----------
        weights
            ``(n_channels,)``; the channel weighting of the counted quantity.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, size)``.
        """
        return self._weighted_sum(
            self.blocks, lambda transfer: float(np.dot(weights, np.abs(transfer)))
        )

    def second_moment(
        self, left_weights: np.ndarray, right_weights: np.ndarray
    ) -> np.ndarray:
        """``sum_q (u . q)(v . q) K_q``: the second counting moment.

        Parameters
        ----------
        left_weights, right_weights
            ``(n_channels,)`` each; the two counted quantities.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, size)``.
        """
        return self._weighted_sum(
            self.blocks,
            lambda transfer: (
                float(np.dot(left_weights, transfer))
                * float(np.dot(right_weights, transfer))
            ),
        )

    def tilted(self, chi: np.ndarray, *, derivative: bool = False) -> np.ndarray:
        """``sum_q exp(i q . chi) K_q``: the tilted kernel at a counting field.

        :func:`qmeqng.observables.counting_cumulants` takes cumulants of any
        order from its leading eigenvalue; the second-cumulant formula of
        :func:`qmeqng.observables.cumulants` takes exact moments instead.

        Parameters
        ----------
        chi
            ``(n_channels,)``; the counting field. Complex values are
            allowed, which is what a Cauchy extraction needs.
        derivative
            Tilt the stored ``dK_q/dzeta = -i dK_q/dz`` instead.

        Returns
        -------
        numpy.ndarray
            Complex, ``(size, size)``.
        """
        source = self.derivatives if derivative else self.blocks
        chi = np.asarray(chi)
        return self._weighted_sum(
            source, lambda transfer: complex(np.exp(1j * np.dot(chi, transfer)))
        )

    def transfers(self) -> tuple[TransferVector, ...]:
        """Every transfer vector that carries a block, sorted.

        Returns
        -------
        tuple
            The keys of :attr:`blocks`, as tuples of integers. A block stored
            under a key may still be zero.
        """
        return tuple(sorted(self.blocks))
