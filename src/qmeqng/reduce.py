"""Eliminating coherences: one block set, three reductions, no new physics.

Blocks are physics; elimination is linear algebra. This module does only the
linear algebra, and it does it to whatever block set it is handed, so no block
is ever obtainable *only* as a by-product of eliminating something else.

## The exact statement

Split the pair basis into a retained set ``R`` and an eliminated set ``E``. The
Nakajima--Zwanzig reduction of the generator ``G = L_0 + Sigma`` onto ``R`` is
the Schur complement [explainer:eq:Kexact]

    G_eff = G_RR - G_RE (G_EE)^-1 G_ER

**Schur complements compose** (the quotient property): eliminating one subset
and then another gives the same result as eliminating both at once. So the exact
reduction does not depend on the partition, and the retained *block set* -- not
the partition -- is the physical content [explainer:sec:partial]. The threshold
below is therefore a convergence parameter, not a convention: raise it until the
answer stops moving, and test that it does.

## The three modes, and why they differ at all

If the reduction is partition independent, why offer a choice? Because the
truncation is not. At order 2 the resolvent of an *eliminated* coherence is
taken bare, ``(G_EE)^-1 -> (L_0)^-1 = i / (E_a - E_b)``: the self-energy inside
it would contribute at ``Gamma^3`` and is dropped for order consistency
[explainer:eq:K2]. That approximation is excellent when ``|E_a - E_b| >> Gamma``
and *divergent* when the pair is quasi-degenerate, since ``1 / (E_a - E_b)``
grows without bound while the true resolvent saturates at ``1 / Gamma``.

A retained coherence keeps its self-energy, because it stays in the linear
system that gets solved. So:

| mode | meaning | valid when |
|---|---|---|
| ``"eliminate"`` | populations only, bare resolvents | every splitting >> Gamma |
| ``"auto"`` | retain the quasi-degenerate pairs | always |
| ``"keep"`` | retain every same-sector coherence | always, at more cost |

``"auto"`` retains the pair ``(a, b)`` when

    |E_a - E_b| < threshold * max[(Gamma_a + Gamma_b) / 2, C_ab]

with ``Gamma_a`` the total escape rate of state ``a``, read off the diagonal of
the population block, and ``C_ab`` the coupling scale of the coherence: the
largest entry in its row and column of the first-order kernel
(:func:`coupling_scale`) -- local, physical scales rather than a global one.

The escape rates alone are not enough. The bare resolvent drops *everything*
the coherence couples to, and two parts of that can be large while the
first-order escape rates are exponentially small, as they are for a singly
occupied doublet in a Coulomb valley:

* the principal-value part of the first-order kernel, which acts on the pair as
  a Lamb-shift field and rotates it into the populations at a rate of order
  ``Gamma`` [explainer:sec:threelamb]. ``C_ab`` carries it.
* the second-order escape rates, i.e. cotunneling. They are the only scale left
  where the first-order field vanishes, as it does at the particle--hole point
  of an Anderson dot. The second-order population block supplies them, so the
  caller adds them to ``Gamma_a`` once that block exists and re-partitions if
  the retained set grows.

Judging the splitting against the escape rates alone there eliminates the
pair with a resolvent ``1 / (E_a - E_b)`` that the true one, saturated by the
field or by cotunneling, never reaches. The answer then does not depend on the
splitting at all, and it is wrong by the full coherent contribution.

At ``threshold = 0`` nothing is retained and ``"auto"`` reduces to
``"eliminate"`` exactly; as the threshold grows it approaches ``"keep"``. Away
from degeneracy all three agree, which is the acceptance test in
``tests/test_reduce.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernel import EnergyMoments, Kernel, PairBasis

ELIMINATE = "eliminate"
AUTO = "auto"
KEEP = "keep"
MODES = (ELIMINATE, AUTO, KEEP)

# Default retention window, in units of the mean escape rate of the two states.
# Chosen so that a splitting of five broadenings is already eliminated: there
# the bare resolvent is accurate to a few percent of a term that is itself a
# correction, and the test that the answer does not move confirms it.
DEFAULT_THRESHOLD = 5.0

# A splitting below this fraction of the energy scale cannot be eliminated at
# all: the bare resolvent is 1/dE, so the reduction diverges rather than merely
# losing accuracy. Reaching it means the partition was wrong, and the fix is to
# retain that pair -- which is what AUTO does -- not to regularise the division.
MIN_SPLITTING_FRACTION = 1.0e-9


class ReductionError(ValueError):
    """Raised for a partition or a mode that cannot be used."""


@dataclass(frozen=True)
class Reduction:
    """A reduced generator together with the partition that produced it.

    Attributes
    ----------
    generator
        The Schur complement, square on the retained set, from
        :func:`reduce_generator`. :func:`reduce_kernel` leaves it at zero: its
        result is the reduced :class:`~qmeqng.kernel.Kernel`, and this object
        records only the partition.
    retained
        Positions in the pair basis that survive, populations first.
    eliminated
        The positions that were removed.
    basis
        The full pair basis the reduction came from.
    """

    generator: np.ndarray
    retained: np.ndarray
    eliminated: np.ndarray
    basis: PairBasis

    @property
    def n_retained_coherences(self) -> int:
        """How many coherences survived the partition.

        Returns
        -------
        int
            Retained positions beyond the populations.
        """
        return int(self.retained.size - self.basis.n_populations)

    def expand(self, vector: np.ndarray) -> np.ndarray:
        """Place a solution on the retained set back into the full basis.

        The eliminated entries are left at zero. Recovering their values needs
        :func:`eliminated_coherences`, which requires the source blocks.

        Parameters
        ----------
        vector
            ``(n_retained,)``; a solution on the retained set.

        Returns
        -------
        numpy.ndarray
            Complex, ``(basis.size,)``, with the eliminated entries at zero.
        """
        full = np.zeros(self.basis.size, dtype=complex)
        full[self.retained] = vector
        return full


def escape_rates(population_block: np.ndarray) -> np.ndarray:
    """``Gamma_a``: the total first-order rate out of each state.

    Read off the diagonal of the population block, where trace preservation put
    minus the sum of the outgoing rates [explainer:eq:W1].

    Parameters
    ----------
    population_block
        ``(n_populations, n_populations)``; the ``dd`` block of a first-order
        kernel.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_populations,)``, non-negative.
    """
    return -np.real(np.diag(population_block))


def coupling_scale(kernel: np.ndarray) -> np.ndarray:
    """``C``: the largest entry in each position's row and column of a kernel.

    For a coherence, this is how strongly the kernel couples it to anything,
    itself included: its decay, the principal-value shift of its splitting, and
    the field that rotates it into the populations. The bare resolvent of an
    eliminated coherence drops all of them, so its splitting has to be large
    against this, not only against the escape rates.

    Parameters
    ----------
    kernel
        ``(size, size)``; a kernel on the full pair basis, without ``L_0``.

    Returns
    -------
    numpy.ndarray
        Real, ``(size,)``, non-negative.
    """
    magnitude = np.abs(kernel)
    return np.maximum(magnitude.max(axis=0), magnitude.max(axis=1))


def retention_mask(
    basis: PairBasis,
    energies: np.ndarray,
    rates: np.ndarray,
    *,
    mode: str = ELIMINATE,
    threshold: float = DEFAULT_THRESHOLD,
    coupling: np.ndarray | None = None,
) -> np.ndarray:
    """Which basis positions to retain. Populations are always retained.

    Parameters
    ----------
    basis
        The full pair basis.
    energies
        ``(n_states,)``; the eigenenergies.
    rates
        ``(n_populations,)``; the escape rates, which set the broadening.
    mode
        ``KEEP``, ``ELIMINATE`` or ``AUTO``. ``AUTO`` retains a coherence whose
        splitting is not large against the broadening.
    threshold
        The splitting-over-broadening ratio ``AUTO`` compares against.
    coupling
        ``(basis.size,)``; :func:`coupling_scale` of the first-order kernel.
        A coherence's broadening is the larger of this and its mean escape
        rate. ``None`` uses the escape rates alone.

    Returns
    -------
    numpy.ndarray
        Boolean, ``(basis.size,)``, true on the retained positions.
    """
    if mode not in MODES:
        raise ReductionError(f"unknown mode {mode!r}; expected one of {MODES}")
    keep = np.zeros(basis.size, dtype=bool)
    keep[basis.populations] = True
    if mode == ELIMINATE:
        return keep
    if mode == KEEP:
        keep[:] = True
        return keep

    if threshold < 0.0:
        raise ReductionError("the retention threshold cannot be negative")
    pairs = basis.pairs[basis.n_populations :]
    splitting = np.abs(energies[pairs[:, 0]] - energies[pairs[:, 1]])
    broadening = 0.5 * (rates[pairs[:, 0]] + rates[pairs[:, 1]])
    if coupling is not None:
        broadening = np.maximum(broadening, coupling[basis.n_populations :])
    keep[basis.n_populations :] = splitting < threshold * broadening
    return keep


def reduce_generator(
    generator: np.ndarray,
    basis: PairBasis,
    energies: np.ndarray,
    keep: np.ndarray,
    *,
    bare_resolvent: bool = True,
) -> Reduction:
    """Schur-complement the generator onto the retained positions.

    Parameters
    ----------
    generator
        ``L_0 + Sigma`` on the full pair basis.
    keep
        Boolean mask of retained positions, from :func:`retention_mask`.
    bare_resolvent
        Use ``(L_0)^-1`` for the eliminated block rather than the full
        ``(G_EE)^-1``. True is the order-consistent choice at order 2, because
        the self-energy inside that resolvent contributes at ``Gamma^3``
        [explainer:eq:K2]. Setting it False is the exact reduction of the given
        blocks, which a test uses to confirm that the two agree away from
        degeneracy and to show which one degrades near it.

    Returns
    -------
    Reduction
        Its ``generator`` is complex and ``(n_retained, n_retained)``.
    """
    retained = np.flatnonzero(keep)
    eliminated = np.flatnonzero(~keep)
    if retained.size == 0:
        raise ReductionError("the retained set is empty")

    block = generator[np.ix_(retained, retained)]
    if eliminated.size == 0:
        return Reduction(
            generator=block,
            retained=retained,
            eliminated=eliminated,
            basis=basis,
        )

    coupling_out = generator[np.ix_(retained, eliminated)]
    coupling_in = generator[np.ix_(eliminated, retained)]

    if bare_resolvent:
        # [z - L_0]^-1 at z = 0 is -i/dE, and the Schur complement subtracts
        # (G_EE)^-1 = -[z - L_0]^-1, hence the sign flip here.
        resolved = (
            -bare_resolvent_diagonal(basis, energies, eliminated)[:, None] * coupling_in
        )
    else:
        resolved = np.linalg.solve(
            generator[np.ix_(eliminated, eliminated)], coupling_in
        )

    return Reduction(
        generator=block - coupling_out @ resolved,
        retained=retained,
        eliminated=eliminated,
        basis=basis,
    )


def bare_resolvent_diagonal(
    basis: PairBasis, energies: np.ndarray, positions: np.ndarray
) -> np.ndarray:
    """``[z - L_0]^-1`` at ``z = 0`` on the given positions: ``-i / dE``.

    The Nakajima--Zwanzig resolvent of the eliminated block, with the
    self-energy dropped as ``Gamma^3`` [explainer:eq:bareres]. Returned as a
    diagonal because ``L_0`` is diagonal on the pair basis, which is the whole
    reason a coherence can be eliminated in closed form at all.

    Raises rather than regularising when a pair is too degenerate to eliminate.
    Clamping the splitting would return a large finite number in place of a
    divergence, which is worse than failing: the answer would look like an
    answer. The fix is to retain that pair.

    Parameters
    ----------
    basis
        The full pair basis.
    energies
        ``(n_states,)``; the eigenenergies.
    positions
        The eliminated positions to build the resolvent on.

    Returns
    -------
    numpy.ndarray
        Complex, ``(len(positions),)`` -- the diagonal only.

    Raises
    ------
    ReductionError
        If an eliminated position has no splitting to divide by, which is the
        degenerate case the reduction cannot handle.
    """
    pairs = basis.pairs[positions]
    splitting = energies[pairs[:, 0]] - energies[pairs[:, 1]]
    scale = max(float(np.ptp(energies)), float(np.finfo(float).tiny))
    unresolved = np.abs(splitting) < MIN_SPLITTING_FRACTION * scale
    if unresolved.any():
        offenders = pairs[unresolved][:3].tolist()
        raise ReductionError(
            f"{int(unresolved.sum())} coherence(s) are too degenerate to "
            f"eliminate -- e.g. the pairs {offenders}, split by "
            f"{np.abs(splitting[unresolved]).max():.3e} against an energy scale "
            f"of {scale:.3e}. The bare resolvent is 1/dE, so eliminating them "
            "diverges. Use coherences='auto' (the default), which retains "
            "exactly these, or 'keep'."
        )
    return -1j / splitting


def _reduce_energy_moments(
    moments: EnergyMoments,
    kernel: Kernel,
    resolvent: np.ndarray,
    resolvent_dz: np.ndarray,
    out: tuple[np.ndarray, ...],
    back: tuple[np.ndarray, ...],
) -> None:
    """Fold the eliminated block into the device-energy moments, in place.

    A path that leaves the retained set with phase ``phi_1`` and returns with
    ``phi_2`` is the product of its two halves and carries ``phi_1 + phi_2``,
    as its transfer carries ``q_1 + q_2``. So each moment of the Schur
    complement ``K_ii + K_io R K_oi`` is the moment of that product:
    ``phi`` on either half for the first moment, and for the second the two
    squares plus the cross term, twice, between one half's weight and the
    other's.
    """
    full = kernel.energy_moments
    if full is None:
        raise ValueError("the kernel carries no energy moments to reduce")
    total = kernel.total
    total_dz = kernel.total_derivative
    identity = np.eye(kernel.n_channels)
    charge = [kernel.moment(identity[c]) for c in range(kernel.n_channels)]

    def fold(left, right):
        return (left[out] * resolvent) @ right[back]

    for c in range(kernel.n_channels):
        moments.first[c] += fold(full.first[c], total) + fold(total, full.first[c])
        moments.first_dz[c] += (
            fold(full.first_dz[c], total)
            + fold(full.first[c], total_dz)
            + fold(total_dz, full.first[c])
            + fold(total, full.first_dz[c])
            + (full.first[c][out] * resolvent_dz) @ total[back]
            + (total[out] * resolvent_dz) @ full.first[c][back]
        )
        for other in range(kernel.n_channels):
            moments.charge_energy[other, c] += (
                fold(full.charge_energy[other, c], total)
                + fold(total, full.charge_energy[other, c])
                + fold(charge[other], full.first[c])
                + fold(full.first[c], charge[other])
            )
            moments.second[c, other] += (
                fold(full.second[c, other], total)
                + fold(total, full.second[c, other])
                + fold(full.first[c], full.first[other])
                + fold(full.first[other], full.first[c])
            )


def reduce_kernel(
    kernel: Kernel,
    energies: np.ndarray,
    keep: np.ndarray,
    *,
    include_coupling: bool = True,
) -> tuple[Kernel, Reduction]:
    """Reduce a transfer-resolved kernel onto the retained positions.

    The eliminated resolvent is bare, hence free of any counting field, so the
    reduction is *exact* on the transfer decomposition: a path that leaves the
    retained set carrying ``q1`` and returns carrying ``q2`` contributes to the
    block of ``q1 + q2``. The reduced object is therefore another
    :class:`~qmeqng.kernel.Kernel` and every cumulant formula applies to it
    unchanged, with no separate reduced-counting assembly to keep in step.

    ``include_coupling=False`` drops the correction entirely. That is the right
    thing at order 1, where the coupling term is ``Gamma^2`` and so beyond the
    truncation [explainer:eq:K2] -- keeping it there would be a different
    approximation (nonsecular Redfield), which this package reaches by retaining
    the coherences instead of eliminating them.

    Parameters
    ----------
    kernel
        The transfer-resolved kernel to reduce.
    energies
        ``(n_states,)``; the eigenenergies.
    keep
        Boolean, ``(basis.size,)``; the retention mask.
    include_coupling
        Fold the eliminated block back in through a Schur complement. At first
        order the coupling term is ``Gamma^2`` and beyond the truncation, so
        eliminating there means dropping rather than complementing.

    Returns
    -------
    tuple
        ``(reduced_kernel, reduction)``.
    """
    basis = kernel.basis
    retained = np.flatnonzero(keep)
    eliminated = np.flatnonzero(~keep)
    reduction = Reduction(
        generator=np.zeros((retained.size, retained.size), dtype=complex),
        retained=retained,
        eliminated=eliminated,
        basis=basis,
    )

    inner = np.ix_(retained, retained)
    blocks = {
        transfer: block[inner].copy() for transfer, block in kernel.blocks.items()
    }
    derivatives = {
        transfer: block[inner].copy() for transfer, block in kernel.derivatives.items()
    }
    source_lead_blocks = kernel.lead_blocks
    lead_blocks = (
        None
        if source_lead_blocks is None
        else source_lead_blocks[:, retained][:, :, retained].copy()
    )
    moments = (
        None
        if kernel.energy_moments is None
        else kernel.energy_moments.restricted(retained)
    )

    if include_coupling and eliminated.size:
        resolvent = bare_resolvent_diagonal(basis, energies, eliminated)
        # d/dz of [z - L_0]^-1 is -[z - L_0]^-2, since L_0 carries no z. The
        # blocks store dK/dz divided by LAPLACE_ORIENTATION (= 1j), and the
        # resolvent's derivative is stored the same way, -resolvent^2 / 1j, so
        # that the three terms of the product rule share one orientation.
        resolvent_dz = 1j * resolvent**2
        out = np.ix_(retained, eliminated)
        back = np.ix_(eliminated, retained)
        # Each path R <- E <- R is K_left[out] [z - L_0]^-1 K_right[back], and
        # its z-derivative follows the product rule over the three factors.
        for left_transfer, left in kernel.blocks.items():
            left_resolved = left[out] * resolvent
            left_resolved_dz = left[out] * resolvent_dz
            left_dz = kernel.derivatives.get(left_transfer)
            if left_dz is not None:
                left_resolved_dz = left_resolved_dz + left_dz[out] * resolvent
            for right_transfer, right in kernel.blocks.items():
                key = tuple(a + b for a, b in zip(left_transfer, right_transfer))
                right_back = right[back]
                blocks[key] = blocks.get(key, 0.0) + left_resolved @ right_back
                term = left_resolved_dz @ right_back
                right_dz = kernel.derivatives.get(right_transfer)
                if right_dz is not None:
                    term = term + left_resolved @ right_dz[back]
                derivatives[key] = derivatives.get(key, 0.0) + term

        if source_lead_blocks is not None and lead_blocks is not None:
            # W_alpha is assigned by the leftmost vertex. In the Schur path
            # that is the retained<-eliminated block; the returning block is
            # summed over all reservoirs. Thus this is the same reduction as
            # the stationary kernel, not a separate current approximation.
            right_total = kernel.total[back]
            for channel in range(kernel.n_channels):
                left = source_lead_blocks[channel][out]
                lead_blocks[channel] += (left * resolvent) @ right_total

        if moments is not None:
            _reduce_energy_moments(
                moments,
                kernel,
                resolvent,
                resolvent_dz,
                out,
                back,
            )

    reduced_basis = PairBasis(
        pairs=basis.pairs[retained], n_populations=basis.n_populations
    )
    reduced = Kernel(
        basis=reduced_basis,
        blocks=blocks,
        derivatives=derivatives,
        n_channels=kernel.n_channels,
        lead_blocks=lead_blocks,
        energy_moments=moments,
    )
    return reduced, reduction


def eliminated_coherences(
    reduction: Reduction,
    generator: np.ndarray,
    retained_state: np.ndarray,
    energies: np.ndarray,
    *,
    bare_resolvent: bool = True,
) -> np.ndarray:
    """Recover the eliminated coherences from the retained solution.

    ``rho_E = -(G_EE)^-1 G_ER rho_R`` [explainer:eq:rhon]. Needed because the
    coherence-sensitive observables are exactly the ones that discriminate
    between methods, so a solver that eliminates a coherence still has to be
    able to say what its value was.

    Parameters
    ----------
    reduction
        The partition that produced ``retained_state``.
    generator
        The full generator the reduction came from.
    retained_state
        ``(n_retained,)``; the solved retained part.
    energies
        ``(n_states,)``; the eigenenergies.
    bare_resolvent
        Use the bare ``[z - L_0]^-1`` rather than the dressed one.

    Returns
    -------
    numpy.ndarray
        Complex, ``(n_eliminated,)``.
    """
    if reduction.eliminated.size == 0:
        return np.zeros(0, dtype=complex)
    coupling_in = generator[np.ix_(reduction.eliminated, reduction.retained)]
    source = coupling_in @ retained_state
    if bare_resolvent:
        # rho_E = -(G_EE)^-1 G_ER rho_R, and [z - L_0]^-1 = -(L_0)^-1 at z = 0.
        return (
            bare_resolvent_diagonal(reduction.basis, energies, reduction.eliminated)
            * source
        )
    return -np.linalg.solve(
        generator[np.ix_(reduction.eliminated, reduction.eliminated)], source
    )


def density_matrix(
    reduction: Reduction,
    generator: np.ndarray,
    retained_state: np.ndarray,
    energies: np.ndarray,
    n_states: int,
    *,
    bare_resolvent: bool = True,
    reconstruct: bool = True,
) -> np.ndarray:
    """The full density matrix, retained and eliminated parts together.

    ``reconstruct=False`` leaves the eliminated coherences at zero, which is
    what the order counting says they are when no elimination was performed:
    ``rho_n`` is retained through ``H_T^(2X-2)``, so at ``X = 1`` it vanishes
    identically [explainer:eq:K2]. Reconstructing it there would divide by a
    level splitting to produce a quantity the truncation sets to zero.

    Parameters
    ----------
    reduction
        The partition that produced ``retained_state``.
    generator
        The full generator the reduction came from.
    retained_state
        ``(n_retained,)``; the solved retained part.
    energies
        ``(n_states,)``; the eigenenergies.
    n_states
        The dimension to write back into.
    bare_resolvent
        Passed through to :func:`eliminated_coherences`.
    reconstruct
        Recover the eliminated coherences instead of leaving them at zero.

    Returns
    -------
    numpy.ndarray
        Complex, ``(n_states, n_states)``. Nothing symmetrises it: it is
        Hermitian to the extent that the generator preserves Hermiticity.
    """
    full = reduction.expand(retained_state)
    if reconstruct:
        full[reduction.eliminated] = eliminated_coherences(
            reduction,
            generator,
            retained_state,
            energies,
            bare_resolvent=bare_resolvent,
        )
    return reduction.basis.unpack(full, n_states)
