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
| ``"keep"`` | retain every same-charge coherence | always, at more cost |

``"auto"`` retains the pair ``(a, b)`` when

    |E_a - E_b| < threshold * (Gamma_a + Gamma_b) / 2

with ``Gamma_a`` the total first-order escape rate of state ``a``, read off the
diagonal of the population block -- a local, physical broadening rather than a
global scale. At ``threshold = 0`` nothing is retained and ``"auto"`` reduces to
``"eliminate"`` exactly; as the threshold grows it approaches ``"keep"``. Away
from degeneracy all three agree, which is the acceptance test in
``tests/test_reduce.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernel import Kernel, PairBasis

ELIMINATE = "eliminate"
AUTO = "auto"
KEEP = "keep"
MODES = (ELIMINATE, AUTO, KEEP)

# Default retention window, in units of the mean escape rate of the two states.
# Chosen so that a splitting of five broadenings is already eliminated: there
# the bare resolvent is accurate to a few percent of a term that is itself a
# correction, and the test that the answer does not move confirms it.
DEFAULT_THRESHOLD = 5.0

# A splitting below this, in units of the energy scale, cannot be inverted at
# all. It is only reached for pairs the retention rule keeps anyway, so it is a
# guard against a division, not a physical regularisation.
MIN_SPLITTING = 1.0e-300


class ReductionError(ValueError):
    """Raised for a partition or a mode that cannot be used."""


@dataclass(frozen=True)
class Reduction:
    """A reduced generator together with the partition that produced it.

    Attributes
    ----------
    generator
        The Schur complement, square on the retained set.
    retained
        Positions in the pair basis that survive, populations first.
    basis
        The full pair basis the reduction came from.
    eliminated
        The positions that were removed.
    """

    generator: np.ndarray
    retained: np.ndarray
    eliminated: np.ndarray
    basis: PairBasis

    @property
    def n_retained_coherences(self) -> int:
        return int(self.retained.size - self.basis.n_populations)

    def expand(self, vector: np.ndarray) -> np.ndarray:
        """Place a solution on the retained set back into the full basis.

        The eliminated entries are left at zero. Recovering their values needs
        :func:`eliminated_coherences`, which requires the source blocks.
        """
        full = np.zeros(self.basis.size, dtype=complex)
        full[self.retained] = vector
        return full


def escape_rates(population_block: np.ndarray) -> np.ndarray:
    """``Gamma_a``: the total first-order rate out of each state.

    Read off the diagonal of the population block, where trace preservation put
    minus the sum of the outgoing rates [explainer:eq:W1].
    """
    return -np.real(np.diag(population_block))


def retention_mask(
    basis: PairBasis,
    energies: np.ndarray,
    rates: np.ndarray,
    *,
    mode: str = ELIMINATE,
    threshold: float = DEFAULT_THRESHOLD,
) -> np.ndarray:
    """Which basis positions to retain. Populations are always retained."""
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
    pairs = basis.pairs[basis.n_populations:]
    splitting = np.abs(energies[pairs[:, 0]] - energies[pairs[:, 1]])
    broadening = 0.5 * (rates[pairs[:, 0]] + rates[pairs[:, 1]])
    keep[basis.n_populations:] = splitting < threshold * broadening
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
        pairs = basis.pairs[eliminated]
        splitting = energies[pairs[:, 0]] - energies[pairs[:, 1]]
        signed = np.where(
            np.abs(splitting) < MIN_SPLITTING,
            np.where(splitting < 0.0, -MIN_SPLITTING, MIN_SPLITTING),
            splitting,
        )
        # (L_0)^-1 on the pair (a, b) is 1 / (-i dE) = i / dE.
        resolved = (1j / signed)[:, None] * coupling_in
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
    """
    pairs = basis.pairs[positions]
    splitting = energies[pairs[:, 0]] - energies[pairs[:, 1]]
    signed = np.where(
        np.abs(splitting) < MIN_SPLITTING,
        np.where(splitting < 0.0, -MIN_SPLITTING, MIN_SPLITTING),
        splitting,
    )
    return -1j / signed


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
        transfer: block[inner].copy()
        for transfer, block in kernel.derivatives.items()
    }

    if include_coupling and eliminated.size:
        resolvent = bare_resolvent_diagonal(basis, energies, eliminated)
        # d/dz of [z - L_0]^-1 is -[z - L_0]^-2, since L_0 carries no z.
        resolvent_dz = -resolvent**2
        out = np.ix_(retained, eliminated)
        back = np.ix_(eliminated, retained)
        for left_transfer, left in kernel.blocks.items():
            left_out = left[out]
            left_out_dz = kernel.derivatives.get(left_transfer)
            for right_transfer, right in kernel.blocks.items():
                key = tuple(
                    a + b for a, b in zip(left_transfer, right_transfer)
                )
                right_back = right[back]
                blocks[key] = blocks.get(key, 0.0) + (
                    left_out * resolvent
                ) @ right_back
                term = (left_out * resolvent_dz) @ right_back
                if left_out_dz is not None:
                    term = term + (left_out_dz[out] * resolvent) @ right_back
                right_back_dz = kernel.derivatives.get(right_transfer)
                if right_back_dz is not None:
                    term = term + (left_out * resolvent) @ right_back_dz[back]
                derivatives[key] = derivatives.get(key, 0.0) + term

    reduced_basis = PairBasis(
        pairs=basis.pairs[retained], n_populations=basis.n_populations
    )
    reduced = Kernel(
        basis=reduced_basis,
        blocks=blocks,
        derivatives=derivatives,
        n_channels=kernel.n_channels,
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
    """
    if reduction.eliminated.size == 0:
        return np.zeros(0, dtype=complex)
    coupling_in = generator[np.ix_(reduction.eliminated, reduction.retained)]
    source = coupling_in @ retained_state
    if bare_resolvent:
        pairs = reduction.basis.pairs[reduction.eliminated]
        splitting = energies[pairs[:, 0]] - energies[pairs[:, 1]]
        signed = np.where(
            np.abs(splitting) < MIN_SPLITTING,
            np.where(splitting < 0.0, -MIN_SPLITTING, MIN_SPLITTING),
            splitting,
        )
        return -(1j / signed) * source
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
) -> np.ndarray:
    """The full density matrix, retained and eliminated parts together."""
    full = reduction.expand(retained_state)
    full[reduction.eliminated] = eliminated_coherences(
        reduction, generator, retained_state, energies,
        bare_resolvent=bare_resolvent,
    )
    return reduction.basis.unpack(full, n_states)
