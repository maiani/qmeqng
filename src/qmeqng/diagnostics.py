"""Whether a solved point is inside the domain its method was derived in.

Every method here is a weak-coupling expansion, and a truncated expansion does
not announce its own failure: it returns a density matrix with a negative
population, or a current that silently depends on a parameter the answer should
not depend on. The numbers stay plausible. This module computes the quantities
that *do* announce it, so a caller can ask rather than assume.

The screens below were assembled while generating a reference answer key, where
a point that could not be graded had to raise rather than be cached, and they
divide into two kinds that should not be confused:

**Identities.** Trace one, Hermiticity, a real non-negative spectrum, current
conservation, a symmetric positive-semidefinite covariance whose rows sum to
zero. These hold exactly for the true solution, so a violation is a defect --
either in this package or in the truncation, and the magnitude says which.
Roundoff is ``1e-15``; a truncation artefact is much larger and scales with the
coupling.

**Domain conditions.** ``Gamma_max / T``, the ratio of the smallest same-charge
splitting to the broadening where coherences were eliminated, and the weight of
the coherences a closure dropped. These are not violated identities; they are
the inequalities the derivation assumed. Nothing is wrong with the code when
they fail, and the answer is still wrong.

:meth:`Diagnostics.problems` reports; :meth:`Diagnostics.check` raises. The
limits are arguments with documented defaults rather than module constants,
because the right limit depends on what the caller is doing -- caching a
reference key warrants a stricter positivity bound than plotting a sweep.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - imported for annotations only
    from .result import Result

# Identity tolerances, relative to the natural scale of each quantity. A few
# hundred eps: the stationary solve is an SVD plus one inverse iteration, and
# the covariance a pseudo-inverse, so a handful of condition numbers stand
# between the input and these numbers.
IDENTITY_TOLERANCE = 1.0e-10

# Domain defaults. Five is this package's own coherence-retention threshold
# (``reduce.DEFAULT_THRESHOLD``) and the same inequality appears here for the
# same reason: the bare resolvent 1/(E_a - E_b) is what elimination divides by.
MIN_GAP_RATIO = 5.0
# The same inequality for a dropped coherence: a driven coherence settles at
# about Gamma / splitting of the populations, so this is MIN_GAP_RATIO inverted.
MAX_DROPPED_WEIGHT = 1.0 / MIN_GAP_RATIO
# Gamma/T = 0.2 keeps the neglected order of a second-order kernel near 4% and
# is the strongest coupling the convergence gate in ``tests/test_negf_orders.py``
# grades at.
MAX_COUPLING_RATIO = 0.2
# A truncated kernel can put a little weight below zero without the result being
# meaningless; a tenth of a percent of the largest population is the point past
# which it is.
MAX_NEGATIVITY = 1.0e-3


class DomainError(ValueError):
    """Raised by :meth:`Diagnostics.check` for a point that failed a screen."""


def _relative(value: float, scale: float) -> float:
    """``value / scale``, and ``value`` itself when the scale underflows."""
    return float(value / scale) if scale > 0.0 else float(value)


@dataclass(frozen=True)
class Diagnostics:
    """Measured screens for one :class:`~qmeqng.result.Result`.

    Every field is a non-negative number that should be small, except
    ``min_gap_ratio``, which should be *large*, and the two coherence counts.

    Fields that need information a solve did not produce are ``None`` rather
    than zero -- ``covariance_*`` without counting, and the two conservation
    laws when the counters are not one per channel, or when the Hamiltonian
    pairs electrons and so takes charge out of the channels itself, where no
    conservation law among the counters exists to check.

    ``sector`` is the symmetry ``min_gap_ratio`` was measured within,
    ``"charge"`` or ``"parity"``.

    ``weak_coupling`` is copied from the result. The coupling screen applies
    only to an expansion in ``Gamma``, so it is skipped for an exact method,
    whose ``coupling_ratio`` is still measured and reported.
    """

    trace_deviation: float
    hermiticity: float
    min_population: float
    negativity: float
    coupling_ratio: float
    min_gap_ratio: float
    eliminated_coherences: int
    dropped_coherences: int
    dropped_coherence_weight: float
    weak_coupling: bool
    current_imbalance: float | None
    covariance_asymmetry: float | None
    covariance_row_sum: float | None
    covariance_min_eigenvalue: float | None
    sector: str = "charge"

    def problems(
        self,
        *,
        identity_tolerance: float = IDENTITY_TOLERANCE,
        max_negativity: float = MAX_NEGATIVITY,
        max_coupling_ratio: float = MAX_COUPLING_RATIO,
        min_gap_ratio: float = MIN_GAP_RATIO,
        max_dropped_weight: float = MAX_DROPPED_WEIGHT,
    ) -> list[str]:
        """One sentence per failed screen, worst first; empty if all passed.

        Two screens concern coherences, and they are different failures. An
        elimination divides by the bare splitting, so it is screened by the
        splitting-over-broadening ratio, and only when coherences were actually
        eliminated. A closure that drops coherences -- first-order RTD, and the
        secular generator between non-degenerate states -- divides by nothing,
        but neglects the term an elimination would have kept, which near a
        degeneracy is as large as the rates. That is screened by the dropped
        weight, which is zero for a coherence nothing drives, so a spin doublet
        of a spin-conserving model is not flagged.

        Parameters
        ----------
        identity_tolerance
            How far the trace may sit from one.
        max_negativity
            How negative a population may be.
        max_coupling_ratio
            Largest ``Gamma / T`` the method is screened for.
        min_gap_ratio
            Smallest splitting-over-broadening an elimination may rest on.
        max_dropped_weight
            Largest size, relative to the largest population, that a
            dropped coherence would have had.

        Returns
        -------
        list of str
            One sentence per failed screen, worst first; empty if all passed.
        """
        found: list[tuple[float, str]] = []

        def note(severity: float, message: str) -> None:
            found.append((severity, message))

        if self.trace_deviation > identity_tolerance:
            note(
                self.trace_deviation / identity_tolerance,
                f"the density matrix has trace deviation "
                f"{self.trace_deviation:.2e}, so it is not normalised",
            )
        if self.hermiticity > identity_tolerance:
            note(
                self.hermiticity / identity_tolerance,
                f"the density matrix is not Hermitian to "
                f"{self.hermiticity:.2e} of its largest entry",
            )
        if self.negativity > max_negativity:
            note(
                self.negativity / max_negativity,
                f"the most negative population is {self.min_population:.3e}, "
                f"{self.negativity:.2e} of the largest -- the truncated kernel "
                "has left the physical region",
            )
        if self.weak_coupling and self.coupling_ratio > max_coupling_ratio:
            note(
                self.coupling_ratio / max_coupling_ratio,
                f"Gamma_max / T = {self.coupling_ratio:.3f} exceeds "
                f"{max_coupling_ratio}, outside the weak-coupling domain every "
                "method here is derived in",
            )
        if self.eliminated_coherences and self.min_gap_ratio < min_gap_ratio:
            note(
                min_gap_ratio / max(self.min_gap_ratio, 1e-300),
                f"the smallest same-{self.sector} splitting is "
                f"{self.min_gap_ratio:.2f} times the broadening (wanted "
                f">= {min_gap_ratio}), and {self.eliminated_coherences} "
                "coherences were eliminated by dividing by exactly that "
                "splitting; retain them with coherences='auto'",
            )
        if self.dropped_coherences and not np.isfinite(self.dropped_coherence_weight):
            note(
                np.inf,
                f"{self.dropped_coherences} coherences were dropped, and keeping "
                "them leaves the stationary state non-unique: the closure has "
                "hidden a decoupled sector or a conserved quantity by discarding "
                "the coherence that shows it",
            )
        elif self.dropped_coherences and self.dropped_coherence_weight > max_dropped_weight:
            note(
                self.dropped_coherence_weight / max_dropped_weight,
                f"{self.dropped_coherences} coherences were dropped, and kept "
                f"the largest would be {self.dropped_coherence_weight:.2f} of the "
                f"largest population (wanted <= {max_dropped_weight}): its states "
                "are too close for a population-only or secular closure; keep "
                "the coherences with Redfield, ULE or RTD(order=2, "
                "coherences='auto')",
            )
        for value, what in (
            (self.current_imbalance, "the currents do not sum to zero"),
            (self.covariance_asymmetry, "the covariance is not symmetric"),
            (self.covariance_row_sum, "the covariance rows do not sum to zero"),
        ):
            if value is not None and value > identity_tolerance:
                note(value / identity_tolerance, f"{what} ({value:.2e})")
        if (self.covariance_min_eigenvalue is not None
                and self.covariance_min_eigenvalue < -identity_tolerance):
            note(
                -self.covariance_min_eigenvalue / identity_tolerance,
                f"the covariance has eigenvalue "
                f"{self.covariance_min_eigenvalue:.2e}, so it is not a "
                "covariance",
            )

        found.sort(key=lambda entry: -entry[0])
        return [message for _, message in found]

    def check(self, **limits: float) -> None:
        """Raise :class:`DomainError` listing every failed screen.

        Accepts the same keyword limits as :meth:`problems`.

        Raises
        ------
        DomainError
            Listing every failed screen. Returns ``None`` when all passed.
        """
        problems = self.problems(**limits)
        if problems:
            raise DomainError(
                "this point failed "
                f"{len(problems)} screen{'s' if len(problems) > 1 else ''}:\n"
                + "\n".join(f"  - {line}" for line in problems)
            )

    def __str__(self) -> str:
        problems = self.problems()
        if not problems:
            return "all screens passed"
        return "\n".join(problems)


def diagnose(result: Result) -> Diagnostics:
    """Measure every screen on one result.

    Takes a :class:`~qmeqng.result.Result` rather than being a method on it so
    that this module imports nothing from the solve path, and so a caller can
    screen a density matrix that came from somewhere else.

    Parameters
    ----------
    result
        A solved :class:`~qmeqng.result.Result`.

    Returns
    -------
    Diagnostics
        The measured screens; nothing is raised until ``check()`` is called.
    """
    gaussian = result.correlation is not None
    source = result.problem if result.problem is not None else result.system
    if gaussian:
        # The exact solver's state is Gaussian, fixed by its single-particle
        # correlations, and screened through them: the doubled correlation
        # must be Hermitian with its natural occupations in [0, 1]. Its trace
        # is one by construction, and nothing 2^n square is formed.
        doubled = _doubled(result.correlation, result.anomalous_correlation)
        largest = max(float(np.max(np.abs(doubled))), np.finfo(float).tiny)
        occupations = np.linalg.eigvalsh(0.5 * (doubled + doubled.conj().T))
        trace_deviation = 0.0
        hermiticity = _relative(
            float(np.max(np.abs(doubled - doubled.conj().T))), largest
        )
        most_negative = float(min(occupations.min(), 1.0 - occupations.max()))
        negativity = max(0.0, -most_negative)
        widths = np.linalg.eigvalsh(_width_matrix(source))
        coupling = _relative(float(widths.max()), float(np.min(source.temperature)))
        gap_ratio = np.inf
        sector = "charge"
    else:
        system = result.system
        density = np.asarray(result.density)
        populations = np.real(np.diag(density))
        largest = float(np.max(np.abs(density))) if density.size else 0.0
        most_negative = float(np.min(populations)) if populations.size else 0.0
        trace_deviation = abs(float(np.trace(density).real) - 1.0)
        hermiticity = _relative(
            float(np.max(np.abs(density - density.conj().T))), largest
        )
        negativity = _relative(
            max(0.0, -most_negative),
            float(np.max(populations)) if populations.size else 0.0,
        )
        rates = np.asarray(result.escape_rates, dtype=float)
        coupling = _relative(
            float(np.max(rates)) if rates.size else 0.0,
            float(np.min(system.temperature)),
        )
        sectors = system.sectors
        sector = sectors.symmetry
        gap_ratio = splitting_over_broadening(system.energies, sectors.labels, rates)

    # Conservation laws exist only when each counter is one channel, and only
    # when the Hamiltonian conserves the charge. An arbitrary linear
    # combination has no reason to sum to anything, and a pairing term takes
    # charge out of the channels without a counter to record it.
    per_channel = (
        tuple(result.counters) == tuple(source.channel_names)
        and source.conserves_charge
    )
    imbalance = None
    if per_channel and result.current_array.size:
        currents = np.asarray(result.current_array, dtype=float)
        imbalance = _relative(
            abs(float(np.sum(currents))), float(np.max(np.abs(currents)))
        )

    asymmetry = row_sum = min_eigenvalue = None
    if result.noise_array is not None:
        covariance = np.real(np.asarray(result.noise_array))
        scale = float(np.max(np.abs(covariance))) if covariance.size else 0.0
        asymmetry = _relative(
            float(np.max(np.abs(covariance - covariance.T))), scale
        )
        min_eigenvalue = _relative(
            float(np.min(np.linalg.eigvalsh(
                0.5 * (covariance + covariance.T)
            ))), scale
        )
        if per_channel:
            row_sum = _relative(
                float(np.max(np.abs(covariance.sum(axis=1)))), scale
            )

    return Diagnostics(
        trace_deviation=trace_deviation,
        hermiticity=hermiticity,
        min_population=most_negative,
        negativity=negativity,
        coupling_ratio=coupling,
        min_gap_ratio=gap_ratio,
        eliminated_coherences=int(result.eliminated_coherences),
        dropped_coherences=int(result.dropped_coherences),
        dropped_coherence_weight=float(result.dropped_coherence_weight),
        weak_coupling=bool(result.weak_coupling),
        current_imbalance=imbalance,
        covariance_asymmetry=asymmetry,
        covariance_row_sum=row_sum,
        covariance_min_eigenvalue=min_eigenvalue,
        sector=sector,
    )


def _doubled(correlation: np.ndarray, anomalous: np.ndarray | None) -> np.ndarray:
    """``[[C, F], [F^dag, 1 - C^T]]``, the Nambu correlation."""
    n = correlation.shape[0]
    anomalous = np.zeros((n, n)) if anomalous is None else anomalous
    return np.block([
        [correlation, anomalous], [anomalous.conj().T, np.eye(n) - correlation.T],
    ])


def _width_matrix(source) -> np.ndarray:
    """``sum_c Gamma_c = g^T conj(g)`` over the modes, from the channel couplings."""
    couplings = np.asarray(source.couplings, dtype=complex)
    return couplings.T @ couplings.conj()


def splitting_over_broadening(
    energies: np.ndarray, sectors: np.ndarray, rates: np.ndarray
) -> float:
    """The smallest same-sector ``|E_a - E_b| / broadening`` in the spectrum.

    The denominator is the mean of the two escape rates, which is exactly what
    :func:`qmeqng.reduce.retention_mask` compares a splitting against, so this
    number and the retention threshold are measured on the same scale.

    ``inf`` when no sector holds two states, since then there is no
    coherence to eliminate and no ratio to bound.

    Parameters
    ----------
    energies
        ``(n_states,)``; the eigenenergies.
    sectors
        ``(n_states,)``; the sector of each, as
        :attr:`~qmeqng.system.System.sectors` labels it: a particle number,
        or a parity.
    rates
        ``(n_states,)``; the escape rates, which set the broadening.

    Returns
    -------
    float
        The smallest same-sector ratio, or ``inf`` when no pair shares a sector.
    """
    energies = np.asarray(energies, dtype=float)
    sectors = np.asarray(sectors)
    rates = np.asarray(rates, dtype=float)
    smallest = np.inf
    for sector in np.unique(sectors):
        members = np.flatnonzero(sectors == sector)
        if members.size < 2:
            continue
        first, second = np.triu_indices(members.size, k=1)
        left, right = members[first], members[second]
        splitting = np.abs(energies[left] - energies[right])
        broadening = 0.5 * (rates[left] + rates[right])
        usable = broadening > 0.0
        if not usable.any():
            continue
        smallest = min(
            smallest, float(np.min(splitting[usable] / broadening[usable]))
        )
    return smallest
