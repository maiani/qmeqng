"""What one solve produced: :class:`Result`, and its :class:`StationaryState`.

Its own module rather than a class inside ``methods`` because several solve
paths build one -- the diagrammatic kernels, the GKLS closures and the exact
solver -- and a shared type imported by all of them needs no class passed in as
an argument to dodge a circular import.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from . import diagnostics as diagnostics_module
from .fockspace import Operator
from .system import System

if TYPE_CHECKING:  # pragma: no cover - imported for annotations only
    from .problem import Problem


class StationaryState:
    """The stationary state of one solve, as a density matrix or what fixes it.

    A kernel method has the many-body density matrix, and gives it. The exact
    solver has a Gaussian state, fixed by its single-particle correlations, and
    the many-body density matrix of a Gaussian state is ``2^n`` square: so it
    gives the correlations, and a ``form`` that builds the density matrix and
    the first-order escape rates on the eigensystem of its problem. They are
    built on first read, and a problem too large for that raises then, not
    when it is solved. A system with a paired channel has no escape rates
    here, since a first-order rate into a superconductor is set by its gap:
    ``form`` returns ``None`` for them.

    Parameters
    ----------
    system, density, escape_rates
        The many-body eigensystem, the density matrix in its eigenbasis, and
        the first-order escape rate of each state, when already built. A
        given density is read with the escape rates given beside it, ``None``
        included; ``form`` is used only without a density.
    problem
        The problem the state belongs to, when it was solved as one.
    correlation
        ``(n, n)``, ``C[j, k] = <d_k^dag d_j>`` over the problem's modes.
    anomalous
        ``(n, n)``, ``F[j, k] = <d_k d_j>``, or ``None`` without pairing.
    form
        ``form(system) -> (density, escape_rates)``, the rates ``None`` for a
        paired system.
    """

    def __init__(
        self,
        system: System | None = None,
        density: np.ndarray | None = None,
        escape_rates: np.ndarray | None = None,
        *,
        problem: Problem | None = None,
        correlation: np.ndarray | None = None,
        anomalous: np.ndarray | None = None,
        form: Callable[[System], tuple[np.ndarray, np.ndarray | None]] | None = None,
    ) -> None:
        if density is None and form is None:
            raise ValueError("a stationary state needs a density or a way to form one")
        if system is None and problem is None:
            raise ValueError("a stationary state needs its system or its problem")
        self._system = system
        self._given: tuple[np.ndarray, np.ndarray | None] | None = (
            None if density is None else (density, escape_rates)
        )
        self.problem = problem
        self.correlation = correlation
        self.anomalous = anomalous
        self._form = form

    @property
    def formed(self) -> bool:
        """Whether the many-body density matrix exists already."""
        return self._given is not None or "_formed" in self.__dict__

    def formable(self) -> bool:
        """Whether forming the many-body density matrix fits in memory."""
        if self.formed or self._system is not None:
            return True
        from .problem import MAX_FOCK_BYTES

        return self._problem().fock_bytes() <= MAX_FOCK_BYTES

    @cached_property
    def system(self) -> System:
        """The many-body eigensystem, built from the problem if not given."""
        return self._system if self._system is not None else self._problem().system()

    def _problem(self) -> Problem:
        """``problem``, never ``None`` when no system was given: the
        constructor refuses a state with neither."""
        assert self.problem is not None
        return self.problem

    @cached_property
    def _formed(self) -> tuple[np.ndarray, np.ndarray | None]:
        """``(density, escape_rates)`` from ``form``, which the constructor
        requires when no density is given."""
        if self._given is not None:
            return self._given
        assert self._form is not None
        return self._form(self.system)

    @property
    def density(self) -> np.ndarray:
        """The many-body density matrix, in the eigenbasis of :attr:`system`."""
        return self._formed[0]

    @property
    def escape_rates(self) -> np.ndarray | None:
        """The first-order escape rate of each eigenstate, when it exists."""
        return self._formed[1]


@dataclass(frozen=True)
class Result:
    """Everything one solve produced, named and frozen.

    ``current`` and ``noise`` are keyed by *counter* name. Counters default to
    one per channel; pass your own to :func:`qmeqng.solve` to get charge, spin
    or any other linear combination directly.

    ``state`` is the stationary state (:class:`StationaryState`), and
    :attr:`system`, :attr:`density` and :attr:`escape_rates` read it. The
    escape rates and ``eliminated_coherences`` are what :attr:`diagnostics`
    needs and a solve already knows: ``escape_rates`` is the total first-order
    rate out of each state,
    which is the broadening every domain condition is measured against, and
    ``eliminated_coherences`` counts the coherences that were Schur-complemented
    away by dividing by a bare splitting. It is zero for a first-order kernel,
    which drops coherences rather than eliminating them, and for a GKLS
    generator, which retains all of them. ``dropped_coherences`` counts the ones
    a closure discards instead -- every coherence at first order, those between
    non-degenerate states for the secular generator -- and
    ``dropped_coherence_weight`` is how large they would have been, relative
    to the largest population, from
    :func:`qmeqng.rtd.first_order.dropped_coherence_weight`.

    ``weak_coupling`` is whether the method is an expansion in ``Gamma``. It is
    ``False`` for ``"NEGF"``, which is exact at any coupling, and it is what
    switches off the weak-coupling screen of :mod:`qmeqng.diagnostics`.
    """

    method: str
    state: StationaryState
    counters: tuple[str, ...]
    current_array: np.ndarray
    noise_array: np.ndarray | None
    retained_coherences: int
    eliminated_coherences: int = 0
    dropped_coherences: int = 0
    dropped_coherence_weight: float = 0.0
    energy_array: np.ndarray | None = None
    heat_array: np.ndarray | None = None
    weak_coupling: bool = True
    cumulant_array: np.ndarray | None = None
    energy_covariance_array: np.ndarray | None = None

    @property
    def system(self) -> System:
        """The many-body eigensystem the state lives on.

        For an exact solve of a :class:`~qmeqng.problem.Problem` it is built
        on first read, which is the step whose memory grows as ``4^n``.

        Returns
        -------
        System
            The eigensystem.
        """
        return self.state.system

    @property
    def density(self) -> np.ndarray:
        """The many-body density matrix in the eigenbasis of :attr:`system`.

        For an exact solve it is the Gaussian state of :attr:`correlation`,
        formed on first read.

        Returns
        -------
        numpy.ndarray
            Complex, ``(n_states, n_states)``.
        """
        return self.state.density

    @property
    def escape_rates(self) -> np.ndarray | None:
        """The first-order escape rate out of each eigenstate.

        Returns
        -------
        numpy.ndarray or None
            Real, ``(n_states,)``. ``None`` for a ``"NEGF"`` result on a system
            with a paired channel, whose first-order rate is set by the gap.
        """
        return self.state.escape_rates

    @property
    def problem(self) -> Problem | None:
        """The problem that was solved, or ``None`` for a ``System`` solve."""
        return self.state.problem

    @property
    def correlation(self) -> np.ndarray | None:
        """``C[j, k] = <d_k^dag d_j>`` over the problem's modes, from ``"NEGF"``.

        With superconducting leads it is in the frame of the superconductors'
        chemical potential, as :attr:`anomalous_correlation` is.

        Returns
        -------
        numpy.ndarray or None
            Complex Hermitian ``(n_modes, n_modes)``; ``None`` for a kernel
            method, whose state is not Gaussian.
        """
        return self.state.correlation

    @property
    def anomalous_correlation(self) -> np.ndarray | None:
        """``F[j, k] = <d_k d_j>``, the pair amplitudes, from ``"NEGF"``.

        Returns
        -------
        numpy.ndarray or None
            Complex antisymmetric ``(n_modes, n_modes)``; ``None`` without
            superconducting leads, or for a kernel method.
        """
        return self.state.anomalous

    @property
    def populations(self) -> np.ndarray:
        """The real diagonal of the density matrix.

        Returns
        -------
        numpy.ndarray
            Real, ``(n_states,)``, summing to one.
        """
        return np.real(np.diag(self.density))

    @property
    def current(self) -> dict[str, float]:
        """Particle current into the device through each counter.

        Returns
        -------
        dict
            Counter name to its current, positive into the device.
        """
        return dict(zip(self.counters, self.current_array.tolist()))

    @property
    def energy_current(self) -> dict[str, float] | None:
        """Energy into the device through each counter, or ``None``.

        ``None`` unless ``solve(..., energy=True)`` asked for it. RTD2 uses the
        stationary continuity identity [explainer:eq:energyward], with the
        contact term of [explainer:eq:contactcomplex].

        Returns
        -------
        dict or None
            Counter name to the energy current into the device, or ``None``.
        """
        if self.energy_array is None:
            return None
        return dict(zip(self.counters, self.energy_array.tolist()))

    @property
    def heat_current(self) -> dict[str, float] | None:
        """``Q = E - mu I`` through each counter, or ``None``.

        Returns
        -------
        dict or None
            Counter name to the heat current into the device, or ``None``.
        """
        if self.heat_array is None:
            return None
        return dict(zip(self.counters, self.heat_array.tolist()))

    def _energy_block(self, row: int, column: int):
        if self.energy_covariance_array is None:
            return None
        n = len(self.counters)
        block = self.energy_covariance_array[
            row * n : (row + 1) * n, column * n : (column + 1) * n
        ]
        return {
            (first, second): float(block[a, b])
            for a, first in enumerate(self.counters)
            for b, second in enumerate(self.counters)
        }

    @property
    def energy_noise(self) -> dict[tuple[str, str], float] | None:
        """Zero-frequency covariance of the energy currents, or ``None``.

        Present when ``solve`` was asked for ``energy=True`` and
        ``counting=True`` with a method that has an energy counting field:
        ``RTD1``, ``RTD2``, ``Davies``, ``ULE`` and normal-state ``NEGF``.

        Returns
        -------
        dict or None
            ``(name_a, name_b)`` to ``S_EaEb``, ``d Var/dt`` convention.
        """
        return self._energy_block(1, 1)

    @property
    def heat_noise(self) -> dict[tuple[str, str], float] | None:
        """Zero-frequency covariance of the heat currents, or ``None``.

        Returns
        -------
        dict or None
            ``(name_a, name_b)`` to ``S_QaQb``.
        """
        return self._energy_block(2, 2)

    @property
    def charge_energy_noise(self) -> dict[tuple[str, str], float] | None:
        """``S_{N_a E_b}``: charge of counter ``a`` against energy of ``b``.

        Returns
        -------
        dict or None
            ``(name_a, name_b)`` to the cross-covariance.
        """
        return self._energy_block(0, 1)

    @property
    def charge_heat_noise(self) -> dict[tuple[str, str], float] | None:
        """``S_{N_a Q_b}``: charge of counter ``a`` against heat of ``b``.

        Returns
        -------
        dict or None
            ``(name_a, name_b)`` to the cross-covariance.
        """
        return self._energy_block(0, 2)

    @property
    def cumulants(self) -> dict[str, np.ndarray] | None:
        """``C_1 .. C_n`` of each counter, or ``None``.

        ``None`` unless ``solve(..., cumulant_order=n)`` asked for them.
        ``C_1`` is the current and ``C_2`` the counter's own noise, the same
        numbers as :attr:`current` and :attr:`noise` to roundoff.

        Returns
        -------
        dict or None
            Counter name to a real ``(n,)`` array.
        """
        if self.cumulant_array is None:
            return None
        return {
            name: np.asarray(row)
            for name, row in zip(self.counters, self.cumulant_array)
        }

    @property
    def noise(self) -> dict[tuple[str, str], float] | None:
        """Zero-frequency current cross-correlators, or ``None``.

        Returns
        -------
        dict or None
            ``(name_a, name_b)`` to ``S_AB``, or ``None`` when the solve was
            asked for the first cumulant only.
        """
        if self.noise_array is None:
            return None
        return {
            (first, second): float(self.noise_array[a, b])
            for a, first in enumerate(self.counters)
            for b, second in enumerate(self.counters)
        }

    @property
    def diagnostics(self) -> diagnostics_module.Diagnostics:
        """Screens for whether this point is inside the method's domain.

        See :mod:`qmeqng.diagnostics`. ``result.diagnostics.check()`` raises on
        anything that failed; ``print(result.diagnostics)`` lists it.

        Returns
        -------
        Diagnostics
            The measured screens; nothing is raised until ``check()`` is called.
        """
        return diagnostics_module.diagnose(self)

    def expectation(self, operator: Operator | np.ndarray) -> float:
        """``Re tr(operator rho)``, accepting a Fock-basis operator.

        This is where retained coherences earn their place: an operator that is
        not diagonal in the energy eigenbasis reads them, and those are exactly
        the observables that discriminate between methods
        [explainer:eq:obs_rtd].

        Parameters
        ----------
        operator
            An :class:`~qmeqng.fockspace.Operator` or a dense matrix on the Fock
            basis the system was built from.

        Returns
        -------
        float
            ``Re tr(operator rho)``.
        """
        matrix = self.system.in_eigenbasis(operator)
        return float(np.real(np.trace(matrix @ self.density)))

    def __repr__(self) -> str:
        return (
            f"Result({self.method}, {len(self.counters)} counters, "
            f"{self.retained_coherences} coherences retained)"
        )
