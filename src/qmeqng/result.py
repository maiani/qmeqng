"""What one solve produced: :class:`Result`.

Its own module rather than a class inside ``methods`` because two solve paths
build one -- the diagrammatic kernels and the GKLS closures -- and a shared type
imported by both is clearer than passing the class in as an argument to dodge a
circular import, which is what this used to do.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import diagnostics as diagnostics_module
from .fockspace import Operator
from .system import System


@dataclass(frozen=True)
class Result:
    """Everything one solve produced, named and frozen.

    ``current`` and ``noise`` are keyed by *counter* name. Counters default to
    one per channel; pass your own to :func:`qmeqng.solve` to get charge, spin
    or any other linear combination directly.

    The last two fields are what :attr:`diagnostics` needs and a solve already
    knows: ``escape_rates`` is the total first-order rate out of each state,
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
    system: System
    density: np.ndarray
    counters: tuple[str, ...]
    current_array: np.ndarray
    noise_array: np.ndarray | None
    retained_coherences: int
    escape_rates: np.ndarray
    eliminated_coherences: int = 0
    dropped_coherences: int = 0
    dropped_coherence_weight: float = 0.0
    energy_array: np.ndarray | None = None
    heat_array: np.ndarray | None = None
    weak_coupling: bool = True
    cumulant_array: np.ndarray | None = None
    energy_covariance_array: np.ndarray | None = None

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
            row * n:(row + 1) * n, column * n:(column + 1) * n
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
        ``RTD1``, ``RTD2``, ``Davies``, ``ULE`` and ``NEGF``.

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
            f"Result({self.method}, {self.system.n_states} states, "
            f"{len(self.counters)} counters, "
            f"{self.retained_coherences} coherences retained)"
        )
