"""Methods, results, and the front door ``solve(system, method) -> Result``.

The module is called ``methods`` rather than ``solve`` on purpose: a package
that exports a function ``solve`` must not also have a submodule named
``solve``, or ``from qmeqng import solve`` and ``import qmeqng.solve`` give
different objects and monkeypatching one silently sets an attribute on the
other. That trap cost an afternoon of debugging while this package was being
built.

One function, one call, no hidden state. ``solve`` is a function of a
:class:`~qmeqng.system.System` and a method; it mutates neither and returns a
frozen :class:`Result`. Running a second method on the same system is another
call.

The design decisions here, and what each of them is a reaction to in QmeQ's
API, are in ``docs/api.md``. In one line each: methods are objects so no option
can be silently irrelevant; an unknown method raises rather than falling back to
another one; results are keyed by channel *name*; and the density matrix is a
density matrix, not a packed real vector with a layout documented elsewhere.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from . import lindblad, observables, reduce as reduction_module
from .fockspace import Operator
from .kernel import Kernel, PairBasis
from .rtd.first_order import first_order_kernel
from .rtd.second_order import second_order_kernel
from .system import System


class MethodError(ValueError):
    """Raised for a method name or option that does not exist."""


@dataclass(frozen=True)
class RTD:
    """Real-time diagrammatic kernel through ``order`` contracted lead lines.

    Parameters
    ----------
    order
        ``X`` in ``RTD``*X*. 1 is the golden-rule/Redfield order, 2 adds the
        four-vertex population blocks and the coherence elimination. The
        enumeration in ``rtd/diagrams.py`` is written for general ``X``; the
        closed-form integrals exist for 1 and 2.
    coherences
        ``"auto"`` (the default), ``"eliminate"`` or ``"keep"``; see
        :mod:`qmeqng.reduce`. ``"auto"`` is the default because it is the only
        one of the three that is correct in both regimes: ``"eliminate"``
        divides by a level splitting, so it fails outright on a degenerate pair
        -- which a spinful dot at zero field has by symmetry. Away from
        degeneracy ``"auto"`` reduces to ``"eliminate"`` exactly.

        At order 1 it reduces to ``"eliminate"`` always, because the truncation
        does not populate the coherences there, so no elimination is performed
        and nothing can diverge. ``"keep"`` at order 1 is the nonsecular
        Redfield generator, which resums the coupling term; it is a different
        approximation and has to be asked for.
    degeneracy_threshold
        Used by ``"auto"``: retain the pair ``(a, b)`` when
        ``|E_a - E_b| < threshold * (Gamma_a + Gamma_b) / 2``. A convergence
        parameter, not a convention -- raising it must not move an observable,
        and a test asserts that.
    """

    order: int = 2
    coherences: str = reduction_module.AUTO
    degeneracy_threshold: float = reduction_module.DEFAULT_THRESHOLD

    def __post_init__(self) -> None:
        if self.order not in (1, 2):
            raise MethodError(
                f"RTD order {self.order} is not implemented; the closed-form "
                "integrals exist for orders 1 and 2. The diagram enumeration is "
                "written for any order, so adding one means adding its "
                "integrals, not restructuring the assembly."
            )
        if self.coherences not in reduction_module.MODES:
            raise MethodError(
                f"unknown coherence mode {self.coherences!r}; expected one of "
                f"{reduction_module.MODES}"
            )

    @property
    def name(self) -> str:
        return f"RTD{self.order}"


LAMB_SHIFT_WEIGHTS = ("none", "secular", "arithmetic", "ule")


@dataclass(frozen=True)
class Davies:
    """The secular (rotating-wave) GKLS generator [explainer:sec:davies].

    ``lamb_shift`` names the weight rather than switching one on and off,
    because there are three inequivalent choices off the diagonal and none of
    them is "the" Lamb shift [explainer:sec:threelamb]. ``"secular"`` is the one
    that belongs with a secular dissipator.
    """

    lamb_shift: str = "secular"
    name: str = field(default="Davies", init=False)

    def __post_init__(self) -> None:
        _check_lamb_shift(self.lamb_shift)


@dataclass(frozen=True)
class ULE:
    """The universal Lindblad equation of Nathan & Rudner [explainer:sec:ule].

    ``lamb_shift="ule"`` is the weight that belongs with this dissipator.
    ``"arithmetic"`` pairs the same jump operators with the Bloch--Redfield
    shift, which is a legitimate second-order generator differing only inside
    the ``Gamma tau`` error bar -- and is the combination the inherited
    reference implementation used, so it is what reproduces those numbers.
    """

    lamb_shift: str = "ule"
    name: str = field(default="ULE", init=False)

    def __post_init__(self) -> None:
        _check_lamb_shift(self.lamb_shift)


def _check_lamb_shift(weight: str) -> None:
    if weight not in LAMB_SHIFT_WEIGHTS:
        raise MethodError(
            f"unknown Lamb-shift weight {weight!r}; expected one of "
            f"{LAMB_SHIFT_WEIGHTS}"
        )


@dataclass(frozen=True)
class Redfield:
    """Nonsecular Born--Markov, i.e. ``RTD(order=1, coherences="keep")``.

    Provided as a name, not as a second implementation: the nonsecular
    second-order generator with coherences retained *is* the first-order RTD
    kernel on the full pair basis [explainer:sec:rtdfirst], and having it twice
    would mean two things to keep in agreement for no physical gain.
    """

    name: str = field(default="Redfield", init=False)


Method = RTD | Davies | ULE | Redfield

_NAMED: Mapping[str, Method] = {
    "RTD1": RTD(order=1),
    "RTD2": RTD(order=2),
    "Davies": Davies(),
    "ULE": ULE(),
    "Redfield": Redfield(),
}


def resolve_method(method: Method | str) -> Method:
    """Turn a name into a method object, or pass an object through."""
    if not isinstance(method, str):
        return method
    try:
        return _NAMED[method]
    except KeyError:
        raise MethodError(
            f"unknown method {method!r}; known names are "
            f"{sorted(_NAMED)}. Pass a method object for non-default options."
        ) from None


@dataclass(frozen=True)
class Result:
    """Everything one solve produced, named and frozen.

    ``current`` and ``noise`` are keyed by *counter* name. Counters default to
    one per channel; pass your own to :func:`solve` to get charge, spin or any
    other linear combination directly.
    """

    method: str
    system: System
    density: np.ndarray
    counters: tuple[str, ...]
    current_array: np.ndarray
    noise_array: np.ndarray | None
    retained_coherences: int

    @property
    def populations(self) -> np.ndarray:
        """The real diagonal of the density matrix."""
        return np.real(np.diag(self.density))

    @property
    def current(self) -> dict[str, float]:
        return dict(zip(self.counters, self.current_array.tolist()))

    @property
    def noise(self) -> dict[tuple[str, str], float] | None:
        if self.noise_array is None:
            return None
        return {
            (first, second): float(self.noise_array[a, b])
            for a, first in enumerate(self.counters)
            for b, second in enumerate(self.counters)
        }

    def expectation(self, operator: Operator | np.ndarray) -> float:
        """``Re tr(operator rho)``, accepting a Fock-basis operator.

        This is where retained coherences earn their place: an operator that is
        not diagonal in the energy eigenbasis reads them, and those are exactly
        the observables that discriminate between methods
        [explainer:eq:obs_rtd].
        """
        matrix = self.system.in_eigenbasis(operator)
        return float(np.real(np.trace(matrix @ self.density)))

    def __repr__(self) -> str:
        return (
            f"Result({self.method}, {self.system.n_states} states, "
            f"{len(self.counters)} counters, "
            f"{self.retained_coherences} coherences retained)"
        )


def _default_counters(system: System) -> tuple[tuple[str, ...], np.ndarray]:
    """One counter per channel, named after it."""
    return system.channel_names, np.eye(system.n_channels)


def _counter_arrays(
    system: System, counters: Mapping[str, Mapping[str, float]] | None
) -> tuple[tuple[str, ...], np.ndarray]:
    if counters is None:
        return _default_counters(system)
    names = tuple(counters)
    weights = np.zeros((len(names), system.n_channels))
    for row, name in enumerate(names):
        for channel, value in counters[name].items():
            weights[row, system.channel(channel)] = float(value)
    return names, weights


def _rtd_kernel(
    system: System, method: RTD, basis: PairBasis, counting: bool
) -> Kernel:
    """``Sigma`` plus ``L_0``, transfer resolved, at the requested order."""
    kernel = first_order_kernel(system, basis)
    if method.order >= 2:
        kernel = kernel + second_order_kernel(system, basis, counting=counting)
    # L_0 transfers nothing, so it belongs in the q = 0 block; putting it there
    # rather than adding it later keeps `kernel.total` the generator itself and
    # leaves every counting moment untouched, since a zero transfer contributes
    # nothing to any moment.
    free = basis.free_liouvillian(system.energies)
    zero = tuple([0] * system.n_channels)
    blocks = dict(kernel.blocks)
    blocks[zero] = blocks.get(zero, 0.0) + free
    return Kernel(
        basis=basis,
        blocks=blocks,
        derivatives=kernel.derivatives,
        n_channels=system.n_channels,
    )


def _solve_rtd(
    system: System,
    method: RTD,
    counters: tuple[tuple[str, ...], np.ndarray],
    counting: bool,
) -> Result:
    basis = PairBasis.from_charges(system.charges)
    kernel = _rtd_kernel(system, method, basis, counting)

    first = first_order_kernel(system, basis)
    rates = reduction_module.escape_rates(
        first.total[basis.populations, basis.populations]
    )
    mode = method.coherences
    if method.order < 2 and mode == reduction_module.AUTO:
        # "auto" means "retain the coherences whose elimination would be
        # invalid", and at order 1 no elimination is performed: the truncation
        # does not populate the coherences at all [explainer:eq:K2]. So there
        # is nothing to retain, and retaining anything anyway would quietly
        # turn RTD1 into Redfield -- a different approximation, available by
        # asking for it.
        mode = reduction_module.ELIMINATE
    keep = reduction_module.retention_mask(
        basis, system.energies, rates,
        mode=mode, threshold=method.degeneracy_threshold,
    )
    # The coupling term is Gamma^2. At order 1 it is beyond the truncation, so
    # eliminating a coherence there means dropping it, not Schur-complementing
    # it [explainer:eq:K2].
    reduced, partition = reduction_module.reduce_kernel(
        kernel, system.energies, keep, include_coupling=method.order >= 2
    )

    trace = observables.trace_row(reduced)
    generator = reduced.total
    state = observables.stationary_state(generator, trace)

    names, weights = counters
    if counting:
        currents, covariance = observables.cumulants(
            reduced, generator, state, weights
        )
    else:
        currents = np.array([
            observables.current(reduced, generator, state, row)
            for row in weights
        ])
        covariance = None

    density = reduction_module.density_matrix(
        partition, kernel.total, state, system.energies, system.n_states,
        reconstruct=method.order >= 2,
    )
    return Result(
        method=method.name,
        system=system,
        density=density,
        counters=names,
        current_array=currents,
        noise_array=covariance,
        retained_coherences=partition.n_retained_coherences,
    )


def solve(
    system: System,
    method: Method | str = "RTD2",
    *,
    counters: Mapping[str, Mapping[str, float]] | None = None,
    counting: bool = True,
) -> Result:
    """Solve one system with one method.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    method
        A method object, or one of ``"RTD1"``, ``"RTD2"``, ``"Davies"``,
        ``"ULE"``, ``"Redfield"``. Unknown names raise.
    counters
        ``{name: {channel: weight}}``. Defaults to one counter per channel.
    counting
        Compute the second cumulant as well as the first. Skipping it avoids
        the counting integrals and the pseudo-inverse.
    """
    resolved = resolve_method(method)
    counter_arrays = _counter_arrays(system, counters)
    if isinstance(resolved, RTD):
        return _solve_rtd(system, resolved, counter_arrays, counting)
    if isinstance(resolved, Redfield):
        return _solve_rtd(
            system,
            RTD(order=1, coherences=reduction_module.KEEP),
            counter_arrays,
            counting,
        )
    if isinstance(resolved, (Davies, ULE)):
        return lindblad.solve_gkls(
            system, resolved, counter_arrays, counting, Result
        )
    raise MethodError(f"unhandled method {resolved!r}")
