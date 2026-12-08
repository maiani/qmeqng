"""One system at many coupling strengths, without rebuilding the kernel.

A coupling sweep is how an order claim is measured: a kernel truncated at
``Gamma^X`` must have a residual against an exact solution that falls as
``Gamma^(X+1)``, and reading that slope takes a run of points spanning a
decade or two. It is also how a crossover is mapped, from the golden-rule
regime into the one where cotunnelling matters.

## What is reused, and why it is exact

Rescaling the level widths by ``s`` multiplies every tunnelling amplitude by
``sqrt(s)`` and leaves the Hamiltonian, the eigenbasis, the energies and the
reservoirs alone [:meth:`~qmeqng.system.System.with_coupling_scale`]. A
diagram of order ``X`` carries ``2X`` amplitudes and its integrals read only
energies, ``mu`` and ``T``, so it carries exactly ``s^X`` and nothing else
moves. Hence

    K(s) = L_0 + s K^(1) + s^2 K^(2),

with ``L_0`` the free Liouvillian, which no amplitude reaches. The order-2
kernel is the whole cost of a second-order solve to within a per cent, so
building it once for the sweep instead of once per point is the entire saving,
and it is an identity rather than an approximation: this is not an expansion of
anything in ``Gamma``. In particular the stationary state is **not** expanded --
``K(s) p(s) = 0`` is solved afresh at every point, and the reduction, the
Schur complement and the cumulants are all redone.

## What is not reused

The retained coherence set. ``"auto"`` retains a coherence whose splitting is
small against its broadening, and the broadening is the escape rates, which are
proportional to ``s``. So the set genuinely moves along a sweep -- on a pair
split by ``0.01`` it is retained down to ``s ~ 0.005`` and eliminated below --
and it decides both the basis and which coherence-indexed second-order blocks
exist. A cached kernel is therefore keyed on
:attr:`~qmeqng.methods.RTDLayout.signature`, and a sweep that crosses a
retention boundary simply builds more than once. Deciding it costs a
population-block kernel per point, which is the cheapest object in the package.

## How closely it agrees with solving point by point

Not bit for bit, and the reason is worth stating because it is not this
module's arithmetic. Rescaling a block is one multiplication and is often
exact; what is *not* exact is the other side of the comparison. Building the
same kernel from amplitudes that differ by a factor rounds its integrals
differently, at the ``1e-16`` the evaluation is good to. The stationary solve
then amplifies that by its condition number, which on the 16-state reference system with a
flux is around ``1e7``, so two mathematically identical kernels give currents
that differ in the eleventh digit. Measured on the systems in
``tests/test_sweep.py`` the worst relative difference is ``6e-11``, and most
points agree exactly. Neither path is the more accurate one: the difference is
the conditioning of the problem, not a property of either route through it.

Nothing here is a different approximation from :func:`~qmeqng.methods.solve` --
same diagrams, same integrals, same reduction, same stationary solve.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .kernel import Kernel
from .methods import (
    NEGF,
    RTD,
    Method,
    Result,
    _counter_arrays,
    _rtd_first_order,
    _rtd_layout,
    _rtd_refine,
    _rtd_result,
    _rtd_second_order,
    refuse_pairing,
    resolve_method,
    solve,
)
from .problem import Problem
from .system import System


def solve_coupling_sweep(
    system: Problem | System,
    scales: Iterable[float],
    method: Method | str = "RTD2",
    *,
    counters: Mapping[str, Mapping[str, float]] | None = None,
    counting: bool = True,
) -> list[Result]:
    """Solve one system at each coupling scale, reusing what does not change.

    Parameters
    ----------
    system
        The problem, or the eigensystem, at the coupling the scales multiply.
        A scale of ``1.0`` reproduces it exactly.
    scales
        The level-width multipliers, in the order the results should come back.
        Repeats and non-monotone orders are fine.
    method
        As for :func:`~qmeqng.methods.solve`. Only the real-time diagrammatic
        kernels take the fast path; the Markovian closures are solved point by
        point, because they have no expensive build to amortise.
    counters
        ``{name: {channel: weight}}``. Defaults to one counter per channel.
    counting
        Compute the second cumulant as well as the first.

    Returns
    -------
    list
        One :class:`~qmeqng.methods.Result` per scale, in the input order, each
        the result :func:`~qmeqng.methods.solve` gives for
        ``system.with_coupling_scale(scale)`` -- to the conditioning of the
        stationary solve, as the module docstring quantifies.

    Raises
    ------
    qmeqng.system.SystemError
        If any scale is negative or not finite.
    """
    scales = [float(scale) for scale in scales]
    method = resolve_method(method)
    refuse_pairing(system, method)
    # Rescaling the couplings leaves the eigenbasis alone, so a kernel method
    # builds it once for the whole sweep.
    if isinstance(method, RTD):
        eigensystem = system.system() if isinstance(system, Problem) else system
        return _rtd_sweep(eigensystem, scales, method, counters, counting)
    if isinstance(system, Problem) and not isinstance(method, NEGF):
        system = system.system()
    return [
        solve(
            system.with_coupling_scale(scale),
            method,
            counters=counters,
            counting=counting,
        )
        for scale in scales
    ]


def _rtd_sweep(
    system: System,
    scales: list[float],
    method: RTD,
    counters: Mapping[str, Mapping[str, float]] | None,
    counting: bool,
) -> list[Result]:
    """The real-time diagrammatic kernels along a sweep, each order-2 kernel built once."""
    names_and_weights = _counter_arrays(system, counters)
    scaled = [system.with_coupling_scale(scale) for scale in scales]
    layouts = [_rtd_layout(one, method) for one in scaled]

    # One cached order-2 kernel per distinct layout, with the scale it was
    # built at; ``None`` at order 1. Insertion order follows the sweep, so the
    # first point of each group pays for it.
    cache: dict[tuple, tuple[float, Kernel | None]] = {}
    results: list[Result] = []
    for scale, one, layout in zip(scales, scaled, layouts, strict=True):
        key = layout.signature
        if key not in cache:
            cache[key] = (scale, _rtd_second_order(one, method, layout, counting))
        built_at, built = cache[key]
        if built is None or scale == built_at:
            second = built
        elif built_at == 0.0 or scale == 0.0:
            # A zero-coupling point cannot seed a group, and cannot be reached
            # from one either: the ratio is either undefined or infinite. It
            # is also the one scale whose kernel is free to build.
            second = _rtd_second_order(one, method, layout, counting)
        else:
            second = built.scaled((scale / built_at) ** 2)
        # Cotunneling can enlarge the retained set, as in a direct solve. Such
        # a point is built on its own: it is the exception, and a refined
        # layout is decided by a scale-dependent ratio, so it seeds no group.
        refined = _rtd_refine(one, method, layout, second)
        if refined is not None:
            layout = refined
            second = _rtd_second_order(one, method, layout, counting)
        first = _rtd_first_order(one, layout)
        results.append(
            _rtd_result(
                one,
                method,
                names_and_weights,
                counting,
                False,
                "cut",
                layout,
                first,
                second,
            )
        )
    return results
