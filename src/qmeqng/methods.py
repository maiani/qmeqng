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

from . import diagnostics, lindblad, observables, reduce as reduction_module
from .kernel import Kernel, PairBasis
from .result import Result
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
        """The method's name, as ``Result.method`` reports it.

        Returns
        -------
        str
            ``"RTD"`` followed by the order, e.g. ``"RTD2"``.
        """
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
    """Nonsecular Bloch--Markov: the *vertex* placement, with coherences kept.

    This is not ``RTD(order=1, coherences="keep")``, and the difference is the
    one thing worth knowing about it. Both are two-vertex kernels on the full
    pair basis, but they read a coherent column's Fermi weight at different
    energies: the RTD kernel reads it off the cut, this one dresses each
    amplitude at its own transition energy, which is what Bloch--Redfield
    means [explainer:sec:cutplacement].

    They agree exactly wherever the index the cut leaves untouched is a
    population label, so a model whose same-charge pairs are unsplit gives
    identical numbers and the distinction is invisible. Split that pair and
    they part company at the splitting. Both are first-order closures, so the
    disagreement is ``O(Gamma^2)`` and neither is wrong; they are different
    approximations with the same error order, and
    ``validation/qmeq_crosscheck/`` measures both statements.

    The placement reaches the energy current as well, where it costs something
    the cut does not: the cut's weight is pinned by the flanking resolvents and
    therefore conserves identically, while this one is read at each vertex and
    does not. The failure is ``O(Gamma^2)``, one order beyond what either
    closure claims, and it appears only once the dot is interacting.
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
    """Turn a name into a method object, or pass an object through.

    Parameters
    ----------
    method
        A method object, or one of the names :func:`solve` accepts.

    Returns
    -------
    Method
        The object, unchanged if one was given.

    Raises
    ------
    MethodError
        If the name is not one of the known ones.
    """
    if not isinstance(method, str):
        return method
    try:
        return _NAMED[method]
    except KeyError:
        raise MethodError(
            f"unknown method {method!r}; known names are "
            f"{sorted(_NAMED)}. Pass a method object for non-default options."
        ) from None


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
    system: System, method: RTD, basis: PairBasis, counting: bool,
    first: Kernel, retained_coherences: np.ndarray,
) -> Kernel:
    """``Sigma`` plus ``L_0``, transfer resolved, at the requested order.

    ``first`` is passed in rather than built here because the caller needs it
    anyway, for the escape rates that set the retention threshold.

    ``retained_coherences`` holds the basis positions of the coherences the
    reduction is going to keep as dynamical variables, and it decides which of
    the three coherence-indexed second-order blocks get built. They are needed
    exactly on those positions, and they cost four times the diagram families,
    so the reduction is decided first and the kernel built to match
    [explainer:sec:partial].
    """
    kernel = first
    if method.order >= 2:
        kernel = kernel + second_order_kernel(
            system, basis, counting=counting,
            retained=retained_coherences,
        )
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


def _explain_if_degenerate(error, system, rates, partition):
    """Add the two things that make a stationary state non-unique, and the fix.

    A near-degenerate same-charge subspace does it in two quite different ways,
    and they need opposite responses, so the message names both rather than
    guessing. The bare error is accurate and unhelpful: the reader is usually
    looking at a spinful dot at zero field, which is the most ordinary model
    there is, and will go hunting for a bug in it.
    """
    ratio = diagnostics.splitting_over_broadening(
        system.energies, system.charges, rates
    )
    if ratio > reduction_module.DEFAULT_THRESHOLD:
        return error
    retained = partition.n_retained_coherences
    trapped = (
        "" if retained else
        "\n  (a) Nothing couples the states inside it, because no coherences "
        "were retained and the coherences are what couple them. Retain them: "
        "Redfield, or RTD(order=2, coherences='auto')."
    )
    return type(error)(
        f"{error}\n\n"
        f"The smallest same-charge splitting is {ratio:.2e} times the "
        f"broadening, and {retained} coherences were retained. Two things make "
        f"that subspace a trap:{trapped}\n  (b) It is dynamically isolated -- "
        "if every level in it sits far below both chemical potentials on the "
        "scale of the temperature, the charge cannot change and the subspace "
        "cannot be left. Then the model really does have a conserved quantity, "
        "no method will produce a unique answer, and the fix is a mechanism "
        "that connects the states: a Zeeman field to split them, a spin-flip "
        "or hopping term, or an operating point where transport actually "
        "happens."
    )


def _solve_rtd(
    system: System,
    method: RTD,
    counters: tuple[tuple[str, ...], np.ndarray],
    counting: bool,
    energy: bool = False,
    placement: str = "cut",
) -> Result:
    basis = PairBasis.from_charges(system.charges)
    n_populations = basis.n_populations
    # The partition comes first. Retention compares a splitting against a
    # broadening and the broadening is the escape rates, which are the diagonal
    # of the population block, so nothing about which coherences survive needs
    # a coherence block. Assembling them all and masking afterwards is what made
    # a seven-mode device spend ten seconds answering a question that the
    # population block answers in nine hundredths of one.
    populations_only = PairBasis(
        pairs=basis.pairs[:n_populations], n_populations=n_populations
    )
    # The escape rates are a population-block quantity, where the two
    # placements agree identically, so the partition never needs to know which
    # kernel is coming.
    population_kernel = first_order_kernel(system, populations_only)
    rates = reduction_module.escape_rates(population_kernel.total)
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
    # The kernel is built to match the reduction, not the other way round:
    # only the coherences the reduction keeps need their coherence-indexed
    # blocks, and building them for the rest is what makes a four-mode device
    # slow. At first order that goes further than skipping ``ff``: the coupling
    # term is Gamma^2, so with nothing retained no coherence is read at all and
    # the whole solve belongs on the population basis.
    positions = np.flatnonzero(keep)
    retained_coherences = positions[positions >= n_populations]
    if method.order < 2 and retained_coherences.size == 0:
        basis, keep, first = populations_only, keep[:n_populations], population_kernel
    else:
        first = first_order_kernel(
            system, basis, retained_coherences, placement=placement
        )
    # The vertex placement reads its energy weight at each vertex rather than
    # at the cut, so it needs a second kernel rather than a second contraction
    # of the first. Built on the settled basis and retention, so it matches
    # whichever of the two ``first`` is.
    line_kernel = (
        first_order_kernel(
            system, basis, retained_coherences,
            placement=placement, line_energy=True,
        )
        if energy and placement == "vertex" else None
    )
    kernel = _rtd_kernel(
        system, method, basis, counting, first, retained_coherences
    )
    # The coupling term is Gamma^2. At order 1 it is beyond the truncation, so
    # eliminating a coherence there means dropping it, not Schur-complementing
    # it [explainer:eq:K2].
    reduced, partition = reduction_module.reduce_kernel(
        kernel, system.energies, keep, include_coupling=method.order >= 2
    )

    trace = observables.trace_row(reduced)
    generator = reduced.total
    try:
        state = observables.stationary_state(generator, trace)
    except observables.StationaryStateError as error:
        raise _explain_if_degenerate(error, system, rates, partition) from error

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

    energies, heats = observables.energy_and_heat(
        kernel, state, weights, system, line_kernel=line_kernel
    ) if energy else (None, None)

    density = reduction_module.density_matrix(
        partition, kernel.total, state, system.energies, system.n_states,
        reconstruct=method.order >= 2,
    )
    return Result(
        energy_array=energies,
        heat_array=heats,
        method=method.name,
        system=system,
        density=density,
        counters=names,
        current_array=currents,
        noise_array=covariance,
        retained_coherences=partition.n_retained_coherences,
        escape_rates=rates,
        # A first-order kernel drops the coherences it does not retain rather
        # than Schur-complementing them, so it never divides by a splitting and
        # the gap condition does not apply to it.
        eliminated_coherences=(
            basis.n_coherences - partition.n_retained_coherences
            if method.order >= 2 else 0
        ),
    )


def solve(
    system: System,
    method: Method | str = "RTD2",
    *,
    counters: Mapping[str, Mapping[str, float]] | None = None,
    counting: bool = True,
    energy: bool = False,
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
    energy
        Also compute the energy and heat currents, as
        ``result.energy_current`` and ``result.heat_current``. First order
        only: at one line the line energy is fixed, and at second order it is
        integrated instead, which needs moments this package does not have.
        Asking for it at second order raises rather than returning a number
        that is wrong by an unbounded amount.

        Each closure carries its own weight, because which energy the line is
        fixed at depends on where the kernel reads its Fermi factor. ``RTD1``,
        ``Davies`` and ``ULE`` are the cut placement and take the pinned
        pair-energy difference of [explainer:eq:heatfirstweight]; ``Redfield``
        is the vertex placement and takes each vertex's own transition energy,
        which is the first moment of the same integral that gives its rate
        [explainer:eq:mom1]. Both are cutoff free, and the bandwidth term that
        polynomial division leaves beside the second cancels between a term's
        two factors.

    Returns
    -------
    Result
        Carrying the stationary state, the requested currents, and the
        diagnostics for whether the point is inside the method's domain.

    Raises
    ------
    MethodError
        If the method name is unknown, if ``energy`` is asked for at second
        order, or if the stationary state is not unique.
    """
    if energy:
        order = getattr(resolve_method(method), "order", 1)
        if order >= 2:
            raise MethodError(
                "energy and heat currents are first order only. At second "
                "order the line energy is integrated rather than pinned, and "
                "its moments (the reduced objects P\' and Q\' of the note\'s "
                "Sec. 14) are open. Use RTD1, Redfield, Davies or ULE, or "
                "drop energy=True."
            )
    resolved = resolve_method(method)
    counter_arrays = _counter_arrays(system, counters)
    if isinstance(resolved, RTD):
        return _solve_rtd(system, resolved, counter_arrays, counting, energy)
    if isinstance(resolved, Redfield):
        return _solve_rtd(
            system,
            RTD(order=1, coherences=reduction_module.KEEP),
            counter_arrays,
            counting,
            energy,
            placement="vertex",
        )
    if isinstance(resolved, (Davies, ULE)):
        return lindblad.solve_gkls(
            system, resolved, counter_arrays, counting, energy
        )
    raise MethodError(f"unhandled method {resolved!r}")
