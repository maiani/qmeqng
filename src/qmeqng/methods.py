"""Methods, results, and the front door ``solve(system, method) -> Result``.

The module is called ``methods`` rather than ``solve`` on purpose: a package
that exports a function ``solve`` must not also have a submodule named
``solve``, or ``from qmeqng import solve`` and ``import qmeqng.solve`` give
different objects and monkeypatching one silently sets an attribute on the
other.

One function, one call, no hidden state. ``solve`` is a function of a
:class:`~qmeqng.system.System` and a method; it mutates neither and returns a
frozen :class:`Result`. Running a second method on the same system is another
call.

The design decisions are in ``docs/api.md``. In one line each: methods are
objects so no option can be silently irrelevant; an unknown method raises rather than falling back to
another one; results are keyed by channel *name*; and the density matrix is a
density matrix, not a packed real vector with a layout documented elsewhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from . import diagnostics, lindblad, nambu, noninteracting, observables
from . import reduce as reduction_module
from .counting import check_order
from .kernel import Kernel, PairBasis
from .result import Result, StationaryState
from .rtd.first_order import dropped_coherence_weight, first_order_kernel
from .rtd.second_order import second_order_kernel
from .problem import Problem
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
        ``"auto"`` (the default) retains quasi-degenerate coherences using
        the criterion below. ``"keep"`` retains every same-sector coherence.
        ``"eliminate"`` restricts the stationary state to populations. At order
        1 it drops the coherences. At order 2 they contribute through a bare
        resolvent, an approximation that requires well-separated levels.

        Fully retained RTD1 evaluates the reservoir weight at the cut energy.
        :class:`Redfield` retains the same coherences and evaluates that weight
        at the individual vertices.
    degeneracy_threshold
        Used by ``"auto"``: retain the pair ``(a, b)`` when
        ``|E_a - E_b| < threshold * max[(Gamma_a + Gamma_b) / 2, C_ab]``, with
        ``Gamma_a`` the escape rate (first plus, at order 2, second order) and ``C_ab`` the
        pair's coupling scale in the first-order kernel; see
        :mod:`qmeqng.reduce`. A convergence parameter, not a convention --
        raising it must not move an observable, and a test asserts that.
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
    shift, which is also of GKLS form and differs only in nonsecular entries,
    inside the ``Gamma tau`` error bar [explainer:sec:threelamb].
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
    closure claims, and it appears only once the system is interacting.
    """

    name: str = field(default="Redfield", init=False)


@dataclass(frozen=True)
class NEGF:
    """The exact solution of a non-interacting system, at all orders in ``Gamma``.

    Landauer--Büttiker currents, Levitov--Lesovik--Klich cumulants and the
    Gaussian stationary state, from :mod:`qmeqng.negf`. It has no coupling
    domain, so it is what the weak-coupling methods here converge to, and a
    device can be solved perturbatively with its interaction and exactly
    without it:

        ng.solve(Hubbard(..., charging=U).wire(leads), "RTD2")
        ng.solve(Hubbard(..., charging=0.0).wire(leads), "NEGF")

    It raises :class:`MethodError` on an interacting system and does nothing
    cleverer. "Interacting" is decided on the ``System``, by comparing its
    Hamiltonian and its tunnelling amplitudes against their quadratic parts;
    :mod:`qmeqng.noninteracting` says how.

    It is the one method that reads superconducting leads: with a paired
    channel it solves the Nambu problem of :mod:`qmeqng.nambu` instead --
    Andreev and quasiparticle currents at any gap, the Josephson current in
    equilibrium, the subgap counting statistics of the normal leads, and the
    stationary state with its pair amplitudes.
    """

    name: str = field(default="NEGF", init=False)


Method = RTD | Davies | ULE | Redfield | NEGF

_NAMED: Mapping[str, Method] = {
    "RTD1": RTD(order=1),
    "RTD2": RTD(order=2),
    "Davies": Davies(),
    "ULE": ULE(),
    "Redfield": Redfield(),
    "NEGF": NEGF(),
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


def refuse_pairing(system: Problem | System, method: Method) -> None:
    """Raise unless ``method`` reads the pairing of ``system``.

    Two things pair electrons. A paired channel, which only ``NEGF`` reads:
    every other method would treat its components as two normal channels -- a
    wrong answer with nothing to show for it. And a pairing term in the
    Hamiltonian, which leaves the states without a charge: ``NEGF`` reads it
    in Nambu form and the first-order methods through parity sectors, while
    second-order ``RTD``, whose diagram tables are laid out by charge, refuses
    it. A normal system pays two attribute tests.

    Parameters
    ----------
    system
        The system to be solved.
    method
        The resolved method.

    Raises
    ------
    MethodError
        If paired reservoirs sit at different chemical potentials, which no
        stationary method can solve; if any channel is paired and ``method``
        is not ``NEGF``; or if the Hamiltonian pairs electrons and ``method``
        is second-order ``RTD``.
    """
    if not system.conserves_charge and isinstance(method, RTD) and method.order >= 2:
        raise MethodError(
            "the Hamiltonian pairs electrons, so its states carry a parity "
            f"and no charge, and {method.name} is built on charge sectors; "
            "the first-order methods and NEGF read it"
        )
    if system.pairing is None:
        return
    rows = np.any(system.pairing != 0.0, axis=1)
    potentials = sorted(set(np.asarray(system.mu)[rows].tolist()))
    if len(potentials) > 1:
        raise MethodError(
            f"superconducting reservoirs sit at chemical potentials {potentials}; "
            "the phase difference between two of them winds at the difference "
            "(the AC Josephson effect), so there is no stationary state, and "
            f"{method.name} solves for one"
        )
    if isinstance(method, NEGF):
        return
    paired = [
        name for name, flag in zip(system.channel_names, rows, strict=True) if flag
    ]
    raise MethodError(
        f"channels {paired} are paired by a superconducting gap, and "
        f"{method.name} would drop the pairing and solve them as normal "
        "channels; only NEGF reads it, for a non-interacting device"
    )


def _counter_arrays(
    system: Problem | System, counters: Mapping[str, Mapping[str, float]] | None
) -> tuple[tuple[str, ...], np.ndarray]:
    """``(names, weights)``, weights ``(n_counters, n_channels)``.

    ``None`` is one counter per channel, named after it.
    """
    if counters is None:
        return system.channel_names, np.eye(system.n_channels)
    names = tuple(counters)
    weights = np.zeros((len(names), system.n_channels))
    for row, name in enumerate(names):
        for channel, value in counters[name].items():
            weights[row, system.channel(channel)] = float(value)
    return names, weights


@dataclass(frozen=True)
class RTDLayout:
    """What the reduction decides, before any expensive block is built.

    Everything here is settled by the first-order kernel and the spectrum:
    which coherences survive elimination, and therefore which basis the kernel
    is built on and which coherence-indexed second-order blocks are needed at
    all. The second-order escape rates can enlarge the retained set once that
    kernel exists; :func:`_rtd_refine` does it.
    Separating it from the build is what lets a caller reuse one expensive
    second-order kernel across several solves that share a layout
    [:func:`~qmeqng.sweep.solve_coupling_sweep`].

    Attributes
    ----------
    basis
        The layout the kernel is built on: the full pair basis, or the
        population-only slice when nothing coherent survives at order 1.
    keep
        Boolean over ``basis``; true on the retained positions.
    rates
        ``(n_populations,)`` escape rates, which set the broadening.
    retained_coherences
        Positions in ``basis`` of the coherences kept as dynamical variables.
    population_kernel
        The order-1 kernel on the population-only slice, built here because the
        escape rates are its diagonal. It *is* the order-1 kernel whenever
        ``basis`` is that slice, and :func:`_rtd_first_order` returns it rather
        than building it again.
    coupling
        ``(full basis size,)``; :func:`~qmeqng.reduce.coupling_scale` of the
        first-order kernel, which the ``"auto"`` partition compares the
        splittings against beside the escape rates. ``None`` for the other
        modes, which do not compare anything.
    """

    basis: PairBasis
    keep: np.ndarray
    rates: np.ndarray
    retained_coherences: np.ndarray
    population_kernel: Kernel
    coupling: np.ndarray | None = None

    @property
    def populations_only(self) -> bool:
        """Whether the kernel basis carries no coherences at all.

        Returns
        -------
        bool
            True when ``basis`` is the population-only slice.
        """
        return self.basis.size == self.basis.n_populations

    @property
    def signature(self) -> tuple:
        """What two layouts must share to admit the same second-order kernel.

        Returns
        -------
        tuple
            Hashable; the basis shape and the retained positions.
        """
        return (
            self.basis.size,
            self.basis.n_populations,
            tuple(int(position) for position in self.retained_coherences),
        )


def _rtd_layout(
    system: System, method: RTD, second_rates: np.ndarray | None = None
) -> RTDLayout:
    """Settle which coherences survive, and on which basis the kernel is built.

    ``second_rates`` are the second-order escape rates, which exist only once
    an order-2 kernel has been built; :func:`_rtd_refine` passes them, and they
    add to the first-order ones in the broadening.
    """
    basis = PairBasis.from_sectors(system.sectors)
    n_populations = basis.n_populations
    # The partition comes first. Retention compares a splitting against a
    # broadening: the escape rates, which are the diagonal of the population
    # block, and under "auto" the coupling scale of each coherence in the
    # first-order kernel. Neither needs a second-order block.
    populations_only = PairBasis(
        pairs=basis.pairs[:n_populations], n_populations=n_populations
    )
    # The escape rates are a population-block quantity, where the two
    # placements agree identically, so the partition never needs to know which
    # kernel is coming.
    population_kernel = first_order_kernel(system, populations_only)
    rates = reduction_module.escape_rates(population_kernel.total)
    mode = method.coherences
    # "auto" retains the same coherences at both orders, judged by the same
    # first-order scales. At order 1 a coherence that is not retained is
    # dropped rather than eliminated, which costs O(Gamma / dE) for a split
    # pair and is exact for one nothing drives -- but for a quasi-degenerate,
    # driven pair it is an O(1) error and makes the answer depend on the basis
    # chosen inside the degenerate subspace [docs/derivations.md §4.12].
    coupling = None
    if mode == reduction_module.AUTO:
        # The escape rates miss the principal-value part of the kernel, which
        # acts on a coherence as a field of order Gamma even where every real
        # rate is exponentially small, as in a Coulomb valley
        # [:mod:`qmeqng.reduce`]. Reading it needs the coherence rows and
        # columns of the first-order kernel, which are cheap beside the
        # second-order blocks this partition decides about.
        coupling = reduction_module.coupling_scale(
            first_order_kernel(system, basis).total
        )
    broadening = rates if second_rates is None else rates + second_rates
    keep = reduction_module.retention_mask(
        basis,
        system.energies,
        broadening,
        mode=mode,
        threshold=method.degeneracy_threshold,
        coupling=coupling,
    )
    # The kernel is built to match the reduction, not the other way round:
    # only the coherences the reduction keeps need their coherence-indexed
    # blocks, which dominate the cost of a device with several modes. At
    # first order that goes further than skipping ``ff``: the coupling
    # term is Gamma^2, so with nothing retained no coherence is read at all and
    # the whole solve belongs on the population basis.
    positions = np.flatnonzero(keep)
    retained_coherences = positions[positions >= n_populations]
    if method.order < 2 and retained_coherences.size == 0:
        basis, keep = populations_only, keep[:n_populations]
    return RTDLayout(
        basis=basis,
        keep=keep,
        rates=rates,
        retained_coherences=retained_coherences,
        population_kernel=population_kernel,
        coupling=coupling,
    )


def _rtd_refine(
    system: System, method: RTD, layout: RTDLayout, second: Kernel | None
) -> RTDLayout | None:
    """The layout with cotunneling in the broadening, or ``None`` if unchanged.

    Where the first-order field vanishes -- at the particle--hole point of an
    Anderson dot -- and the first-order rates are exponentially small, the only
    broadening a quasi-degenerate pair has is second order. Its escape rates are
    the diagonal of the order-2 population block, so they exist only after the
    build the layout decides, and a retained set they enlarge needs that build
    again. The population block does not depend on which coherences are
    retained, so one pass settles it.
    """
    if second is None or method.coherences != reduction_module.AUTO:
        return None
    populations = layout.basis.populations
    second_rates = np.abs(
        reduction_module.escape_rates(second.total[populations, populations])
    )
    refined = _rtd_layout(system, method, second_rates)
    return None if refined.signature == layout.signature else refined


def _rtd_kernels(
    system: System,
    method: RTD,
    counting: bool,
    placement: str = "cut",
    lead_resolved: bool = False,
    energy_counting: bool = False,
) -> tuple[RTDLayout, Kernel, Kernel | None]:
    """The settled layout and the kernels of both orders on it."""
    layout = _rtd_layout(system, method)
    second = _rtd_second_order(
        system,
        method,
        layout,
        counting,
        lead_resolved=lead_resolved,
        energy_counting=energy_counting,
    )
    refined = _rtd_refine(system, method, layout, second)
    if refined is not None:
        layout = refined
        second = _rtd_second_order(
            system,
            method,
            layout,
            counting,
            lead_resolved=lead_resolved,
            energy_counting=energy_counting,
        )
    first = _rtd_first_order(
        system,
        layout,
        placement,
        lead_resolved=lead_resolved,
        energy_counting=energy_counting,
    )
    return layout, first, second


def _rtd_first_order(
    system: System,
    layout: RTDLayout,
    placement: str = "cut",
    lead_resolved: bool = False,
    energy_counting: bool = False,
) -> Kernel:
    """The order-1 kernel on the layout's basis. Linear in the coupling scale."""
    if layout.populations_only and not (lead_resolved or energy_counting):
        return layout.population_kernel
    return first_order_kernel(
        system,
        layout.basis,
        layout.retained_coherences,
        placement=placement,
        lead_resolved=lead_resolved,
        energy_counting=energy_counting,
    )


def _rtd_second_order(
    system: System,
    method: RTD,
    layout: RTDLayout,
    counting: bool,
    lead_resolved: bool = False,
    energy_counting: bool = False,
) -> Kernel | None:
    """The order-2 kernel on the layout's basis, or ``None`` at order 1.

    Quadratic in the coupling scale, where :func:`_rtd_first_order` is linear.

    ``layout.retained_coherences`` decides which of the three coherence-indexed
    second-order blocks get built. They are needed exactly on those positions,
    and they cost four times the diagram families, so the reduction is decided
    first and the kernel built to match [explainer:sec:partial].

    This is the expensive call -- on a 16-state, 4-channel point it is the
    whole solve to within a per cent -- and the only one in the RTD path that
    is worth reusing across systems that differ solely by a coupling scale.
    """
    if method.order < 2:
        return None
    return second_order_kernel(
        system,
        layout.basis,
        counting=counting,
        retained=layout.retained_coherences,
        lead_resolved=lead_resolved,
        energy_counting=energy_counting,
    )


def _rtd_generator(
    system: System, layout: RTDLayout, first: Kernel, second: Kernel | None
) -> Kernel:
    """``Sigma`` plus ``L_0``, transfer resolved, at the requested order."""
    kernel = first if second is None else first + second
    # L_0 transfers nothing, so it belongs in the q = 0 block; putting it there
    # rather than adding it later keeps `kernel.total` the generator itself and
    # leaves every counting moment untouched, since a zero transfer contributes
    # nothing to any moment.
    free = layout.basis.free_liouvillian(system.energies)
    zero = tuple([0] * system.n_channels)
    blocks = dict(kernel.blocks)
    blocks[zero] = blocks.get(zero, 0.0) + free
    return Kernel(
        basis=layout.basis,
        blocks=blocks,
        derivatives=kernel.derivatives,
        n_channels=system.n_channels,
        lead_blocks=kernel.lead_blocks,
        energy_moments=kernel.energy_moments,
    )


def _explain_if_degenerate(
    error: observables.StationaryStateError,
    system: System,
    rates: np.ndarray,
    partition: reduction_module.Reduction,
) -> observables.StationaryStateError:
    """Add the two things that make a stationary state non-unique, and the fix.

    A near-degenerate same-sector subspace does it in two quite different ways,
    and they need opposite responses, so the message names both rather than
    guessing. The bare error is accurate and unhelpful: the reader is usually
    looking at a spinful dot at zero field, which is the most ordinary model
    there is, and will go hunting for a bug in it.
    """
    sectors = system.sectors
    ratio = diagnostics.splitting_over_broadening(
        system.energies, sectors.labels, rates
    )
    if ratio > reduction_module.DEFAULT_THRESHOLD:
        return error
    retained = partition.n_retained_coherences
    trapped = (
        ""
        if retained
        else "\n  (a) Nothing couples the states inside it, because no coherences "
        "were retained and the coherences are what couple them. Retain them: "
        "Redfield, or RTD(order=2, coherences='auto')."
    )
    return type(error)(
        f"{error}\n\n"
        f"The smallest same-{sectors.symmetry} splitting is {ratio:.2e} times the "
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
    cumulant_order: int | None = None,
) -> Result:
    """Build the kernel the request needs on its layout, then solve it."""
    lead_resolved = energy and method.order >= 2
    # The second-order energy noise needs the device-energy counting field at both
    # orders, in the same convention; the first-order noise uses the pinned
    # tilt, which needs nothing extra.
    energy_counting = energy and counting and method.order >= 2
    layout, first, second = _rtd_kernels(
        system,
        method,
        counting,
        placement,
        lead_resolved=lead_resolved,
        energy_counting=energy_counting,
    )
    return _rtd_result(
        system,
        method,
        counters,
        counting,
        energy,
        placement,
        layout,
        first,
        second,
        cumulant_order=cumulant_order,
    )


def _rtd_energy(
    system: System,
    method: RTD,
    placement: str,
    layout: RTDLayout,
    kernel: Kernel,
    reduced: Kernel,
    state: np.ndarray,
    weights: np.ndarray,
    counting: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Energy and heat currents per counter, and with ``counting`` their covariance.

    ``kernel`` is the unreduced generator and ``reduced`` its reduction, on
    which the stationary state lives. At order 1 the reduction only drops the
    coherences it does not retain, so ``reduced`` is ``kernel`` restricted to
    the retained positions, and both orders read it.
    """
    second_order = method.order >= 2
    # The vertex placement reads its energy weight at each vertex rather than
    # at the cut, so it needs a second kernel rather than a second contraction
    # of the first, built on the same basis and restricted the same way.
    line_kernel = (
        reduction_module.reduce_kernel(
            first_order_kernel(
                system,
                layout.basis,
                layout.retained_coherences,
                placement=placement,
                line_energy=True,
            ),
            system.energies,
            layout.keep,
            include_coupling=False,
        )[0]
        if placement == "vertex"
        else None
    )
    energies, heats = observables.energy_and_heat(
        reduced,
        state,
        weights,
        system,
        line_kernel=line_kernel,
        second_order=second_order,
    )
    if not counting:
        return energies, heats, None
    if second_order:
        # The lead energy is the device energy each channel delivers, counted
        # at the vertices [explainer:eq:deviceenergytilt], plus the contact
        # term, whose moments the second-order kernel carries
        # [explainer:eq:contactmoments].
        moments = reduced
    elif placement == "cut":
        # The energy counting field needs the line energy pinned, which the
        # cut placement does at one line.
        moments = replace(
            reduced,
            energy_moments=observables.pinned_energy_moments(
                reduced,
                system.energies,
            ),
        )
    else:
        # The vertex placement reads the line energy at each vertex, so it has
        # no energy counting field.
        return energies, heats, None
    _, covariance = observables.device_energy_covariance(
        moments,
        reduced.total,
        state,
        observables.energy_counters(weights, system.mu),
    )
    return energies, heats, covariance


def _rtd_result(
    system: System,
    method: RTD,
    counters: tuple[tuple[str, ...], np.ndarray],
    counting: bool,
    energy: bool,
    placement: str,
    layout: RTDLayout,
    first: Kernel,
    second: Kernel | None,
    cumulant_order: int | None = None,
) -> Result:
    """Reduce, solve and report. Everything here is cheap beside the build."""
    kernel = _rtd_generator(system, layout, first, second)
    # The coupling term is Gamma^2. At order 1 it is beyond the truncation, so
    # eliminating a coherence there means dropping it, not Schur-complementing
    # it [explainer:eq:K2].
    reduced, partition = reduction_module.reduce_kernel(
        kernel, system.energies, layout.keep, include_coupling=method.order >= 2
    )

    trace = observables.trace_row(reduced)
    generator = reduced.total
    try:
        state = observables.stationary_state(generator, trace)
    except observables.StationaryStateError as error:
        raise _explain_if_degenerate(error, system, layout.rates, partition) from error

    names, weights = counters
    if counting:
        currents, covariance = observables.cumulants(reduced, generator, state, weights)
    else:
        currents = np.array(
            [observables.current(reduced, generator, state, row) for row in weights]
        )
        covariance = None

    energies, heats, energy_covariance = (
        _rtd_energy(
            system,
            method,
            placement,
            layout,
            kernel,
            reduced,
            state,
            weights,
            counting,
        )
        if energy
        else (None, None, None)
    )
    density = reduction_module.density_matrix(
        partition,
        kernel.total,
        state,
        system.energies,
        system.n_states,
        reconstruct=method.order >= 2,
    )
    cumulant_array = (
        None
        if cumulant_order is None
        else observables.higher_cumulants(reduced, weights, cumulant_order)
    )
    # At order 1 a coherence that is not retained is dropped, not eliminated;
    # at order 2 it is eliminated, which the gap screen covers instead.
    dropped, dropped_weight = (
        dropped_coherence_weight(system, layout.rates, layout.retained_coherences)
        if method.order < 2
        else (0, 0.0)
    )
    return Result(
        dropped_coherences=dropped,
        dropped_coherence_weight=dropped_weight,
        cumulant_array=cumulant_array,
        energy_covariance_array=energy_covariance,
        energy_array=energies,
        heat_array=heats,
        method=method.name,
        state=StationaryState(system, density, layout.rates),
        counters=names,
        current_array=currents,
        noise_array=covariance,
        retained_coherences=partition.n_retained_coherences,
        # A first-order kernel drops the coherences it does not retain rather
        # than Schur-complementing them, so it never divides by a splitting and
        # the gap condition does not apply to it.
        eliminated_coherences=(
            layout.basis.n_coherences - partition.n_retained_coherences
            if method.order >= 2
            else 0
        ),
    )


def solve(
    system: Problem | System,
    method: Method | str = "RTD2",
    *,
    counters: Mapping[str, Mapping[str, float]] | None = None,
    counting: bool = True,
    energy: bool = False,
    cumulant_order: int | None = None,
) -> Result:
    """Solve one problem with one method.

    Parameters
    ----------
    system
        A :class:`~qmeqng.problem.Problem`, as :meth:`Hubbard.wire` returns,
        or a :class:`~qmeqng.system.System` already diagonalised. The kernel
        methods build the many-body eigensystem of a problem here, and a
        problem too large for it raises here; ``"NEGF"`` solves a problem from
        its single-particle terms, at any size.
    method
        A method object, or one of ``"RTD1"``, ``"RTD2"``, ``"Davies"``,
        ``"ULE"``, ``"Redfield"``, ``"NEGF"``. Unknown names raise.
    counters
        ``{name: {channel: weight}}``. Defaults to one counter per channel.
    counting
        Compute the second cumulant as well as the first. Skipping it avoids
        the counting integrals and the pseudo-inverse.
    energy
        Also compute the stationary energy and heat currents, as
        ``result.energy_current`` and ``result.heat_current``. At RTD2 these
        use the stationary energy-continuity identity: the device-energy
        contraction of the lead-resolved kernel plus its cutoff-free contact
        term [explainer:eq:energyward, explainer:eq:contactcomplex]. With ``counting=True``,
        RTD1, RTD2, Davies, ULE and normal-state NEGF also return energy,
        heat and mixed covariances. Redfield supplies their mean currents.
        Nambu NEGF rejects ``energy=True``. At RTD2 the device energy is
        counted at the vertices and the contact term by its composite line [explainer:eq:deviceenergytilt,
        explainer:eq:contactmoments].

        Each closure carries its own weight, because which energy the line is
        fixed at depends on where the kernel reads its Fermi factor. ``RTD1``,
        ``Davies`` and ``ULE`` are the cut placement and take the pinned
        pair-energy difference of [explainer:eq:heatfirstweight]; ``Redfield``
        is the vertex placement and takes each vertex's own transition energy,
        which is the first moment of the same integral that gives its rate
        [explainer:eq:mom1]. Both are cutoff free, and the bandwidth term that
        polynomial division leaves beside the second cancels between a term's
        two factors.
    cumulant_order
        For integer orders 1 through 4, return ``C_1 .. C_n`` of every counter as
        ``result.cumulants``, from the leading eigenvalue of the tilted
        generator with its memory term (:func:`observables.counting_cumulants`);
        ``NEGF`` returns the exact ones. ``C_1`` and ``C_2`` agree with
        ``current`` and ``noise`` to roundoff.

    Returns
    -------
    Result
        Carrying the stationary state, the requested currents, and the
        diagnostics for whether the point is inside the method's domain.

    Raises
    ------
    MethodError
        If the method name is unknown, if ``"NEGF"`` is asked of an
        interacting system, if ``RTD2`` is asked for ``energy`` on a system
        without single-particle couplings, if a channel is paired, which only
        ``"NEGF"`` reads, or if the Hamiltonian pairs electrons and the method
        is ``RTD2`` (:func:`refuse_pairing`). With pairing,
        ``"NEGF"`` itself refuses superconductors at different chemical
        potentials, energy currents, and counting that tells the
        superconducting channels apart. With static device pairing, only
        normal channels may have nonzero counting weights.
    StationaryStateError
        If the stationary state is not unique -- a decoupled sector or a
        conserved quantity -- whichever method is asked.
    BasisTooLargeError
        If a kernel method is asked of a problem whose many-body eigensystem,
        or whose pair basis, would not fit in memory.
    """
    resolved = resolve_method(method)
    refuse_pairing(system, resolved)
    if (
        energy
        and isinstance(resolved, RTD)
        and resolved.order >= 2
        and system.couplings is None
    ):
        raise MethodError(
            "RTD2 energy and heat currents need the microscopic "
            "single-particle channel couplings for the contact term. Build "
            "the System with System.from_hamiltonian, or supply its couplings "
            "array explicitly."
        )
    if cumulant_order is not None:
        try:
            cumulant_order = check_order(cumulant_order)
        except ValueError as error:
            raise MethodError(str(error)) from error
    counter_arrays = _counter_arrays(system, counters)
    if isinstance(resolved, NEGF):
        try:
            return noninteracting.solve_negf(
                system,
                resolved,
                counter_arrays,
                counting,
                energy,
                cumulant_order=cumulant_order,
            )
        except (
            noninteracting.InteractingSystemError,
            nambu.UnsupportedModelError,
        ) as error:
            raise MethodError(str(error)) from error
    if isinstance(system, Problem):
        # The kernel methods work on the many-body eigenbasis; building it is
        # where a problem's size is met.
        system = system.system()
    if isinstance(resolved, RTD):
        return _solve_rtd(
            system,
            resolved,
            counter_arrays,
            counting,
            energy,
            cumulant_order=cumulant_order,
        )
    if isinstance(resolved, Redfield):
        # The first-order kernel with every coherence kept, at the vertex
        # placement; the result carries the name it was asked for.
        result = _solve_rtd(
            system,
            RTD(order=1, coherences=reduction_module.KEEP),
            counter_arrays,
            counting,
            energy,
            placement="vertex",
            cumulant_order=cumulant_order,
        )
        return replace(result, method=resolved.name)
    if isinstance(resolved, (Davies, ULE)):
        return lindblad.solve_gkls(
            system,
            resolved,
            counter_arrays,
            counting,
            energy,
            cumulant_order=cumulant_order,
        )
    raise MethodError(f"unhandled method {resolved!r}")


@dataclass(frozen=True)
class RelaxationSpectrum:
    """The slow poles of the reduced propagator, and the kernel they come from.

    Attributes
    ----------
    method
        The method's name, e.g. ``"RTD2"``.
    memory
        Whether the Laplace derivative entered the poles.
    eigenvalues
        ``(n,)`` complex, the poles ``lambda`` of ``[z - K(z)]^{-1}``, sorted by
        decay rate ``-Re lambda``, so the stationary ``0`` comes first. A mode
        decays as ``exp(lambda t)``.
    vectors
        ``(n, n)``, the right eigenvectors as columns, on the reduced basis.
    generator
        ``(n, n)``, ``K(0)`` including the free Liouvillian: the generator
        :func:`solve` finds the stationary state of.
    derivative
        ``(n, n)``, the true Laplace derivative ``dK/dz`` at ``z = 0``, in the
        orientation of :data:`~qmeqng.observables.LAPLACE_ORIENTATION`.
    positions
        The retained positions of :attr:`basis`, in the order of the rows.
    basis
        The full pair basis the kernel was built on.
    """

    method: str
    memory: bool
    eigenvalues: np.ndarray
    vectors: np.ndarray
    generator: np.ndarray
    derivative: np.ndarray
    positions: np.ndarray
    basis: PairBasis


def relaxation_spectrum(
    system: Problem | System,
    method: Method | str = "RTD2",
    *,
    memory: bool | None = None,
) -> RelaxationSpectrum:
    """The relaxation modes of the reduced density matrix, to the kernel's order.

    The reduced propagator is ``[z - K(z)]^{-1}``, with ``K`` the kernel plus
    the free Liouvillian, and its poles are the rates and frequencies at which
    a perturbed state returns to the stationary one. :func:`solve` needs only
    ``K(0)``: the stationary state solves ``K(0) rho = 0`` exactly, at every
    order. The poles also need the kernel's frequency dependence. Linearising
    it [explainer:sec:poleexpansion], ``K(z) = K(0) + z K_z``, they solve the
    generalized eigenproblem

        K(0) v = lambda (1 - K_z) v.

    ``lambda K_z`` is one order higher than the kernel it differentiates, so a
    consistent spectrum at order 2 needs the first-order ``K_z``, while the
    eigenvalues of ``K(0)`` alone -- a time-local generator -- miss a term of
    their own order. At order 1 the same term is beyond the truncation.
    Hence the default: ``memory`` is on from order 2, off at order 1. Its size
    is ``Gamma / max(Delta, pi T)`` relative, with ``Delta`` the distance of a
    transition from the nearest chemical potential, and ``lambda / T`` on a
    thermally activated rate.

    Only the first-order derivative is assembled. ``lambda`` times the
    second-order one is ``O(Gamma^3)``, beyond any kernel here, as dropping
    ``K_zz`` is (:func:`~qmeqng.observables.counting_cumulants` makes the same
    truncation). The eliminated coherences enter through the same Schur
    complement as in :func:`solve`, with its derivative.

    Parameters
    ----------
    system
        A :class:`~qmeqng.problem.Problem` or a diagonalised
        :class:`~qmeqng.system.System`.
    method
        An ``RTD`` method or its name. Only the real-time kernels carry a
        Laplace derivative. ``RTD(order=1, coherences="keep")`` keeps the
        coherences that order 1 would otherwise drop.
    memory
        Include ``K_z``. ``None`` (the default) means ``order >= 2``.

    Returns
    -------
    RelaxationSpectrum

    Raises
    ------
    MethodError
        If ``method`` is not a real-time kernel, or :func:`refuse_pairing`
        refuses the system.
    """
    resolved = resolve_method(method)
    if not isinstance(resolved, RTD):
        raise MethodError(
            f"relaxation_spectrum needs a real-time kernel, got "
            f"{type(resolved).__name__}; "
            "only RTD carries the Laplace derivative of its kernel"
        )
    refuse_pairing(system, resolved)
    if isinstance(system, Problem):
        system = system.system()
    if memory is None:
        memory = resolved.order >= 2

    # The second-order derivative would be O(Gamma^3) in the poles; building
    # it means building the counting blocks, which is the expensive part.
    layout, first, second = _rtd_kernels(system, resolved, False)
    kernel = _rtd_generator(system, layout, first, second)
    reduced, partition = reduction_module.reduce_kernel(
        kernel,
        system.energies,
        layout.keep,
        include_coupling=resolved.order >= 2,
    )
    generator = reduced.total
    derivative = observables.LAPLACE_ORIENTATION * reduced.total_derivative
    identity = np.eye(generator.shape[0])
    if memory:
        eigenvalues, vectors = _generalized_eig(generator, identity - derivative)
    else:
        eigenvalues, vectors = np.linalg.eig(generator)
    order = np.lexsort((np.abs(eigenvalues.imag), -eigenvalues.real))
    return RelaxationSpectrum(
        method=resolved.name,
        memory=bool(memory),
        eigenvalues=eigenvalues[order],
        vectors=vectors[:, order],
        generator=generator,
        derivative=derivative,
        positions=partition.retained,
        basis=layout.basis,
    )


def _generalized_eig(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a v = lambda b v`` with ``b = 1 - K_z`` close to the identity.

    ``K_z`` is ``O(Gamma / T)``, so ``b`` is invertible and the problem is the
    ordinary one for ``b^{-1} a``. Solving it that way keeps every eigenvalue
    finite, which a QZ solve does not promise.
    """
    return np.linalg.eig(np.linalg.solve(b, a))
