"""GKLS generators: the Davies (secular) closure and the universal Lindblad equation.

A superoperator generates a completely positive, trace-preserving semigroup if
and only if it can be written [explainer:eq:gklsform]

    drho/dt = -i [H, rho] + sum_k ( L_k rho L_k^dag - (1/2){L_k^dag L_k, rho} )

That is a **form**, not an approximation: it says nothing about where ``H`` and
the ``L_k`` come from. Both methods here land in it, and they differ in exactly
two places -- how the jump operators are built, and how the Hamiltonian shift
interpolates off the diagonal.

## Davies

Davies' weak-coupling limit resolves the coupling operator by Bohr frequency
[explainer:eq:davies]: one jump operator per ``(channel, direction, transition
energy)``. The frequency decomposition presupposes that distinct Bohr
frequencies are *resolvable*, so degenerate and near-degenerate transitions must
be grouped, and the limit is not uniform in the level spacing -- which is why
:func:`bohr_groups` takes an explicit tolerance rather than hiding one. A secular
generator cannot produce a coherence between two states whose transitions to a
common third state have different energies, which is precisely the physics a
coherence-weighted observable probes.

## ULE

The universal Lindblad equation of Nathan & Rudner, PRB 102, 115109 (2020),
keeps every nonsecular term and reaches GKLS form by replacing the arithmetic
mean of the two Fermi factors with the **geometric** mean
[explainer:eq:geom] -- a coefficient that factorises as
``sqrt(f_1) sqrt(f_2)`` can be absorbed into one operator acting from the left
and its adjoint from the right. That gives **one jump operator per channel and
direction** rather than one per transition [explainer:eq:Jin]:

    J_in^c  = sum_{ba} sqrt(f_c(E_b - E_a))     C^c_{ba}  |b><a|
    J_out^c = sum_{ba} sqrt(1 - f_c(E_b - E_a)) conj(C^c_{ba}) |a><b|

with ``C^c`` the creation amplitudes of :class:`~qmeqng.system.System`.

Using one jump per channel rather than one per transition is what keeps the
nonsecular terms at all. The two means agree exactly whenever the two transition
energies coincide, so both methods share every golden-rule rate. They differ
in the nonsecular sector, at relative order
``Gamma tau``.

## The three Lamb shifts, and the one derived here

All three closures give a shift of the form "weight times two amplitudes, summed
over the intermediate state", and differ only in the weight
[explainer:sec:threelamb]. With ``S(x) = -phi(x)`` the single-argument
principal value:

| closure | weight ``w(x1, x2)`` |
|---|---|
| Davies / secular | ``S(x1)`` if ``x1 == x2``, else 0 |
| Bloch--Redfield | ``[S(x1) + S(x2)] / 2`` |
| ULE, lower intermediate | ``[S(x1) + S(x2)] / 2 + delta_f(-x1, -x2)`` |
| ULE, upper intermediate | ``[S(y1) + S(y2)] / 2 + delta_f(y1, y2)`` |

All three agree on the diagonal, where the level shift is ordinary second-order
perturbation theory and is not a matter of choice. Off the diagonal the shift is
*not determined at this order*: the closures differ there by ``O(Gamma tau)``,
which is the error bar of any second-order Markovian generator.

The correction is fixed by Nathan--Rudner D7 and the **corrected** D8 in
PRB 104, 119901 (2021), Eq. (6), not by imposing the diagonal alone:

    delta_f(u,v) = (1/2) P int dz [sqrt(f(u-z))-sqrt(f(v-z))]^2/z
    lower intermediate: mean(S(x1), S(x2)) + delta_f(-x1, -x2)
    upper intermediate: mean(S(y1), S(y2)) + delta_f(y1, y2)

Here x_i=(E_bi-E_a-mu)/T and y_i=(E_c-E_bi-mu)/T. The first path
emits into an empty bath state, the second absorbs an occupied one. Reversing
the lower path's integration variable reverses both scaled arguments,
including mu. S is even; delta_f is not. Both logarithmic bandwidth terms
have the same negative sign and sum to the fermionic anticommutator.
See [explainer:eq:lamuleclosed] and the direct-integral tests. Shared oracle
lineage is a consistency check, not independent evidence for this formula.

## Counting

A GKLS generator is memoryless, so its kernel has **no** ``z`` dependence: the
``derivatives`` of the returned :class:`~qmeqng.kernel.Kernel` are empty and the
non-Markovian term of the noise formula vanishes identically rather than being
switched off by a flag. Only the sandwich terms transfer charge
[explainer:eq:tiltedgksl]; the anticommutator halves and the commutator carry
zero transfer.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from . import observables, reduce, specfunc
from .kernel import Kernel, PairBasis
from .result import Result, StationaryState
from .rtd.first_order import dropped_coherence_weight
from .system import System

if TYPE_CHECKING:  # pragma: no cover - imported for annotations only
    from .methods import ULE, Davies


# Quadrature breakpoints closer than this, relative to their size, are merged.
# The breakpoints are |first| and |second|, which coincide to roundoff for a
# particle-hole symmetric pair; quad then gets a subinterval of width ~1e-15,
# fails on it, and returns the correction several per cent off.
BREAKPOINT_TOLERANCE = 1.0e-9

# Bohr frequencies closer than this, in units of temperature, are one group for
# the secular closure. Davies' limit is not uniform in the level spacing, so
# this is a modelling choice and it is exposed rather than hidden.
BOHR_TOLERANCE = 1.0e-8


@lru_cache(maxsize=4096)
def ule_shift_correction(first: float, second: float) -> float:
    """The ULE's Fermi correction to the arithmetic Lamb-shift weight.

        delta_f(x, y) = (1/2) P int dv [sqrt(f(x - v)) - sqrt(f(y - v))]^2 / v

    from Nathan & Rudner, PRB 102, 115109 (2020), D7, with D8 as corrected in
    PRB 104, 119901 (2021), Eq. (6) [explainer:eq:lamuleclosed]. It is the
    same function for both intermediate states; only the arguments differ:

    * lower intermediate ``a``: ``((E_a - E_b + mu)/T, (E_a - E_b' + mu)/T)``.
      The path emits into an empty lead state, ``+P int sqrt(h h) / v`` with
      ``h = 1 - f``, and reversing ``v`` turns that into ``delta_f(-x, -y)``;
    * upper intermediate ``c``: ``((E_c - E_b - mu)/T, (E_c - E_b' - mu)/T)``.
      The path absorbs an occupied lead state, ``-P int sqrt(f f) / v``.

    Both corrections add to the arithmetic mean of the digamma weights. They
    vanish at equal arguments, so the diagonal cannot test this mapping; the
    direct principal-value tests in ``tests/test_lindblad.py`` do.

    Parameters
    ----------
    first, second
        The two scaled transition energies the correction compares.

    Returns
    -------
    float
        Dimensionless; :func:`lamb_shift` supplies the two amplitudes and the
        ``1 / (2 pi)``.
    """
    if first == second:
        return 0.0

    def numerator(value: float) -> float:
        return (
            0.5
            * (
                math.sqrt(float(expit(value - first)))
                - math.sqrt(float(expit(value - second)))
            )
            ** 2
        )

    reach = max(400.0, abs(first) + 80.0, abs(second) + 80.0)
    points: list[float] = []
    for value in sorted(abs(x) for x in (first, second) if abs(x) > 1e-13):
        if not points or value - points[-1] > BREAKPOINT_TOLERANCE * max(1.0, value):
            points.append(value)
    result, _ = quad(
        lambda value: (numerator(value) - numerator(-value)) / value,
        1.0e-13,
        reach,
        points=points or None,
        limit=400,
        epsabs=1.0e-13,
        epsrel=1.0e-11,
    )
    return float(result)


def bohr_groups(frequencies: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """Indices of transitions sharing a Bohr frequency, within ``tolerance``.

    Parameters
    ----------
    frequencies
        ``(n_transitions,)``; each transition's Bohr frequency.
    tolerance
        How close two frequencies must be to share a group.

    Returns
    -------
    list of numpy.ndarray
        Integer index arrays, one per group.
    """
    order = np.argsort(frequencies)
    groups: list[list[int]] = []
    for index in order:
        if groups and abs(frequencies[index] - frequencies[groups[-1][0]]) <= tolerance:
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    return [np.array(group, dtype=int) for group in groups]


def jump_operators(
    system: System, *, secular: bool
) -> list[tuple[np.ndarray, int, int]]:
    """``(operator, channel, transfer)`` for every jump.

    ``secular=False`` gives the ULE's one operator per channel and direction;
    ``secular=True`` splits each of those by Bohr frequency, which is the
    Davies generator. Over the transitions ``b <- a`` of one selection,

        transfer +1:  L = sum sqrt(f_c(E_b - E_a))     C^c_ba  |b><a|
        transfer -1:  L = sum sqrt(1 - f_c(E_b - E_a)) conj(C^c_ba) |a><b|

    Parameters
    ----------
    system
        The eigensystem and its channels.
    secular
        Split each operator by Bohr frequency, which is the Davies generator.
        ``False`` keeps one per channel and direction, which is the ULE's.

    Returns
    -------
    list of tuple
        ``(operator, channel, transfer)`` per jump, the operator complex and
        ``(n_states, n_states)``.
    """
    rows, columns = np.nonzero(system.creation_support)
    transitions = system.energies[rows] - system.energies[columns]
    result: list[tuple[np.ndarray, int, int]] = []

    for channel in range(system.n_channels):
        amplitude = system.amplitudes[channel][rows, columns]
        scaled = (transitions - system.mu[channel]) / system.temperature[channel]
        occupation = specfunc.fermi(scaled)
        families = (
            # (weight, transfer, conjugate) -- the electron line carries the
            # creation amplitude and the hole line its adjoint.
            (np.sqrt(occupation), +1, False),
            (np.sqrt(1.0 - occupation), -1, True),
        )
        selections = (
            bohr_groups(
                transitions, BOHR_TOLERANCE * float(system.temperature[channel])
            )
            if secular
            else [np.arange(rows.size)]
        )
        for weight, transfer, conjugate in families:
            for selection in selections:
                operator = np.zeros((system.n_states, system.n_states), dtype=complex)
                value = weight[selection] * amplitude[selection]
                if conjugate:
                    operator[columns[selection], rows[selection]] = np.conj(value)
                else:
                    operator[rows[selection], columns[selection]] = value
                if np.abs(operator).max(initial=0.0) == 0.0:
                    continue
                result.append((operator, channel, transfer))
    return result


def lamb_shift(system: System, weight: str) -> np.ndarray:
    """The lead-induced Hamiltonian, in one of the three closures.

        H_LS[r, s] = (1/2 pi) sum_c [ sum_(m below) C_rm conj(C_sm) w(x_rm, x_sm)
                                    + sum_(m above) conj(C_mr) C_ms w(x_mr, x_ms) ],

    ``x_ba = (E_b - E_a - mu_c) / T_c`` and ``w`` the weight of the module
    table, with the ULE's ``delta_f(-x1, -x2)`` below and ``delta_f(x1, x2)``
    above.

    ``weight`` is ``"none"``, ``"secular"``, ``"arithmetic"`` or ``"ule"``.
    Hermitian and block diagonal in the sectors of the pair basis by
    construction: the two amplitudes that meet at an intermediate state
    necessarily start and end in the same sector. The intermediate state is one
    annihilation below (``D^dag`` then ``D``) or one creation above (``D`` then
    ``D^dag``); with parity sectors both lie in the other parity.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    weight
        ``"none"``, ``"secular"``, ``"arithmetic"`` or ``"ule"``.

    Returns
    -------
    numpy.ndarray
        Complex, ``(n_states, n_states)``, Hermitian and block diagonal in the
        sectors. All zero for ``"none"``.

    Raises
    ------
    ValueError
        If ``weight`` is not one of the four names.
    """
    if weight == "none":
        return np.zeros((system.n_states, system.n_states), dtype=complex)
    if weight not in ("secular", "arithmetic", "ule"):
        raise ValueError(f"unknown Lamb-shift weight {weight!r}")

    energies = system.energies
    shift = np.zeros((system.n_states, system.n_states), dtype=complex)
    sectors = system.sectors
    members = sectors.members
    empty = np.empty(0, dtype=int)

    for channel in range(system.n_channels):
        amplitude = system.amplitudes[channel]
        mu = float(system.mu[channel])
        temperature = float(system.temperature[channel])

        def combine(first: float, second: float, lower: bool) -> float:
            """``w(x1, x2)`` for this channel's scaled arguments."""
            # S = -phi is the wide-band single-argument principal value,
            # i.e. 2 pi Lambda in the note's normalisation
            # [explainer:eq:Lambda], with the bandwidth logarithm dropped
            # because it is proportional to the identity
            # [explainer:eq:identitycollapse].
            if weight == "secular":
                return (
                    -float(specfunc.phi(first))
                    if abs(first - second) <= BOHR_TOLERANCE
                    else 0.0
                )

            mean = -0.5 * float(specfunc.phi(first) + specfunc.phi(second))
            if weight == "arithmetic":
                return mean
            return mean + (
                ule_shift_correction(-first, -second)
                if lower
                else ule_shift_correction(first, second)
            )

        for label, states in members.items():
            lower = members.get(sectors.below(label), empty)
            upper = members.get(sectors.above(label), empty)
            for position, row in enumerate(states):
                for column in states[position:]:
                    value = 0.0j
                    for middle in lower:
                        # Lower intermediate emits into an empty lead: delta_f(-x).
                        first = (energies[row] - energies[middle] - mu) / temperature
                        second = (
                            energies[column] - energies[middle] - mu
                        ) / temperature
                        value += (
                            amplitude[row, middle]
                            * np.conj(amplitude[column, middle])
                            * combine(first, second, lower=True)
                        )
                    for middle in upper:
                        # Upper intermediate absorbs an occupied lead: delta_f(y).
                        first = (energies[middle] - energies[row] - mu) / temperature
                        second = (
                            energies[middle] - energies[column] - mu
                        ) / temperature
                        value += (
                            np.conj(amplitude[middle, row])
                            * amplitude[middle, column]
                            * combine(first, second, lower=False)
                        )
                    shift[row, column] += value / specfunc.TWO_PI
                    if row != column:
                        shift[column, row] += np.conj(value) / specfunc.TWO_PI
    return shift


def gkls_kernel(
    system: System,
    basis: PairBasis,
    *,
    secular: bool,
    lamb_shift_weight: str,
) -> Kernel:
    """The GKLS generator as a transfer-resolved kernel.

    ``K_q = sum_(k: q_k = q) L_k . L_k^dag``, and ``K_0`` also holds
    ``-i[H_D + H_LS, .] - (1/2) sum_k {L_k^dag L_k, .}``.

    ``derivatives`` is left empty: a memoryless generator has no ``z``
    dependence, so the non-Markovian term of the noise formula vanishes
    identically instead of being disabled.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    basis
        The pair basis to build on.
    secular
        Passed to :func:`jump_operators`.
    lamb_shift_weight
        Passed to :func:`lamb_shift`.

    Returns
    -------
    Kernel
        Transfer-resolved blocks, with no Laplace derivatives.
    """
    hamiltonian = np.diag(system.energies).astype(complex) + lamb_shift(
        system, lamb_shift_weight
    )
    zero = tuple([0] * system.n_channels)

    blocks: dict[tuple[int, ...], np.ndarray] = {}

    def accumulate(key: tuple[int, ...], value: np.ndarray) -> None:
        blocks[key] = blocks.get(key, 0.0) + value

    accumulate(
        zero,
        -1j * (basis.left_multiply(hamiltonian) - basis.right_multiply(hamiltonian)),
    )
    for operator, channel, transfer in jump_operators(system, secular=secular):
        product = operator.conj().T @ operator
        key = [0] * system.n_channels
        key[channel] = transfer
        accumulate(tuple(key), basis.superoperator(operator, operator.conj().T))
        accumulate(
            zero,
            -0.5 * (basis.left_multiply(product) + basis.right_multiply(product)),
        )
    return Kernel(
        basis=basis, blocks=blocks, derivatives={}, n_channels=system.n_channels
    )


def solve_gkls(
    system: System,
    method: Davies | ULE,
    counters: tuple[tuple[str, ...], np.ndarray],
    counting: bool,
    energy: bool = False,
    cumulant_order: int | None = None,
) -> Result:
    """Stationary solve for a GKLS generator; used by :func:`qmeqng.solve`.

    Coherences are always retained: the whole point of a nonsecular GKLS
    generator is that it populates them, and the secular one produces a
    generator that simply has no coherence sources.

    Parameters
    ----------
    system
        The eigensystem and its channels.
    method
        A :class:`~qmeqng.methods.Davies` or :class:`~qmeqng.methods.ULE`.
    counters
        ``(names, weights)`` as :func:`qmeqng.solve` resolves them.
    counting
        Also compute the second cumulant.
    energy
        Also compute the energy and heat currents.

    Returns
    -------
    Result
        With the coherences always retained.
    """
    basis = PairBasis.from_sectors(system.sectors)
    secular = method.name == "Davies"
    kernel = gkls_kernel(
        system, basis, secular=secular, lamb_shift_weight=method.lamb_shift
    )
    generator = kernel.total
    trace = observables.trace_row(kernel)
    state = observables.stationary_state(generator, trace)

    names, weights = counters
    if counting:
        currents, covariance = observables.cumulants(kernel, generator, state, weights)
    else:
        currents = np.array(
            [observables.current(kernel, generator, state, row) for row in weights]
        )
        covariance = None

    energies, heats = (
        observables.energy_and_heat(kernel, state, weights, system)
        if energy
        else (None, None)
    )

    density = basis.unpack(state, system.n_states)
    density = 0.5 * (density + density.conj().T)
    rates = reduce.escape_rates(generator[basis.populations, basis.populations])
    # The secular generator gives a coherence a source only inside a Bohr group,
    # so between split states it drops them; the ULE keeps every one.
    dropped, dropped_weight = 0, 0.0
    if secular:
        coherences = np.arange(basis.n_populations, basis.size)
        split = np.abs(
            system.energies[basis.pairs[coherences, 0]]
            - system.energies[basis.pairs[coherences, 1]]
        )
        kept = coherences[split <= BOHR_TOLERANCE * float(np.min(system.temperature))]
        dropped, dropped_weight = dropped_coherence_weight(system, rates, kept)
    energy_covariance = None
    if energy and counting:
        pinned = replace(
            kernel,
            energy_moments=observables.pinned_energy_moments(
                kernel,
                system.energies,
            ),
        )
        _, energy_covariance = observables.device_energy_covariance(
            pinned,
            generator,
            state,
            observables.energy_counters(weights, system.mu),
        )
    return Result(
        energy_covariance_array=energy_covariance,
        cumulant_array=(
            None
            if cumulant_order is None
            else observables.higher_cumulants(kernel, weights, cumulant_order)
        ),
        energy_array=energies,
        heat_array=heats,
        method=method.name,
        state=StationaryState(system, density, rates),
        counters=names,
        current_array=currents,
        noise_array=covariance,
        retained_coherences=basis.n_coherences,
        # A GKLS generator retains every coherence as a variable, so nothing is
        # eliminated and the bare-splitting condition does not apply.
        eliminated_coherences=0,
        dropped_coherences=dropped,
        dropped_coherence_weight=dropped_weight,
    )
