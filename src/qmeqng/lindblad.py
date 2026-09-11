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

    J_in^c  = sum_{ba} sqrt(f_c(E_b - E_a))     M^c_{ba}  |b><a|
    J_out^c = sum_{ba} sqrt(1 - f_c(E_b - E_a)) conj(M^c_{ba}) |a><b|

Using one jump per channel rather than one per transition is what keeps the
nonsecular terms at all. The two means agree exactly whenever the two transition
energies coincide, so both methods share every golden-rule rate and every
population; they differ only in the nonsecular sector, at relative order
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
| ULE | ``[S(x1) + S(x2)] / 2 + dw(x1, x2)`` |

All three agree on the diagonal, where the level shift is ordinary second-order
perturbation theory and is not a matter of choice. Off the diagonal the shift is
*not determined at this order*: the closures differ there by ``O(Gamma tau)``,
which is the error bar of any second-order Markovian generator.

The ULE correction ``dw`` has a closed form which this module derives rather
than quoting, because the note's [explainer:eq:lambule] gives the two-argument
weight with an argument sign that does not reproduce ``S`` on the diagonal.
Requiring that it does fixes the structure to
``w(x1, x2) = -P int dv sqrt(J(x1 - v) J(x2 - v)) / v``, and subtracting the
same object at coincident arguments -- which cancels the bandwidth logarithm
exactly -- leaves

    dw(x1, x2) = (1/2) P int dv [ sqrt(J(x1 - v)) - sqrt(J(x2 - v)) ]^2 / v

with ``J = f`` on the electron family and ``J = 1 - f`` on the hole family. It
is cutoff-free, vanishes identically on the diagonal, and is manifestly second
order in the energy mismatch -- the same order at which the two means differ.
``tests/test_lindblad.py`` checks all three properties.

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
from functools import lru_cache

import numpy as np
from scipy.integrate import quad

from . import observables, reduce, specfunc
from .kernel import Kernel, PairBasis
from .result import Result
from .system import System

TWO_PI = 2.0 * math.pi

# Bohr frequencies closer than this, in units of temperature, are one group for
# the secular closure. Davies' limit is not uniform in the level spacing, so
# this is a modelling choice and it is exposed rather than hidden.
BOHR_TOLERANCE = 1.0e-8

# Quadrature reach for the ULE correction, in units of temperature. The
# integrand decays exponentially, so this is convergence, not a bandwidth.
ULE_QUADRATURE_REACH = 400.0
ULE_QUADRATURE_FLOOR = 1.0e-13


@lru_cache(maxsize=4096)
def ule_shift_correction(first: float, second: float, hole: bool) -> float:
    """``dw(x1, x2)``: the ULE weight minus the arithmetic mean.

    Zero when the arguments coincide, so a cache miss on the diagonal is cheap
    and the diagonal is exact rather than nearly so.
    """
    if first == second:
        return 0.0
    occupation = (
        (lambda x: specfunc.fermi(-x)) if hole else specfunc.fermi
    )

    def numerator(value: float) -> float:
        return 0.5 * (
            math.sqrt(float(occupation(first - value)))
            - math.sqrt(float(occupation(second - value)))
        ) ** 2

    integrand = lambda value: (numerator(value) - numerator(-value)) / value
    result, _ = quad(
        integrand,
        ULE_QUADRATURE_FLOOR,
        ULE_QUADRATURE_REACH,
        limit=400,
        epsabs=1.0e-13,
        epsrel=1.0e-11,
    )
    return float(result)


def bohr_groups(
    frequencies: np.ndarray, tolerance: float
) -> list[np.ndarray]:
    """Indices of transitions sharing a Bohr frequency, within ``tolerance``."""
    order = np.argsort(frequencies)
    groups: list[list[int]] = []
    for index in order:
        if groups and abs(
            frequencies[index] - frequencies[groups[-1][0]]
        ) <= tolerance:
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
    Davies generator.
    """
    raising = system.charges[:, None] == system.charges[None, :] + 1
    rows, columns = np.nonzero(raising)
    transitions = system.energies[rows] - system.energies[columns]
    result: list[tuple[np.ndarray, int, int]] = []

    for channel in range(system.n_channels):
        amplitude = system.amplitudes[channel][rows, columns]
        scaled = (transitions - system.mu[channel]) / system.temperature[channel]
        occupation = specfunc.fermi(scaled)
        families = (
            # (weight, transfer, conjugate) -- the electron line raises the dot
            # charge and the hole line lowers it.
            (np.sqrt(occupation), +1, False),
            (np.sqrt(1.0 - occupation), -1, True),
        )
        selections = (
            bohr_groups(transitions, BOHR_TOLERANCE * float(
                system.temperature[channel]
            ))
            if secular
            else [np.arange(rows.size)]
        )
        for weight, transfer, conjugate in families:
            for selection in selections:
                operator = np.zeros(
                    (system.n_states, system.n_states), dtype=complex
                )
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

    ``weight`` is ``"none"``, ``"secular"``, ``"arithmetic"`` or ``"ule"``.
    Hermitian and block diagonal in the charge by construction: the two
    amplitudes that meet at an intermediate state necessarily start and end in
    the same sector.
    """
    if weight == "none":
        return np.zeros((system.n_states, system.n_states), dtype=complex)
    if weight not in ("secular", "arithmetic", "ule"):
        raise ValueError(f"unknown Lamb-shift weight {weight!r}")

    energies = system.energies
    shift = np.zeros((system.n_states, system.n_states), dtype=complex)
    sectors = system.charge_sectors

    for channel in range(system.n_channels):
        amplitude = system.amplitudes[channel]
        mu = float(system.mu[channel])
        temperature = float(system.temperature[channel])

        def combine(first: float, second: float, hole: bool) -> float:
            """``w(x1, x2)`` for this channel's scaled arguments."""
            # S = -phi is the wide-band single-argument principal value,
            # i.e. 2 pi Lambda in the note's normalisation
            # [explainer:eq:Lambda], with the bandwidth logarithm dropped
            # because it is proportional to the identity in each charge sector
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
            return mean + ule_shift_correction(first, second, hole)

        for charge, states in sectors.items():
            lower = sectors.get(charge - 1, np.empty(0, dtype=int))
            upper = sectors.get(charge + 1, np.empty(0, dtype=int))
            for position, row in enumerate(states):
                for column in states[position:]:
                    value = 0.0j
                    for middle in lower:
                        # Electron family: the dot rises out of |middle>.
                        first = (energies[row] - energies[middle] - mu) / temperature
                        second = (
                            energies[column] - energies[middle] - mu
                        ) / temperature
                        value += (
                            amplitude[row, middle]
                            * np.conj(amplitude[column, middle])
                            * combine(first, second, hole=False)
                        )
                    for middle in upper:
                        # Hole family: the dot falls out of |middle>, so the
                        # scaled argument is measured the other way.
                        first = (energies[middle] - energies[row] - mu) / temperature
                        second = (
                            energies[middle] - energies[column] - mu
                        ) / temperature
                        value += (
                            np.conj(amplitude[middle, row])
                            * amplitude[middle, column]
                            * combine(first, second, hole=True)
                        )
                    shift[row, column] += value / TWO_PI
                    if row != column:
                        shift[column, row] += np.conj(value) / TWO_PI
    return shift


def gkls_kernel(
    system: System,
    basis: PairBasis,
    *,
    secular: bool,
    lamb_shift_weight: str,
) -> Kernel:
    """The GKLS generator as a transfer-resolved kernel.

    ``derivatives`` is left empty: a memoryless generator has no ``z``
    dependence, so the non-Markovian term of the noise formula vanishes
    identically instead of being disabled.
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
        -1j * (
            basis.left_multiply(hamiltonian)
            - basis.right_multiply(hamiltonian)
        ),
    )
    for operator, channel, transfer in jump_operators(system, secular=secular):
        product = operator.conj().T @ operator
        key = [0] * system.n_channels
        key[channel] = transfer
        accumulate(tuple(key), basis.superoperator(operator, operator.conj().T))
        accumulate(
            zero,
            -0.5 * (
                basis.left_multiply(product) + basis.right_multiply(product)
            ),
        )
    return Kernel(
        basis=basis, blocks=blocks, derivatives={}, n_channels=system.n_channels
    )


def solve_gkls(system, method, counters, counting):
    """Stationary solve for a GKLS generator; used by :func:`qmeqng.solve`.

    Coherences are always retained: the whole point of a nonsecular GKLS
    generator is that it populates them, and the secular one produces a
    generator that simply has no coherence sources.
    """
    basis = PairBasis.from_charges(system.charges)
    secular = method.name == "Davies"
    kernel = gkls_kernel(
        system, basis, secular=secular, lamb_shift_weight=method.lamb_shift
    )
    generator = kernel.total
    trace = observables.trace_row(kernel)
    state = observables.stationary_state(generator, trace)

    names, weights = counters
    if counting:
        currents, covariance = observables.cumulants(
            kernel, generator, state, weights
        )
    else:
        currents = np.array([
            observables.current(kernel, generator, state, row) for row in weights
        ])
        covariance = None

    density = basis.unpack(state, system.n_states)
    density = 0.5 * (density + density.conj().T)
    return Result(
        method=method.name,
        system=system,
        density=density,
        counters=names,
        current_array=currents,
        noise_array=covariance,
        retained_coherences=basis.n_coherences,
        escape_rates=reduce.escape_rates(
            generator[basis.populations, basis.populations]
        ),
        # A GKLS generator retains every coherence, so nothing is eliminated and
        # the bare-splitting condition does not apply.
        eliminated_coherences=0,
    )
