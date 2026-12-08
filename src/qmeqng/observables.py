"""Stationary state and cumulants, from a transfer-resolved kernel.

Everything here is an exact moment of the blocks in
:class:`~qmeqng.kernel.Kernel`. Nothing is differentiated numerically, and no
counting field is ever given a value: because the tilted kernel is the finite sum
``W(chi) = sum_q exp(i q . chi) K_q``, its derivatives at ``chi = 0`` are

    K_chi      = i sum_q (q.u) K_q          = i * kernel.moment(u)
    K_chi_chi  = - sum_q (q.u)(q.v) K_q     = - kernel.second_moment(u, v)
    K_chi_z    = i sum_q (q.u) dK_q/dz      = i * LAPLACE_ORIENTATION
                                              * kernel.moment(u, derivative=True)

so the cumulant formulas of [explainer:sec:poleexpansion] become one line each.
Here and below ``d/dz`` is the true Laplace derivative; ``Kernel.derivatives``
holds it divided by :data:`LAPLACE_ORIENTATION`.

## The two formulas

With ``rho`` the stationary state, ``<1|`` the trace row and ``R`` the
pseudo-inverse of the generator on the complement of ``rho``:

    I_A   = <1| M_A |rho>                                    [explainer:eq:current]

    S_AB  = <1| Q_AB |rho> - <1| M_A R M_B + M_B R M_A |rho>
            + I_A B_B + I_B B_A                              [explainer:eq:crossnoise]

    B_X   = <1| M'_X - M_X R D |rho>

where ``M_X`` is the first moment with weights ``X``, ``Q_AB`` the second moment,
``D = sum_q dK_q/dz``, and ``M'_X`` the first moment of the derivatives. The last
two terms are the **non-Markovian correction**: present whenever the kernel
depends on ``z``, which every RTD kernel does from first order on, since each
vertex weight reads its cut energy
(:func:`~qmeqng.rtd.first_order.vertex_weight_dz`). A GKLS generator is
memoryless and its correction vanishes.

The current has no ``z``-derivative in it at all. That is not an approximation --
it follows from trace preservation holding at *every* ``z``, which makes
``<1| K_z = 0`` [explainer:eq:leftnull]. It is the reason a memory kernel still
gives the naive current formula, and it is a cheap test: if ``<1| K_z`` is not
zero to machine precision, a diagram is missing.

## The pseudo-inverse

``R = Q K^+ Q`` with ``Q = 1 - |rho><1|`` is formed as
``Q (K + |rho><1|)^-1 Q``: adding the rank-one projector makes the generator
invertible without perturbing its action on the complement, which is both exact
and better conditioned than a least-squares pseudo-inverse of a matrix whose
nonzero singular values all scale with ``Gamma``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import math

import numpy as np

from .counting import check_order, normalized_counter
from .kernel import EnergyMoments, Kernel
from . import specfunc

if TYPE_CHECKING:  # pragma: no cover - import cycle at runtime only
    from .system import System

# The stationary state must be unique. A second singular value this small,
# relative to the largest, means a decoupled sector and an ill-posed problem --
# not a numerical difficulty to be worked around.
UNIQUENESS_TOLERANCE = 1.0e-9

# How far the stationary solution may miss being a null vector, relative to the
# generator's scale, before the solve is reported as failed.
STATIONARY_TOLERANCE = 1.0e-8

# The kernels store the derivative in the energy-like variable ``zeta = i z``:
# the Laplace variable shifts every cut energy by ``-i z = -zeta``
# (rtd/second_order.py), so each vertex argument moves as ``u -> u + s zeta / T``
# (rtd/first_order.vertex_weight_dz). Since ``d/dz = i d/dzeta``, what
# ``Kernel.derivatives`` holds is **-i times** the true ``K_z``, the true ``K_z``
# is ``LAPLACE_ORIENTATION`` times it, and the memory term of the noise formula
# carries that factor.
#
# This is the single most consequential convention in the package: it is
# invisible in every current (trace preservation kills the z-derivative there,
# [explainer:eq:leftnull]), invisible in the zero-bias noise (the memory term is
# proportional to the current), and wrong by a factor of i everywhere else.
# ``tests/test_negf_orders.py`` is what pins it.
LAPLACE_ORIENTATION = 1j


class StationaryStateError(RuntimeError):
    """Raised when the stationary state is not unique or not attainable."""


def _population_row(kernel: Kernel, values: np.ndarray | float) -> np.ndarray:
    """A row vector holding ``values`` on the populations and zero elsewhere."""
    row = np.zeros(kernel.basis.size, dtype=complex)
    row[kernel.basis.populations] = values
    return row


def trace_row(kernel: Kernel) -> np.ndarray:
    """``<1|``: sums the populations and ignores the coherences.

    Parameters
    ----------
    kernel
        Supplies the basis; nothing else about it is read.

    Returns
    -------
    numpy.ndarray
        Complex, ``(basis.size,)``, one on the populations and zero elsewhere.
    """
    return _population_row(kernel, 1.0)


def stationary_state(generator: np.ndarray, trace: np.ndarray) -> np.ndarray:
    """The normalised right null vector of ``generator``.

    Taken from a singular-value decomposition and normalised afterwards, rather
    than by stacking the trace row onto the generator. Stacking an ``O(1)``
    constraint onto a matrix whose nonzero singular values all scale with
    ``Gamma`` squares the condition number, and the defect grows as the coupling
    weakens -- so no choice of operating point avoids it. One step of inverse
    iteration then polishes the null residual without reintroducing the mixing.

    Parameters
    ----------
    generator
        ``(n, n)``; the total kernel, whose right null vector is wanted.
    trace
        ``(n,)``; the trace row that normalises it.

    Returns
    -------
    numpy.ndarray
        Complex, ``(n,)``, normalised to unit trace.

    Raises
    ------
    StationaryStateError
        If the null space is not one dimensional, if the null vector is
        traceless, or if the polished solution leaves too large a residual.
    """
    values = np.linalg.svd(generator, compute_uv=False)
    if values.size > 1 and values[-2] <= UNIQUENESS_TOLERANCE * values[0]:
        raise StationaryStateError(
            "the stationary state is not unique: the two smallest singular "
            f"values are {values[-1]:.3e} and {values[-2]:.3e} against a "
            f"largest of {values[0]:.3e}. A decoupled sector or a conserved "
            "quantity makes the problem ill-posed rather than merely hard."
        )
    _, _, right = np.linalg.svd(generator)
    state = right[-1].conj()
    normalisation = complex(trace @ state)
    if normalisation == 0.0:
        raise StationaryStateError(
            "the stationary null vector is traceless, so it cannot be "
            "normalised to a density matrix"
        )
    state = state / normalisation
    regularised = generator + np.outer(state, trace)
    state = np.linalg.solve(regularised, state)
    state = state / complex(trace @ state)

    residual = np.abs(generator @ state).max()
    scale = np.abs(generator).max()
    if residual > STATIONARY_TOLERANCE * scale:
        raise StationaryStateError(
            f"the stationary solve left a residual of {residual:.3e} against a "
            f"generator scale of {scale:.3e}"
        )
    return state


def pseudo_inverse(
    generator: np.ndarray, state: np.ndarray, trace: np.ndarray
) -> np.ndarray:
    """``R = Q K^+ Q`` with ``Q = 1 - |state><trace|``.

    Parameters
    ----------
    generator
        ``(n, n)``; the total kernel.
    state
        ``(n,)``; its stationary null vector.
    trace
        ``(n,)``; the trace row.

    Returns
    -------
    numpy.ndarray
        ``(n, n)``, acting as the inverse on the complement of ``state`` and
        as zero on it.
    """
    size = generator.shape[0]
    projector = np.eye(size) - np.outer(state, trace)
    regularised = generator + np.outer(state, trace)
    return projector @ np.linalg.inv(regularised) @ projector


def current(
    kernel: Kernel,
    generator: np.ndarray,
    state: np.ndarray,
    weights: np.ndarray,
) -> float:
    """``I = <1| M |rho>`` for one weighted combination of channels.

    Parameters
    ----------
    kernel
        Supplies the transfer-resolved blocks and the basis.
    generator
        Unused; accepted so that the first- and second-cumulant calls share a
        signature.
    state
        The stationary state on that basis.
    weights
        ``(n_channels,)``; the channel weighting of the counted quantity.

    Returns
    -------
    float
        The current of that quantity into the device.
    """
    trace = trace_row(kernel)
    return float(np.real(trace @ kernel.moment(weights) @ state))


def pair_energies(kernel: Kernel, energies: np.ndarray) -> np.ndarray:
    """``eps_(a,b) = (E_a + E_b)/2`` on the pair basis.

    The symmetrised mean is what a diagram's two Keldysh branches leave behind
    when one line has to satisfy both of their energy constraints
    [explainer:eq:heatfirstweight]. Which reading is used off the diagonal does
    not in fact matter: the difference from either endpoint is odd under
    ``(a, b) -> (b, a)`` while ``rho`` is Hermitian, so it is imaginary and the
    real part of :func:`energy_current` discards it. A test asserts that.

    Parameters
    ----------
    kernel
        Supplies the pair basis.
    energies
        ``(n_states,)``; the eigenenergies.

    Returns
    -------
    numpy.ndarray
        Real, ``(basis.size,)``.
    """
    energies = np.asarray(energies, dtype=float)
    return 0.5 * (
        energies[kernel.basis.pairs[:, 0]] + energies[kernel.basis.pairs[:, 1]]
    )


def energy_current(
    kernel: Kernel,
    state: np.ndarray,
    weights: np.ndarray,
    energies: np.ndarray,
) -> float:
    """``E = sum_ij (eps_i - eps_j) K^|w|_ij rho_j``, into the device.

    The first-order energy current [explainer:eq:heatfirstcurrent]. At one line
    the flanking resolvents pin the line energy to the transition energy, so no
    moment of it is needed and no cutoff enters -- which is also why complex
    tunnel amplitudes are admitted here. Neither holds at second order.

    Parameters
    ----------
    kernel
        A cut-placement kernel. The vertex placement needs
        :func:`line_energy_current` instead.
    state
        The stationary state on that kernel's basis.
    weights
        ``(n_channels,)``; the channel weighting of the counted quantity.
    energies
        ``(n_states,)``; the eigenenergies.

    Returns
    -------
    float
        The energy current into the device through the weighted channels.
    """
    epsilon = pair_energies(kernel, energies)
    trace = trace_row(kernel)
    selector = kernel.unsigned_moment(np.asarray(weights, dtype=float))
    energy_row = _population_row(kernel, epsilon[kernel.basis.populations])
    return float(
        np.real(energy_row @ selector @ state - trace @ selector @ (epsilon * state))
    )


def heat_current(
    energy: float,
    weights: np.ndarray,
    channel_currents: np.ndarray,
    mu: np.ndarray,
) -> float:
    """``Q = E - sum_c w_c mu_c I_c``.

    The heat counting weight is ``omega_l - mu_alpha`` rather than ``omega_l``
    [explainer:eq:heatweights], and the ``mu`` piece is a constant, so it
    multiplies the ordinary *signed* charge current of each channel. For a
    counter supported on one lead this is the familiar ``E - mu I``.

    Parameters
    ----------
    energy
        The energy current of the same counter.
    weights
        ``(n_channels,)``; that counter's channel weighting.
    channel_currents
        ``(n_channels,)``; each channel's own signed charge current.
    mu
        ``(n_channels,)``; each channel's chemical potential.

    Returns
    -------
    float
        ``Q = E - sum_c w_c mu_c I_c``.
    """
    weights = np.asarray(weights, dtype=float)
    return float(
        energy
        - np.sum(
            weights
            * np.asarray(mu, dtype=float)
            * np.asarray(channel_currents, dtype=float)
        )
    )


def line_energy_current(
    kernel: Kernel, state: np.ndarray, weights: np.ndarray
) -> float:
    """``E = <1| sum_q (w.q) K^E_q |rho>``, the vertex placement's.

    ``kernel`` is the line-energy kernel of
    :func:`~qmeqng.rtd.first_order.first_order_kernel`: the same eight terms
    with each dressed vertex weight multiplied by its own transition energy,
    which is the energy the line carries when the weight is read there rather
    than at the cut [explainer:sec:cutplacement].

    The transfer enters **signed** here, where :func:`energy_current` takes it
    unsigned. That is not a second convention but the same one: the cut's
    weight ``eps_i - eps_j`` already reverses when the transfer does, and the
    vertex's transition energy -- defined charge-raising whichever way the line
    runs -- does not, so the sign has to come from ``q``. On a single level the
    two agree to machine precision, which is what fixes it.

    Parameters
    ----------
    kernel
        The line-energy kernel, built with ``line_energy=True``. Passing an
        ordinary kernel silently returns a charge current instead.
    state
        The stationary state on that kernel's basis.
    weights
        ``(n_channels,)``; the channel weighting of the counted quantity.

    Returns
    -------
    float
        The energy current into the device through the weighted channels.
    """
    return float(
        np.real(
            trace_row(kernel) @ kernel.moment(np.asarray(weights, dtype=float)) @ state
        )
    )


def rtd2_energy_currents(
    kernel: Kernel, state: np.ndarray, system: System
) -> np.ndarray:
    """Stationary RTD2 energy current into the device, one value per channel.

    From the definition ``J_alpha = -d<H_alpha>/dt`` and the exact operator
    identity [explainer:eq:energyward], a stationary state gives

    ``J_alpha = i <[H_T,alpha, H_D]> + i sum_{beta != alpha} <[H_T,alpha, H_T,beta]>``.

    The first term is ``Tr(H_D W_alpha rho)``, with ``W_alpha`` the kernel
    whose last (leftmost) vertex is in channel ``alpha``; ``kernel.lead_blocks``
    carries it through the same coherence reduction as the generator. The
    second, the contact term, is :func:`_contact_energy_currents`.

    Parameters
    ----------
    kernel
        The reduced RTD2 kernel, with ``lead_blocks`` present.
    state
        Its stationary state, on ``kernel.basis``.
    system
        Supplies energies, temperatures, chemical potentials, the many-body
        amplitudes and the microscopic single-particle couplings.

    Returns
    -------
    numpy.ndarray
        Real energy current into the device for every channel.

    Raises
    ------
    ValueError
        Without ``lead_blocks``, or without the single-particle couplings.
    """
    if kernel.lead_blocks is None:
        raise ValueError("RTD2 energy current needs a lead-resolved kernel")
    if system.couplings is None:
        raise ValueError(
            "RTD2 energy current needs the single-particle channel couplings; "
            "build the System with System.from_hamiltonian or supply couplings"
        )
    energy_row = _population_row(kernel, system.energies)
    device_term = np.array(
        [float(np.real(energy_row @ block @ state)) for block in kernel.lead_blocks]
    )
    density = kernel.basis.unpack(state, system.n_states)
    return device_term + _contact_energy_currents(density, system)


def _contact_energy_currents(density: np.ndarray, system: System) -> np.ndarray:
    """``i sum_{beta != alpha} <[H_T,alpha, H_T,beta]>`` to leading order.

    With ``H_T,alpha = sum_{k m} (v_{alpha k m} d_m^dag a_{alpha k} + h.c.)``,
    two channels commute to a pure lead--lead operator,

        [H_T,alpha, H_T,beta] = X^dag - X,
        X = sum_{m k q} v_{alpha k m} conj(v_{beta q m}) a_{beta q}^dag a_{alpha k},

    so the contact current is ``2 Im sum_beta <X>``. The lead--lead correlation
    is second order in the tunnelling. Langreth's rules on
    ``g_alpha Gamma^alpha G Gamma^beta g_beta``, with the wide-band lead
    functions ``-i Gamma/2``, ``+i Gamma/2`` and ``i f Gamma``, give

        <X> = -i int dw/2pi Tr[ f_beta Gamma^a G^r Gamma^b / 2
                               + Gamma^a G^< Gamma^b / 4
                               - f_alpha Gamma^a G^a Gamma^b / 2 ],

    ``Gamma^c = g_c g_c^dag`` in this package's normalisation, and ``G`` the
    isolated device's Green's function in the stationary state ``rho``: that is
    already the leading order, since the prefactor is ``O(Gamma^2)``.

    In the eigenbasis ``Gamma^a R Gamma^b`` traces to ``s_ab r_ab``, with
    ``s_ab = sum_m conj(g_bm) g_am`` and ``r_ab`` a product of two many-body
    amplitudes weighted by ``rho``. Each Lehmann term has a transition energy
    ``Delta`` and gives ``int dw f(w)/(w - Delta +- i0) = -Phi -+ i pi f(Delta)``,
    ``Phi = phi(x) + ln(D / 2 pi T)`` at ``x = (Delta - mu)/T``. The two
    ``Phi`` enter as ``Phi_alpha - Phi_beta``, so ``ln D`` cancels pair by pair
    at any thermal bias [explainer:eq:contactphidifference]; what is left is

        <X> = -i/2pi sum_terms s_ab { r_ab [phi(x_a) - phi(x_b)
                                              + ln(T_b / T_a)
                                              - i pi (f_a + f_b)] / 2
                                      + i pi l_ab / 2 },

    with ``l_ab`` the part of ``r_ab`` whose ``rho`` sits on the upper state,
    from ``G^<``. For populations only, ``r = (P_l + P_u) conj(C^a_ul) C^b_ul``
    and ``l = P_u conj(C^a_ul) C^b_ul``, with ``C`` the creation amplitudes.
    A real tunnel product makes the ``f`` and ``l`` terms purely real in
    ``<X>`` and they drop out of ``Im <X>``; with a flux they do not, and the occupation ratio
    ``2 P_u / (P_l + P_u)`` they carry is what a boundary-value term written
    with ``tanh`` misses.

    Coherences of ``rho`` enter through the same Lehmann terms, with the
    transition energy measured from the mean of the two coherent states: at a
    degeneracy they are ``O(1)`` and belong at this order.
    """
    creation = system.amplitudes
    couplings = np.asarray(system.couplings, dtype=complex)
    energies = system.energies
    sectors = system.charge_sectors
    result = np.zeros(system.n_channels)
    for alpha in range(system.n_channels):
        for beta in range(system.n_channels):
            if beta == alpha:
                continue
            overlap = np.sum(np.conj(couplings[beta]) * couplings[alpha])
            if overlap == 0.0:
                continue
            c_a, c_b = creation[alpha], creation[beta]
            total = 0.0j
            for charge, lower in sectors.items():
                upper = sectors.get(charge + 1)
                if upper is None or upper.size == 0 or lower.size == 0:
                    continue
                # Part 1: rho on the lower sector, the device passes through b up.
                # Part 2: rho on the upper sector, through b down; it is also
                # the G^< weight l_ab.
                for kets, others, from_upper in (
                    (lower, upper, False),
                    (upper, lower, True),
                ):
                    for a in kets:
                        for a_prime in kets:
                            weight = density[a_prime, a]
                            if weight == 0.0:
                                continue
                            for b in others:
                                # A lowering matrix element is the conjugate
                                # of the creation one it reverses.
                                if from_upper:
                                    r = weight * c_b[a, b] * np.conj(c_a[a_prime, b])
                                    delta = (
                                        0.5 * (energies[a] + energies[a_prime])
                                        - energies[b]
                                    )
                                else:
                                    r = weight * np.conj(c_a[b, a]) * c_b[b, a_prime]
                                    delta = energies[b] - 0.5 * (
                                        energies[a] + energies[a_prime]
                                    )
                                if r == 0.0:
                                    continue
                                x_a = (delta - system.mu[alpha]) / system.temperature[
                                    alpha
                                ]
                                x_b = (delta - system.mu[beta]) / system.temperature[
                                    beta
                                ]
                                bracket = (
                                    0.5
                                    * r
                                    * (
                                        specfunc.phi(x_a)
                                        - specfunc.phi(x_b)
                                        + np.log(
                                            system.temperature[beta]
                                            / system.temperature[alpha]
                                        )
                                        - 1j
                                        * np.pi
                                        * (specfunc.fermi(x_a) + specfunc.fermi(x_b))
                                    )
                                )
                                if from_upper:
                                    bracket = bracket + 0.5j * np.pi * r
                                total += overlap * bracket
            result[alpha] += 2.0 * float(np.imag(-1j / (2.0 * np.pi) * total))
    return result


def energy_and_heat(
    kernel: Kernel,
    state: np.ndarray,
    weight_set: np.ndarray,
    system: System,
    line_kernel: Kernel | None = None,
    second_order: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """``(energy, heat)`` arrays for a whole set of counters.

    Heat needs each channel's own charge current, because its weight carries
    that channel's ``mu``; those are the single-channel indicators, which is
    why they are computed here rather than taken from the caller's counters.

    ``line_kernel`` selects the placement. Without it the weight is the pinned
    pair-energy difference of [explainer:eq:heatfirstweight], which belongs to
    the cut; with it the weight rides on each vertex instead, which is what a
    Bloch--Redfield kernel needs.

    Parameters
    ----------
    kernel
        The generator's kernel, used for the trace row and for each channel's
        signed charge current.
    state
        The stationary state on that kernel's basis.
    weight_set
        ``(n_counters, n_channels)``; one row per counted quantity.
    system
        Supplies ``energies`` for the cut weight and ``mu`` for the heat
        subtraction.
    line_kernel
        The vertex placement's line-energy kernel, or ``None`` for the cut.
    second_order
        Use the stationary RTD2 continuity identity, including its contact
        term, rather than the pinned one-line weight.

    Returns
    -------
    tuple of numpy.ndarray
        ``(energies, heats)``, each ``(n_counters,)`` and real.
    """
    weight_set = np.atleast_2d(np.asarray(weight_set, dtype=float))
    trace = trace_row(kernel)
    per_channel = np.array(
        [
            float(np.real(trace @ kernel.moment(indicator) @ state))
            for indicator in np.eye(kernel.n_channels)
        ]
    )
    if second_order:
        per_channel_energy = rtd2_energy_currents(kernel, state, system)
        energies = weight_set @ per_channel_energy
    else:
        energies = np.array(
            [
                line_energy_current(line_kernel, state, row)
                if line_kernel is not None
                else energy_current(kernel, state, row, system.energies)
                for row in weight_set
            ]
        )
    heats = np.array(
        [
            heat_current(value, row, per_channel, system.mu)
            for value, row in zip(energies, weight_set)
        ]
    )
    return energies, heats


def cumulants(
    kernel: Kernel,
    generator: np.ndarray,
    state: np.ndarray,
    weight_set: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """First and second stationary cumulants for a set of weightings.

    Parameters
    ----------
    weight_set
        ``(n_counters, n_channels)``; row ``A`` is the channel weighting of
        counted quantity ``A``. Charge, spin and any other linear combination
        are the same call with different rows.

    Returns
    -------
    currents, covariance
        ``(n_counters,)`` and ``(n_counters, n_counters)``, both real.
    """
    weight_set = np.atleast_2d(np.asarray(weight_set, dtype=float))
    firsts = [
        (kernel.moment(row), kernel.moment(row, derivative=True)) for row in weight_set
    ]
    return _means_and_covariance(
        kernel,
        generator,
        state,
        firsts,
        lambda a, b: kernel.second_moment(weight_set[a], weight_set[b]),
    )


def _means_and_covariance(
    kernel: Kernel,
    generator: np.ndarray,
    state: np.ndarray,
    firsts: list[tuple[np.ndarray, np.ndarray]],
    joint: Callable[[int, int], np.ndarray],
    extra_memory: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``I_A`` and ``S_AB`` of the module docstring, from the moments.

    Parameters
    ----------
    kernel
        Supplies the basis and ``D``, the summed stored derivatives.
    generator, state
        The generator and its stationary state.
    firsts
        ``(M_A, M'_A)`` per counter: the first moment of the blocks and of
        their stored derivatives.
    joint
        ``(A, B) -> Q_AB``, the second moment.
    extra_memory
        Additional traced first-moment derivatives on the stationary state,
        in the stored Laplace orientation, one per counter.

    Returns
    -------
    tuple of numpy.ndarray
        ``(means, covariance)``, real.
    """
    trace = trace_row(kernel)
    resolvent = pseudo_inverse(generator, state, trace)
    derivative = kernel.total_derivative
    means = np.array([float(np.real(trace @ moment @ state)) for moment, _ in firsts])
    # B_X in the stored orientation, one per counter.
    memory = np.array(
        [
            complex(trace @ (moment_dz - moment @ resolvent @ derivative) @ state)
            for moment, moment_dz in firsts
        ]
    )
    if extra_memory is not None:
        memory += extra_memory
    n_counters = len(firsts)
    covariance = np.zeros((n_counters, n_counters), dtype=float)
    # S_AB = <1| Q_AB - M_A R M_B - M_B R M_A |rho> + I_A B_B + I_B B_A, the
    # true B being LAPLACE_ORIENTATION times the stored one.
    for a in range(n_counters):
        for b in range(a, n_counters):
            moment_a, moment_b = firsts[a][0], firsts[b][0]
            value = complex(
                trace @ joint(a, b) @ state
                - trace
                @ (moment_a @ resolvent @ moment_b + moment_b @ resolvent @ moment_a)
                @ state
            )
            value += LAPLACE_ORIENTATION * (means[a] * memory[b] + means[b] * memory[a])
            covariance[a, b] = covariance[b, a] = value.real
    return means, covariance


def _leading_eigenvalue(
    tilted: np.ndarray,
    tilted_dz: np.ndarray,
    start: complex,
    tolerance: float = 1e-15,
    iterations: int = 200,
) -> complex:
    """The pole ``z = lambda`` of ``[z - K(z)]^{-1}`` continued from ``start``.

    With the memory linearised, ``K(z) = K + z K_z``, the pole solves the
    fixed point ``lambda = eig[K + lambda K_z]``, taking the eigenvalue
    closest to the current estimate so the branch is the one that is ``0`` at
    zero counting field. ``K_z`` is ``O(Gamma / T)``, so the iteration
    contracts at that rate.
    """
    value = complex(start)
    for _ in range(iterations):
        eigenvalues = np.linalg.eigvals(tilted + value * tilted_dz)
        new = complex(eigenvalues[np.argmin(np.abs(eigenvalues - value))])
        if abs(new - value) <= tolerance * max(1.0, abs(new)):
            return new
        value = new
    raise StationaryStateError(
        "the leading eigenvalue of the tilted generator did not converge; "
        "the counting contour may be too large"
    )


Tilt = Callable[[complex], tuple[np.ndarray, np.ndarray]]


def counting_cumulants(
    tilt: Tilt,
    order: int,
    *,
    radius: float = 0.3,
    nodes: int = 32,
) -> np.ndarray:
    """Stationary cumulants ``C_1 .. C_order`` along one counting direction.

    The scaled cumulant generating function is the pole ``lambda(s)`` of the
    tilted resolvent, ``lambda(s) = sum_m C_m (i s)^m / m!``
    [explainer:eq:eigencumulants]. It is sampled on a circle of radius ``radius``
    in the complex counting parameter ``s``, following the eigenvalue
    continuously from ``s = 0``, and its Taylor coefficients are read off by
    a discrete Fourier transform -- the Cauchy extraction the exact solver
    uses too, so there is no step size.

    The memory enters as ``K(z) = K + z K_z``. ``K_zz`` is dropped, which
    costs ``lambda^2 K_zz = O(Gamma^3)``: beyond the order of any kernel here.
    At second order this reproduces :func:`cumulants` to roundoff.

    Parameters
    ----------
    tilt
        ``s -> (K(s), K_z(s))``, the tilted kernel and its true Laplace
        derivative on the reduced basis.
    order
        The highest cumulant.
    radius, nodes
        The counting contour.

    Returns
    -------
    numpy.ndarray
        Real, ``(order,)``: ``C_1 .. C_order``.
    """
    order = check_order(order, nodes)
    angles = 2.0 * np.pi * np.arange(nodes) / nodes
    values = np.empty(nodes, dtype=complex)

    # Walk out along the real axis first so the branch is the one at s = 0,
    # then around the circle.
    def follow(s: complex, estimate: complex) -> complex:
        tilted, tilted_dz = tilt(s)
        return _leading_eigenvalue(tilted, tilted_dz, estimate)

    estimate = 0.0j
    for fraction in np.linspace(0.0, 1.0, 9)[1:]:
        estimate = follow(fraction * radius, estimate)
    for index, angle in enumerate(angles):
        estimate = follow(complex(radius * np.exp(1j * angle)), estimate)
        values[index] = estimate
    # lambda(s) = sum_m a_m s^m: a_m is DFT mode m over radius^m, and
    # C_m = (-i)^m m! a_m.
    modes = np.fft.fft(values) / nodes
    orders = np.arange(1, order + 1)
    factorials = np.array([math.factorial(int(m)) for m in orders], dtype=float)
    taylor = modes[1 : order + 1] / radius**orders
    return np.real((-1.0j) ** orders * factorials * taylor)


def higher_cumulants(kernel: Kernel, weight_set: np.ndarray, order: int) -> np.ndarray:
    """``C_1 .. C_order`` of every counter, from :func:`counting_cumulants`.

    Parameters
    ----------
    kernel
        The reduced kernel.
    weight_set
        ``(n_counters, n_channels)``.
    order
        The highest cumulant.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_counters, order)``.
    """
    order = check_order(order)
    powers = np.arange(1, order + 1)
    values = []
    for row in np.atleast_2d(np.asarray(weight_set, dtype=float)):
        weights, scale = normalized_counter(row)
        values.append(
            counting_cumulants(charge_tilt(kernel, weights), order) * scale**powers
        )
    return np.asarray(values).reshape(-1, order)


def charge_tilt(kernel: Kernel, weights: np.ndarray) -> Tilt:
    """``s -> (K(s w), K_z(s w))`` for charge-type counting with weights ``w``.

    ``K_z`` is the true Laplace derivative, ``LAPLACE_ORIENTATION`` times the
    stored one.

    Parameters
    ----------
    kernel
        The reduced kernel.
    weights
        ``(n_channels,)``; the counted quantity's channel weighting.

    Returns
    -------
    callable
        For :func:`counting_cumulants`.
    """
    weights = np.asarray(weights, dtype=float)

    def tilt(s: complex) -> tuple[np.ndarray, np.ndarray]:
        chi = s * weights
        return (
            kernel.tilted(chi),
            LAPLACE_ORIENTATION * kernel.tilted(chi, derivative=True),
        )

    return tilt


def pinned_energy_moments(kernel: Kernel, energies: np.ndarray) -> EnergyMoments:
    """The first-order energy counting field of ``kernel``, as moments.

    At one line the energy carried is pinned at the pair-energy difference
    ``eps_i - eps_j`` of the entry ``i <- j`` [explainer:eq:heatfirsttilt], and it
    enters with the unsigned transfer, as in :func:`energy_current`. So a block
    with transfer ``q`` has channel-``c`` phase ``|q_c| (eps_i - eps_j)``, and the
    moments of :class:`~qmeqng.kernel.EnergyMoments` are the blocks, and their
    Laplace derivatives, weighted by it. Exact for a first-order kernel in the
    cut placement and for a GKLS generator, whose jump terms are its only
    transfers.

    Parameters
    ----------
    kernel
        A first-order kernel or GKLS generator, transfer resolved.
    energies
        ``(n_states,)``; the eigenenergies.

    Returns
    -------
    EnergyMoments
        On ``kernel.basis``.
    """
    epsilon = pair_energies(kernel, energies)
    difference = epsilon[:, None] - epsilon[None, :]
    moments = EnergyMoments.zeros(kernel.n_channels, kernel.basis.size)
    for transfer, block in kernel.blocks.items():
        signed = np.asarray(transfer, dtype=float)
        moved = np.abs(signed)
        weighted = difference * block
        moments.first[:] += moved[:, None, None] * weighted
        moments.charge_energy[:] += np.multiply.outer(np.outer(signed, moved), weighted)
        moments.second[:] += np.multiply.outer(
            np.outer(moved, moved), difference * weighted
        )
    for transfer, block in kernel.derivatives.items():
        moved = np.abs(np.asarray(transfer, dtype=float))
        moments.first_dz[:] += moved[:, None, None] * (difference * block)
    return moments


def energy_counters(
    weight_set: np.ndarray, mu: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``N``, ``E`` and ``Q`` of every counter, as ``(a, b)`` weight pairs.

    Ordered all charges, then all energies, then all heats. Heat is
    ``E - mu N`` channel by channel: ``a = -w mu``, ``b = w``.

    Parameters
    ----------
    weight_set
        ``(n_counters, n_channels)``.
    mu
        ``(n_channels,)``.

    Returns
    -------
    list
        ``3 n_counters`` pairs.
    """
    weight_set = np.atleast_2d(np.asarray(weight_set, dtype=float))
    zero = np.zeros(weight_set.shape[1])
    mu = np.asarray(mu, dtype=float)
    return (
        [(row, zero) for row in weight_set]
        + [(zero, row) for row in weight_set]
        + [(-row * mu, row) for row in weight_set]
    )


def device_energy_covariance(
    kernel: Kernel,
    generator: np.ndarray,
    state: np.ndarray,
    counters: list,
) -> tuple[np.ndarray, np.ndarray]:
    """Means and covariance of counters on charge and the device-energy field.

    Counter ``(a, b)`` weights a row by ``a . q + b . phi``: the transfer and
    the device-energy phase of :class:`~qmeqng.kernel.EnergyMoments`. Its first
    and second moments are therefore linear and bilinear in the stored ones,
    and the covariance is the formula of :func:`cumulants` with those moments
    in place of the charge ones -- the same pseudo-inverse and the same memory
    term.

    Parameters
    ----------
    kernel
        The reduced kernel, with ``energy_moments``.
    generator, state
        Its generator and stationary state.
    counters
        A list of ``(a, b)`` pairs of ``(n_channels,)`` arrays.

    Returns
    -------
    tuple of numpy.ndarray
        ``(means, covariance)``, real.
    """
    moments = kernel.energy_moments
    if moments is None:
        raise ValueError("device-energy counting needs a kernel with energy_moments")
    energy_first, energy_first_dz = moments.first, moments.first_dz
    charge_energy, energy_second = moments.charge_energy, moments.second
    channels = range(kernel.n_channels)
    identity = np.eye(kernel.n_channels)
    charge = [kernel.moment(identity[c]) for c in channels]
    charge_dz = [kernel.moment(identity[c], derivative=True) for c in channels]

    def first(a, b):
        return (
            sum(a[c] * charge[c] + b[c] * energy_first[c] for c in channels),
            sum(a[c] * charge_dz[c] + b[c] * energy_first_dz[c] for c in channels),
        )

    def second(x, y):
        (a, b), (a2, b2) = x, y
        total = 0.0
        for c in channels:
            for d in channels:
                total = total + (
                    a[c] * a2[d] * kernel.second_moment(identity[c], identity[d])
                    + a[c] * b2[d] * charge_energy[c, d]
                    + b[c] * a2[d] * charge_energy[d, c]
                    + b[c] * b2[d] * energy_second[c, d]
                )
        return total

    return _means_and_covariance(
        kernel,
        generator,
        state,
        [first(*counter) for counter in counters],
        lambda i, j: second(counters[i], counters[j]),
        None
        if moments.contact_dz_trace is None
        else np.array([b @ moments.contact_dz_trace @ state for _, b in counters]),
    )
