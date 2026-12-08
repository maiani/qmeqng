"""The contact term of the energy counting field, to leading order.

The energy a lead loses splits exactly into the device energy delivered through
its tunnelling and a contact term [explainer:eq:energysplit],

    C_gamma = i sum_{beta != gamma} [H_T,gamma, H_T,beta]
            = sum_{x != y} kappa^gamma_xy B_x^dag B_y,

with ``kappa^gamma_{gamma beta} = i conj(s_{gamma beta})``,
``kappa^gamma_{beta gamma} = -i s_{gamma beta}`` and
``s_{gamma beta} = sum_m g_{gamma m} conj(g_{beta m})`` the overlap of the
coupling vectors [explainer:eq:contactoperator]. It acts on the leads alone, so
it vanishes unless a level couples to two channels, and this module supplies
what it adds to the second-order energy moments of
:class:`~qmeqng.kernel.EnergyMoments` when one does.

## The composite line

``C`` is counted as a source, ``H -+ nu C / 2`` on the ket and the bra, so that
``-i d/dnu`` of the generator is its current [explainer:eq:contactsource].
The contact vertex carries no device operator, so it may sit anywhere on the
Keldysh contour, and summed over every placement its two lead lines meet at one
frequency. What is left is a two-vertex diagram -- the device raised from
channel ``x`` and lowered into ``y`` -- joined by the composite line

    G^{ab}_{xy}(w) = (kappa / 2) sum_sigma g_x^{a sigma}(w) g_y^{sigma b}(w),

the classical-vertex product of the wide-band lead functions
``g = i [[f - 1/2, f], [f - 1, f - 1/2]]`` [explainer:eq:compositeline]. Its
four components, per unit ``kappa / 2``, are :data:`_COMPOSITE`. It is
``O(Gamma)``, so the diagram is ``O(Gamma^2)`` and the leading order of the
contact superoperator is this one diagram, at ``z = 0`` and at the vertex
placement: its coherent columns enter the covariance at ``Gamma^3`` unless the
coherence is retained, and a retained pair is split by less than ``Gamma``,
where the two placements coincide.

## The spikes

The time-ordered and anti-time-ordered lead functions carry ``-i/2 delta(tau)``
supported on ``tau = 0+`` and ``tau = 0-``, and ``g^>`` a symmetric
``-i delta(tau)``. A half-line integral takes the whole of a one-sided spike or
none of it, not the half a constant in frequency implies. For a product of two
spikes, with a band common to the leads, the share on ``tau > 0`` is the
probability ``P(u + v > 0)`` of the two supports: 1, 3/4, 1/2, 1/4 or 0
[explainer:eq:spikefractions]. :data:`_COMPOSITE` carries these masses already
split between the two sides.

## The moments

With ``X`` the later vertex and ``Y`` the earlier, the generator of one
composite line is ``-X Y~ rho``, ``-rho Y~ X``, ``+X rho Y~`` and ``+Y~ rho X``
for the vertex pairs (ket, ket), (bra, bra), (ket, bra) and (bra, ket), with
``Y~`` the earlier vertex dressed elementwise by the half-line transform of the
component at its transition energy [explainer:eq:contactmarkov]. That is
``M_C``, the contact current's first moment. The same terms weighted by each
vertex's charge or device-energy change are ``Q_NC`` and ``Q_DC``
[explainer:eq:contactmoments], and ``S_CC`` is the free-lead correlation of
``C`` with itself [explainer:eq:freecontactnoise]. The traced Laplace derivative
of ``M_C`` is stored separately [explainer:eq:contactmemory]. It is
``O(Gamma^2)`` in the kernel and contributes at ``O(Gamma^3)`` to noise; the
pole prescription retains it without re-expanding the final cumulant.

The band edge enters every principal value of a single occupation as the same
``ln D``, and cancels between the two vertex orderings; it is dropped here.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.special import digamma

from .. import specfunc
from ..kernel import EnergyMoments, PairBasis
from ..system import System

# Thermal widths of an occupation product's support that a quadrature spans.
# Refinement coverage and the derivation snapshot: docs/contact-validation.md.
_REACH = 60.0
_EPSABS = 1.0e-15
_EPSREL = 1.0e-12

# (g_x o g_y)^{ab} per unit kappa/2, by branch pair ``ab``: the coefficients of
# f_x, f_y and f_x f_y, then the spike mass on tau > 0 and on tau < 0.
_COMPOSITE = {
    "++": ((1.5, 0.5, -2.0), (-0.25, 0.0)),
    "+-": ((0.5, 0.5, -2.0), (0.0, 0.0)),
    "-+": ((1.5, 1.5, -2.0), (-0.5, -0.5)),
    "--": ((0.5, 1.5, -2.0), (0.0, -0.25)),
}

# For the branches (b_X, b_Y) of the later and the earlier vertex: the side each
# acts on, the sign of the term, and the Keldysh reordering sign epsilon.
_ARRANGEMENTS = {
    "++": ("ket", "ket", -1.0, +1.0),
    "--": ("bra", "bra", -1.0, -1.0),
    "+-": ("ket", "bra", +1.0, -1.0),
    "-+": ("bra", "ket", +1.0, +1.0),
}


def _occupation(system: System, channel: int, energy: np.ndarray) -> np.ndarray:
    return specfunc.fermi((energy - system.mu[channel]) / system.temperature[channel])


def _principal_value(system: System, channel: int, energy: np.ndarray) -> np.ndarray:
    """``P int dw f_c(w) / (w - E) + ln D`` [explainer:eq:PVresult]."""
    temperature = float(system.temperature[channel])
    argument = 0.5 + 1j * (energy - system.mu[channel]) / (2.0 * math.pi * temperature)
    return digamma(argument).real + math.log(2.0 * math.pi * temperature)


def _product_principal_value(
    system: System,
    x: int,
    y: int,
    energy: np.ndarray,
) -> np.ndarray:
    """``P int dw f_x f_y / (w - E) + ln D``.

    ``f_x f_y = f_y - f_y (1 - f_x)``, and the second product decays on both
    sides, so its principal value is the absolutely convergent
    ``int_0^inf dt [F(E + t) - F(E - t)] / t``.
    """
    if energy.size == 0:
        return energy.astype(float)

    def product(w):
        return _occupation(system, y, w) * (1.0 - _occupation(system, x, w))

    def integrand(t):
        return (product(energy + t) - product(energy - t)) / t

    scale = max(float(system.temperature[x]), float(system.temperature[y]))
    reach = (
        _REACH * scale
        + float(np.max(np.abs(energy)))
        + abs(float(system.mu[x]))
        + abs(float(system.mu[y]))
    )
    tail, _ = quad_vec(integrand, 0.0, reach, epsabs=_EPSABS, epsrel=_EPSREL)
    return _principal_value(system, y, energy) - tail


def _cached_product(
    system: System,
    x: int,
    y: int,
    energy: np.ndarray,
    products: dict,
) -> np.ndarray:
    # Equivalent spin channels share the same thermodynamic quadrature.
    key = (
        float(system.mu[x]),
        float(system.temperature[x]),
        float(system.mu[y]),
        float(system.temperature[y]),
        energy.tobytes(),
    )
    if key not in products:
        products[key] = _product_principal_value(system, x, y, energy)
    return products[key]


def _half_line(
    system: System,
    x: int,
    y: int,
    branch: str,
    energy: np.ndarray,
    after: bool,
    products: dict,
) -> np.ndarray:
    """``int_0^inf dtau e^{-i E tau} G(+-tau)`` of one component, per kappa/2.

    ``after`` is ``G(tau)``, the earlier vertex a time ``tau`` before the
    later: ``F(-E)/2 - (i/2pi) P int F/(w + E)``. Otherwise ``G(-tau)``:
    ``F(E)/2 + (i/2pi) P int F/(w - E)``. The spikes add their mass on that
    side. ``products`` caches the product principal value, which every
    component shares, by the two channels' ``(mu, T)`` and the energies.
    """
    (c_x, c_y, c_xy), (spike_after, spike_before) = _COMPOSITE[branch]
    point = -energy if after else energy
    value = (
        c_x * _occupation(system, x, point)
        + c_y * _occupation(system, y, point)
        + c_xy * _occupation(system, x, point) * _occupation(system, y, point)
    )
    principal = (
        c_x * _principal_value(system, x, point)
        + c_y * _principal_value(system, y, point)
        + c_xy * _cached_product(system, x, y, point, products)
    )
    sign = -1.0 if after else 1.0
    spike = spike_after if after else spike_before
    return 0.5 * value + sign * 0.5j / math.pi * principal + spike


def _dressed(
    operator: np.ndarray,
    energies: np.ndarray,
    weight,
) -> np.ndarray:
    """``operator`` times ``weight(E_row - E_col)`` on its nonzero entries."""
    rows, columns = np.nonzero(operator)
    out = np.zeros(operator.shape, dtype=complex)
    out[rows, columns] = operator[rows, columns] * weight(
        energies[rows] - energies[columns]
    )
    return out


def _term(
    basis: PairBasis,
    sides: tuple[str, str],
    sign: float,
    later: np.ndarray,
    earlier: np.ndarray,
) -> np.ndarray:
    """One of the four arrangements of a later and an earlier vertex."""
    identity = np.eye(later.shape[0], dtype=complex)
    if sides == ("ket", "ket"):
        return sign * basis.superoperator(later @ earlier, identity)
    if sides == ("bra", "bra"):
        return sign * basis.superoperator(identity, earlier @ later)
    if sides == ("ket", "bra"):
        return sign * basis.superoperator(later, earlier)
    return sign * basis.superoperator(earlier, later)


def _moved(operator: np.ndarray, side: str, table: np.ndarray) -> np.ndarray:
    """``operator`` weighted by the change of ``table`` in the index it moves.

    A ket factor moves the ket from its column to its row; a bra factor moves
    the bra from its row to its column.
    """
    change = table[:, None] - table[None, :]
    return (change if side == "ket" else -change) * operator


def _phase_weighted(
    basis: PairBasis,
    sides: tuple[str, str],
    sign: float,
    vertices: tuple[tuple[np.ndarray, int], tuple[np.ndarray, int]],
    channel: int,
    table: np.ndarray,
) -> np.ndarray:
    """``i`` times the term weighted by half of ``table``'s change at ``channel``'s vertices.

    With ``table`` the charges this is the term's share of ``Q_NC``, with the
    eigenenergies its share of ``Q_DC`` [explainer:eq:contactmoments].
    """
    (later, later_lead), (earlier, earlier_lead) = vertices
    total = np.zeros((basis.size, basis.size), dtype=complex)
    if later_lead == channel:
        total += _term(basis, sides, sign, _moved(later, sides[0], table), earlier)
    if earlier_lead == channel:
        total += _term(basis, sides, sign, later, _moved(earlier, sides[1], table))
    return 0.5j * total


def _coefficients(system: System, counted: int) -> list[tuple[int, int, complex]]:
    """``(x, y, kappa)`` for ``C_counted = sum kappa B_x^dag B_y``."""
    couplings = np.asarray(system.couplings, dtype=complex)
    terms = []
    for beta in range(system.n_channels):
        if beta == counted:
            continue
        overlap = complex(np.sum(couplings[counted] * np.conj(couplings[beta])))
        if overlap == 0.0:
            continue
        terms.append((counted, beta, 1j * np.conj(overlap)))
        terms.append((beta, counted, -1j * overlap))
    return terms


def _free_contact_noise(system: System) -> np.ndarray:
    """``S_CC[gamma, gamma']``, the free leads' symmetrised zero-frequency correlation.

    ``int dt <B_x^dag B_y(t) B_y^dag B_x(0)> = int dw/2pi f_x (1 - f_y)``
    [explainer:eq:freecontactnoise], so
    ``S = sum_{x != y} kappa^gamma_xy kappa^gamma'_yx int dw/2pi f_x (1 - f_y)``.
    """
    n = system.n_channels
    kappa = np.zeros((n, n, n), dtype=complex)
    for counted in range(n):
        for x, y, value in _coefficients(system, counted):
            kappa[counted, x, y] = value
    scale = float(np.max(system.temperature))
    low = float(np.min(system.mu)) - _REACH * scale
    high = float(np.max(system.mu)) + _REACH * scale
    occupied_empty = np.zeros((n, n))
    for x in range(n):
        for y in range(n):
            if x != y and np.any(kappa[:, x, y]):
                occupied_empty[x, y] = quad(
                    lambda w: float(
                        _occupation(system, x, np.array(w))
                        * (1.0 - _occupation(system, y, np.array(w)))
                    ),
                    low,
                    high,
                    epsabs=_EPSABS,
                    epsrel=_EPSREL,
                    limit=400,
                )[0] / (2.0 * math.pi)
    correlation = np.einsum("axy,byx,xy->ab", kappa, kappa, occupied_empty)
    return np.real(0.5 * (correlation + correlation.T))


def contact_moments(
    system: System,
    basis: PairBasis,
    retained: np.ndarray | None = None,
) -> EnergyMoments:
    """What the contact term adds to the energy moments, on ``basis``.

    ``first[gamma]`` gains ``M_C``, ``charge_energy[c, gamma]`` gains
    ``Q_{N_c C_gamma}``, and ``second[c, gamma]`` gains ``Q_{D_c C_gamma}``,
    its transpose and ``S_CC``, so that every counter of ``E = D + C`` reads
    them through the covariance formula unchanged.

    Like the other second-order blocks, the moments are laid out on the
    populations and the retained coherences only. On an eliminated coherence
    a contact block would reach the stationary quantities only through the
    elimination's resolvent, at ``H_T^6``, which is beyond the kernel's order
    and, near a small splitting, not small.

    Parameters
    ----------
    system
        The eigensystem, with its single-particle ``couplings``, which fix the
        overlaps ``s``.
    basis
        The pair basis the energy moments are laid out on.
    retained
        Positions in ``basis`` of the retained coherences. ``None`` keeps
        every position.

    Returns
    -------
    EnergyMoments
        Zero when no two channels share a level.
    """
    n_channels = system.n_channels
    derivative_trace = _contact_derivative_trace(system, basis)
    moments = replace(
        EnergyMoments.zeros(n_channels, basis.size), contact_dz_trace=derivative_trace
    )
    energies = np.asarray(system.energies, dtype=float)
    charges = np.asarray(system.charges, dtype=float)
    products: dict = {}
    for counted in range(n_channels):
        for x, y, kappa in _coefficients(system, counted):
            raising = np.asarray(system.amplitudes[x])
            lowering = np.asarray(system.amplitudes[y]).conj().T
            # Later vertex raising from x, earlier lowering into y; then the
            # reverse, with the component's branches swapped.
            for later, earlier, later_lead, earlier_lead, after in (
                (raising, lowering, x, y, True),
                (lowering, raising, y, x, False),
            ):
                for branches, (
                    later_side,
                    earlier_side,
                    sign,
                    epsilon,
                ) in _ARRANGEMENTS.items():
                    component = branches if after else branches[::-1]
                    # Y~_rc = Y_rc (+-i) epsilon (kappa/2) int_0^inf dtau
                    # e^{-i E tau} G(+-tau) at E = E_r - E_c, the upper signs
                    # for ``after``; M_C gains i times each arrangement.
                    factor = (1j if after else -1j) * epsilon * 0.5 * kappa

                    def weight(energy, component=component, factor=factor, after=after):
                        return factor * _half_line(
                            system, x, y, component, energy, after, products
                        )

                    dressed = _dressed(earlier, energies, weight)
                    sides = (later_side, earlier_side)
                    vertices = ((later, later_lead), (dressed, earlier_lead))
                    moments.first[counted] += 1j * _term(
                        basis, sides, sign, later, dressed
                    )
                    for channel in {later_lead, earlier_lead}:
                        moments.charge_energy[channel, counted] += _phase_weighted(
                            basis, sides, sign, vertices, channel, charges
                        )
                        device = _phase_weighted(
                            basis, sides, sign, vertices, channel, energies
                        )
                        moments.second[channel, counted] += device
                        moments.second[counted, channel] += device
    free = _free_contact_noise(system)
    identity = np.eye(basis.size)
    for a in range(n_channels):
        for b in range(n_channels):
            moments.second[a, b] += free[a, b] * identity
    if retained is not None:
        kept = np.zeros(basis.size, dtype=bool)
        kept[basis.populations] = True
        kept[np.asarray(retained, dtype=int)] = True
        outside = ~(kept[:, None] & kept[None, :])
        for moment in (moments.first, moments.charge_energy, moments.second):
            moment[..., outside] = 0.0
        derivative_trace[:, ~kept] = 0.0
    return moments


def _contact_derivative_trace(system: System, basis: PairBasis) -> np.ndarray:
    """Traced contact derivative, stored as ``-i d/dz`` [explainer:eq:contactmemory].

    After tracing the output, the source is the last vertex. Integrating the
    other lead's free resolvent gives 1/2. The remaining retarded/advanced
    integrals have derivatives ``P'_c(E)/(2 pi) -/+ i f'_c(E)/2``. The
    derivative of the constant in the empty-state integral is zero.

    The two energies in a coherent input column remain distinct. Only a row
    is constructed: the covariance needs ``Tr M'_C rho``, not a full counted
    derivative superoperator or an arbitrary matrix with the same trace.
    """
    energies = system.energies
    a, b = basis.pairs.T
    middle = energies[:, None]
    # Upper intermediate state for a lower-sector input; the converse below.
    lower_x, lower_y = middle - energies[b], middle - energies[a]
    upper_x, upper_y = energies[a] - middle, energies[b] - middle

    def derivative(channel, energy):
        temperature = float(system.temperature[channel])
        argument = (energy - system.mu[channel]) / temperature
        fprime = specfunc.diff_fermi(argument) / temperature
        pprime = -specfunc.polygamma_complex(
            0.5 + 1j * argument / (2 * math.pi), 1
        ).imag / (2 * math.pi * temperature)
        return pprime / (2 * math.pi) - 0.5j * fprime

    lower_minus = [derivative(c, lower_x) for c in range(system.n_channels)]
    lower_plus = [derivative(c, lower_y).conj() for c in range(system.n_channels)]
    upper_minus = [derivative(c, upper_x) for c in range(system.n_channels)]
    upper_plus = [derivative(c, upper_y).conj() for c in range(system.n_channels)]
    result = np.zeros((system.n_channels, basis.size), dtype=complex)
    for counted in range(system.n_channels):
        for x, y, kappa in _coefficients(system, counted):
            rx, ry = system.amplitudes[x], system.amplitudes[y]
            # Entry (a, b) gains (i/2) kappa times, summed over the
            # intermediate m, with P^-+_c(E) = P'_c(E)/(2 pi) -+ i f'_c(E)/2:
            #   C^x_ma conj(C^y_mb) [P^-_x(E_m - E_b) + P^+_y(E_m - E_a)]
            # + C^x_bm conj(C^y_am) [P^-_x(E_a - E_m) + P^+_y(E_b - E_m)].
            lower = rx[:, a] * ry[:, b].conj()
            upper = rx[b, :].T * ry[a, :].conj().T
            # -1/2 from the two tunnel commutators; -i for stored orientation.
            result[counted] += (
                0.5j
                * kappa
                * np.sum(
                    lower * (lower_minus[x] + lower_plus[y])
                    + upper * (upper_minus[x] + upper_plus[y]),
                    axis=0,
                )
            )
    return result
