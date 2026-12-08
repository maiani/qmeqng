"""Exact non-interacting transport with superconducting leads, in Nambu form.

The core of ``"NEGF"`` when a channel is paired. Like :mod:`qmeqng.negf` it
works on plain arrays, and the package reaches it through
:mod:`qmeqng.noninteracting`. It is exact at zero interaction, at all orders in
the coupling, at any gap, Zeeman splitting and phase, and it stays independent
of the normal solver: at zero gap the two agree, and that agreement is a test
of both.

Conventions (``e = hbar = k_B = 1``), from [explainer:sec:negfnambu]:

* Energies are measured from the chemical potential of the superconductors,
  which must be common: a gap's phase is defined in the frame rotating at its
  reservoir's ``mu`` [explainer:eq:HBCS]. Normal channels keep any ``mu`` and
  ``T``.
* ``Psi = (d_1 .. d_n, d_1^dag .. d_n^dag)`` and ``H_D = Psi^dag H Psi / 2``
  with ``H = [[h, Delta_d], [Delta_d^dag, -h^T]]`` [explainer:eq:bdg]. The
  lead operators ``Phi = (psi_1 .. psi_m, psi_1^dag .. psi_m^dag)`` couple
  through ``W = diag(A, -A^*)``, ``A[j, c] = g_{cj}`` the coefficient of
  ``d_j^dag`` in channel ``c``, so that ``Sigma = W g W^dag``
  [explainer:eq:nambuamplitude]; ``W`` is the adjoint of the explainer's
  ``V_c`` stacked over channels, with the lead components ordered all
  particles, then all holes. ``2 pi`` is absorbed into ``A``, as in
  :mod:`qmeqng.negf`.
* A normal channel has the local function ``-i/2`` on its particle and hole
  components, occupied with ``f^e(w) = f((w - mu)/T)`` and
  ``f^h(w) = f((w + mu)/T)`` [explainer:eq:fehfh, explainer:eq:nambunormal].
* A paired channel ``a`` with partner ``b``, ``pairing[a, b] = Delta``, forms
  the two blocks ``(psi_a, psi_b^dag)`` and ``(psi_b, psi_a^dag)``, each with
  the BCS local function [explainer:eq:bcslocal]

      g(z) = -(z_s - D) / (2 sqrt(|Delta|^2 - z_s^2)),

  ``D`` the block's off-diagonal ``[[0, pairing[e, p]], [conj, 0]]``, on the
  principal branch. The block of ``a`` has ``z_s = z - (eps_a - eps_b) / 2``
  and that of ``b`` the opposite shift, ``eps = band_offset``: only the
  splitting enters, because a common shift of a flat band is absorbed into
  its momentum integral. At ``eps_a = -eps_b = h/2`` this is the spin-split
  lead of [explainer:sec:negfnambu]. Its occupation is ``f(w / T)``.
* Currents are particle currents into the device, per channel, and count the
  contribution of that channel's tunnelling term to ``dN_D/dt``. A paired
  reservoir's total is the physical current into it; a single component of
  it is well defined but not conserved by the reservoir.

## How the integrals are done

With ``G^< = G^r Sigma^< G^a``, write every reservoir's occupation as the
reference ``f_0(w) = f(w / T_0)`` plus a difference. The reference part is an
equilibrium Green's function, ``G^< = -f_0 (G^r - G^a)``, and it is analytic
in the upper half plane, so its integrals against ``f_0`` are sums over the
Matsubara frequencies ``i w_n = i (2n + 1) pi T_0`` (the residue of ``f_0``
there is ``-T_0``). The difference vanishes outside a few temperatures of
the chemical potentials, and is integrated on the real axis
[explainer:eq:nambucurrent]. In equilibrium there is no difference at all, and
that is also the only case that needs no normal lead: without one the subgap
states are undamped and the real-axis part does not exist, which
[explainer:sec:negfnambu] states for the Josephson current.

The Matsubara sums run exactly over the first :data:`MATSUBARA_EXACT`
frequencies. The remainder is a midpoint sum of a function analytic in
``Re y > 0``, whose singularities are at least ``y`` away at ``y``, so it is
its integral plus the midpoint correction ``(h^2/24) F'``, with a relative
error ``O((h/y)^4)`` at the cut: expanding each term about its midpoint,
``h F(y_n) = int F - h^3 F''(y_n) / 24 + O(h^5)``. The cost does not grow as
the temperature falls.

## Counting

The statistics of the normal channels are the Levitov--Lesovik--Klich formula
on the particle and hole components, halved for the doubling
[explainer:eq:nambufcs]. The formula needs a unitary scattering matrix, so it
runs over every lead component, the superconductors' included, with

    S = 1 - i Lambda^dag W^dag G^r W Lambda,    Lambda Lambda^dag = i (g^r - g^a),

``Lambda`` the square root of each component's spectral function: ``1`` on a
normal component, and on a BCS block ``nu_N 1 - nu_A Delta_hat``, which
vanishes inside the gap and opens the quasiparticle channels above it
[explainer:eq:bcslocal]. The superconductors' components carry no counting
field. Inside every gap their rows of ``S`` are the identity, and the normal
block is unitary alone. Above a gap they carry the quasiparticles the
superconductor absorbs, so the count holds at any bias. A counter on the
paired channels is read through charge conservation. It is countable only when
it weights every paired channel alike, since a quasiparticle has no charge of
its own component.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq

from .fockspace import bdg_hamiltonian
from .negf import THERMAL_MARGIN, NonUniqueStateError
from .specfunc import fermi

# Matsubara frequencies summed term by term; the rest is an integral. The
# midpoint remainder at the cut is (7/5760) h^4 F''' ~ 7e-3 / N^4 of the
# tail, 3e-11 at N = 128.
MATSUBARA_EXACT = 128

# Relative size, against the model's own scale, below which a decay rate
# counts as zero: a mode no channel damps.
DECAY_TOLERANCE = 1.0e-12

# Relative size, against the largest one, below which a singular value counts
# as zero when the components the normal channels reach are spanned.
DEGENERACY_TOLERANCE = 1.0e-10

# How far above the real axis, relative to the gap, the BCS function is taken
# at an energy exactly on a gap edge, where it diverges.
EDGE_OFFSET = 1.0e-12

Window = tuple[float, float]


class UnsupportedModelError(ValueError):
    """Raised for a well-defined model this solver does not solve."""


@dataclass(frozen=True)
class NambuModel:
    """A non-interacting device wired to normal and superconducting channels.

    Parameters
    ----------
    hamiltonian
        ``(n, n)`` Hermitian ``h``, measured from the superconductors'
        chemical potential.
    couplings
        ``(n, m)``: column ``c`` holds ``g_{cj}``, the coefficient of
        ``d_j^dag`` in channel ``c``, as in
        :class:`~qmeqng.negf.NoninteractingModel`.
    mu, temperature
        ``(m,)``: per channel. ``mu`` is zero on every paired channel.
    pairing
        ``(m, m)`` antisymmetric: ``pairing[a, b] = Delta`` pairs the
        components ``a`` and ``b`` of one reservoir. All zero for normal
        channels only.
    band_offset
        ``(m,)`` real: the band shift of each paired component.
    device_pairing
        ``(n, n)`` antisymmetric ``Delta_d`` of ``H_D``, or ``None``.

    Raises
    ------
    ValueError
        If a shape disagrees, ``h`` is not Hermitian, a pairing matrix is not
        antisymmetric, a temperature is not positive, or a paired channel has
        a chemical potential, or a temperature its partner does not share.
    UnsupportedModelError
        If a channel is paired with more than one partner.
    """

    hamiltonian: np.ndarray
    couplings: np.ndarray
    mu: np.ndarray
    temperature: np.ndarray
    pairing: np.ndarray
    band_offset: np.ndarray
    device_pairing: np.ndarray | None = None

    def __post_init__(self) -> None:
        h = np.asarray(self.hamiltonian, dtype=complex)
        a = np.asarray(self.couplings, dtype=complex)
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError("hamiltonian must be square.")
        if not np.allclose(h, h.conj().T, atol=1e-12, rtol=0.0):
            raise ValueError("hamiltonian must be Hermitian.")
        if a.ndim != 2 or a.shape[0] != h.shape[0]:
            raise ValueError("couplings must have one row per device mode.")
        m = a.shape[1]
        for name in ("mu", "temperature", "band_offset"):
            if np.asarray(getattr(self, name)).shape != (m,):
                raise ValueError(f"{name} must have one entry per channel.")
        if np.any(np.asarray(self.temperature) <= 0.0):
            raise ValueError("temperature must be positive.")
        pairing = np.asarray(self.pairing, dtype=complex)
        if pairing.shape != (m, m) or not np.allclose(pairing, -pairing.T, atol=0.0):
            raise ValueError("pairing must be an antisymmetric (m, m) matrix.")
        if self.device_pairing is not None:
            local = np.asarray(self.device_pairing, dtype=complex)
            if local.shape != h.shape or not np.allclose(local, -local.T, atol=0.0):
                raise ValueError(
                    "device_pairing must be an antisymmetric (n, n) matrix."
                )
        partners = np.count_nonzero(pairing, axis=1)
        if np.any(partners > 1):
            channel = int(np.flatnonzero(partners > 1)[0])
            raise UnsupportedModelError(
                f"channel {channel} is paired with {partners[channel]} channels; "
                "this solver reads each gap as one pair of components"
            )
        mu = np.asarray(self.mu, dtype=float)
        temperature = np.asarray(self.temperature, dtype=float)
        for first, second in self.pairs:
            if mu[first] != 0.0 or mu[second] != 0.0:
                raise ValueError(
                    "energies are measured from the superconductors' chemical "
                    "potential, so a paired channel has mu = 0."
                )
            if temperature[first] != temperature[second]:
                raise ValueError("paired channels must share a temperature.")

    @property
    def nstates(self) -> int:
        """The number of device modes."""
        return int(np.asarray(self.hamiltonian).shape[0])

    @property
    def nchannels(self) -> int:
        """The number of channels, paired components included."""
        return int(np.asarray(self.couplings).shape[1])

    @property
    def pairs(self) -> list[tuple[int, int]]:
        """``(a, b)`` with ``a < b`` for each paired couple of channels."""
        rows, columns = np.nonzero(np.asarray(self.pairing))
        return [(int(r), int(c)) for r, c in zip(rows, columns, strict=True) if r < c]

    @property
    def paired(self) -> np.ndarray:
        """Boolean ``(m,)``: which channels are paired."""
        return np.any(np.asarray(self.pairing) != 0.0, axis=1)

    @property
    def n_normal(self) -> int:
        """The number of normal channels."""
        return int(np.count_nonzero(~self.paired))

    @property
    def normal_components(self) -> np.ndarray:
        """Lead Nambu indices of the normal channels: particles, then holes."""
        unpaired = np.flatnonzero(~self.paired)
        return np.concatenate([unpaired, unpaired + self.nchannels])

    def _sectors(self) -> list[tuple[int, int, complex, float]]:
        """``(e, h, Delta, shift)`` for each BCS block, in lead Nambu indices."""
        m = self.nchannels
        pairing = np.asarray(self.pairing, dtype=complex)
        offset = np.asarray(self.band_offset, dtype=float)
        sectors = []
        for a, b in self.pairs:
            split = 0.5 * (offset[a] - offset[b])
            sectors.append((a, m + b, complex(pairing[a, b]), split))
            sectors.append((b, m + a, complex(pairing[b, a]), -split))
        return sectors

    def subgap_window(self) -> Window | None:
        """Where every paired block is inside its gap, or ``None`` unpaired."""
        sectors = self._sectors()
        if not sectors:
            return None
        low = max(shift - abs(delta) for _, _, delta, shift in sectors)
        high = min(shift + abs(delta) for _, _, delta, shift in sectors)
        return low, high

    def bdg_hamiltonian(self) -> np.ndarray:
        """``H = [[h, Delta_d], [Delta_d^dag, -h^T]]`` [explainer:eq:bdg].

        :func:`qmeqng.fockspace.bdg_hamiltonian` of the device's terms.

        Returns
        -------
        numpy.ndarray
            Complex Hermitian, ``(2n, 2n)``.
        """
        return bdg_hamiltonian(self.hamiltonian, self.device_pairing)

    def amplitude_matrix(self) -> np.ndarray:
        """``W = diag(A, -A^*)``, with ``Sigma = W g W^dag``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(2n, 2m)``.
        """
        a = np.asarray(self.couplings, dtype=complex)
        zero = np.zeros_like(a)
        return np.block([[a, zero], [zero, -a.conj()]])

    def lead_function(
        self,
        z: np.ndarray | float | complex,
        real_axis: bool,
        normal: bool = True,
    ) -> np.ndarray:
        """The local functions of the channels, ``g(z)``, block diagonal.

        Parameters
        ----------
        z
            Energies. On the real axis the retarded branch is taken,
            ``sqrt(|Delta|^2 - x^2) = -i sgn(x) sqrt(x^2 - |Delta|^2)`` above
            the gap; off it, ``z`` must be in the upper half plane, where the
            principal branch is the retarded function continued.
        real_axis
            Whether ``z`` is real.
        normal
            Include the normal channels' ``-i/2``. Without it, the result is
            the paired channels' part, which is Hermitian inside the gap.

        Returns
        -------
        numpy.ndarray
            Complex, ``(len(z), 2m, 2m)``.
        """
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        m = self.nchannels
        g = np.zeros((z.size, 2 * m, 2 * m), dtype=complex)
        if normal:
            for index in self.normal_components:
                g[:, index, index] = -0.5j
        for e, h, delta, shift in self._sectors():
            shifted = z - shift
            root = _gap_root(shifted, abs(delta), real_axis)
            g[:, e, e] = g[:, h, h] = -shifted / (2.0 * root)
            g[:, e, h] = delta / (2.0 * root)
            g[:, h, e] = np.conj(delta) / (2.0 * root)
        return g

    def retarded(
        self,
        z: np.ndarray | float | complex,
        real_axis: bool,
        lead: np.ndarray | None = None,
    ) -> np.ndarray:
        """``G(z) = [z - H - W g(z) W^dag]^{-1}``.

        Parameters
        ----------
        z
            Energies, as in :meth:`lead_function`.
        real_axis
            Whether ``z`` is real.
        lead
            ``lead_function(z, real_axis)``, if already computed.

        Returns
        -------
        numpy.ndarray
            Complex, ``(len(z), 2n, 2n)``.
        """
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        lead = self.lead_function(z, real_axis) if lead is None else lead
        h, w = self._matrices
        inverse = z[:, None, None] * np.eye(h.shape[0]) - h - w @ lead @ w.conj().T
        return np.linalg.inv(inverse)

    @cached_property
    def _matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """``(H, W)``, built once: every integrand needs both."""
        return self.bdg_hamiltonian(), self.amplitude_matrix()

    def occupations(self, energy: float) -> np.ndarray:
        """Occupations of the channels' particle and hole components.

        Parameters
        ----------
        energy
            ``w``.

        Returns
        -------
        numpy.ndarray
            Real, ``(2m,)``: ``f^e`` then ``f^h`` [explainer:eq:fehfh]. Both
            are ``f(w / T)`` on a paired channel.
        """
        mu = np.asarray(self.mu, dtype=float)
        temperature = np.asarray(self.temperature, dtype=float)
        return np.concatenate(
            [
                fermi((energy - mu) / temperature),
                fermi((energy + mu) / temperature),
            ]
        )

    def reference_temperature(self) -> float:
        """The temperature of the equilibrium the Matsubara part describes.

        The paired channels' largest temperature, or the largest of all when
        nothing is paired. Any choice is exact; this one makes a Josephson
        junction at one temperature an equilibrium problem.
        """
        temperature = np.asarray(self.temperature, dtype=float)
        paired = self.paired
        return float(np.max(temperature[paired] if np.any(paired) else temperature))

    def transport_window(self, margin: float = THERMAL_MARGIN) -> Window:
        """Where the reservoirs' occupations may differ from ``0`` and ``1``.

        Parameters
        ----------
        margin
            Thermal widths kept around the chemical potentials, which are
            ``+-mu`` for the particle and hole components.

        Returns
        -------
        tuple of float
            ``(-reach, reach)``.
        """
        mu = np.abs(np.asarray(self.mu, dtype=float))
        reach = float(np.max(mu)) + margin * float(np.max(self.temperature))
        return -reach, reach

    def scales(self) -> list[float]:
        """The energies the functions vary on: gaps, levels, widths, splits."""
        w = self.amplitude_matrix()
        values = [abs(delta) for _, _, delta, _ in self._sectors()]
        values += [abs(shift) for _, _, _, shift in self._sectors()]
        values += list(np.abs(np.linalg.eigvalsh(self.bdg_hamiltonian())))
        values.append(0.5 * float(np.linalg.norm(w @ w.conj().T, ord=2)))
        return sorted({value for value in values if value > 0.0})


def _gap_root(z: np.ndarray, gap: float, real_axis: bool) -> np.ndarray:
    """``sqrt(|Delta|^2 - z^2)`` on the retarded branch.

    Formed as ``sqrt((|Delta| - z)(|Delta| + z))``. The same number, but near
    a gap edge ``|Delta|^2 - z^2`` cancels to a relative error of
    ``eps |Delta|^2 / (|Delta|^2 - z^2)``, and the factored form does not.
    """
    if not real_axis:
        return np.sqrt((gap - z) * (gap + z))
    x = z.real
    magnitude = np.abs(x)
    inside = magnitude < gap
    root = np.empty_like(z)
    root[inside] = np.sqrt((gap - magnitude[inside]) * (gap + magnitude[inside]))
    outside = ~inside
    root[outside] = (
        -1.0j
        * np.sign(x[outside])
        * np.sqrt((magnitude[outside] - gap) * (magnitude[outside] + gap))
    )
    # Exactly at a gap edge the function diverges, integrably; the retarded
    # limit from an infinitesimal distance above the axis keeps it finite.
    edge = root == 0.0
    if np.any(edge):
        shifted = x[edge] + 1.0j * EDGE_OFFSET * max(gap, 1.0)
        root[edge] = np.sqrt((gap - shifted) * (gap + shifted))
    return root


def _check_unique(model: NambuModel, nonequilibrium: bool) -> None:
    """Raise unless the leads fix the stationary state.

    A mode that couples to no channel is fixed by nothing, in or out of
    equilibrium, and shows up as a real eigenvalue of
    ``H - i W W^dag / 2``, the large-frequency limit of the propagator's
    inverse. Out of equilibrium the subgap states must also be damped, which
    only a normal channel does: ``G^r`` has a real pole at ``w`` exactly when
    a vector annihilated by the normal widths is an eigenvector of
    ``H + Sigma_S(w)``, so it is orthogonal to everything those widths reach
    through ``H`` and the paired channels' self-energy. ``Sigma_S`` is a sum of
    fixed matrices times scalar functions of ``w``, one diagonal and one
    anomalous matrix per gap and splitting, and the space reached through all
    of them is the structural test. It misses only a pole that a special
    frequency decouples by coincidence.
    """
    h, w = model._matrices
    effective = h - 0.5j * (w @ w.conj().T)
    scale = max(float(np.linalg.norm(effective, ord=2)), np.finfo(float).tiny)
    decay = -np.linalg.eigvals(effective).imag
    if decay.min() <= DECAY_TOLERANCE * scale:
        raise NonUniqueStateError(
            "a mode couples to no channel (H - i W W^dag/2 has the eigenvalue "
            f"decay {decay.min():.2e}), so the leads do not fix its occupation "
            "and the stationary state is not unique."
        )
    if not nonequilibrium:
        return

    normal = w[:, model.normal_components]
    # Blocks with one gap and one shift share their scalar functions, so their
    # matrices enter summed; the phase of each gap stays in its matrix.
    diagonal: dict[tuple[float, float], np.ndarray] = {}
    anomalous: dict[tuple[float, float], np.ndarray] = {}
    for e, hole, delta, shift in model._sectors():
        key = (abs(delta), shift)
        phase = delta / abs(delta)
        diagonal[key] = diagonal.get(key, 0.0) + (
            np.outer(w[:, e], w[:, e].conj()) + np.outer(w[:, hole], w[:, hole].conj())
        )
        anomalous[key] = anomalous.get(key, 0.0) + (
            phase * np.outer(w[:, e], w[:, hole].conj())
            + np.conj(phase) * np.outer(w[:, hole], w[:, e].conj())
        )
    generators = [
        matrix / np.linalg.norm(matrix, ord=2)
        for matrix in [h, *diagonal.values(), *anomalous.values()]
        if np.linalg.norm(matrix, ord=2) > 0.0
    ]

    def span(vectors: np.ndarray) -> np.ndarray:
        if vectors.shape[1] == 0:
            return vectors
        left, values, _ = np.linalg.svd(vectors, full_matrices=False)
        return left[:, values > DEGENERACY_TOLERANCE * values.max()]

    reached = span(normal)
    while True:
        grown = span(np.hstack([reached] + [g @ reached for g in generators]))
        if grown.shape[1] == reached.shape[1]:
            break
        reached = grown
    if reached.shape[1] < h.shape[0]:
        raise NonUniqueStateError(
            f"{h.shape[0] - reached.shape[1]} of the {h.shape[0]} Nambu "
            "components are reached by no normal channel, so out of equilibrium "
            "nothing damps their subgap states and their occupation is not "
            "fixed; a superconductor alone fixes it only in equilibrium."
        )


def _bound_states(model: NambuModel) -> list[float]:
    """The subgap poles of ``G^r`` without the normal channels.

    Inside every gap the paired channels' self-energy is Hermitian and
    decreasing, so each ordered eigenvalue of ``w - H - Sigma_S(w)`` increases
    strictly with ``w`` and crosses zero at most once. With the normal
    channels restored, these are where the Andreev resonances sit, and they
    are given to the quadrature as breakpoints.
    """
    window = model.subgap_window()
    if window is None or window[1] <= window[0]:
        return []
    guard = 1e-9 * (window[1] - window[0])
    low, high = window[0] + guard, window[1] - guard
    h, w = model._matrices
    identity = np.eye(h.shape[0])

    def spectrum(x: float) -> np.ndarray:
        lead = model.lead_function(x, real_axis=True, normal=False)[0]
        matrix = x * identity - h - w @ lead @ w.conj().T
        return np.linalg.eigvalsh(0.5 * (matrix + matrix.conj().T))

    bottom, top = spectrum(low), spectrum(high)
    roots = []
    for index in range(h.shape[0]):
        if bottom[index] < 0.0 < top[index]:
            roots.append(
                brentq(lambda x, k=index: spectrum(x)[k], low, high, xtol=1e-12)
            )
    return roots


def _breakpoints(model: NambuModel, window: Window) -> list[float] | None:
    """Chemical potentials, gap edges, levels and bound states in ``window``."""
    low, high = window
    mu = np.asarray(model.mu, dtype=float)
    points = [0.0, *mu, *(-mu)]
    for _, _, delta, shift in model._sectors():
        points += [shift - abs(delta), shift + abs(delta)]
    points += list(np.linalg.eigvalsh(model.bdg_hamiltonian()))
    points += _bound_states(model)
    inside = sorted({float(point) for point in points if low < point < high})
    return inside or None


def _integrate_real(
    integrand: Callable[[float], np.ndarray],
    model: NambuModel,
    window: Window,
    epsabs: float,
    epsrel: float,
) -> np.ndarray:
    """``integrand`` over ``window``, each piece between breakpoints mapped.

    On a piece ``[a, b]``, ``x = a + (b - a)(1 - cos(pi t))/2``. The BCS
    functions behave as ``sqrt(x - a)`` or ``1/sqrt(x - a)`` at a gap edge, and
    ``x - a`` is quadratic in ``t`` there, so after the Jacobian
    ``(b - a)(pi/2) sin(pi t)`` both are analytic in ``t``; the nodes also
    crowd towards the bound states, which are breakpoints too.
    """
    edges = np.array([window[0], *(_breakpoints(model, window) or []), window[1]])
    widths = np.diff(edges)

    def mapped(s: float) -> np.ndarray:
        piece = min(int(s), widths.size - 1)
        t = s - piece
        x = edges[piece] + widths[piece] * 0.5 * (1.0 - math.cos(math.pi * t))
        return integrand(x) * (widths[piece] * 0.5 * math.pi * math.sin(math.pi * t))

    value, _ = quad_vec(
        mapped,
        0.0,
        float(widths.size),
        points=list(range(1, widths.size)) or None,
        epsabs=epsabs,
        epsrel=epsrel,
        quadrature="gk21",
        limit=10000,
    )
    return value


def _matsubara_sum(
    summand: Callable[[np.ndarray], np.ndarray],
    temperature: float,
    scales: Sequence[float],
    epsabs: float,
    epsrel: float,
) -> np.ndarray:
    """``T sum_{n >= 0} F(y_n)`` at ``y_n = (n + 1/2) 2 pi T``.

    ``summand`` maps an array of ``y`` to one row per ``y``, and must decay
    at least as ``y^-2``. Past ``N = MATSUBARA_EXACT`` terms the sum is
    ``(1/h) int_a^inf F + (1/24)(F(y_N) - F(y_{N-1}))`` with ``a = N h``, the
    second term being ``(h/24) F'(a)`` by a centred difference; the integral
    is taken in ``t = a / y``.
    """
    step = 2.0 * math.pi * temperature
    count = MATSUBARA_EXACT
    values = summand((np.arange(count + 1) + 0.5) * step)
    edge = count * step

    def tail(t: float) -> np.ndarray:
        return summand(np.array([edge / t]))[0] * (edge / t**2)

    points = sorted({edge / scale for scale in scales if scale > edge})
    integral, _ = quad_vec(
        tail,
        0.0,
        1.0,
        points=points or None,
        epsabs=epsabs,
        epsrel=epsrel,
        quadrature="gk21",
    )
    return (
        temperature * values[:count].sum(axis=0)
        + integral / (2.0 * math.pi)
        + temperature * (values[count] - values[count - 1]) / 24.0
    )


def _equilibrium(
    model: NambuModel,
    temperature: float,
    epsabs: float,
    epsrel: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Currents and correlation with every reservoir at ``(0, temperature)``.

    ``G^< = -f (G^r - G^a)`` makes the current of channel ``c``
    [explainer:eq:nambucurrent]

    ``I_c = int dw/2pi f Re K_c(w + i0)``,
    ``K_c(z) = tr(W [Q_c, g(z)] W^dag G(z))``,

    with ``Q_c`` equal to ``+1`` on the particle and ``-1`` on the hole
    component of ``c``. ``K_c`` is analytic in the upper half plane and falls
    as ``z^-2``, so ``I_c = T sum_{n >= 0} Im K_c(i w_n)``. A normal channel's
    ``g`` commutes with ``Q_c``, and carries no equilibrium current. The
    correlation ``C = <Psi_B^dag Psi_A>`` is
    ``1/2 + T sum_{n in Z} G(i w_n)``, and ``G(-i w) = G(i w)^dag``.
    """
    m = model.nchannels
    size = 2 * model.nstates
    w = model.amplitude_matrix()

    def summand(y: np.ndarray) -> np.ndarray:
        z = 1.0j * y
        lead = model.lead_function(z, real_axis=False)
        g = model.retarded(z, real_axis=False, lead=lead)
        b = w.conj().T @ g @ w
        # K_c = sum_ij (q_c(i) - q_c(j)) g_ij b_ji.
        product = lead * np.swapaxes(b, 1, 2)
        rows, columns = product.sum(axis=2), product.sum(axis=1)
        k = rows[:, :m] - rows[:, m:] - columns[:, :m] + columns[:, m:]
        correlation = (g + np.conj(np.swapaxes(g, 1, 2))).reshape(y.size, -1)
        return np.hstack([k.imag, correlation.real, correlation.imag])

    total = _matsubara_sum(summand, temperature, model.scales(), epsabs, epsrel)
    currents, correlation = _unpack(total, m, size)
    return currents, 0.5 * np.eye(size) + correlation


def _correction(
    model: NambuModel,
    temperature: float,
    window: Window,
    epsabs: float,
    epsrel: float,
) -> tuple[np.ndarray, np.ndarray]:
    """What the reservoirs' departure from ``f(w / temperature)`` adds.

    ``dg^< = -(F - f_0)(g^r - g^a)``, ``F`` the occupations of
    :meth:`NambuModel.occupations`, adds ``dG^< = G^r W dg^< W^dag G^a`` and,
    with ``B = W^dag G^r W``, the current
    ``-Re tr[Q_c (g^r B dg^< B^dag + dg^< B^dag)]``: the lead-device function
    ``g W^dag G`` by the Langreth rules, contracted with channel ``c``'s
    tunnelling term [explainer:eq:nambucurrent].
    """
    m = model.nchannels
    w = model.amplitude_matrix()

    def integrand(energy: float) -> np.ndarray:
        lead = model.lead_function(energy, real_axis=True)[0]
        g = model.retarded(energy, real_axis=True, lead=lead[None])[0]
        b = w.conj().T @ g @ w
        difference = model.occupations(energy) - fermi(energy / temperature)
        lesser = -difference[:, None] * (lead - lead.conj().T)
        d = np.diag(lead @ b @ lesser @ b.conj().T + lesser @ b.conj().T)
        currents = -np.real(d[:m] - d[m:])
        correlation = -1.0j * (g @ w @ lesser @ w.conj().T @ g.conj().T)
        flat = correlation.ravel()
        return np.concatenate([currents, flat.real, flat.imag]) / (2.0 * math.pi)

    value = _integrate_real(integrand, model, window, epsabs, epsrel)
    return _unpack(value, m, 2 * model.nstates)


def _unpack(values: np.ndarray, m: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """``(currents, matrix)`` from ``[currents, Re matrix, Im matrix]``, flattened.

    The real integrators take real rows, so :func:`_equilibrium` and
    :func:`_correction` carry the ``(size, size)`` correlation as its real and
    imaginary parts after the ``m`` currents.
    """
    square = size * size
    flat = values[m : m + square] + 1.0j * values[m + square :]
    return values[:m], flat.reshape(size, size)


def _in_equilibrium(model: NambuModel, temperature: float) -> bool:
    return bool(
        np.all(np.asarray(model.mu) == 0.0)
        and np.all(np.asarray(model.temperature) == temperature)
    )


def stationary(
    model: NambuModel,
    reference_temperature: float | None = None,
    epsabs: float = 1e-13,
    epsrel: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """The channel currents and the Nambu correlation matrix, exactly.

    Parameters
    ----------
    model
        The device and its channels.
    reference_temperature
        The equilibrium the Matsubara part describes;
        :meth:`NambuModel.reference_temperature` by default. The result does
        not depend on it, which is a test of the two parts together.
    epsabs, epsrel
        Quadrature tolerances.

    Returns
    -------
    tuple of numpy.ndarray
        ``(currents, correlation)``: real ``(m,)`` particle currents into the
        device, and the complex Hermitian ``(2n, 2n)``
        ``C[A, B] = <Psi_B^dag Psi_A>``, whose top-right block is
        ``C[j, n + k] = <d_k d_j>``.

    Raises
    ------
    NonUniqueStateError
        If a mode couples to no channel or, out of equilibrium, if a subgap
        state is reached by no normal channel.
    """
    temperature = (
        model.reference_temperature()
        if reference_temperature is None
        else float(reference_temperature)
    )
    nonequilibrium = not _in_equilibrium(model, temperature)
    _check_unique(model, nonequilibrium)
    currents, correlation = _equilibrium(model, temperature, epsabs, epsrel)
    if nonequilibrium:
        extra_currents, extra = _correction(
            model,
            temperature,
            model.transport_window(),
            epsabs,
            epsrel,
        )
        currents = currents + extra_currents
        correlation = correlation + extra
    correlation = 0.5 * (correlation + correlation.conj().T)
    # The doubling: C = 1 - tau_x C^* tau_x.
    n = model.nstates
    swap = np.block(
        [
            [np.zeros((n, n)), np.eye(n)],
            [np.eye(n), np.zeros((n, n))],
        ]
    )
    correlation = 0.5 * (correlation + np.eye(2 * n) - swap @ correlation.conj() @ swap)
    return currents, correlation


def _components(model: NambuModel) -> np.ndarray:
    """Lead Nambu indices in counting order.

    The normal channels' particles, their holes, then the paired channels'
    particles and holes.
    """
    paired = np.flatnonzero(model.paired)
    return np.concatenate([model.normal_components, paired, paired + model.nchannels])


def _spectral_root(model: NambuModel, lead: np.ndarray) -> np.ndarray:
    """``Lambda`` with ``Lambda Lambda^dag = i (g - g^dag)`` on the lead components.

    ``lead`` is :meth:`NambuModel.lead_function` at one real energy. A normal
    component's spectral function is ``1``. A BCS block's,
    ``nu_N 1 - nu_A Delta_hat`` [explainer:eq:bcsdos], is positive
    semidefinite and vanishes inside the gap; its principal square root is
    taken from the same ``g`` the retarded function is built with, so ``S`` is
    unitary to rounding: to ``1e-13`` at ``1e-8 |Delta|`` from an edge.
    Exactly on an edge the lead function stands :data:`EDGE_OFFSET` off the
    axis, and ``S`` is unitary to that order. Any other root is a rotation
    among channels that share an occupation and a zero counting field, which
    no count sees.
    """
    spectral = 1.0j * (lead - lead.conj().T)
    root = np.zeros_like(spectral)
    for component in model.normal_components:
        root[component, component] = 1.0
    for e, h, _, _ in model._sectors():
        block = np.ix_([e, h], [e, h])
        values, vectors = np.linalg.eigh(spectral[block])
        root[block] = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.conj().T
    return root


def channel_scattering_matrix(model: NambuModel, energy: float) -> np.ndarray:
    """``S = 1 - i Lambda^dag W^dag G^r W Lambda`` on every lead component.

    [explainer:eq:nambufullS]. The superconductors' quasiparticle channels are
    included through the spectral root ``Lambda`` (the module's "Counting"), so
    ``S`` is unitary at every energy, inside the gaps and above them.

    Parameters
    ----------
    model
        The device and its channels.
    energy
        ``w``, real.

    Returns
    -------
    numpy.ndarray
        Complex, ``(2m, 2m)`` in :func:`_components` order: the normal
        channels' particles and holes first, then the paired components.
    """
    index = _components(model)
    lead = model.lead_function(energy, real_axis=True)
    g = model.retarded(energy, real_axis=True, lead=lead)[0]
    w = (model.amplitude_matrix() @ _spectral_root(model, lead[0]))[:, index]
    return np.eye(index.size) - 1.0j * w.conj().T @ g @ w


def normal_scattering_matrix(model: NambuModel, energy: float) -> np.ndarray:
    """The normal channels' block of :func:`channel_scattering_matrix`.

    Unitary inside every gap; above one it misses the quasiparticles the
    superconductors absorb.

    Parameters
    ----------
    model
        The device and its channels.
    energy
        ``w``, real.

    Returns
    -------
    numpy.ndarray
        Complex, ``(2k, 2k)`` for ``k`` normal channels, particles first
        [explainer:eq:nambufcs].
    """
    k = model.n_normal
    return channel_scattering_matrix(model, energy)[: 2 * k, : 2 * k]


def normal_covariance(
    model: NambuModel,
    epsabs: float = 1e-13,
    epsrel: float = 1e-11,
) -> np.ndarray:
    """Zero-frequency covariance of the normal channels' transfers.

    The second Taylor coefficient of [explainer:eq:nambufcs], as
    :func:`qmeqng.negf.channel_covariance` takes it from
    [explainer:eq:buttikernoise], on the particle and hole components and
    halved:

    ``S_ab = (1/2) int dw/2pi sum_{gd} n_g (1 - n_d) Re(D^a_gd conj D^b_gd)``,
    ``D^a = Q_a - S^dag Q_a S``, over every component of
    :func:`channel_scattering_matrix`, with ``Q_a = diag(e_a, -e_a, 0)``
    counting the normal channel ``a`` and nothing on a superconductor.

    Parameters
    ----------
    model
        The device and its channels.
    epsabs, epsrel
        Quadrature tolerances.

    Returns
    -------
    numpy.ndarray
        Real symmetric, ``(k, k)`` over the normal channels in order, in the
        ``d Var / dt`` convention.
    """
    index = _components(model)
    k = model.n_normal
    if k == 0:
        return np.zeros((0, 0))
    # The sum over g, d runs over every component, the quasiparticle channels
    # included; only the normal ones are counted.
    counts = np.zeros((k, index.size))
    counts[:, :k], counts[:, k : 2 * k] = np.eye(k), -np.eye(k)
    size = index.size

    def integrand(energy: float) -> np.ndarray:
        scattering = channel_scattering_matrix(model, energy)
        occupation = model.occupations(energy)[index]
        d = counts[:, :, None] * np.eye(size) - np.einsum(
            "ji,aj,jk->aik", scattering.conj(), counts, scattering
        )
        weight = occupation[:, None] * (1.0 - occupation[None, :])
        covariance = np.einsum("gd,agd,bgd->ab", weight, d, d.conj()).real
        return covariance.ravel() / (4.0 * math.pi)

    window = model.transport_window()
    return _integrate_real(integrand, model, window, epsabs, epsrel).reshape(k, k)


def _log_det_contour(
    scattering: np.ndarray,
    occupation: np.ndarray,
    charges: np.ndarray,
    radius: float,
    nnodes: int,
    energy: float,
) -> np.ndarray:
    """``ln det M(lambda)`` on a circle in ``lambda``, as in :mod:`qmeqng.negf`."""
    identity = np.eye(scattering.shape[0], dtype=complex)
    lam = radius * np.exp(2.0j * np.pi * np.arange(nnodes) / nnodes)
    values = np.empty(nnodes, dtype=complex)
    for index, value in enumerate(lam):
        phases = np.exp(1.0j * value * charges)
        scaled = (scattering / phases[:, None]) * phases[None, :]
        kernel = identity + occupation[:, None] * (
            scattering.conj().T @ scaled - identity
        )
        sign, logabs = np.linalg.slogdet(kernel)
        if sign == 0:
            raise FloatingPointError(
                f"det M vanished at w={energy!r} on the counting contour; reduce radius."
            )
        values[index] = logabs + np.log(sign)
    unwrapped = np.unwrap(np.concatenate([values.imag, values.imag[:1]]))
    if abs(unwrapped[-1] - unwrapped[0]) > 1e-6:
        raise FloatingPointError(
            f"ln det M wound around the counting contour at w={energy!r}; "
            "reduce radius."
        )
    return values.real + 1.0j * unwrapped[:nnodes]


def cumulants(
    model: NambuModel,
    weights: Sequence[float] | np.ndarray,
    order: int = 2,
    radius: float = 0.2,
    nnodes: int = 32,
    epsabs: float = 1e-13,
    epsrel: float = 1e-11,
) -> np.ndarray:
    """Zero-frequency cumulants of a weighted count of the normal channels.

    [explainer:eq:nambufcs], with the Taylor coefficients in the counting
    field taken on a Cauchy contour as :func:`qmeqng.negf.cumulants` does.
    Andreev reflection moves charge ``2``, so ``lambda`` enters as ``2
    lambda`` and the default radius is smaller than there.

    Parameters
    ----------
    model
        The device and its channels.
    weights
        ``(k,)``: what one electron entering from each normal channel counts.
    order
        The highest cumulant.
    radius, nnodes
        The contour.
    epsabs, epsrel
        Quadrature tolerances.

    Returns
    -------
    numpy.ndarray
        Complex, ``(order + 1,)``; ``[1]`` is the current and ``[2]`` the
        noise.
    """
    index = _components(model)
    k = model.n_normal
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (k,):
        raise ValueError("weights must have one entry per normal channel.")
    # The paired components are scattering channels no counter reads.
    charges = np.concatenate([weights, -weights, np.zeros(index.size - 2 * k)])
    window = model.transport_window()
    orders = np.arange(order + 1)
    factorials = np.array([math.factorial(int(p)) for p in orders], dtype=float)

    def integrand(energy: float) -> np.ndarray:
        logdet = _log_det_contour(
            channel_scattering_matrix(model, energy),
            model.occupations(energy)[index],
            charges,
            radius,
            nnodes,
            energy,
        )
        modes = np.fft.fft(logdet)[: order + 1] / nnodes
        return ((-1.0j) ** orders) * factorials * modes / radius**orders / (4.0 * np.pi)

    return _integrate_real(integrand, model, window, epsabs, epsrel)


def majorana_covariance(correlation: np.ndarray) -> np.ndarray:
    """``Gamma_ab = (i/2) <[gamma_a, gamma_b]>`` from the Nambu correlation.

    With ``gamma_{2j} = d_j + d_j^dag`` and ``gamma_{2j+1} = -i (d_j - d_j^dag)``,
    ``gamma = M Psi``, ``<gamma gamma^T> = M (1 - C) M^dag = 1 - i Gamma``, so
    ``Gamma = i (1 - M C M^dag)``, real and antisymmetric.

    Parameters
    ----------
    correlation
        ``(2n, 2n)``, ``C[A, B] = <Psi_B^dag Psi_A>``.

    Returns
    -------
    numpy.ndarray
        Real antisymmetric, ``(2n, 2n)``.
    """
    n = correlation.shape[0] // 2
    m = np.zeros((2 * n, 2 * n), dtype=complex)
    for j in range(n):
        m[2 * j, j] = m[2 * j, n + j] = 1.0
        m[2 * j + 1, j], m[2 * j + 1, n + j] = -1.0j, 1.0j
    gamma = np.real(1.0j * (np.eye(2 * n) - m @ correlation @ m.conj().T))
    return 0.5 * (gamma - gamma.T)
