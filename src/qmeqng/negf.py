"""Exact non-interacting transport: the core of the ``"NEGF"`` method.

A bare single-particle Hamiltonian and bare channel coupling vectors, as plain
arrays, and the scattering problem built from them. It is exact at zero
interaction only, at all orders in :math:`\\Gamma`, for arbitrary complex
hopping, arbitrary non-collinear Zeeman fields, arbitrary bias and unequal lead
temperatures, and it says nothing about an interacting model.

It is the method ``ng.solve(system, "NEGF")`` runs, and it is also the exact
reference the approximate kernels are graded against at ``U = 0``. That second
role is worth something only while it shares none of their convention layers:
an error in a shared layer is exactly what a comparison through that layer
cannot see. So it works on plain arrays, and the package reaches it through one
adapter, :mod:`qmeqng.noninteracting`, which reads the model off a ``System``.
What it does share is :func:`qmeqng.specfunc.fermi`, graded on its own in
``tests/test_specfunc.py``.

Conventions, pinned by ``validation/negf/test_negf_solver.py``:

* :math:`e=\\hbar=k_B=1`.
* The tunnelling Hamiltonian is
  :math:`H_T=\\sum_{c j}(g_{cj}\\,d_j^\\dagger\\gamma_c + \\mathrm{h.c.})` with
  :math:`2\\pi` absorbed into :math:`g`, so :math:`g` is the coefficient of
  :math:`d^\\dagger` and the level-width matrix of channel :math:`c` is
  :math:`\\Gamma_c=u_cu_c^\\dagger` with :math:`(u_c)_j=g_{cj}` -- the amplitude
  itself, unconjugated; see :meth:`NoninteractingModel.amplitude_matrix`. This
  is the ``coupling`` of a :class:`~qmeqng.system.Channel`.
* Currents are **positive inward** (into the device).
* The zero-frequency noise is
  :math:`S=\\lim_{t\\to\\infty}\\mathrm d\\,\\mathrm{Var}X(t)/\\mathrm dt`, with
  **no** additional factor of two.

Cumulants come from the Levitov--Lesovik--Klich determinant formula. Its
derivatives are extracted by a Cauchy contour integral rather than by a finite
difference, so there is no step size to tune.

## Closed forms and quadratures

In the wide-band limit ``G^r(E) = (E - H)^{-1}`` with the constant
``H = h - i Gamma / 2``, so everything linear in the Fermi functions is an
integral of a resolvent against one of them, and is in closed form
[explainer:eq:fermiresolvent]:

``int dE f_c(E) (E - H)^{-1} = K_c(H) - ln D``,
``K_c(z) = psi(1/2 + i (z - mu_c) / (2 pi T_c)) + ln(2 pi T_c) - i pi / 2``,

for the spectrum of ``H`` in the lower half plane; ``ln D`` is the band edge,
and cancels from every current. The correlation matrix, and the currents of
charge and energy, follow from ``K_c(H)`` by one Sylvester equation per channel
[explainer:eq:sylvestercorrelation], with no quadrature and no eigenvector
basis, so an exceptional point of ``H`` is not special.

The second cumulant has a product of two Fermi functions, at two temperatures
in general, and is integrated [explainer:eq:buttikernoise]. Its integrand, and
the Levitov--Lesovik--Klich integrand of the higher cumulants, vanish
exponentially wherever all the reservoirs agree on the occupation: at ``f = 0``
the kernel below is the identity, and at ``f = 1`` it is
``S^dagger e^{-i lambda Q} S e^{i lambda Q}``, whose determinant is one. So
they are integrated over :meth:`NoninteractingModel.transport_window`, a few
temperatures around the chemical potentials, however wide the levels are.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import logm, solve_sylvester

from .specfunc import fermi

# Thermal widths kept on either side of the chemical potentials. The Fermi
# function there is exp(-40) ~ 4e-18 of its value, below the absolute
# quadrature tolerance.
THERMAL_MARGIN = 40.0

Window = tuple[float, float]


class NonUniqueStateError(ValueError):
    """Raised when a mode couples to no channel, so the leads do not fix it."""


@dataclass(frozen=True)
class NoninteractingModel:
    """A non-interacting device wired to independent reservoir channels.

    Parameters
    ----------
    hamiltonian
        ``(n, n)`` complex single-particle Hamiltonian ``h`` with
        ``H = sum_{jk} h[j, k] d_j^dagger d_k``. Must be Hermitian.
    couplings
        ``(n, n_channels)`` complex. Column ``c`` holds the tunnelling
        amplitudes ``g_{cj}`` of channel ``c``, exactly as they appear in
        ``H_T``. They enter the level-width matrix unconjugated; see
        :meth:`amplitude_matrix`.
    mu, temperature
        ``(n_channels,)`` each: per-channel chemical potential and temperature.
        Channels of the same physical lead repeat that lead's values.
    lead_of_channel
        ``(n_channels,)`` integers: which lead each channel belongs to, used
        only by :func:`lead_weights`.

    Raises
    ------
    ValueError
        If the shapes disagree, ``h`` is not Hermitian, or a temperature is
        not positive.
    """

    hamiltonian: np.ndarray
    couplings: np.ndarray
    mu: np.ndarray
    temperature: np.ndarray
    lead_of_channel: np.ndarray

    def __post_init__(self) -> None:
        h = np.asarray(self.hamiltonian, dtype=complex)
        a = np.asarray(self.couplings, dtype=complex)
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError("hamiltonian must be square.")
        if not np.allclose(h, h.conj().T, atol=1e-12, rtol=0.0):
            raise ValueError("hamiltonian must be Hermitian.")
        if a.ndim != 2 or a.shape[0] != h.shape[0]:
            raise ValueError("couplings must have one row per device mode.")
        for name in ("mu", "temperature", "lead_of_channel"):
            value = np.asarray(getattr(self, name))
            if value.shape != (a.shape[1],):
                raise ValueError(f"{name} must have one entry per channel.")
        if np.any(np.asarray(self.temperature) <= 0.0):
            raise ValueError("temperature must be positive.")

    @property
    def nstates(self) -> int:
        """The number of device single-particle modes."""
        return int(np.asarray(self.hamiltonian).shape[0])

    @property
    def nchannels(self) -> int:
        """The number of reservoir channels."""
        return int(np.asarray(self.couplings).shape[1])

    @property
    def nleads(self) -> int:
        """The number of leads the channels are grouped into."""
        return int(np.max(self.lead_of_channel)) + 1

    def amplitude_matrix(self) -> np.ndarray:
        """``A`` with ``Gamma_c = outer(A[:, c], conj(A[:, c]))``, i.e. ``g``.

        Contracting the reservoir in
        ``H_T = sum_{cj} (g_{cj} d_j^dagger gamma_c + h.c.)`` gives a self-energy
        proportional to ``g_{cj} conj(g_{ck})``, so the vector that enters the
        level-width matrix is the tunnelling amplitude itself: ``g`` is already
        the coefficient of ``d^dagger``.

        This choice and its conjugate are both covariant: both rephase
        consistently under a gauge transformation of the device modes. They
        differ by conjugating every amplitude, which is the **time reversed**
        model: same spectrum, same ``|g|^2``, same golden-rule rates, opposite
        plaquette flux. So a gauge-invariance check cannot separate them, and
        neither can an observable that is even in the flux, such as the
        two-terminal non-interacting current.
        ``test_gauge_invariance_of_observables`` pins covariance;
        ``tests/test_negf_orders.py`` pins the orientation, by requiring the
        approximate kernels to converge to this solver on a fluxed model.

        Returns
        -------
        numpy.ndarray
            Complex, ``(n, n_channels)``.
        """
        return np.asarray(self.couplings, dtype=complex)

    def width_matrix(self) -> np.ndarray:
        """Total level-width matrix ``sum_c Gamma_c = A A^dagger``.

        Returns
        -------
        numpy.ndarray
            Complex Hermitian, ``(n, n)``.
        """
        a = self.amplitude_matrix()
        return a @ a.conj().T

    def retarded(self, energy: float) -> np.ndarray:
        """``G^r(E) = (E - h + i Gamma / 2)^{-1}``, the system propagator.

        Parameters
        ----------
        energy
            ``E``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(n, n)``.
        """
        h = np.asarray(self.hamiltonian, dtype=complex)
        inverse = energy * np.eye(self.nstates) - h + 0.5j * self.width_matrix()
        return np.linalg.inv(inverse)

    def scattering_matrix(self, energy: float) -> np.ndarray:
        """Unitary channel scattering matrix ``S(E) = 1 - i A^dagger G^r A``.

        Parameters
        ----------
        energy
            ``E``.

        Returns
        -------
        numpy.ndarray
            Complex unitary, ``(n_channels, n_channels)``.
        """
        a = self.amplitude_matrix()
        return np.eye(self.nchannels) - 1.0j * a.conj().T @ self.retarded(energy) @ a

    def occupations(self, energy: float) -> np.ndarray:
        """Per-channel Fermi occupations at ``energy``.

        Parameters
        ----------
        energy
            ``E``.

        Returns
        -------
        numpy.ndarray
            Real, ``(n_channels,)``.
        """
        mu = np.asarray(self.mu, dtype=float)
        temperature = np.asarray(self.temperature, dtype=float)
        return fermi((float(energy) - mu) / temperature)

    def transport_window(self, margin: float = THERMAL_MARGIN) -> Window:
        """Where the transport integrands are not exponentially small.

        ``margin`` of the largest temperature on either side of the chemical
        potentials; the module docstring says why no margin in ``Gamma`` is
        needed.

        Parameters
        ----------
        margin
            Thermal widths to keep.

        Returns
        -------
        tuple of float
            ``(low, high)``.
        """
        mu = np.asarray(self.mu, dtype=float)
        reach = margin * float(np.max(self.temperature))
        return float(np.min(mu) - reach), float(np.max(mu) + reach)

    def effective_hamiltonian(self) -> np.ndarray:
        """``H = h - i Gamma / 2``, so that ``G^r(E) = (E - H)^{-1}``.

        Returns
        -------
        numpy.ndarray
            Complex, ``(n, n)``.

        Raises
        ------
        NonUniqueStateError
            If an eigenmode has no coupling to any channel.
        """
        h = np.asarray(self.hamiltonian, dtype=complex) - 0.5j * self.width_matrix()
        if np.any(resonance_poles(h, self.amplitude_matrix()).imag == 0):
            raise NonUniqueStateError(
                "a mode couples to no channel, so the leads do not fix its "
                "occupation and the stationary state is not unique."
            )
        return h


def resonance_poles(effective: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    """Complex resonance energies, with half-widths from the lead amplitudes.

    For a normalized right eigenvector v of h - i AA†/2, -Im E = ||A†v||² / 2.
    Centering before diagonalization and testing the amplitude directly keeps
    the dark-state criterion independent of the energy origin.
    """
    origin = effective[0, 0].real
    energies, modes = np.linalg.eig(effective - origin * np.eye(effective.shape[0]))
    overlaps = np.linalg.norm(amplitude.conj().T @ modes, axis=0)
    roundoff = np.finfo(float).eps * max(amplitude.shape) * np.linalg.norm(amplitude)
    overlaps[overlaps <= roundoff] = 0.0
    return energies.real + origin - 0.5j * overlaps**2


def _breakpoints(model: NoninteractingModel, window: Window) -> list[float]:
    """Resolve each resonance core and its tails on the scale of its half-width."""
    low, high = window
    effective = np.asarray(model.hamiltonian) - 0.5j * model.width_matrix()
    poles = resonance_poles(effective, model.amplitude_matrix())
    points = {float(mu) for mu in model.mu if low < mu < high}
    points.update(float(z.real) for z in poles if low < z.real < high)
    boundaries = np.array(sorted({low, high, *points}))
    for pole in poles:
        # A pole just outside the integration window can still have a narrow
        # tail at its edge. Start there with the distance to the complex pole.
        center = float(np.clip(pole.real, low, high))
        width = abs(pole - center)
        if width == 0:
            continue
        i = int(np.searchsorted(boundaries, center))
        for neighbor in boundaries[max(i - 1, 0) : i + 2]:
            span = neighbor - center
            if abs(span) <= 32 * width:
                continue
            distance = width
            while distance < abs(span):
                points.add(float(center + np.copysign(distance, span)))
                distance *= 8
    return sorted(points)


def _integrate(
    integrand: Callable[[float], np.ndarray],
    model: NoninteractingModel,
    window: Window,
    epsabs: float,
    epsrel: float,
) -> np.ndarray:
    """``integrand`` over ``window``, broken at the model's features."""
    value, _ = quad_vec(
        integrand,
        window[0],
        window[1],
        points=_breakpoints(model, window),
        epsabs=epsabs,
        epsrel=epsrel,
        quadrature="gk21",
    )
    return value


def _log_det_contour(
    model: NoninteractingModel,
    energy: float,
    weights: np.ndarray,
    radius: float,
    nnodes: int,
) -> np.ndarray:
    """``ln det M(lambda)`` on a circle of radius ``radius`` in complex lambda.

    The Levitov-Lesovik-Klich kernel is

    ``M(lambda) = 1 + n (S^dagger e^{-i lambda Q} S e^{+i lambda Q} - 1)``,
    ``Q = diag(weights)``,

    written with ``e^{-i lambda Q}`` rather than a complex conjugate so that it
    is an analytic function of ``lambda`` and its Taylor coefficients are the
    cumulants. ``M(0) = 1``, so for a small enough radius ``det M`` has no zero
    inside the contour; the phase is unwrapped along the circle and the winding
    is checked, which is what detects a radius that is too large.
    """
    scattering = model.scattering_matrix(energy)
    occupation = model.occupations(energy)
    identity = np.eye(model.nchannels, dtype=complex)
    lam = radius * np.exp(2.0j * np.pi * np.arange(nnodes) / nnodes)

    values = np.empty(nnodes, dtype=complex)
    for index, value in enumerate(lam):
        phases = np.exp(1.0j * value * weights)
        # S^dagger diag(1/p) S diag(p)
        scaled = (scattering / phases[:, np.newaxis]) * phases[np.newaxis, :]
        dressed = scattering.conj().T @ scaled
        kernel = identity + occupation[:, np.newaxis] * (dressed - identity)
        sign, logabs = np.linalg.slogdet(kernel)
        if sign == 0:
            raise FloatingPointError(
                f"det M vanished at E={energy!r} on the counting contour; "
                "reduce radius."
            )
        values[index] = logabs + np.log(sign)

    closed = np.concatenate([values.imag, values.imag[:1]])
    unwrapped = np.unwrap(closed)
    winding = unwrapped[-1] - unwrapped[0]
    if abs(winding) > 1e-6:
        raise FloatingPointError(
            f"ln det M wound by {winding:.3g} around the counting contour at "
            f"E={energy!r}; det M has a zero inside it. Reduce radius."
        )
    return values.real + 1.0j * unwrapped[:nnodes]


def _cumulant_integrand(
    model: NoninteractingModel,
    energy: float,
    weights: np.ndarray,
    order: int,
    radius: float,
    nnodes: int,
) -> np.ndarray:
    """Taylor coefficients of the CGF at one energy, as cumulants.

    The Cauchy extraction: with ``F(lambda) = sum_m a_m lambda^m`` sampled on a
    circle of radius ``r``, ``a_m`` is the ``m``-th DFT mode divided by ``r^m``,
    and ``C_m = (-i d/dlambda)^m F|_0 = (-i)^m m! a_m``.
    """
    logdet = _log_det_contour(model, energy, weights, radius, nnodes)
    modes = np.fft.fft(logdet) / nnodes
    orders = np.arange(order + 1)
    factorials = np.array([math.factorial(int(m)) for m in orders], dtype=float)
    taylor = modes[: order + 1] / radius**orders
    return ((-1.0j) ** orders) * factorials * taylor / (2.0 * np.pi)


def cumulants(
    model: NoninteractingModel,
    weights: Sequence[float] | np.ndarray,
    order: int = 2,
    radius: float = 0.35,
    nnodes: int = 32,
    window: Window | None = None,
    epsabs: float = 1e-13,
    epsrel: float = 1e-11,
) -> np.ndarray:
    """Zero-frequency cumulants of the weighted transferred charge.

    Parameters
    ----------
    model
        The device and its channels.
    weights
        ``(n_channels,)``: the amount credited to the counted observable when
        one electron moves from channel ``c`` into the device. Charge counting at
        a lead is ``1`` on its channels and ``0`` elsewhere; ``S_z`` counting is
        ``+1/2`` and ``-1/2`` on its spin-up and spin-down channels.
    order
        The highest cumulant.
    radius, nnodes
        The Cauchy contour in the counting field.
    window
        Integration range; :meth:`NoninteractingModel.transport_window` by
        default.
    epsabs, epsrel
        Quadrature tolerances.

    Returns
    -------
    numpy.ndarray
        Complex, ``(order + 1,)``. ``[0]`` is zero by construction, ``[1]`` the
        current and ``[2]`` the zero-frequency noise in the ``d Var/dt``
        convention.

    Raises
    ------
    ValueError
        If ``weights`` has the wrong length.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (model.nchannels,):
        raise ValueError("weights must have one entry per channel.")
    window = model.transport_window() if window is None else window
    return _integrate(
        lambda energy: _cumulant_integrand(
            model, energy, weights, order, radius, nnodes
        ),
        model,
        window,
        epsabs,
        epsrel,
    )


def channel_covariance(
    model: NoninteractingModel,
    energy: bool = False,
    window: Window | None = None,
    epsabs: float = 1e-13,
    epsrel: float = 1e-11,
) -> np.ndarray:
    """Zero-frequency covariance of the transfers of every channel, in one quadrature.

    The second Taylor coefficient of the Levitov--Lesovik--Klich determinant,
    taken analytically [explainer:eq:buttikernoise]:

    ``S_AB = int dE / (2 pi) sum_{gd} f_g (1 - f_d) Re(D^A_gd conj(D^B_gd))``,
    ``D^A = Q_A - S^dagger Q_A S``,

    with ``Q_A`` diagonal in the channels. The counters are the particle
    transfers ``N_c`` (``Q = e_c``) and, with ``energy``, the energy transfers
    ``E_c`` (``Q = E e_c``): scattering is elastic, so the energy an electron
    carries is the integration variable. Any counter ``a . N + b . E`` then has
    variance ``[a, b] @ result @ [a, b]``. The integrand is a finite sum of
    products of matrix elements, with no contour in the counting field, so it
    carries no roundoff that the quadrature would have to resolve.

    Parameters
    ----------
    model
        The device and its channels.
    energy
        Also count the energy transfers.
    window
        Integration range; :meth:`NoninteractingModel.transport_window` by
        default.
    epsabs, epsrel
        Quadrature tolerances.

    Returns
    -------
    numpy.ndarray
        Real symmetric, ``(n, n)`` over ``N_c``, or ``(2 n, 2 n)`` over
        ``(N_1 .. N_n, E_1 .. E_n)`` with ``energy``, in the ``d Var/dt``
        convention of :func:`cumulants`.
    """
    n = model.nchannels
    identity = np.eye(n)
    window = model.transport_window() if window is None else window

    def integrand(value: float) -> np.ndarray:
        scattering = model.scattering_matrix(value)
        occupation = model.occupations(value)
        counts = np.vstack([identity, value * identity]) if energy else identity
        # D^A = Q_A - S^dagger Q_A S for every counter A at once.
        d = counts[:, :, None] * identity - np.einsum(
            "ji,aj,jk->aik", scattering.conj(), counts, scattering
        )
        weight = occupation[:, None] * (1.0 - occupation[None, :])
        covariance = np.einsum("gd,agd,bgd->ab", weight, d, d.conj()).real
        return covariance.ravel() / (2.0 * np.pi)

    size = 2 * n if energy else n
    return _integrate(integrand, model, window, epsabs, epsrel).reshape(size, size)


# B_{2k} / (2k), k = 1..6: the asymptotic series of the digamma function
# [DLMF, Eq. 5.11.2].
_DIGAMMA_SERIES = (
    1.0 / 12.0,
    -1.0 / 120.0,
    1.0 / 252.0,
    -1.0 / 240.0,
    1.0 / 132.0,
    -691.0 / 32760.0,
)
# Recurrence steps before the series: an argument whose spectrum has real part
# at least 1/2 is moved to modulus at least 16.5, where the first omitted term
# of the series, (1/12) 16.5^-14, is below 1e-18.
_DIGAMMA_SHIFT = 16


def _digamma(argument: np.ndarray) -> np.ndarray:
    """``psi(W)`` of a matrix whose spectrum has real part at least ``1/2``.

    ``psi(W) = psi(W + N) - sum_{k < N} (W + k)^{-1}`` [DLMF, Eq. 5.5.2], and
    ``psi(X) = ln X - X^{-1} / 2 - sum_k B_2k / (2k) X^{-2k}`` at
    ``X = W + N`` [DLMF, Eq. 5.11.2]; [explainer:eq:matrixdigamma]. Inverses
    and the principal logarithm are computed without an eigenvector basis, so
    a non-normal ``W``, or one at an exceptional point, is not special.
    """
    identity = np.eye(argument.shape[0])
    total = -sum(np.linalg.inv(argument + k * identity) for k in range(_DIGAMMA_SHIFT))
    shifted = argument + _DIGAMMA_SHIFT * identity
    inverse = np.linalg.inv(shifted)
    square = inverse @ inverse
    power = identity
    for coefficient in _DIGAMMA_SERIES:
        power = power @ square
        total = total - coefficient * power
    return total + logm(shifted) - 0.5 * inverse


def _fermi_resolvent(h: np.ndarray, mu: float, temperature: float) -> np.ndarray:
    """``K_c(H) = int dE f_c(E) (E - H)^{-1} + ln D`` [explainer:eq:fermiresolvent].

    ``K_c(z) = psi(1/2 + i (z - mu_c) / (2 pi T_c)) + ln(2 pi T_c) - i pi / 2``
    for ``Im z < 0``, as a function of ``H = h - i Gamma / 2``, whose whole
    spectrum is there. ``ln D`` is the band edge, the same for every channel.
    """
    identity = np.eye(h.shape[0])
    argument = 0.5 * identity + 1.0j * (h - mu * identity) / (2.0 * np.pi * temperature)
    constant = math.log(2.0 * math.pi * temperature) - 0.5j * math.pi
    return _digamma(argument) + constant * identity


def _fermi_resolvents(
    model: NoninteractingModel,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """``H = h - i Gamma / 2`` and every channel's ``K_c(H)``, computed once."""
    h = model.effective_hamiltonian()
    resolvents = [
        _fermi_resolvent(h, float(mu), float(temperature))
        for mu, temperature in zip(model.mu, model.temperature, strict=True)
    ]
    return h, resolvents


def _occupation_moments(
    model: NoninteractingModel,
    h: np.ndarray,
    resolvents: list[np.ndarray],
    power: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """``N^(p)`` and the ``A_c^(p)`` of the currents, for ``p = 0`` or ``1``.

    ``h`` and ``resolvents`` are :func:`_fermi_resolvents` of ``model``.

    ``N^(p) = sum_c int dE/(2 pi) E^p f_c G^r Gamma_c G^a`` and
    ``A_c^(p) = int dE/(2 pi) E^p f_c G^r Gamma G^a``. Each ``G^r Y G^a`` term
    solves the Sylvester equation [explainer:eq:sylvestercorrelation]

    ``H Z - Z H^dagger = (H^p K_c Y - Y K_c^dagger H^dagger^p) / (2 pi)``,

    and ``A_c^(p) = i (H^p K_c - K_c^dagger H^dagger^p) / (2 pi)`` needs none,
    because ``G^r Gamma G^a = i (G^r - G^a)``. At ``p = 1`` both lack the same
    ``-(ln D / 2 pi) Gamma``, which cancels from every current.
    """
    lift = h if power else np.eye(model.nstates)
    a = model.amplitude_matrix()
    total = np.zeros((model.nstates, model.nstates), dtype=complex)
    occupied = []
    # A common real energy cancels between the two Sylvester coefficients.
    # Work in the reservoirs' mean-potential frame to preserve that symmetry
    # in the small denominators of the stationary solve.
    centered = h - np.mean(model.mu) * np.eye(model.nstates)
    for channel, k in enumerate(resolvents):
        partial = np.outer(a[:, channel], a[:, channel].conj())
        source = lift @ k @ partial - partial @ k.conj().T @ lift.conj().T
        total += solve_sylvester(centered, -centered.conj().T, source / (2.0 * np.pi))
        occupied.append(1.0j * (lift @ k - k.conj().T @ lift.conj().T) / (2.0 * np.pi))
    return total, occupied


def correlation_matrix(model: NoninteractingModel) -> np.ndarray:
    """``N[j, k] = <d_k^dagger d_j>`` in the stationary state, exactly.

    The lesser Green's function is ``G^< = G^r Sigma^< G^a`` with
    ``Sigma^< = i sum_c Gamma_c f_c``, and ``G^<_{jk}(t, t) = i <d_k^dagger
    d_j>``, so

    ``N = int dE / (2 pi) G^r(E) [sum_c Gamma_c f_c(E)] G^a(E)``,

    in closed form (:func:`_occupation_moments` at ``p = 0``).

    A quadratic device coupled to quadratic leads relaxes to a Gaussian state, and
    the reduced state of a Gaussian state is Gaussian, so this matrix fixes the
    whole reduced density matrix; :mod:`qmeqng.noninteracting` builds it.

    Parameters
    ----------
    model
        The device and its channels.

    Returns
    -------
    numpy.ndarray
        Complex Hermitian, ``(n, n)``.
    """
    matrix, _ = _occupation_moments(model, *_fermi_resolvents(model), power=0)
    return 0.5 * (matrix + matrix.conj().T)


def channel_currents(model: NoninteractingModel) -> tuple[np.ndarray, np.ndarray]:
    """The particle and energy current into the device from each channel.

    The Meir--Wingreen form of the Landauer current,
    ``I_c^(p) = int dE/(2 pi) E^p tr[Gamma_c (f_c A - G^< / i)]
    = tr[Gamma_c (A_c^(p) - N^(p))]``, in closed form
    (:func:`_occupation_moments`). It equals
    ``int dE/(2 pi) E^p sum_c' T_cc'(E) (f_c - f_c')``.

    Parameters
    ----------
    model
        The device and its channels.

    Returns
    -------
    tuple of numpy.ndarray
        ``(particle, energy)``, real ``(n_channels,)`` each, positive inward.
    """
    a = model.amplitude_matrix()
    h, resolvents = _fermi_resolvents(model)
    currents = []
    for power in (0, 1):
        total, occupied = _occupation_moments(model, h, resolvents, power)
        currents.append(
            np.array(
                [
                    np.real(a[:, c].conj() @ (occupied[c] - total) @ a[:, c])
                    for c in range(model.nchannels)
                ]
            )
        )
    return currents[0], currents[1]


def current_analytic(
    model: NoninteractingModel,
    weights: Sequence[float] | np.ndarray,
    energy_power: int = 0,
    mu_shift: float = 0.0,
) -> float:
    """First cumulant in closed form, as a cross-check on :func:`cumulants`.

    ``weights @ I`` of :func:`channel_currents`: no quadrature, and no contour,
    so it is derived independently of the contour extraction.

    ``energy_power=1`` puts one factor of ``E - mu_shift`` in the integrand,
    which turns the charge current into the energy current at ``mu_shift=0``
    and into the heat current at ``mu_shift=mu`` of the counted lead. Nothing
    else changes, because the scattering energy is already this integral's
    variable -- the energy an electron carries is not a property of its
    channel, which is exactly why it cannot be a :func:`lead_weights` entry.

    This is exact in the coupling, so it grades a first-order kernel by the
    *order* of the disagreement rather than its size.

    Parameters
    ----------
    model
        The device and its channels.
    weights
        As :func:`cumulants`.
    energy_power
        ``0`` for particles, ``1`` for energy.
    mu_shift
        The energy the carried energy is measured from.

    Returns
    -------
    float
        The current into the device.

    Raises
    ------
    ValueError
        If ``energy_power`` is not ``0`` or ``1``.
    """
    if energy_power not in (0, 1):
        raise ValueError("energy_power must be 0 or 1.")
    weights = np.asarray(weights, dtype=float)
    particle, energy = channel_currents(model)
    if energy_power == 0:
        return float(weights @ particle)
    return float(weights @ (energy - mu_shift * particle))


def lead_weights(
    model: NoninteractingModel,
    lead: int,
    observable: str = "charge",
    spin_of_channel: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Counting weights for charge or ``S_z`` transfer at one lead.

    Parameters
    ----------
    model
        The device and its channels.
    lead
        Which lead, by :attr:`NoninteractingModel.lead_of_channel`.
    observable
        ``"charge"`` or ``"spin"``.
    spin_of_channel
        ``0`` for spin up and ``1`` for spin down, per channel; needed for
        ``"spin"``.

    Returns
    -------
    numpy.ndarray
        Real, ``(n_channels,)``.

    Raises
    ------
    ValueError
        For an unknown observable, or spin counting without spins.
    """
    weights = np.zeros(model.nchannels, dtype=float)
    for channel in range(model.nchannels):
        if model.lead_of_channel[channel] != lead:
            continue
        if observable == "charge":
            weights[channel] = 1.0
        elif observable == "spin":
            if spin_of_channel is None:
                raise ValueError("spin counting needs spin_of_channel.")
            weights[channel] = 0.5 if spin_of_channel[channel] == 0 else -0.5
        else:
            raise ValueError(f"Unknown observable {observable!r}.")
    return weights
