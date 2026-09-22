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
  is the ``coupling`` of a :class:`~qmeqng.system.Channel`, and QmeQ's ``t`` is
  :math:`g/\\sqrt{2\\pi}` with no conjugation (:mod:`qmeqng.compat`).
* Currents are **positive inward** (into the dot).
* The zero-frequency noise is
  :math:`S=\\lim_{t\\to\\infty}\\mathrm d\\,\\mathrm{Var}X(t)/\\mathrm dt`, with
  **no** additional factor of two.

Cumulants come from the Levitov--Lesovik--Klich determinant formula. Its
derivatives are extracted by a Cauchy contour integral rather than by a finite
difference, so there is no step size to tune.

## Where the integrands live

Every transport integrand here vanishes exponentially wherever all the
reservoirs agree on the occupation: at ``f = 0`` the kernel below is the
identity, and at ``f = 1`` it is ``S^dagger e^{-i lambda Q} S e^{i lambda Q}``,
whose determinant is one. So currents and cumulants are integrated over
:meth:`NoninteractingModel.transport_window`, a few temperatures around the
chemical potentials, however wide the levels are. The correlation matrix is
different: its integrand is a Lorentzian times one Fermi function, which falls
only as ``Gamma / E^2``, so it takes the infinite tails as well.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec

from .specfunc import fermi

# Thermal widths kept on either side of the chemical potentials. The Fermi
# function there is exp(-40) ~ 4e-18 of its value, below the absolute
# quadrature tolerance.
THERMAL_MARGIN = 40.0

Window = tuple[float, float]


@dataclass(frozen=True)
class NoninteractingModel:
    """A non-interacting dot wired to independent reservoir channels.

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
            raise ValueError("couplings must have one row per dot state.")
        for name in ("mu", "temperature", "lead_of_channel"):
            value = np.asarray(getattr(self, name))
            if value.shape != (a.shape[1],):
                raise ValueError(f"{name} must have one entry per channel.")
        if np.any(np.asarray(self.temperature) <= 0.0):
            raise ValueError("temperature must be positive.")

    @property
    def nstates(self) -> int:
        """The number of single-particle modes of the dot."""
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

        Neither this choice nor its conjugate is non-covariant -- both rephase
        consistently under a gauge transformation of the dot states. They
        differ by conjugating every amplitude, which is the **time reversed**
        model: same spectrum, same ``|g|^2``, same golden-rule rates, opposite
        plaquette flux. So a gauge-invariance check cannot separate them, and
        neither can any observable even in the flux -- the two-terminal
        non-interacting current included, at first order.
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
        """``G^r(E) = (E - h + i Gamma / 2)^{-1}``, the wide-band dot propagator.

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

    def spectral_window(self, margin: float = THERMAL_MARGIN) -> Window:
        """The transport window, widened to contain every level.

        The finite part of the correlation integral, which is split off from
        its infinite tails here; the tails carry the Lorentzian weight beyond.

        Parameters
        ----------
        margin
            Thermal widths to keep around the chemical potentials, and level
            widths around the levels.

        Returns
        -------
        tuple of float
            ``(low, high)``.
        """
        low, high = self.transport_window(margin)
        levels = np.linalg.eigvalsh(np.asarray(self.hamiltonian, dtype=complex))
        width = float(np.max(np.linalg.eigvalsh(self.width_matrix()), initial=0.0))
        return (
            min(low, float(np.min(levels)) - margin * width),
            max(high, float(np.max(levels)) + margin * width),
        )


def _breakpoints(model: NoninteractingModel, window: Window) -> list[float] | None:
    """The chemical potentials and levels inside ``window``, for the quadrature."""
    low, high = window
    levels = np.linalg.eigvalsh(np.asarray(model.hamiltonian, dtype=complex))
    points = sorted(
        float(point)
        for point in np.concatenate([np.asarray(model.mu, dtype=float), levels])
        if low < point < high
    )
    return points or None


def _integrate(
    integrand: Callable[[float], np.ndarray],
    model: NoninteractingModel,
    window: Window,
    epsabs: float,
    epsrel: float,
) -> np.ndarray:
    """``integrand`` over ``window``, broken at the model's features."""
    value, _ = quad_vec(
        integrand, window[0], window[1], points=_breakpoints(model, window),
        epsabs=epsabs, epsrel=epsrel, quadrature="gk21",
    )
    return value


def _log_det_contour(
    model: NoninteractingModel, energy: float, weights: np.ndarray,
    radius: float, nnodes: int,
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
    model: NoninteractingModel, energy: float, weights: np.ndarray,
    order: int, radius: float, nnodes: int,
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
    model: NoninteractingModel, weights: Sequence[float] | np.ndarray,
    order: int = 2, radius: float = 0.35, nnodes: int = 32,
    window: Window | None = None, epsabs: float = 1e-13, epsrel: float = 1e-11,
) -> np.ndarray:
    """Zero-frequency cumulants of the weighted transferred charge.

    Parameters
    ----------
    model
        The dot and its channels.
    weights
        ``(n_channels,)``: the amount credited to the counted observable when
        one electron moves from channel ``c`` into the dot. Charge counting at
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
        model, window, epsabs, epsrel,
    )


def channel_covariance(
    model: NoninteractingModel, radius: float = 0.35, nnodes: int = 32,
    window: Window | None = None, epsabs: float = 1e-13, epsrel: float = 1e-11,
) -> np.ndarray:
    """Zero-frequency covariance of every pair of channels, in one quadrature.

    The second cumulant is bilinear in the counting weights, so channel ``c``'s
    variance is the cumulant at ``e_c``, and a pair's cross term is half of what
    ``e_c + e_c'`` adds to the two variances. Any counted observable ``w`` then
    has variance ``w @ result @ w``, and no observable needs its own integral.

    Parameters
    ----------
    model
        The dot and its channels.
    radius, nnodes, window, epsabs, epsrel
        As :func:`cumulants`.

    Returns
    -------
    numpy.ndarray
        Real symmetric, ``(n_channels, n_channels)``, in the ``d Var/dt``
        convention of :func:`cumulants`.
    """
    n = model.nchannels
    identity = np.eye(n)
    pairs = [(c, c) for c in range(n)] + [
        (c, d) for c in range(n) for d in range(c + 1, n)
    ]
    weight_set = [identity[c] + (identity[d] if d != c else 0.0) for c, d in pairs]
    window = model.transport_window() if window is None else window
    variance = np.real(_integrate(
        lambda energy: np.array([
            _cumulant_integrand(model, energy, weights, 2, radius, nnodes)[2]
            for weights in weight_set
        ]),
        model, window, epsabs, epsrel,
    ))
    covariance = np.diag(variance[:n])
    for (c, d), value in zip(pairs[n:], variance[n:]):
        covariance[c, d] = covariance[d, c] = 0.5 * (
            value - covariance[c, c] - covariance[d, d]
        )
    return covariance


def joint_cumulants(
    model: NoninteractingModel,
    charge_weights: np.ndarray,
    energy_weights: np.ndarray,
    radius: float = 0.35, nnodes: int = 32,
    epsabs: float = 1e-13, epsrel: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Means and covariance of counted quantities that weight energy too.

    Counter ``A`` credits an electron entering the dot from channel ``c`` at
    energy ``E`` with ``a_Ac + b_Ac E``. Charge is ``(w, 0)``, the energy
    current is ``(0, w)`` and the heat current ``(-w mu, w)``. Scattering is
    elastic, so ``E`` is a good quantum number of each transfer and the
    Levitov--Lesovik--Klich kernel takes ``Q = diag(a + b E)`` energy by
    energy; this is the same formula as :func:`cumulants` with that ``Q``.

    The second cumulant is bilinear in the weights, so the covariance comes
    from the variances of every counter and of every pair's sum, in one
    quadrature, as in :func:`channel_covariance`. The transport window is
    still enough: at ``f = 0`` or ``1`` in every channel the kernel is the
    identity or has unit determinant whatever ``Q(E)`` is.

    Parameters
    ----------
    model
        The dot and its channels.
    charge_weights, energy_weights
        ``(n_counters, n_channels)`` each: ``a`` and ``b``.
    radius, nnodes, epsabs, epsrel
        As :func:`cumulants`.

    Returns
    -------
    tuple of numpy.ndarray
        ``(means, covariance)``: real ``(n_counters,)`` and real symmetric
        ``(n_counters, n_counters)``, in the ``d Var/dt`` convention.
    """
    a = np.atleast_2d(np.asarray(charge_weights, dtype=float))
    b = np.atleast_2d(np.asarray(energy_weights, dtype=float))
    n = a.shape[0]
    pairs = [(k, k) for k in range(n)] + [
        (k, m) for k in range(n) for m in range(k + 1, n)
    ]

    lam = radius * np.exp(2.0j * np.pi * np.arange(nnodes) / nnodes)
    orders = np.arange(3)
    factorials = np.array([1.0, 1.0, 2.0])
    identity = np.eye(model.nchannels)

    def integrand(energy: float) -> np.ndarray:
        # Every pair's kernel at every contour node in one batch; the
        # arithmetic is _log_det_contour's, vectorised.
        scattering = model.scattering_matrix(energy)
        occupation = model.occupations(energy)
        weights = np.array([
            (a[k] + b[k] * energy) + ((a[m] + b[m] * energy) if m != k else 0.0)
            for k, m in pairs
        ])
        phases = np.exp(1.0j * lam[None, :, None] * weights[:, None, :])
        scaled = (scattering[None, None] / phases[..., :, None]) * phases[..., None, :]
        dressed = np.einsum("ji,pnjk->pnik", scattering.conj(), scaled)
        kernel = identity + occupation[:, None] * (dressed - identity)
        sign, logabs = np.linalg.slogdet(kernel)
        if np.any(sign == 0):
            raise FloatingPointError(
                f"det M vanished at E={energy!r} on the counting contour; "
                "reduce radius."
            )
        values = logabs + np.log(sign)
        closed = np.concatenate([values.imag, values.imag[:, :1]], axis=1)
        unwrapped = np.unwrap(closed, axis=1)
        if np.any(np.abs(unwrapped[:, -1] - unwrapped[:, 0]) > 1e-6):
            raise FloatingPointError(
                f"ln det M wound around the counting contour at E={energy!r}; "
                "reduce radius."
            )
        logdet = values.real + 1.0j * unwrapped[:, :nnodes]
        modes = np.fft.fft(logdet, axis=1) / nnodes
        taylor = modes[:, :3] / radius**orders
        cumulants = ((-1.0j) ** orders) * factorials * taylor / (2.0 * np.pi)
        return cumulants[:, 1:].ravel()

    total = np.real(_integrate(
        integrand, model, model.transport_window(), epsabs, epsrel,
    )).reshape(len(pairs), 2)
    means = total[:n, 0]
    covariance = np.diag(total[:n, 1])
    for (k, m), (_, value) in zip(pairs[n:], total[n:]):
        covariance[k, m] = covariance[m, k] = 0.5 * (
            value - covariance[k, k] - covariance[m, m]
        )
    return means, covariance


def correlation_matrix(
    model: NoninteractingModel, epsabs: float = 1e-13, epsrel: float = 1e-11,
) -> np.ndarray:
    """``N[j, k] = <d_k^dagger d_j>`` in the stationary state, exactly.

    The lesser Green's function of the dot is ``G^< = G^r Sigma^< G^a`` with
    ``Sigma^< = i sum_c Gamma_c f_c``, and ``G^<_{jk}(t, t) = i <d_k^dagger
    d_j>``, so

    ``N = int dE / (2 pi) G^r(E) [sum_c Gamma_c f_c(E)] G^a(E)``.

    The integrand falls as ``Gamma / E^2``, not exponentially, so the tails
    beyond :meth:`NoninteractingModel.spectral_window` are integrated too, on
    the infinite intervals, where every ``f_c`` is 0 or 1 to machine precision.

    A quadratic dot coupled to quadratic leads relaxes to a Gaussian state, and
    the reduced state of a Gaussian state is Gaussian, so this matrix fixes the
    whole reduced density matrix; :mod:`qmeqng.noninteracting` builds it.

    Parameters
    ----------
    model
        The dot and its channels.
    epsabs, epsrel
        Quadrature tolerances.

    Returns
    -------
    numpy.ndarray
        Complex Hermitian, ``(n, n)``.
    """
    a = model.amplitude_matrix()
    partial = [np.outer(a[:, c], a[:, c].conj()) for c in range(model.nchannels)]

    def integrand(energy: float) -> np.ndarray:
        retarded = model.retarded(energy)
        source = sum(
            f * block for f, block in zip(model.occupations(energy), partial)
        )
        return (retarded @ source @ retarded.conj().T).ravel() / (2.0 * np.pi)

    low, high = model.spectral_window()
    total = _integrate(integrand, model, (low, high), epsabs, epsrel)
    for start, stop in ((-np.inf, low), (high, np.inf)):
        value, _ = quad_vec(integrand, start, stop, epsabs=epsabs, epsrel=epsrel)
        total = total + value
    matrix = total.reshape(model.nstates, model.nstates)
    return 0.5 * (matrix + matrix.conj().T)


def current_analytic(
    model: NoninteractingModel, weights: Sequence[float] | np.ndarray,
    window: Window | None = None, epsabs: float = 1e-13, epsrel: float = 1e-11,
    energy_power: int = 0, mu_shift: float = 0.0,
) -> float:
    """First cumulant in closed form, as a cross-check on :func:`cumulants`.

    Derived independently of the contour extraction:
    :math:`I=\\int\\frac{dE}{2\\pi}\\,\\mathrm{tr}[n(Q-S^\\dagger QS)]` with
    :math:`Q=\\mathrm{diag}(w_c)`, which reduces to the Landauer form
    :math:`\\sum_{c'}w_{c'}\\sum_c|S_{c'c}|^2(f_{c'}-f_c)`.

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
        The dot and its channels.
    weights
        As :func:`cumulants`.
    window, epsabs, epsrel
        As :func:`cumulants`.
    energy_power
        ``0`` for particles, ``1`` for energy.
    mu_shift
        The energy the carried energy is measured from.

    Returns
    -------
    float
        The current into the dot.
    """
    weights = np.asarray(weights, dtype=float)
    window = model.transport_window() if window is None else window

    def integrand(energy: float) -> np.ndarray:
        probability = np.abs(model.scattering_matrix(energy)) ** 2
        occupation = model.occupations(energy)
        value = np.sum(
            weights[:, None] * probability
            * (occupation[:, None] - occupation[None, :])
        )
        return np.array([
            value / (2.0 * np.pi) * (energy - mu_shift) ** energy_power
        ])

    return float(_integrate(integrand, model, window, epsabs, epsrel)[0])


def lead_weights(
    model: NoninteractingModel, lead: int, observable: str = "charge",
    spin_of_channel: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Counting weights for charge or ``S_z`` transfer at one lead.

    Parameters
    ----------
    model
        The dot and its channels.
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
