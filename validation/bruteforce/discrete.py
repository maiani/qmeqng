"""Evaluating this package's own diagrams on a lead with finitely many modes.

:mod:`validation.bruteforce.nz` gives the self-energy of a finite-mode lead
without ever drawing a diagram. This module makes the diagram sum answer the
same question, so the two can be compared *exactly* -- same mode set, same
Laplace variable, no continuum limit and no convergence study. What is being
compared is the assembly: which amplitudes meet at which states, what the cut
energies are, which Keldysh branch carries which sign, and where the transfer
goes.

## The substitution

A first-order diagram has one line and one cut, and all of its ``z`` dependence
and all of its lead structure sit in one scalar,
:func:`~qmeqng.rtd.first_order.vertex_weight`. In the wide-band continuum that
scalar is a Cauchy integral of the occupation. Writing ``phi(x) = -Re psi(1/2 +
i x / 2 pi)`` and using ``P int dnu f(nu)/(nu - x) = -phi(x) - ln(D / 2 pi)``,

    pi f(x) + s i phi(x) = -s i [ int dnu f(nu) / (nu - x - i s 0+)
                                  + ln(D / 2 pi) ],

so the branch index ``s`` is the sign of the regulator and nothing else. The
Laplace variable enters as a *finite* regulator, ``0+ -> z / T``, and a lead
with finitely many modes replaces the integral by their sum. Restoring the
electron--hole index explicitly -- see below -- the replacement is

    W(s, eta, x) = -s eta i sum_k w_k F_eta(u_k) / (u_k - x - i s eta z / T)

with ``u_k`` the modes in units of that channel's temperature measured from its
chemical potential, ``w_k`` their weights, ``F_+1`` the occupation and ``F_-1``
its complement.

**Why ``eta`` cannot stay inside the argument.** The continuum weight is written
as ``f(eta * x)``, folding the hole line into the electron one by reflecting the
integration variable. That is legitimate only because the continuum measure is
symmetric and infinite. A finite mode set is neither, so reflecting it produces
modes that are not there; the occupation and the regulator sign have to be
carried explicitly instead. Getting this wrong leaves the rates of a single
level exactly right and breaks everything with more than one state per charge
sector, which is a good description of how it was found.

## The normalisation, which is a change of units and not a convention

This package writes the amplitude as ``t = C / sqrt(2 pi)`` and integrates
against a unit density in ``nu = (omega - mu) / T``. A mode of weight ``w_k``
therefore carries an energy-space weight ``T w_k``, and the wide-band density is
``Gamma / 2 pi``, so the matching single-particle coupling is

    g_k = sqrt(w_k T / 2 pi) * g_channel.

That factor is fixed once, by a single level with one channel where every other
structure is absent, and :func:`lead_modes` is the only place it appears.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from qmeqng import specfunc
from qmeqng.kernel import PairBasis
from qmeqng.rtd import first_order
from qmeqng.system import System

from .nz import FiniteLeadModel, LeadMode

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class DiscreteLead:
    """A handful of lead levels, in units of the channel's own temperature.

    The same dimensionless grid is used for every channel, so a channel's modes
    sit at ``mu_c + T u_k``: each reservoir is sampled at the same places
    relative to its own Fermi level. That is what makes the replacement weight
    below independent of the channel, which in turn is what lets it be
    substituted for a function that is not told which channel it is serving.

    Attributes
    ----------
    positions
        ``(n_modes,)`` the grid ``u_k``, in units of the temperature and
        measured from the chemical potential. Need not be symmetric, ordered or
        equally spaced, and deliberately is not in the tests.
    weights
        ``(n_modes,)`` positive weights ``w_k``.
    occupations
        ``(n_modes,)`` the reservoir occupation of each mode. Defaults to the
        Fermi function at ``u_k``, which is the thermal choice; it is separate
        so that a test can break thermality and see what notices.
    """

    positions: np.ndarray
    weights: np.ndarray
    occupations: np.ndarray | None = None

    def filled(self) -> np.ndarray:
        """The occupation of each mode, thermal unless one was given.

        Returns
        -------
        numpy.ndarray
            Real, ``(n_modes,)``.
        """
        if self.occupations is None:
            return np.asarray(specfunc.fermi(self.positions), dtype=float)
        return np.asarray(self.occupations, dtype=float)


def vertex_weight_on(lead: DiscreteLead, temperature: float, laplace: float):
    """The finite-mode replacement for :func:`~qmeqng.rtd.first_order.vertex_weight`.

    Parameters
    ----------
    lead
        The mode set.
    temperature
        The shared channel temperature, which sets ``z / T``.
    laplace
        ``z``. Must be well above the mode spacing: a discrete lead has no
        continuum, so this cannot be taken to zero and nothing here pretends it
        can.

    Returns
    -------
    callable
        ``(branch, electron_hole, scaled) -> complex array``, with the
        signature the continuum weight has.
    """
    regulator = laplace / temperature
    positions = np.asarray(lead.positions, dtype=float)
    weights = np.asarray(lead.weights, dtype=float)
    filled = lead.filled()

    def weight(branch: int, electron_hole: int, scaled: np.ndarray) -> np.ndarray:
        scaled = np.asarray(scaled)
        occupation = filled if electron_hole > 0 else 1.0 - filled
        total = np.zeros(np.shape(scaled), dtype=complex)
        for position, share, value in zip(positions, weights, occupation, strict=True):
            total = total + share * value / (
                position - scaled - 1j * branch * electron_hole * regulator
            )
        return -branch * electron_hole * 1j * total

    return weight


@contextmanager
def substituted(lead: DiscreteLead, temperature: float, laplace: float):
    """Run the first-order kernel against a finite-mode lead.

    A module attribute is replaced for the duration, which is the whole point:
    everything else about the kernel -- the state labelling, the amplitudes, the
    branch signs, the transfer vectors, the placement of the weight at the cut
    -- stays exactly as the package wrote it, and only the line integral becomes
    a sum. Substituting anything more would be testing this file.
    """
    original = first_order.vertex_weight
    first_order.vertex_weight = vertex_weight_on(lead, temperature, laplace)
    try:
        yield
    finally:
        first_order.vertex_weight = original


def lead_modes(
    lead: DiscreteLead,
    chemical_potentials: Sequence[float],
    couplings: Sequence[np.ndarray],
    temperature: float | Sequence[float],
) -> list[LeadMode]:
    """The same lead, as the microscopic modes :mod:`.nz` takes.

    Parameters
    ----------
    lead
        The mode set.
    chemical_potentials
        One per channel, in the channel order of the system.
    couplings
        One ``(n_dot_modes,)`` vector of single-particle amplitudes per channel.
    temperature
        The shared temperature, or one per channel. Each channel's modes sit at
        ``mu_c + T_c u_k``, so a thermal bias stretches the grid per channel.

    Returns
    -------
    list
        ``n_channels * n_modes`` levels.
    """
    filled = lead.filled()
    temperatures = np.broadcast_to(
        np.asarray(temperature, dtype=float), (len(chemical_potentials),)
    )
    modes: list[LeadMode] = []
    for channel, (mu, coupling, channel_temperature) in enumerate(
        zip(chemical_potentials, couplings, temperatures, strict=True)
    ):
        for position, share, value in zip(
            lead.positions, lead.weights, filled, strict=True
        ):
            modes.append(
                LeadMode(
                    channel=channel,
                    energy=float(mu) + channel_temperature * float(position),
                    occupation=float(value),
                    # The one place the change of units appears.
                    coupling=np.sqrt(share * channel_temperature / TWO_PI)
                    * np.asarray(coupling, dtype=complex),
                )
            )
    return modes


def in_pair_basis(
    self_energy: np.ndarray, system: System, basis: PairBasis
) -> np.ndarray:
    """A dot-Fock-basis superoperator, rotated and restricted to the pair basis.

    :mod:`.nz` works in the occupation-number basis on the whole dot Liouville
    space; a kernel here is in the many-body eigenbasis on the same-charge pairs
    only. Both use row-major ``vec``, so the rotation is
    ``V^dag (x) V^T`` and the restriction is a pair of index selections.

    Parameters
    ----------
    self_energy
        ``(dim**2, dim**2)`` on the dot Fock space.
    system
        Supplies ``eigenvectors``, whose columns are the eigenbasis.
    basis
        The pair layout to restrict to.

    Returns
    -------
    numpy.ndarray
        Complex, ``(basis.size, basis.size)``.

    Raises
    ------
    ValueError
        If the system was built from arrays and has no eigenvectors.
    """
    vectors = system.eigenvectors
    if vectors is None:
        raise ValueError(
            "the system has no eigenvectors, so its Fock basis is unknown; "
            "build it with System.from_hamiltonian"
        )
    dimension = vectors.shape[0]
    rotated = (
        np.kron(vectors.conj().T, vectors.T)
        @ self_energy
        @ np.kron(vectors, np.conj(vectors))
    )
    positions = np.array([int(ket) * dimension + int(bra) for ket, bra in basis.pairs])
    return rotated[np.ix_(positions, positions)]


def brute_force_model(
    dot_hamiltonian: np.ndarray,
    n_dot_modes: int,
    lead: DiscreteLead,
    chemical_potentials: Sequence[float],
    couplings: Sequence[np.ndarray],
    temperature: float | Sequence[float],
) -> FiniteLeadModel:
    """The finite-mode model matching a system, ready for :meth:`.nz.FiniteLeadModel.self_energy`."""
    return FiniteLeadModel(
        dot_hamiltonian=dot_hamiltonian,
        n_dot_modes=n_dot_modes,
        modes=lead_modes(lead, chemical_potentials, couplings, temperature),
    )
