"""Leads, the channels they split into, and the counters that recombine them.

Part of the **high-level layer**, with :mod:`qmeqng.hubbard`. The core takes
:class:`~qmeqng.system.Channel` objects -- one per independent reservoir
species -- and for a spinful lead that means **two** channels rather than one:
spin is a good quantum number of the reservoir, so spin-up and spin-down
electrons in the same lead share neither a Fermi function nor a counting
statistic. That is the right physics and slightly tedious bookkeeping, so it
lives here rather than in every caller.

Nothing in this module is specific to any geometry. It knows two things: the
``"<site>.<spin>"`` mode-naming convention that :mod:`qmeqng.hubbard` uses, and
that charge and spin currents are the sum and the difference of a lead's two
spin channels.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .fockspace import FockSpace, Operator
from .system import Channel

SPINFUL: tuple[str, str] = ("up", "dn")


@dataclass(frozen=True)
class Lead:
    """A reservoir, contributing one channel per conserved spin label.

    Parameters
    ----------
    name
        Channel names become ``f"{name}.{spin}"``, e.g. ``"L.up"``, or just
        ``name`` for a spinless model.
    mu, temperature
        Shared by every channel of this lead, because they are one reservoir.
    coupling
        ``{site: g}`` -- the amplitude to each *site*, spin diagonal. Which
        sites appear here is what fixes the geometry: both ends of a chain make
        a two-terminal wire, while coupling both leads to one site makes a dot.
        The relative phases between
        different leads' coupling vectors form a flux and are physical, so they
        are complex.
    spins
        Conserved labels, or ``None`` for a spinless model, in which case the
        lead is a single channel.
    """

    name: str
    mu: float
    temperature: float
    coupling: Mapping[str, complex]
    spins: Sequence[str] | None = SPINFUL

    def channels(self) -> list[Channel]:
        """One :class:`~qmeqng.system.Channel` per spin label.

        Returns
        -------
        list of Channel
            One per spin label, sharing this lead's ``mu`` and temperature.
        """
        if not self.spins:
            return [
                Channel(
                    name=self.name,
                    mu=self.mu,
                    temperature=self.temperature,
                    coupling=dict(self.coupling),
                )
            ]
        return [
            Channel(
                name=f"{self.name}.{spin}",
                mu=self.mu,
                temperature=self.temperature,
                coupling={
                    f"{site}.{spin}": amplitude
                    for site, amplitude in self.coupling.items()
                },
            )
            for spin in self.spins
        ]

    @property
    def channel_names(self) -> tuple[str, ...]:
        """The channel names this lead contributes.

        Returns
        -------
        tuple of str
            ``"<lead>.<spin>"`` for each spin label.
        """
        return tuple(channel.name for channel in self.channels())

    def charge_counter(self) -> dict[str, float]:
        """Weights that count every electron crossing this lead.

        Returns
        -------
        dict
            Channel name to ``1.0``, ready for ``solve(counters=...)``.
        """
        return {name: 1.0 for name in self.channel_names}

    def spin_counter(self) -> dict[str, float]:
        """Weights that count spin, with the ``1/2`` that makes it a spin.

        Meaningful only for exactly two spin labels; a spinless or fully
        polarised lead has no spin current to speak of, and saying so beats
        returning zeros.

        Returns
        -------
        dict
            Channel name to ``+-0.5``; empty when there are not exactly two spin
            labels.
        """
        if not self.spins or len(self.spins) != 2:
            raise ValueError(
                f"a spin current needs two spin labels, got {self.spins!r}"
            )
        first, second = self.channel_names
        return {first: +0.5, second: -0.5}


def channels_of(leads: Sequence[Lead]) -> list[Channel]:
    """Every lead's channels, in lead order then spin order.

    Parameters
    ----------
    leads
        The leads, in the order the channels should follow.

    Returns
    -------
    list of Channel
        Lead order first, spin order within a lead.
    """
    return [channel for lead in leads for channel in lead.channels()]


def counters_of(
    leads: Sequence[Lead], *, spin: bool = True
) -> dict[str, dict[str, float]]:
    """Charge (and where meaningful spin) counters, ready for ``solve``.

    ``{"I_L": {"L.up": 1, "L.dn": 1}, "I_L_spin": {"L.up": 0.5, "L.dn": -0.5}}``
    -- there is no privileged set of counted quantities in the core
    [explainer:eq:kweight], so this is a convenience and not a definition. Pass
    your own mapping to ``solve`` for anything else, energy and heat included.

    Parameters
    ----------
    leads
        The leads to build counters for.
    spin
        Also emit a spin counter per lead that has two spin labels.

    Returns
    -------
    dict
        Counter name to its channel weighting.
    """
    counters: dict[str, dict[str, float]] = {}
    for lead in leads:
        counters[f"I_{lead.name}"] = lead.charge_counter()
        if spin and lead.spins and len(lead.spins) == 2:
            counters[f"I_{lead.name}_spin"] = lead.spin_counter()
    return counters


def dark_mode_number(
    space: FockSpace,
    coupling: Mapping[str, complex],
    *,
    spins: Sequence[str] | None = SPINFUL,
) -> Operator:
    """Occupation of the site combination a lead does **not** couple to.

    With coupling ``{a: g1, b: g2}`` the dark combination is
    ``(-g2 d_a + g1 d_b) / |g|``, summed over spin. The lead couples to the system
    through ``sum_i g_i d^dag_i`` [qmeqng.system], so the bright annihilation
    operator is ``sum_i conj(g_i) d_i`` and this is its orthogonal complement.
    Conjugating the coefficients here instead would build the complement of the
    *time-reversed* coupling vector, which coincides with the right one exactly
    when the coupling is real. It is not
    diagonal in the energy eigenbasis, so it reads the same-charge coherences --
    which is exactly why it discriminates between the methods
    [explainer:eq:darkorbital]. A population-only kernel cannot produce it, and
    that makes it the useful observable for comparing them.

    Defined for a two-site coupling vector, where the orthogonal complement is
    unique.

    Parameters
    ----------
    space
        The Fock space the modes live on.
    coupling
        Mode name to that lead's amplitude.
    spins
        Spin suffixes to sum over, or ``None`` for a spinless space.

    Returns
    -------
    Operator
        The number operator of the dark combination.
    """
    sites = list(coupling)
    if len(sites) != 2:
        raise ValueError(
            "a dark mode is the complement of a coupling vector in a "
            f"two-dimensional space; got {sites}"
        )
    first, second = (complex(coupling[site]) for site in sites)
    norm = np.sqrt(abs(first) ** 2 + abs(second) ** 2)
    if norm == 0.0:
        raise ValueError("a dark mode needs a nonzero coupling vector")

    labels = tuple(spins) if spins else (None,)
    total = space.zero
    for spin in labels:
        def mode(site: str, spin: str | None = spin) -> str:
            return f"{site}.{spin}" if spin else site

        dark = (
            -second * space.c(mode(sites[0]))
            + first * space.c(mode(sites[1]))
        ) * (1.0 / norm)
        total = total + dark.dag() * dark
    return total
