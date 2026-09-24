"""Leads, the channels they split into, and the counters that recombine them.

Part of the **high-level layer**, with :mod:`qmeqng.hubbard`. The core takes
:class:`~qmeqng.system.Channel` objects -- one per independent reservoir
species -- and for a spinful lead that means **two** channels rather than one:
spin is a good quantum number of the reservoir, so spin-up and spin-down
electrons in the same lead share neither a Fermi function nor a counting
statistic. That is the right physics and slightly tedious bookkeeping, so it
lives here rather than in every caller.

Nothing in this module is specific to any geometry. It knows that charge and
spin currents are the sum and the difference of a lead's two spin channels, and
it spells the modes a lead couples to with :func:`~qmeqng.fockspace.mode_name`,
as the model spells them.

A lead with a gap is the exception to "two independent channels": the gap
correlates its spin-up electrons with its spin-down holes, so its two spin
labels become the components of one
:class:`~qmeqng.system.SuperconductingChannel`, still named and counted as
``"<lead>.<spin>"``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .fockspace import SPIN_LABELS, Site, mode_name
from .system import Channel, SuperconductingChannel
from .zeeman import FieldValue, field_vector, spin_frame

@dataclass(frozen=True)
class Lead:
    """A reservoir: one channel per spin when spinful, one channel when not.

    Parameters
    ----------
    name
        Channel names become ``f"{name}.up"`` and ``f"{name}.dn"`` when
        spinful, or just ``name`` when not.
    mu, temperature
        Shared by every channel of this lead, because they are one reservoir.
    coupling
        ``{site: g}`` -- the amplitude to each *site*, keyed by the model's
        site labels and spin diagonal. Which
        sites appear here is what fixes the geometry: both ends of a chain make
        a two-terminal wire, while coupling both leads to one site makes a dot.
        The relative phases between
        different leads' coupling vectors form a flux and are physical, so they
        are complex.
    spinful
        As the model's ``spinful``, which it must match: a spinful lead couples
        to the modes ``"<site>.up"`` and ``"<site>.dn"``, a spinless one to
        ``"<site>"``. Required, and keyword only. A lead that reaches one spin
        only is a :class:`~qmeqng.system.Channel` keyed by ``"<site>.up"``.
    delta
        The singlet gap ``Delta_0 e^{i phi_0}``, entering the lead as the BCS
        mean field ``-Delta c^dag_{up,k} c^dag_{dn,-k} + h.c.``
        [explainer:eq:HBCS]. Nonzero
        makes the lead one
        :class:`~qmeqng.system.SuperconductingChannel`; it needs a spinful
        lead, since a singlet pairs ``up`` with ``dn``.
    zeeman
        The field in the lead, as ``Hubbard``'s: a scalar (meaning ``B_z``) or
        three components, entering as ``(1/2) B . sigma``. It needs a gap: a
        flat band shifted rigidly has no edge to move. A field off the z axis
        is taken into the couplings -- the lead's spin frame is chosen along
        it, which a spin-isotropic band and a singlet gap allow exactly -- so
        the two components are the spin projections along the field, and
        :meth:`spin_counter` counts spin along it.
    """

    name: str
    mu: float
    temperature: float
    coupling: Mapping[Site, complex]
    spinful: bool = field(kw_only=True)
    delta: complex = 0.0
    zeeman: FieldValue = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.delta):
            raise ValueError(f"lead {self.name!r} has a non-finite gap")
        field = field_vector(self.zeeman)
        if not np.all(np.isfinite(field)):
            raise ValueError(f"lead {self.name!r} has a non-finite Zeeman field")
        if not self.superconducting and np.any(field != 0.0):
            raise ValueError(
                f"lead {self.name!r} has a Zeeman field and no gap. A flat band "
                "shifted rigidly has no edge to move, so the field would change "
                "nothing; a spin-polarised normal lead needs spin-dependent "
                "couplings, which Channel takes directly"
            )
        if self.superconducting and not self.spinful:
            raise ValueError(
                f"lead {self.name!r} has a gap but is spinless; a singlet "
                "pairs the two spins, and one spin cannot pair with itself"
            )

    @property
    def superconducting(self) -> bool:
        """Whether this lead has a gap.

        Returns
        -------
        bool
            ``True`` when ``delta`` is nonzero.
        """
        return self.delta != 0.0

    def channels(self) -> list[Channel | SuperconductingChannel]:
        """One :class:`~qmeqng.system.Channel` per spin label.

        A lead with a gap gives one
        :class:`~qmeqng.system.SuperconductingChannel` instead, whose
        components carry the channel names a normal lead would have.

        Returns
        -------
        list
            One channel per spin label, sharing this lead's ``mu`` and
            temperature, or the one superconducting channel.
        """
        if self.superconducting:
            return [self._superconducting_channel()]
        if not self.spinful:
            return [
                Channel(
                    name=self.name,
                    mu=self.mu,
                    temperature=self.temperature,
                    coupling={
                        mode_name(site): amplitude
                        for site, amplitude in self.coupling.items()
                    },
                )
            ]
        return [
            Channel(
                name=f"{self.name}.{spin}",
                mu=self.mu,
                temperature=self.temperature,
                coupling={
                    mode_name(site, spin): amplitude
                    for site, amplitude in self.coupling.items()
                },
            )
            for spin in SPIN_LABELS
        ]

    def _superconducting_channel(self) -> SuperconductingChannel:
        """Both spin labels as the components of one gapped reservoir.

        The tunnelling term ``sum_{i,s} g_i d^dag_{i s} c_s`` with
        ``c_s = sum_c U_{s c} c_c`` gives component ``c`` the amplitude
        ``g_i U_{s c}`` to mode ``(i, s)``; ``U`` is :func:`spin_frame`'s, the
        identity for a field along z.
        """
        rotation, splitting = spin_frame(field_vector(self.zeeman))
        couplings = tuple(
            {
                mode_name(site, spin): amplitude * rotation[row, column]
                for site, amplitude in self.coupling.items()
                for row, spin in enumerate(SPIN_LABELS)
                if rotation[row, column] != 0.0
            }
            for column in range(2)
        )
        return SuperconductingChannel(
            names=tuple(f"{self.name}.{spin}" for spin in SPIN_LABELS),
            mu=self.mu,
            temperature=self.temperature,
            coupling=couplings,
            delta=complex(self.delta),
            zeeman=splitting,
        )

    @property
    def channel_names(self) -> tuple[str, ...]:
        """The channel names this lead contributes.

        Returns
        -------
        tuple of str
            ``"<lead>.<spin>"`` for each spin label.
        """
        if self.superconducting:
            return self._superconducting_channel().names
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

        Meaningful only for a spinful lead; a spinless one has no spin current
        to speak of, and saying so beats returning zeros. The spin is along z, except in a superconducting lead
        with a field off the z axis, whose components are the projections
        along that field.

        Returns
        -------
        dict
            Channel name to ``+-0.5``.

        Raises
        ------
        ValueError
            For a spinless lead.
        """
        if not self.spinful:
            raise ValueError(
                f"lead {self.name!r} is spinless and has no spin current"
            )
        first, second = self.channel_names
        return {first: +0.5, second: -0.5}


def channels_of(leads: Sequence[Lead]) -> list[Channel | SuperconductingChannel]:
    """Every lead's channels, in lead order then spin order.

    Parameters
    ----------
    leads
        The leads, in the order the channels should follow.

    Returns
    -------
    list
        Lead order first, spin order within a lead; a lead with a gap gives
        its one superconducting channel.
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
        Also emit a spin counter per spinful lead.

    Returns
    -------
    dict
        Counter name to its channel weighting.
    """
    counters: dict[str, dict[str, float]] = {}
    for lead in leads:
        counters[f"I_{lead.name}"] = lead.charge_counter()
        if spin and lead.spinful:
            counters[f"I_{lead.name}_spin"] = lead.spin_counter()
    return counters


def biased(
    leads: Sequence[Lead], bias: float, *, thermal_bias: float = 0.0
) -> list[Lead]:
    """Two leads at ``mu = +-bias/2`` and ``T = T +- thermal_bias/2``.

    A convenience for the two-terminal sweep that every transport calculation
    runs, and no more: the first lead takes the plus sign. For three or more
    reservoirs set each ``mu`` explicitly -- there is no convention to guess.

    Parameters
    ----------
    leads
        Exactly two leads, the first taken as the source.
    bias
        The source sits at ``+bias/2`` and the drain at ``-bias/2``.
    thermal_bias
        Added to the source's temperature and subtracted from the drain's.

    Returns
    -------
    list of Lead
        Copies; the originals are unchanged.
    """
    if len(leads) != 2:
        raise ValueError(
            f"a bias splits two leads; got {len(leads)}. Set mu on each lead "
            "explicitly for a multi-terminal geometry."
        )
    return [
        replace(
            lead,
            mu=sign * 0.5 * bias,
            temperature=lead.temperature + sign * 0.5 * thermal_bias,
        )
        for lead, sign in zip(leads, (+1.0, -1.0))
    ]
