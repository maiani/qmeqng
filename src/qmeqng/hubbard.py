"""A Hubbard model on an arbitrary graph of sites, said the way one says it.

This is the high-level convenience layer over
:class:`~qmeqng.system.System` and :class:`~qmeqng.fockspace.FockSpace`, which
remain the contract the kernels consume. Nothing here is required: a caller
whose Hamiltonian this class cannot express writes the operator expression
directly and loses nothing.

One class covers the models this package is for, because they are all the same
Hamiltonian on different graphs:

    Hubbard(sites=("1",), charging=U)                       Anderson dot
    Hubbard(sites=("1", "2"), hopping={("1","2"): t})       double dot
    Hubbard.chain(4, hopping=t)                             four-site chain
    Hubbard.ring(6, hopping=t)                              six-site ring
    Hubbard.chain(3, hopping=t, spins=None)                 spinless chain

with leads attached wherever you like -- both ends of a chain, one site of a
ring, every site at once. What makes something a "dot" rather than a "chain" is
which sites the leads touch, and that is a property of the leads.

Conventions, in units ``e = hbar = k_B = 1``:

    H = sum_{i,s} eps_i n_{is}
      + sum_{(i,j), s} ( t_ij d^dag_{is} d_{js} + conj(t_ij) d^dag_{js} d_{is} )
      + (1/2) sum_i d_i^dag (B_i . sigma) d_i
      + sum_i U_i n_{i,up} n_{i,dn}
      + sum_{(i,j)} V_ij n_i n_j

Hopping is spin conserving, and a scalar Zeeman entry means a field along ``z``.
Every per-site parameter accepts either one value for all sites or a mapping
keyed by site name; a missing key is zero, not an error, because "this site has
no charging energy" is a normal thing to say.

Mode names are ``f"{site}.{spin}"`` when the model is spinful and the bare site
name when ``spins=None``. Spinless models have no on-site charging and no
Zeeman term -- there is no second spin to interact with or to split -- and both
are refused rather than silently ignored.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .fockspace import FockSpace, Operator
from .leads import Lead, channels_of
from .system import System

Scalar = float | complex
PerSite = Scalar | Mapping[str, Scalar]
FieldValue = float | Sequence[float]
PerSiteField = FieldValue | Mapping[str, FieldValue]
Pair = tuple[str, str]

SPINFUL: tuple[str, str] = ("up", "dn")


def _per_site(value: PerSite, sites: Sequence[str]) -> dict[str, complex]:
    """Broadcast a scalar over sites, or read a mapping, defaulting to zero."""
    if isinstance(value, Mapping):
        unknown = set(value) - set(sites)
        if unknown:
            raise ValueError(f"unknown sites {sorted(unknown)}")
        return {site: complex(value.get(site, 0.0)) for site in sites}
    return {site: complex(value) for site in sites}


def _field(value: FieldValue) -> np.ndarray:
    """A scalar means a field along z; a triple is the full vector."""
    if np.isscalar(value):
        return np.array([0.0, 0.0, float(value)])
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,):
        raise ValueError(
            "a Zeeman field is a scalar (meaning Bz) or three components, "
            f"got shape {vector.shape}"
        )
    return vector


def _check_pairs(pairs: Mapping[Pair, Scalar], what: str) -> None:
    for first, second in pairs:
        if first == second:
            raise ValueError(
                f"{what} {(first, second)} joins a site to itself; an on-site "
                "term belongs in `energy` or `charging`"
            )
        if (second, first) in pairs:
            raise ValueError(
                f"both {(first, second)} and {(second, first)} are given for "
                f"{what}; the Hermitian partner is added automatically, so "
                "listing both would double the term silently"
            )


@dataclass(frozen=True)
class Hubbard:
    """Sites with hopping, Zeeman fields, on-site and inter-site interaction.

    Parameters
    ----------
    sites
        Site names, in the order that fixes the Jordan--Wigner string.
    energy
        On-site energy per site.
    hopping
        ``{(i, j): t_ij}``, spin conserving and complex. Give each bond once;
        the Hermitian partner is added, so ``{("1", "2"): t}`` is the whole
        term. Listing both directions is an error rather than a doubling,
        because a doubling would be silent.
    zeeman
        Per site: a scalar for a field along ``z``, or ``(Bx, By, Bz)``.
    charging
        On-site ``U_i``, multiplying ``n_up n_dn``. Spinful models only.
    interaction
        Inter-site ``V_ij``, multiplying ``n_i n_j``. A scalar applies to every
        distinct pair -- which is a long-range model, not a nearest-neighbour
        one; use :meth:`chain` or an explicit mapping for that. Keyed like
        ``hopping``.
    spins
        Conserved reservoir labels, or ``None`` for a spinless model.
    """

    sites: Sequence[str]
    energy: PerSite = 0.0
    hopping: Mapping[Pair, Scalar] = field(default_factory=dict)
    zeeman: PerSiteField = 0.0
    charging: PerSite = 0.0
    interaction: Scalar | Mapping[Pair, Scalar] = 0.0
    spins: Sequence[str] | None = SPINFUL

    def __post_init__(self) -> None:
        names = tuple(self.sites)
        if not names:
            raise ValueError("a model needs at least one site")
        if len(set(names)) != len(names):
            raise ValueError(f"site names must be unique, got {list(names)}")
        _check_pairs(self.hopping, "hopping")
        if isinstance(self.interaction, Mapping):
            _check_pairs(self.interaction, "interaction")
        if not self.spinful:
            if _any_nonzero(self.charging, names):
                raise ValueError(
                    "a spinless model has no second spin to charge against; "
                    "put the interaction in `interaction` instead of `charging`"
                )
            if _any_nonzero(self.zeeman, names):
                raise ValueError(
                    "a spinless model has no spin to split with a Zeeman field"
                )

    # -- shape -------------------------------------------------------------
    @property
    def spinful(self) -> bool:
        """Whether the model carries a spin label.

        Returns
        -------
        bool
            ``True`` when a Zeeman field or a spinful interaction was given.
        """
        return bool(self.spins) and len(self.spins) == 2

    @property
    def modes(self) -> tuple[str, ...]:
        """Mode names: ``"site.spin"`` when spinful, bare site names otherwise.

        Returns
        -------
        tuple of str
            In the order :meth:`space` lays them out.
        """
        if not self.spins:
            return tuple(self.sites)
        return tuple(
            f"{site}.{spin}" for site in self.sites for spin in self.spins
        )

    def space(self) -> FockSpace:
        """The Fock space this model lives on.

        Returns
        -------
        FockSpace
            Built from :meth:`modes`.
        """
        return FockSpace(self.modes)

    def _modes_of(self, site: str) -> tuple[str, ...]:
        if not self.spins:
            return (site,)
        return tuple(f"{site}.{spin}" for spin in self.spins)

    # -- named constructions ----------------------------------------------
    @classmethod
    def chain(
        cls,
        n_sites: int,
        *,
        hopping: Scalar,
        interaction: Scalar = 0.0,
        prefix: str = "s",
        **parameters,
    ) -> Hubbard:
        """A linear chain with uniform nearest-neighbour hopping.

        Sites are named ``f"{prefix}{index}"`` from 1, so leads attach to
        ``"s1"`` and ``f"s{n_sites}"`` for the usual two-terminal geometry.
        ``interaction`` here is *nearest neighbour*, unlike the scalar accepted
        by the constructor, because on a chain that is what a single number
        almost always means.

        Parameters
        ----------
        n_sites
            How many sites, at least one.
        hopping
            The uniform nearest-neighbour amplitude.
        interaction
            The uniform nearest-neighbour density-density term.
        prefix
            Site names are ``f"{prefix}{index}"``, indexed from one.

        Returns
        -------
        Hubbard
            With the chain's sites and bonds filled in.
        """
        sites = tuple(f"{prefix}{index}" for index in range(1, n_sites + 1))
        bonds = tuple(zip(sites, sites[1:]))
        return cls(
            sites=sites,
            hopping={bond: hopping for bond in bonds},
            interaction={bond: interaction for bond in bonds} if interaction else 0.0,
            **parameters,
        )

    @classmethod
    def ring(
        cls,
        n_sites: int,
        *,
        hopping: Scalar,
        interaction: Scalar = 0.0,
        prefix: str = "s",
        **parameters,
    ) -> Hubbard:
        """A closed ring: a chain with the last site bonded back to the first.

        Needs at least three sites -- on two, the closing bond would be the
        same bond as the opening one and would double the hopping silently.

        Parameters
        ----------
        n_sites
            How many sites, at least three.
        hopping
            The uniform amplitude on every bond, including the closing one.
        interaction
            The uniform density-density term on every bond.
        prefix
            Site names are ``f"{prefix}{index}"``, indexed from one.

        Returns
        -------
        Hubbard
            With the ring's sites and bonds filled in.

        Raises
        ------
        ValueError
            On fewer than three sites, where the closing bond would double the
            opening one.
        """
        if n_sites < 3:
            raise ValueError(
                f"a ring needs at least three sites, got {n_sites}; on two "
                "the closing bond is the opening bond"
            )
        chain = cls.chain(
            n_sites, hopping=hopping, interaction=interaction,
            prefix=prefix, **parameters,
        )
        closing = (chain.sites[-1], chain.sites[0])
        hoppings = dict(chain.hopping)
        hoppings[closing] = hopping
        interactions = chain.interaction
        if isinstance(interactions, Mapping):
            interactions = dict(interactions) | {closing: interaction}
        return replace(chain, hopping=hoppings, interaction=interactions)

    # -- the Hamiltonian ---------------------------------------------------
    def hamiltonian(self, space: FockSpace | None = None) -> Operator:
        """``H`` as an operator on :meth:`space`.

        Parameters
        ----------
        space
            The space to build on; ``None`` uses :meth:`space`.

        Returns
        -------
        Operator
            ``H`` on that space.
        """
        space = space or self.space()
        sites = tuple(self.sites)
        energies = _per_site(self.energy, sites)
        charging = _per_site(self.charging, sites)

        hamiltonian = space.zero
        for site in sites:
            hamiltonian = hamiltonian + energies[site].real * self._number(
                space, site
            )
            if not self.spinful:
                continue
            up, down = self._modes_of(site)
            bx, by, bz = _field(
                self.zeeman[site]
                if isinstance(self.zeeman, Mapping)
                else self.zeeman
            )
            hamiltonian = hamiltonian + 0.5 * bz * (space.n(up) - space.n(down))
            hamiltonian = hamiltonian + 0.5 * (bx - 1j * by) * space.transfer(
                up, down
            )
            hamiltonian = hamiltonian + 0.5 * (bx + 1j * by) * space.transfer(
                down, up
            )
            hamiltonian = hamiltonian + charging[site].real * (
                space.n(up) * space.n(down)
            )

        spins = self.spins or (None,)
        for (first, second), amplitude in self.hopping.items():
            value = complex(amplitude)
            for spin in spins:
                left = f"{first}.{spin}" if spin else first
                right = f"{second}.{spin}" if spin else second
                hamiltonian = hamiltonian + value * space.transfer(left, right)
                hamiltonian = hamiltonian + np.conj(value) * space.transfer(
                    right, left
                )

        for (first, second), strength in self._interaction_pairs().items():
            hamiltonian = hamiltonian + float(np.real(strength)) * (
                self._number(space, first) * self._number(space, second)
            )
        return hamiltonian

    def _number(self, space: FockSpace, site: str) -> Operator:
        modes = self._modes_of(site)
        total = space.n(modes[0])
        for mode in modes[1:]:
            total = total + space.n(mode)
        return total

    def _interaction_pairs(self) -> dict[Pair, complex]:
        sites = tuple(self.sites)
        if isinstance(self.interaction, Mapping):
            return {
                pair: complex(value)
                for pair, value in self.interaction.items()
                if value != 0.0
            }
        strength = complex(self.interaction)
        if strength == 0.0:
            return {}
        return {
            (sites[i], sites[j]): strength
            for i in range(len(sites))
            for j in range(i + 1, len(sites))
        }

    # -- sweeps ------------------------------------------------------------
    def gated(self, gate: float) -> Hubbard:
        """The same model with every on-site energy lowered by ``gate``.

        A plunger gate shifts all levels together, which is why this is a
        method. For anything less uniform, use
        ``dataclasses.replace(model, energy=...)``.

        Parameters
        ----------
        gate
            How far to lower every on-site energy.

        Returns
        -------
        Hubbard
            A copy; the original is unchanged.
        """
        energies = _per_site(self.energy, tuple(self.sites))
        return replace(
            self,
            energy={site: value.real - gate for site, value in energies.items()},
        )

    # -- wiring ------------------------------------------------------------
    def wire(self, leads: Sequence[Lead]) -> System:
        """Diagonalise this model and attach the leads' channels.

        The leads decide the geometry: coupling them to the two ends of a chain
        makes a two-terminal wire, coupling both to one site makes a dot.

        Parameters
        ----------
        leads
            The leads to attach. Their couplings decide the geometry.

        Returns
        -------
        System
            Diagonalised, with one channel per lead and spin label.
        """
        space = self.space()
        return System.from_hamiltonian(
            space, self.hamiltonian(space), channels_of(leads)
        )


def _any_nonzero(value: PerSite | PerSiteField, sites: Sequence[str]) -> bool:
    if isinstance(value, Mapping):
        return any(np.any(np.asarray(entry) != 0.0) for entry in value.values())
    return bool(np.any(np.asarray(value) != 0.0))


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
