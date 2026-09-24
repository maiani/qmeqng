"""A Hubbard model on an arbitrary graph of sites, said the way one says it.

This is the high-level convenience layer over
:class:`~qmeqng.problem.Problem`, which :meth:`Hubbard.wire` returns: the
Hamiltonian as one-body and two-body terms, and the leads' channels. Nothing is
diagonalised here, so a model of any size can be written down. Nothing here is
required either: a caller whose Hamiltonian this class cannot express writes the
terms, or an operator on a :class:`~qmeqng.fockspace.FockSpace`, directly and
loses nothing.

One class covers the models this package is for, because they are all the same
Hamiltonian on different graphs:

    Hubbard(sites=("1",), spinful=True, charging=U)                  Anderson dot
    Hubbard(sites=("1", "2"), spinful=True, hopping={("1","2"): t})  double dot
    Hubbard.chain(4, spinful=True, hopping=t)                        four-site chain
    Hubbard.ring(6, spinful=True, hopping=t)                         six-site ring
    Hubbard.chain(3, spinful=False, hopping=t)                       spinless chain

with leads attached wherever you like -- both ends of a chain, one site of a
ring, every site at once. What makes something a "dot" rather than a "chain" is
which sites the leads touch, and that is a property of the leads.

Every site is one orbital, and ``spinful`` fixes its local Fock space:

    spinful=True    modes  site.up, site.dn    basis |0>, |up>, |dn>, |up dn>    d = 4
    spinful=False   mode   site                basis |0>, |1>                    d = 2

It has no default, because neither answer is the obvious one. Several orbitals
on one dot are several sites with no bond between them, and ``interaction`` for
the repulsion between them. A local space this class does not spell -- other
labels, or more modes per orbital -- is written on a
:class:`~qmeqng.problem.Problem` directly, with
:func:`~qmeqng.fockspace.spin_orbital_names` for the names.

Conventions, in units ``e = hbar = k_B = 1``:

    H = sum_{i,s} eps_i n_{is}
      + sum_{(i,j), s} ( t_ij d^dag_{is} d_{js} + conj(t_ij) d^dag_{js} d_{is} )
      + (1/2) sum_i d_i^dag (B_i . sigma) d_i
      + sum_i U_i n_{i,up} n_{i,dn}
      + sum_{(i,j)} V_ij n_i n_j

with ``s`` over ``up, dn`` when spinful and absent when not, and
``n_i = sum_s n_{is}``. A scalar hopping is spin conserving; a ``2 x 2`` matrix
``T_ij``, rows and columns ordered ``up, dn``, replaces ``t_ij delta_{ss'}`` and
carries a spin--orbit rotation. A scalar Zeeman entry means a field along ``z``.
Every per-site parameter accepts either one value for all sites or a mapping
keyed by site name; a missing key is zero, not an error, because "this site has
no charging energy" is a normal thing to say.

Spinless models have no on-site charging and no Zeeman term -- there is no
second spin to interact with or to split -- and both are refused rather than
silently ignored.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .fockspace import FockSpace, Operator, spin_orbital_names
from .leads import SPINFUL, FieldValue, Lead, channels_of
from .leads import field_vector as _field
from .problem import Problem, terms_operator

Scalar = float | complex
Hopping = Scalar | np.ndarray
PerSite = Scalar | Mapping[str, Scalar]
PerSiteField = FieldValue | Mapping[str, FieldValue]
Pair = tuple[str, str]


def _per_site(value: PerSite, sites: Sequence[str]) -> dict[str, complex]:
    """Broadcast a scalar over sites, or read a mapping, defaulting to zero."""
    if isinstance(value, Mapping):
        unknown = set(value) - set(sites)
        if unknown:
            raise ValueError(f"unknown sites {sorted(unknown)}")
        return {site: complex(value.get(site, 0.0)) for site in sites}
    return {site: complex(value) for site in sites}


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
    spinful
        What one site holds. ``True``: one spin-degenerate orbital, the modes
        ``"<site>.up"`` and ``"<site>.dn"``, a local Fock space of dimension 4.
        ``False``: one spinless level, the mode ``"<site>"``, dimension 2, with
        no ``charging`` and no ``zeeman``. Required, and keyword only.
    energy
        On-site energy per site.
    hopping
        ``{(i, j): t_ij}``: a complex scalar, spin conserving, or, when
        spinful, a ``2 x 2`` matrix over ``(up, dn)``,
        ``sum_{ss'} T[s, s'] d^dag_{is} d_{js'}``, for a spin--orbit rotation in
        the bond. Give each bond once; the
        Hermitian partner is added, so ``{("1", "2"): t}`` is the whole term.
        Listing both directions is an error rather than a doubling, because a
        doubling would be silent.
    zeeman
        Per site: a scalar for a field along ``z``, or ``(Bx, By, Bz)``.
    charging
        On-site ``U_i``, multiplying ``n_up n_dn``. Spinful models only.
    interaction
        Inter-site ``V_ij``, multiplying ``n_i n_j``. A scalar applies to every
        distinct pair -- which is a long-range model, not a nearest-neighbour
        one; use :meth:`chain` or an explicit mapping for that. Keyed like
        ``hopping``.
    """

    sites: Sequence[str]
    spinful: bool = field(kw_only=True)
    energy: PerSite = 0.0
    hopping: Mapping[Pair, Hopping] = field(default_factory=dict)
    zeeman: PerSiteField = 0.0
    charging: PerSite = 0.0
    interaction: Scalar | Mapping[Pair, Scalar] = 0.0

    def __post_init__(self) -> None:
        names = tuple(self.sites)
        if not names:
            raise ValueError("a model needs at least one site")
        if len(set(names)) != len(names):
            raise ValueError(f"site names must be unique, got {list(names)}")
        _check_pairs(self.hopping, "hopping")
        unknown = {site for pair in self.hopping for site in pair} - set(names)
        if unknown:
            raise ValueError(f"hopping names unknown sites {sorted(unknown)}")
        for (first, second), amplitude in self.hopping.items():
            self._hopping_block(first, second, amplitude)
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
    def modes(self) -> tuple[str, ...]:
        """Mode names: ``"<site>.up"``, ``"<site>.dn"`` when spinful, else sites.

        Returns
        -------
        tuple of str
            Site-major, in the order :meth:`space` lays them out.
        """
        if not self.spinful:
            return tuple(self.sites)
        return spin_orbital_names(self.sites, SPINFUL)

    def space(self) -> FockSpace:
        """The Fock space this model lives on.

        Returns
        -------
        FockSpace
            Built from :meth:`modes`.
        """
        return FockSpace(self.modes)

    def _modes_of(self, site: str) -> tuple[str, ...]:
        if not self.spinful:
            return (site,)
        return spin_orbital_names((site,), SPINFUL)

    # -- named constructions ----------------------------------------------
    @classmethod
    def chain(
        cls,
        n_sites: int,
        *,
        spinful: bool,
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
        spinful
            As for the constructor: one spin-degenerate orbital per site, or
            one spinless level.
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
            spinful=spinful,
            hopping={bond: hopping for bond in bonds},
            interaction={bond: interaction for bond in bonds} if interaction else 0.0,
            **parameters,
        )

    @classmethod
    def ring(
        cls,
        n_sites: int,
        *,
        spinful: bool,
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
        spinful
            As for the constructor: one spin-degenerate orbital per site, or
            one spinless level.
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
            n_sites, spinful=spinful, hopping=hopping, interaction=interaction,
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
    def one_body(self) -> np.ndarray:
        """``h`` with ``H_1 = sum_pq h[p, q] d^dag_p d_q`` over :attr:`modes`.

        The on-site energies, the Zeeman fields and the hopping. A scalar hopping
        ``t_ij`` is spin conserving; a ``2 x 2`` matrix ``T`` acts on the spin
        labels in the order ``up, dn``, as
        ``sum_{ss'} T[s, s'] d^dag_{is} d_{js'} + h.c.``, which is how a
        spin--orbit rotation enters a tunnel barrier.

        Returns
        -------
        numpy.ndarray
            Complex Hermitian, ``(n_modes, n_modes)``.
        """
        sites = tuple(self.sites)
        modes = self.modes
        index = {mode: position for position, mode in enumerate(modes)}
        energies = _per_site(self.energy, sites)
        h = np.zeros((len(modes), len(modes)), dtype=complex)
        for site in sites:
            for mode in self._modes_of(site):
                h[index[mode], index[mode]] += energies[site].real
            if not self.spinful:
                continue
            up, down = (index[mode] for mode in self._modes_of(site))
            bx, by, bz = _field(
                self.zeeman.get(site, 0.0) if isinstance(self.zeeman, Mapping)
                else self.zeeman
            )
            h[up, up] += 0.5 * bz
            h[down, down] -= 0.5 * bz
            h[up, down] += 0.5 * (bx - 1j * by)
            h[down, up] += 0.5 * (bx + 1j * by)
        for (first, second), amplitude in self.hopping.items():
            block = self._hopping_block(first, second, amplitude)
            rows = [index[mode] for mode in self._modes_of(first)]
            columns = [index[mode] for mode in self._modes_of(second)]
            h[np.ix_(rows, columns)] += block
            h[np.ix_(columns, rows)] += block.conj().T
        return h

    def two_body(self) -> dict[tuple[str, str, str, str], complex]:
        """The charging and the inter-site interaction, as two-body terms.

        ``U n_up n_dn`` and ``V n_p n_q`` are the density--density terms
        ``(p, q, q, p): U`` of :class:`~qmeqng.problem.Problem`.

        Returns
        -------
        dict
            Empty for a non-interacting model.
        """
        sites = tuple(self.sites)
        terms: dict[tuple[str, str, str, str], complex] = {}

        def add(p: str, q: str, value: float) -> None:
            terms[(p, q, q, p)] = terms.get((p, q, q, p), 0.0) + value

        if self.spinful:
            for site, value in _per_site(self.charging, sites).items():
                if value.real != 0.0:
                    up, down = self._modes_of(site)
                    add(up, down, value.real)
        for (first, second), strength in self._interaction_pairs().items():
            for p in self._modes_of(first):
                for q in self._modes_of(second):
                    add(p, q, float(np.real(strength)))
        return terms

    def _hopping_block(self, first: str, second: str, amplitude) -> np.ndarray:
        value = np.asarray(amplitude, dtype=complex)
        size = 2 if self.spinful else 1
        if value.ndim == 0:
            return complex(value) * np.eye(size)
        if value.shape != (size, size) or not self.spinful:
            raise ValueError(
                f"hopping {(first, second)} is a matrix of shape {value.shape}; "
                "a spinful model takes a scalar or a 2 x 2 matrix over its "
                "spins, and a spinless one a scalar"
            )
        if not np.all(np.isfinite(value)):
            raise ValueError(f"hopping {(first, second)} is not finite")
        return value

    def hamiltonian(self, space: FockSpace | None = None) -> Operator:
        """``H`` as an operator on :meth:`space`.

        Built from :meth:`one_body` and :meth:`two_body`, the same terms a
        :class:`~qmeqng.problem.Problem` holds.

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
        if tuple(space.modes) != self.modes:
            raise ValueError(
                f"the space has modes {list(space.modes)}, and this model "
                f"{list(self.modes)}"
            )
        return terms_operator(space, self.one_body(), self.two_body())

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
    def wire(self, leads: Sequence[Lead]) -> Problem:
        """This model with the leads' channels attached: a problem to solve.

        The leads decide the geometry: coupling them to the two ends of a chain
        makes a two-terminal wire, coupling both to one site makes a dot.
        Nothing is diagonalised here, so a model of any size can be wired; a
        method builds what it needs when it solves it.

        Parameters
        ----------
        leads
            The leads to attach. Their couplings decide the geometry.

        Returns
        -------
        Problem
            With one channel per lead and spin label; a lead with a gap
            contributes its two spin labels as the components of one
            superconducting channel.

        Raises
        ------
        ValueError
            When a lead's ``spinful`` differs from the model's: its channels
            would couple to modes this model does not have.
        """
        mismatched = [lead.name for lead in leads if lead.spinful != self.spinful]
        if mismatched:
            kind = "spinful" if self.spinful else "spinless"
            raise ValueError(
                f"leads {mismatched} do not match this {kind} model; a lead "
                "couples to the model's modes by name, so both take the same "
                "`spinful`"
            )
        return Problem(
            modes=self.modes,
            one_body=self.one_body(),
            channels=tuple(channels_of(leads)),
            two_body=self.two_body(),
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
