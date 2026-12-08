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

    Hubbard(sites=("1",), spinful=True, charging=U)           Anderson dot
    Hubbard(sites=(1, 2), spinful=True, hopping={(1, 2): t})  double dot
    Hubbard.chain(4, spinful=True, hopping=t)                 four-site wire
    Hubbard.chain(6, spinful=True, hopping=t, closed=True,    six-site ring
                  flux=phi)                                   threaded by phi
    Hubbard.chain(3, spinful=False, hopping=t)                spinless wire

with leads attached wherever you like -- both ends of a wire, one site of a
ring, every site at once. A site is any hashable label, a name, an integer or
a lattice coordinate; ``str`` spells it in the mode names. What makes
something a "dot" rather than a "chain" is which sites the leads touch, and
that is a property of the leads.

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
no charging energy" is a normal thing to say. A key that names no site is an
error, and so is an imaginary part on an energy or an interaction, which would
make ``H`` non-Hermitian.

Spinless models have no on-site charging and no Zeeman term -- there is no
second spin to interact with or to split -- and both are refused rather than
silently ignored.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .fockspace import SPIN_LABELS, FockSpace, Operator, Site, mode_name
from .leads import Lead, channels_of
from .problem import Problem, terms_operator
from .zeeman import FieldValue
from .zeeman import field_vector as _field

Scalar = float | complex
Hopping = Scalar | np.ndarray
PerSite = Scalar | Mapping[Site, Scalar]
PerSiteField = FieldValue | Mapping[Site, FieldValue]
Pair = tuple[Site, Site]


def _check_known_sites(keys: Iterable[Site], sites: Sequence[Site], what: str) -> None:
    unknown = set(keys) - set(sites)
    if unknown:
        raise ValueError(f"{what} names unknown sites {sorted(unknown, key=str)}")


def _real(value: Scalar, what: str) -> float:
    """``value`` as a real number: an energy or an interaction strength."""
    number = complex(value)
    if number.imag != 0.0:
        raise ValueError(
            f"{what} must be real, got {number!r}; an imaginary part would make "
            "the Hamiltonian non-Hermitian"
        )
    return number.real


def _per_site(value: PerSite, sites: Sequence[Site], what: str) -> dict[Site, float]:
    """One real value per site: a scalar broadcast, or a mapping with zero for a missing site."""
    if not isinstance(value, Mapping):
        return dict.fromkeys(sites, _real(value, what))
    _check_known_sites(value, sites, what)
    return {
        site: _real(value.get(site, 0.0), f"{what} at site {site!r}") for site in sites
    }


def _per_site_field(
    value: PerSiteField, sites: Sequence[Site]
) -> dict[Site, np.ndarray]:
    """One ``(B_x, B_y, B_z)`` per site, as :func:`~qmeqng.zeeman.field_vector` reads it."""
    if not isinstance(value, Mapping):
        return dict.fromkeys(sites, _field(value))
    _check_known_sites(value, sites, "zeeman")
    return {site: _field(value.get(site, 0.0)) for site in sites}


def _check_pairs(
    pairs: Mapping[Pair, Hopping], sites: Sequence[Site], what: str
) -> None:
    """Bonds between distinct, known sites, each given in one direction only."""
    _check_known_sites((site for pair in pairs for site in pair), sites, what)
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
        Site labels, in the order that fixes the Jordan--Wigner string: names,
        integers, lattice coordinates -- anything hashable, since ``str``
        spells a site in its mode names, and those must be unique.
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

    sites: Sequence[Site]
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
        spelled = [mode_name(site) for site in names]
        if len(set(spelled)) != len(spelled):
            raise ValueError(
                f"site labels must be unique as their mode names spell them, "
                f"got {spelled}"
            )
        _check_pairs(self.hopping, names, "hopping")
        for (first, second), amplitude in self.hopping.items():
            self._hopping_block(first, second, amplitude)
        _per_site(self.energy, names, "energy")
        charging = _per_site(self.charging, names, "charging")
        fields = _per_site_field(self.zeeman, names)
        if isinstance(self.interaction, Mapping):
            _check_pairs(self.interaction, names, "interaction")
        self._interaction_pairs()
        if not self.spinful:
            if any(value != 0.0 for value in charging.values()):
                raise ValueError(
                    "a spinless model has no second spin to charge against; "
                    "put the interaction in `interaction` instead of `charging`"
                )
            if any(np.any(vector != 0.0) for vector in fields.values()):
                raise ValueError(
                    "a spinless model has no spin to split with a Zeeman field"
                )

    # -- shape -------------------------------------------------------------
    @property
    def modes(self) -> tuple[str, ...]:
        """Mode names: ``"<site>.up"``, ``"<site>.dn"`` when spinful, else ``"<site>"``.

        Returns
        -------
        tuple of str
            Site-major, in the order :meth:`space` lays them out.
        """
        return tuple(mode for site in self.sites for mode in self._modes_of(site))

    def space(self) -> FockSpace:
        """The Fock space this model lives on.

        Returns
        -------
        FockSpace
            Built from :meth:`modes`.
        """
        return FockSpace(self.modes)

    def _modes_of(self, site: Site) -> tuple[str, ...]:
        """The modes of one site, in :attr:`modes` order."""
        if not self.spinful:
            return (mode_name(site),)
        return tuple(mode_name(site, spin) for spin in SPIN_LABELS)

    # -- named constructions ----------------------------------------------
    @classmethod
    def chain(
        cls,
        n_sites: int,
        *,
        spinful: bool,
        hopping: Hopping,
        closed: bool = False,
        flux: float = 0.0,
        interaction: Scalar = 0.0,
        **parameters,
    ) -> Hubbard:
        """A one-dimensional wire of the sites ``1, ..., n_sites``, open or closed.

        The sites are the integers from one, so a lead attaches by index --
        ``Lead(..., coupling={1: g})`` at one end and ``{n_sites: g}`` at the
        other, or any number of leads at any sites. The bonds join ``k`` to
        ``k + 1``, and ``closed`` adds ``(n_sites, 1)``, which makes a ring.
        ``interaction`` here is *nearest neighbour*, unlike the scalar accepted
        by the constructor, because on a wire that is what a single number
        almost always means.

        A closed wire can be threaded by a flux. Every bond then carries
        ``t e^{i flux / n_sites}``, so the product of ``t_ij`` round the bonds
        ``(1, 2), ..., (n_sites, 1)`` is ``t^n e^{i flux}``. The Peierls phase of
        a charge ``q`` on ``t_ij d^dag_i d_j`` is ``q / hbar`` times the line
        integral of ``A`` from site ``j`` to site ``i``. Summed round those bonds
        for an electron, ``q = -|e|``, it is

            flux = 2 pi Phi_B / (h / |e|),

        with the magnetic flux ``Phi_B`` counted along the normal for which
        ``1 -> 2 -> ... -> n_sites`` runs counterclockwise. A uniform ring with a
        real ``t`` has the one-electron levels
        ``eps + 2 t cos((2 pi m + flux) / n_sites)``, ``m = 0, ..., n_sites - 1``.

        Spreading the phase evenly over the bonds is a gauge choice, invisible
        to a lead that touches one site. A lead touching several sites closes a
        smaller loop with an arc of the ring, and the even spread threads that
        loop with ``flux`` times the arc's share of the bonds; write the hopping
        directly when the geometry puts the flux elsewhere.

        Parameters
        ----------
        n_sites
            How many sites: at least one, and at least three when closed.
        spinful
            As for the constructor: one spin-degenerate orbital per site, or
            one spinless level.
        hopping
            The amplitude ``t`` on every bond: a scalar, or when spinful a
            ``2 x 2`` matrix, as for the constructor.
        closed
            Whether the bond ``(n_sites, 1)`` closes the wire into a ring.
        flux
            The phase threading a closed wire, in radians: ``2 pi`` is one flux
            quantum ``h / |e|``.
        interaction
            The uniform nearest-neighbour density-density term, on every bond.

        Returns
        -------
        Hubbard
            With the wire's sites and bonds filled in.

        Raises
        ------
        ValueError
            On a closed wire of fewer than three sites, whose closing bond would
            repeat an opening one or join a site to itself; and on a flux
            through an open wire, which encloses nothing, so the phase would be
            a gauge choice with no effect.
        """
        if closed and n_sites < 3:
            raise ValueError(
                f"a closed wire needs at least three sites, got {n_sites}; on "
                "fewer the closing bond repeats an opening one or joins a site "
                "to itself"
            )
        if flux != 0.0 and not closed:
            raise ValueError(
                "a flux needs a closed wire; an open one encloses nothing, so "
                "the phase would be a gauge choice with no effect"
            )
        sites = tuple(range(1, n_sites + 1))
        bonds = list(zip(sites, sites[1:]))
        if closed:
            bonds.append((sites[-1], sites[0]))
        amplitude = hopping if flux == 0.0 else hopping * np.exp(1j * flux / n_sites)
        return cls(
            sites=sites,
            spinful=spinful,
            hopping={bond: amplitude for bond in bonds},
            interaction={bond: interaction for bond in bonds} if interaction else 0.0,
            **parameters,
        )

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
        energies = _per_site(self.energy, sites, "energy")
        fields = _per_site_field(self.zeeman, sites)
        h = np.zeros((len(modes), len(modes)), dtype=complex)
        for site in sites:
            for mode in self._modes_of(site):
                h[index[mode], index[mode]] += energies[site]
            if not self.spinful:
                continue
            up, down = (index[mode] for mode in self._modes_of(site))
            bx, by, bz = fields[site]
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
            for site, value in _per_site(self.charging, sites, "charging").items():
                if value != 0.0:
                    up, down = self._modes_of(site)
                    add(up, down, value)
        for (first, second), strength in self._interaction_pairs().items():
            for p in self._modes_of(first):
                for q in self._modes_of(second):
                    add(p, q, strength)
        return terms

    def _hopping_block(
        self, first: Site, second: Site, amplitude: Hopping
    ) -> np.ndarray:
        """The bond's block over the two sites' modes, from a scalar or a matrix."""
        value = np.asarray(amplitude, dtype=complex)
        if not np.all(np.isfinite(value)):
            raise ValueError(f"hopping {(first, second)} is not finite")
        size = 2 if self.spinful else 1
        if value.ndim == 0:
            return complex(value) * np.eye(size)
        if value.shape != (size, size) or not self.spinful:
            raise ValueError(
                f"hopping {(first, second)} is a matrix of shape {value.shape}; "
                "a spinful model takes a scalar or a 2 x 2 matrix over its "
                "spins, and a spinless one a scalar"
            )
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

        Raises
        ------
        ValueError
            If ``space`` has other modes than :attr:`modes`.
        """
        if space is None:
            space = self.space()
        if tuple(space.modes) != self.modes:
            raise ValueError(
                f"the space has modes {list(space.modes)}, and this model "
                f"{list(self.modes)}"
            )
        return terms_operator(space, self.one_body(), self.two_body())

    def _interaction_pairs(self) -> dict[Pair, float]:
        """``{(i, j): V_ij}`` over the pairs with a nonzero interaction."""
        sites = tuple(self.sites)
        if isinstance(self.interaction, Mapping):
            strengths = {
                pair: _real(value, f"interaction {pair}")
                for pair, value in self.interaction.items()
            }
            return {pair: value for pair, value in strengths.items() if value != 0.0}
        strength = _real(self.interaction, "interaction")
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
        energies = _per_site(self.energy, tuple(self.sites), "energy")
        return replace(
            self,
            energy={site: value - gate for site, value in energies.items()},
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


def dark_mode_number(
    space: FockSpace,
    coupling: Mapping[Site, complex],
    *,
    spinful: bool,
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
        Site to that lead's amplitude.
    spinful
        Whether the space's modes are ``"<site>.up"`` and ``"<site>.dn"``,
        summed over, or the bare site names.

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

    labels = SPIN_LABELS if spinful else (None,)
    total = space.zero
    for spin in labels:
        dark = (
            -second * space.c(mode_name(sites[0], spin))
            + first * space.c(mode_name(sites[1], spin))
        ) * (1.0 / norm)
        total = total + dark.dag() * dark
    return total
