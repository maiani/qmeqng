"""Small systems the physics tests share.

Deliberately built through the public API, so that a test which fails tells you
something about the library and not about the test's own scaffolding. The
non-interacting ones are the ones the exact reference in ``qmeqng.negf`` can
grade; the interacting ones exercise blockade and pair tunnelling, where that
reference stops. Some of the interacting ones are nonetheless graded from
outside, by published closed forms rather than by a solver -- see
``test_analytic_oracles.py``, and :func:`spin_valve` and :func:`anderson_dot`
below, which exist for exactly that.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np

from qmeqng.fockspace import FockSpace
from qmeqng.system import Channel, DegenerateSubspaceWarning, System


@dataclass(frozen=True)
class Noninteracting:
    """A dot with no interaction, so the exact reference applies to it.

    Holds both the many-body and single-particle descriptions of the *same*
    Hamiltonian, because the exact reference takes the single-particle one.
    """

    space: FockSpace
    hamiltonian: object
    single_particle: np.ndarray
    coupling: np.ndarray  # (n_channels, n_modes)
    mu: np.ndarray
    temperature: np.ndarray

    def at(self, scale: float) -> System:
        """The system with every tunnel amplitude scaled by ``sqrt(scale)``."""
        amplitudes = np.sqrt(scale) * self.coupling
        channels = [
            Channel(
                f"c{index}",
                mu=float(self.mu[index]),
                temperature=float(self.temperature[index]),
                coupling={
                    mode: amplitudes[index, position]
                    for position, mode in enumerate(self.space.modes)
                    if amplitudes[index, position] != 0.0
                },
            )
            for index in range(amplitudes.shape[0])
        ]
        return System.from_hamiltonian(self.space, self.hamiltonian, channels)

    def couplings_at(self, scale: float) -> np.ndarray:
        return np.sqrt(scale) * self.coupling


def _quadratic(space: FockSpace, single_particle: np.ndarray):
    """The many-body operator of a single-particle matrix ``h_ij``."""
    modes = list(space.modes)
    return sum(
        (
            single_particle[i, j]
            * (space.n(modes[i]) if i == j else space.transfer(modes[i], modes[j]))
            for i in range(len(modes))
            for j in range(len(modes))
        ),
        0.0 * space.n(modes[0]),
    )


def _lead_temperatures(temperature) -> np.ndarray:
    """One value per lead, from a scalar or an explicit pair.

    A pair makes the system thermally biased, which is what selects
    :mod:`qmeqng.rtd.unequal_integrals` over the equal-temperature closed forms.
    """
    values = np.atleast_1d(np.asarray(temperature, dtype=float))
    if values.size == 1:
        return np.array([float(values[0])] * 2)
    if values.size != 2:
        raise ValueError("two leads, so one or two temperatures")
    return values


def single_level(*, bias: float = 1.2, temperature=0.5) -> Noninteracting:
    """One spinless level: no coherences at all, so it isolates ``W^(2)_dd``."""
    space = FockSpace(["a"])
    energy = 0.25
    return Noninteracting(
        space=space,
        hamiltonian=energy * space.n("a"),
        single_particle=np.array([[energy + 0j]]),
        coupling=np.array([[0.8], [0.6]], dtype=complex),
        mu=np.array([0.5 * bias, -0.5 * bias]),
        temperature=_lead_temperatures(temperature),
    )


def two_levels(
    *, phases: bool = False, bias: float = 1.2, temperature=0.5
) -> Noninteracting:
    """Two hybridised spinless levels: one coherence pair, and with ``phases``
    a flux, which is what makes ``Im A`` nonzero and the pole expansion matter."""
    space = FockSpace(["a", "b"])
    energies = np.array([0.35, -0.22])
    hop = 0.18 + (0.11j if phases else 0.0)
    coupling = np.array([[0.9, 0.35], [0.4, 1.0]], dtype=complex)
    if phases:
        coupling[0, 1] *= np.exp(0.7j)
        coupling[1, 0] *= np.exp(-0.4j)
    hamiltonian = (
        energies[0] * space.n("a")
        + energies[1] * space.n("b")
        + hop * space.transfer("a", "b")
        + np.conj(hop) * space.transfer("b", "a")
    )
    return Noninteracting(
        space=space,
        hamiltonian=hamiltonian,
        single_particle=np.array(
            [[energies[0], hop], [np.conj(hop), energies[1]]], dtype=complex
        ),
        coupling=coupling,
        mu=np.array([0.5 * bias, -0.5 * bias]),
        temperature=_lead_temperatures(temperature),
    )


def degenerate_pair(
    splitting: float = 0.0,
    *,
    phases: bool = False,
    gate: float = 0.15,
    bias: float = 1.2,
    temperature=0.5,
) -> Noninteracting:
    """Two levels split by ``splitting``, both reached by both leads.

    At zero splitting the coherence between them is exactly as slow as a
    population, so the reduction has to keep it as a variable and the
    second-order blocks that feed it are needed at ``Gamma^2``
    [explainer:sec:partial]. In :func:`two_levels` the levels are split by
    0.71 and those blocks are ``Gamma^3`` content instead, which no fitted
    convergence exponent can resolve -- so this is the model that grades them.

    ``phases`` makes the off-diagonal couplings complex. It is not decoration:
    with real ones the vertex product is real, ``Im v`` is ``s A J''`` alone,
    and in this noninteracting model that part cancels, so a kernel that pairs
    a diagram with its index-inverted partner wrongly
    [explainer:eq:inversionpartner] still gives the right answer. The phase is
    what makes that error observable. Dropping ``J''`` itself is graded by
    ``test_a_real_gauge_keeps_the_second_order_shift_of_the_coherences``, on an
    interacting doublet.

    ``gate`` moves the degenerate pair off the particle-hole symmetric point.
    At ``gate = 0`` the *current* is insensitive to the pairing error above --
    only the noise and the basis-independence check see it -- so the default is
    nonzero and the current grades it too.

    The two rows are deliberately not proportional, or the antisymmetric
    combination is a dark state and the stationary state is not unique.
    """
    space = FockSpace(["a", "b"])
    energies = gate + np.array([+0.5 * splitting, -0.5 * splitting])
    coupling = np.array([[0.9, 0.35], [0.4, 1.0]], dtype=complex)
    if phases:
        coupling[0, 1] *= np.exp(0.7j)
        coupling[1, 0] *= np.exp(-0.4j)
    return Noninteracting(
        space=space,
        hamiltonian=energies[0] * space.n("a") + energies[1] * space.n("b"),
        single_particle=np.diag(energies).astype(complex),
        coupling=coupling,
        mu=np.array([0.5 * bias, -0.5 * bias]),
        temperature=_lead_temperatures(temperature),
    )


def rotate_modes(
    model: Noninteracting,
    angle: float,
    phase: float,
) -> Noninteracting:
    """The same dot in a rotated single-particle basis.

    A unitary on the modes sends ``h -> U^dag h U`` and ``t -> t U``. Within a
    *degenerate* subspace it leaves the Hamiltonian alone entirely, so it is a
    relabelling and no observable may move -- which makes it a check on the
    coherence blocks that needs no reference solver.
    """
    cos, sin = np.cos(angle), np.sin(angle)
    unitary = np.array(
        [
            [cos, -sin * np.exp(1j * phase)],
            [sin * np.exp(-1j * phase), cos],
        ],
        dtype=complex,
    )
    single_particle = unitary.conj().T @ model.single_particle @ unitary
    return replace(
        model,
        hamiltonian=_quadratic(model.space, single_particle),
        single_particle=single_particle,
        coupling=model.coupling @ unitary,
    )


def time_reversed(model: Noninteracting) -> Noninteracting:
    """The same dot with every amplitude conjugated, which is ``B -> -B``.

    Conjugating the single-particle Hamiltonian and the tunnel amplitudes
    together is the antiunitary operation rather than a gauge choice: it leaves
    the spectrum and every ``|M|^2`` alone, so only a quantity that resolves the
    *sign* of a closed loop's phase can tell the two devices apart. The
    Hamiltonian is rebuilt from the conjugated single-particle matrix rather
    than conjugated in the Fock basis, so the statement does not rest on that
    basis being real.
    """
    single_particle = np.conj(model.single_particle)
    return replace(
        model,
        hamiltonian=_quadratic(model.space, single_particle),
        single_particle=single_particle,
        coupling=np.conj(model.coupling),
    )


def three_leads(
    *,
    phases: bool = True,
    temperature=(0.40, 0.65, 0.95),
) -> Noninteracting:
    """Two levels, three leads, three temperatures, complex amplitudes.

    Two leads cannot exercise the ordered line pairs. A four-vertex diagram's
    two lines carry independent channels, and the unequal-temperature map is
    *not* symmetric under exchanging them once ``T_1 != T_2``: line 1 supplies
    the outer resolvents and line 2 the inner half-line integral. With two leads
    every pair is one of ``(a,a)``, ``(a,b)``, ``(b,a)``, ``(b,b)`` and the two
    mixed ones are each other's mirror; with three, the pair ``(T_0, T_2)``
    appears against ``(T_1, T_2)`` as well, so a map that had the two lines the
    wrong way round could no longer be absorbed into a relabelling.

    Three leads are also what makes the current odd in the flux, so this is the
    fixture that would see a conjugation error as well.
    """
    space = FockSpace(["a", "b"])
    energies = np.array([0.35, -0.22])
    hop = 0.18 + (0.11j if phases else 0.0)
    coupling = np.array([[0.9, 0.35], [0.4, 1.0], [0.55, 0.7]], dtype=complex)
    if phases:
        coupling[0, 1] *= np.exp(0.7j)
        coupling[1, 0] *= np.exp(-0.4j)
        coupling[2, 1] *= np.exp(1.3j)
    hamiltonian = (
        energies[0] * space.n("a")
        + energies[1] * space.n("b")
        + hop * space.transfer("a", "b")
        + np.conj(hop) * space.transfer("b", "a")
    )
    values = np.asarray(temperature, dtype=float)
    if values.size == 1:
        values = np.repeat(values, 3)
    if values.size != 3:
        raise ValueError("three leads, so one or three temperatures")
    return Noninteracting(
        space=space,
        hamiltonian=hamiltonian,
        single_particle=np.array(
            [[energies[0], hop], [np.conj(hop), energies[1]]], dtype=complex
        ),
        coupling=coupling,
        mu=np.array([0.6, -0.6, 0.15]),
        temperature=values,
    )


def interacting_dot(
    *, bias: float = 0.6, temperature: float = 0.05, scale: float = 1.0
) -> System:
    """A spinful interacting orbital: Coulomb blockade with real cotunnelling."""
    space = FockSpace(["up", "dn"])
    hamiltonian = (
        -0.4 * (space.n("up") + space.n("dn"))
        + 0.03 * (space.n("up") - space.n("dn"))
        + 1.6 * space.n("up") * space.n("dn")
    )
    amplitude = np.sqrt(scale)
    channels = [
        Channel(
            f"{lead}.{spin}",
            mu=+0.5 * bias if lead == "L" else -0.5 * bias,
            temperature=temperature,
            coupling={spin: amplitude * (0.11 if lead == "L" else 0.09)},
        )
        for lead in ("L", "R")
        for spin in ("up", "dn")
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


def serial_double_dot(
    *,
    gamma_left: float = 0.5,
    gamma_right: float = 0.5,
    hopping: float = 0.5,
    detuning: float = 0.0,
    charging: float = 1.0e3,
    bias: float = 100.0,
    temperature: float = 0.05,
) -> System:
    """Two spinless dots in series, in the regime where the current is known.

    Source couples to ``a`` only and drain to ``b`` only, ``charging`` forbids
    double occupation, and ``bias`` saturates both Fermi functions. Stoof and
    Nazarov's Eq. (8) is then exact, which makes this the one Lindblad system
    here graded by an analytic result from outside both this package and QmeQ.

    Note the coupling convention: a channel amplitude ``c`` is a rate
    ``Gamma = c ** 2`` here, where QmeQ's ``tleads`` entry for the same rate
    would be ``sqrt(Gamma / 2 pi)``.
    """
    space = FockSpace(["a", "b"])
    hamiltonian = (
        detuning / 2 * space.n("a")
        - detuning / 2 * space.n("b")
        + hopping * space.transfer("a", "b")
        + hopping * space.transfer("b", "a")
        + charging * space.n("a") * space.n("b")
    )
    channels = [
        Channel(
            "L",
            mu=+0.5 * bias,
            temperature=temperature,
            coupling={"a": np.sqrt(gamma_left)},
        ),
        Channel(
            "R",
            mu=-0.5 * bias,
            temperature=temperature,
            coupling={"b": np.sqrt(gamma_right)},
        ),
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


SPIN_SPACE = FockSpace(["up", "dn"])


def spin_operators() -> tuple[object, object]:
    """``S_y`` and ``S_z`` on :data:`SPIN_SPACE`, in the standard convention.

    ``S_y = (sigma_y)/2`` and ``S_z = (sigma_z)/2`` with ``sigma`` the Pauli
    matrices in the ``(up, dn)`` basis, so ``<S_y> = -Im rho_{up,dn}`` and
    ``<S_z> = (rho_{up,up} - rho_{dn,dn}) / 2``. The sign of ``S_y`` is the
    whole content of the convention and is written out here because the
    opposite one also reproduces ``|S|`` and fails only the *sign* of the
    precession angle in :func:`spin_valve`.
    """
    spin_y = -0.5j * SPIN_SPACE.transfer("up", "dn") + 0.5j * SPIN_SPACE.transfer(
        "dn", "up"
    )
    spin_z = 0.5 * (SPIN_SPACE.n("up") - SPIN_SPACE.n("dn"))
    return spin_y, spin_z


def spin_valve(
    *,
    level: float,
    charging: float,
    angle: float,
    polarisation: float = 1.0,
    temperature: float = 1.0,
    bias: float = 1.0e-4,
    gamma: float = 1.0e-3,
) -> System:
    """One spin-degenerate interacting level between two ferromagnets.

    The model of [KonigMartinek2003]: ``H_dot = level * (n_up + n_dn)
    + charging * n_up n_dn`` with the two leads magnetised along directions
    enclosing ``angle``. Quantising the dot spin along ``(n_R x n_L)`` puts the
    magnetisations in the ``x-y`` plane at azimuth ``+-angle/2``, which is
    [KonigMartinek2003, Eq. (1)]:

        H_T,L = (t / sqrt 2) sum_k (e^{i angle/4} a^dag_Lk c_up
                                    + e^{-i angle/4} a^dag_Lk c_dn + h.c.)

    and ``H_T,R`` the same with ``angle -> -angle``. This package's coupling
    entry is the coefficient of ``d^dag`` rather than of the lead operator
    (``qmeqng.system``), so it is the **conjugate** of the factor written
    above; getting that backwards maps the model to its time reverse, which
    reverses the accumulated spin while leaving the precession *angle* alone.
    The loop phase of the four amplitudes is
    ``angle`` itself, which is why this is an Aharonov--Bohm interferometer
    with the flux replaced by the magnetisation angle.

    ``polarisation`` is ``p = (N_maj - N_min) / (N_maj + N_min)``. At ``p = 1``
    the leads are half metallic and each carries one channel; below 1 each lead
    carries a majority and a minority channel, coupled to the two orthogonal
    spin directions of that lead. Note that ``p = 1`` at ``angle = 0`` has a
    dark state -- both leads then talk to the same spin direction and the
    orthogonal one is decoupled -- so a stationary state exists only at a
    finite angle there.
    """
    space = SPIN_SPACE
    hamiltonian = level * (space.n("up") + space.n("dn")) + charging * space.n(
        "up"
    ) * space.n("dn")
    channels = []
    for lead, orientation in (("L", +1.0), ("R", -1.0)):
        quarter = orientation * angle / 4.0
        for band, weight, parity in (
            ("maj", 1.0 + polarisation, +1.0),
            ("min", 1.0 - polarisation, -1.0),
        ):
            if weight == 0.0:
                continue
            amplitude = np.sqrt(0.5 * gamma * weight)
            channels.append(
                Channel(
                    f"{lead}.{band}",
                    mu=(+0.5 * bias if lead == "L" else -0.5 * bias),
                    temperature=temperature,
                    coupling={
                        "up": amplitude * np.exp(-1j * quarter),
                        "dn": parity * amplitude * np.exp(+1j * quarter),
                    },
                )
            )
    with warnings.catch_warnings():
        # The one-electron sector is exactly degenerate by construction; the
        # coherence between its two states is the observable here, so the
        # basis-dependence warning is the expected state of affairs.
        warnings.simplefilter("ignore", DegenerateSubspaceWarning)
        return System.from_hamiltonian(space, hamiltonian, channels)


def anderson_dot(
    *,
    level: float = -1.5,
    splitting: float = 0.0,
    charging: float = 4.0,
    bias: float = 1.0,
    temperature: float = 0.1,
    gamma: float = 1.0e-3,
) -> System:
    """One spinful interacting orbital, with an optional Zeeman splitting.

    ``eps_dn = level`` and ``eps_up = level + splitting``, charging
    ``charging``, both leads coupled equally to both spins with
    ``Gamma_L = Gamma_R = gamma / 2``, and the bias applied symmetrically.
    Deep in a Coulomb valley this is the model the weak-cotunnelling oracle of
    [SukhorukovBurkardLoss2001] is written for; at ``splitting > 0`` it is the
    spin-flip cotunnelling model of [ThielmannEtAl2005].
    """
    space = SPIN_SPACE
    hamiltonian = (
        (level + splitting) * space.n("up")
        + level * space.n("dn")
        + charging * space.n("up") * space.n("dn")
    )
    amplitude = np.sqrt(0.5 * gamma)
    channels = [
        Channel(
            f"{lead}.{spin}",
            mu=(+0.5 * bias if lead == "L" else -0.5 * bias),
            temperature=temperature,
            coupling={spin: amplitude},
        )
        for lead in ("L", "R")
        for spin in ("up", "dn")
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DegenerateSubspaceWarning)
        return System.from_hamiltonian(space, hamiltonian, channels)


def valley_doublet(
    *, level: float, splitting: float, scale: float = 1.0, basis_angle: float = 0.0
) -> System:
    """A singly occupied, nearly degenerate doublet in a Coulomb valley.

    ``U = 1``, ``T = 0.05`` and a small bias, so the first-order escape rates
    are exponentially small while the two leads' polarizations are tilted in
    opposite directions about the splitting axis. The first-order kernel then
    still acts on the doublet coherence through its principal-value field, of
    order ``Gamma``, and at the particle--hole point ``level = -1/2``, where
    that field vanishes, cotunneling does. Splittings below either scale are
    where eliminating the coherence fails while the escape rates call it safe.

    ``basis_angle`` rotates the amplitudes inside the doublet. At ``splitting =
    0`` that only relabels the degenerate states, so no current may move.
    """
    space = FockSpace(["a", "b"])
    hamiltonian = (
        (level + 0.5 * splitting) * space.n("a")
        + (level - 0.5 * splitting) * space.n("b")
        + 1.0 * space.n("a") * space.n("b")
    )
    amplitude = np.sqrt(scale)
    bias = 0.004
    cos, sin = np.cos(basis_angle), np.sin(basis_angle)
    channels = [
        Channel(
            f"{lead}{index}",
            mu=(+0.5 * bias if lead == "L" else -0.5 * bias),
            temperature=0.05,
            coupling={
                "a": amplitude * (cos * a - sin * sign * b),
                "b": amplitude * (sin * a + cos * sign * b),
            },
        )
        for lead, sign in (("L", 1.0), ("R", -1.0))
        for index, (a, b) in enumerate(((0.09, 0.035), (0.02, 0.05)))
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


def quasi_degenerate(
    *, splitting: float, scale: float = 1.0, phases: bool = False
) -> System:
    """Two nearly degenerate one-electron states, coupled to both leads.

    The regime where eliminating a coherence with a bare resolvent diverges and
    retaining it does not, so it is what the partial reduction is for.

    ``phases`` makes one coupling complex. With real couplings the vertex
    product is real, and a kernel that mishandles the conjugate partner can
    still leave the *state* Hermitian -- the defect hides. A phase is what
    exposes it downstream.
    """
    space = FockSpace(["a", "b"])
    hamiltonian = (
        (0.5 * splitting) * space.n("a")
        - (0.5 * splitting) * space.n("b")
        + 4.0 * space.n("a") * space.n("b")
    )
    amplitude = np.sqrt(scale)
    channels = [
        Channel(
            "L",
            mu=+0.4,
            temperature=0.02,
            coupling={"a": amplitude * 0.04, "b": amplitude * 0.04},
        ),
        Channel(
            "R",
            mu=-0.4,
            temperature=0.02,
            coupling={
                "a": amplitude * 0.04,
                "b": (-0.6j if phases else -1.0) * amplitude * 0.04,
            },
        ),
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


def double_dot(
    *,
    gate: float = 0.2625,
    bias: float = 0.08,
    thermal_bias: float = 0.0,
    scale: float = 0.5,
) -> tuple[System, list]:
    """The two-orbital spinful dot with a flux, as the high-level API says it.

    Returns the system and its leads, because the counters are derived from the
    leads. Parameters are the ``noncollinear`` device of the inherited fixture,
    which is the one with a genuine tunnel phase in both leads -- the case where
    ``Im A`` is nonzero and the pole expansion earns its cost.
    """
    import qmeqng as ng

    magnitude = 0.15
    dot = ng.Hubbard(
        sites=("1", "2"),
        spinful=True,
        energy={"1": 0.1, "2": -0.1},
        hopping={("1", "2"): magnitude},
        charging=1.0,
        interaction=0.6,
        zeeman={"1": 0.09, "2": (0.06, 0.0, 0.07)},
    ).gated(gate)
    amplitude = np.sqrt(scale)
    leads = ng.biased(
        [
            ng.Lead(
                "L",
                mu=0.0,
                temperature=0.05,
                coupling={
                    "1": amplitude * 0.09 * np.exp(0.29j),
                    "2": amplitude * 0.0325,
                },
                spinful=True,
            ),
            ng.Lead(
                "R",
                mu=0.0,
                temperature=0.05,
                coupling={
                    "1": amplitude * 0.0325 * np.exp(-0.41j),
                    "2": amplitude * 0.09,
                },
                spinful=True,
            ),
        ],
        bias=bias,
        thermal_bias=thermal_bias,
    )
    return dot.wire(leads).system(), leads


def from_reference_row(row, devices) -> tuple[System, dict, float]:
    """Rebuild the system of one vendored reference row.

    Returns the system, the drain coupling vector (for the dark-mode operator),
    and the amplitude scale. The device parameters are magnitudes plus a flux,
    which is the form the benchmark stated them in; the flux enters as the phase
    of the first orbital's amplitude, so a closed loop of the four couplings
    carries it and no gauge choice can remove it.

    The benchmark states the flux as the oriented invariant of the loop
    ``alpha -> 1 -> 2 -> alpha``, which in this package's amplitude convention
    is ``arg(g_1 conj(t_c) conj(g_2))``. With a real inter-dot hopping that is
    ``arg(g_1)``, so putting the whole phase on the first orbital realises the
    stated flux directly. Putting it on the second instead would realise the
    conjugate loop and describe the time-reversed device.
    """
    import math

    import qmeqng as ng

    device = devices[row["device"]]

    def coupling(magnitudes, flux):
        return [
            magnitudes[0] * complex(math.cos(flux), math.sin(flux)),
            complex(magnitudes[1]),
        ]

    left = coupling(device["gL_magnitudes"], device["flux_L"])
    right = coupling(device["gR_magnitudes"], device["flux_R"])
    dot = ng.Hubbard(
        sites=("1", "2"),
        spinful=True,
        energy={"1": device["epsilon1"], "2": device["epsilon2"]},
        hopping={("1", "2"): device["tc_magnitude"]},
        charging={"1": device["U"][0], "2": device["U"][1]},
        interaction=device["U12"],
        zeeman={"1": tuple(device["B1"]), "2": tuple(device["B2"])},
    ).gated(row["gate"])
    scale = math.sqrt(row["coupling_scale"])
    leads = ng.biased(
        [
            ng.Lead(
                "L",
                mu=0.0,
                temperature=device["temperature"],
                coupling={"1": scale * left[0], "2": scale * left[1]},
                spinful=True,
            ),
            ng.Lead(
                "R",
                mu=0.0,
                temperature=device["temperature"],
                coupling={"1": scale * right[0], "2": scale * right[1]},
                spinful=True,
            ),
        ],
        bias=row["bias"],
        thermal_bias=row["thermal_bias"],
    )
    return dot.wire(leads).system(), dot, {"1": scale * right[0], "2": scale * right[1]}


REFERENCE_COUNTERS = {
    "I_L": {"L.up": 1.0, "L.dn": 1.0},
    "I_R": {"R.up": 1.0, "R.dn": 1.0},
    "I_L_spin": {"L.up": 0.5, "L.dn": -0.5},
    "I_R_spin": {"R.up": 0.5, "R.dn": -0.5},
}


def observables_of(result, system, dot, drain_coupling) -> dict[str, float]:
    """The twelve reference columns, from a solved result."""
    import qmeqng as ng

    dark = ng.dark_mode_number(dot.space(), drain_coupling, spinful=True)
    noise = result.noise
    return {
        "I_L": result.current["I_L"],
        "I_R": result.current["I_R"],
        "I_L_spin": result.current["I_L_spin"],
        "I_R_spin": result.current["I_R_spin"],
        "N": float(np.real(np.sum(system.charges * result.populations))),
        "N_D": result.expectation(dark),
        "S_L": noise[("I_L", "I_L")],
        "S_R": noise[("I_R", "I_R")],
        "S_LR": noise[("I_L", "I_R")],
        "S_L_spin": noise[("I_L_spin", "I_L_spin")],
        "S_R_spin": noise[("I_R_spin", "I_R_spin")],
        "S_LR_spin": noise[("I_L_spin", "I_R_spin")],
    }


def spin_blockade(bias: float = 0.6) -> System:
    """A spinful double dot in Pauli spin blockade, one orbital per lead.

    Several relaxation eigenvalues lie close to zero, and the Zeeman fields on
    the two orbitals are not collinear. The parameters are the
    ``psb_noncollinear`` device of the dqd-transport benchmark.
    """
    import qmeqng as ng

    dot = ng.Hubbard(
        sites=("1", "2"),
        spinful=True,
        energy={"1": 0.0, "2": -1.0},
        hopping={("1", "2"): 0.02},
        charging={"1": 3.0, "2": 2.0},
        interaction=1.0,
        zeeman={"1": (0.003, 0.0, 0.0), "2": (0.0, 0.0, 0.003)},
    ).gated(1.0)
    leads = ng.biased(
        [
            ng.Lead("L", mu=0.0, temperature=0.01, coupling={"1": 0.03}, spinful=True),
            ng.Lead("R", mu=0.0, temperature=0.01, coupling={"2": 0.03}, spinful=True),
        ],
        bias=bias,
        thermal_bias=0.0,
    )
    return dot.wire(leads).system()
