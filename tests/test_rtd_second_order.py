"""The four-vertex block: structure, and that its parameters are convergence
parameters rather than conventions.

The correctness of the *value* is graded against the exact non-interacting
reference in ``test_negf_orders.py``; what is checked here is everything that
can be checked without an external reference.
"""

from __future__ import annotations

import functools
from unittest.mock import patch

import numpy as np
import pytest

from qmeqng.kernel import PairBasis
from qmeqng.rtd import second_order
from qmeqng.rtd.second_order import second_order_kernel
from qmeqng import reduce
from qmeqng.methods import RTD, solve
from qmeqng.system import Channel, System

from systems import interacting_dot, quasi_degenerate, two_levels


@pytest.fixture(params=[False, True], ids=["real", "phases"])
def system(request) -> System:
    return two_levels(phases=request.param).at(0.4)


@pytest.fixture
def kernel(system):
    return second_order_kernel(system, PairBasis.from_charges(system.charges))


@pytest.fixture
def retained_kernel():
    """The same kernel with the degenerate coherences kept, and with phases.

    The population-only fixture above cannot see the coherence blocks at all,
    which is how a defect confined to them survived the structural tests. The
    invariants that still hold once they are filled are checked against this.
    """
    system = quasi_degenerate(splitting=0.0, scale=0.05, phases=True)
    basis = PairBasis.from_charges(system.charges)
    return second_order_kernel(
        system,
        basis,
        retained=np.arange(basis.n_populations, basis.size),
    )


def test_the_retained_kernel_actually_fills_the_coherence_blocks(retained_kernel):
    """Otherwise the invariants below would be vacuous."""
    coherences = retained_kernel.basis.coherences
    assert np.abs(retained_kernel.total[coherences, :]).max() > 0.0
    assert np.abs(retained_kernel.total[:, coherences]).max() > 0.0


def test_every_column_still_sums_to_zero_with_coherences(retained_kernel):
    """Trace preservation is not a population-block property."""
    trace = np.zeros(retained_kernel.basis.size)
    trace[retained_kernel.basis.populations] = 1.0
    scale = np.abs(retained_kernel.total).max()
    assert np.abs(trace @ retained_kernel.total).max() < 1e-12 * scale


def test_the_derivative_still_preserves_the_trace_with_coherences(retained_kernel):
    trace = np.zeros(retained_kernel.basis.size)
    trace[retained_kernel.basis.populations] = 1.0
    scale = max(np.abs(retained_kernel.total_derivative).max(), 1e-300)
    assert np.abs(trace @ retained_kernel.total_derivative).max() < 1e-12 * scale


def test_every_column_sums_to_zero(system, kernel):
    """The four-partner insertion makes this an identity
    [explainer:eq:fourpartners]; it is the cheapest test of a missing diagram."""
    trace = np.zeros(kernel.basis.size)
    trace[kernel.basis.populations] = 1.0
    scale = np.abs(kernel.total).max()
    assert np.abs(trace @ kernel.total).max() < 1e-12 * scale


def test_the_block_is_real(kernel):
    """A diagram enters as twice a real part, so an imaginary residue means the
    conjugate partner was not paired correctly.

    Population block only. At a coherence entry the partner lands on a
    *different* element, so those blocks are genuinely complex and the
    corresponding statement there is Hermiticity, not reality --
    ``test_retained_coherences_preserve_hermiticity``.
    """
    assert np.abs(np.imag(kernel.total)).max() == 0.0


def test_the_laplace_derivative_is_purely_imaginary(kernel):
    """Structural: a real part means ``d/dz`` was taken where the kernel wants
    ``-i d/dz``."""
    assert np.abs(np.real(kernel.total_derivative)).max() == 0.0


def test_the_derivative_also_preserves_the_trace(kernel):
    trace = np.zeros(kernel.basis.size)
    trace[kernel.basis.populations] = 1.0
    scale = max(np.abs(kernel.total_derivative).max(), 1e-300)
    assert np.abs(trace @ kernel.total_derivative).max() < 1e-12 * scale


def test_only_the_population_block_is_filled(kernel):
    """``Sigma_dn`` and ``Sigma_nd`` are needed at two vertices only, and
    ``Sigma_nn`` starts at ``Gamma^3`` [explainer:eq:K2]."""
    coherences = kernel.basis.coherences
    populations = kernel.basis.populations
    assert np.abs(kernel.total[coherences, :]).max() == 0.0
    assert np.abs(kernel.total[:, coherences]).max() == 0.0
    assert np.abs(kernel.total[populations, populations]).max() > 0.0


def test_transfers_reach_two_electrons(kernel):
    """Pair tunnelling is absent from any first-order kernel and present here
    [explainer:eq:processID]."""
    totals = {sum(transfer) for transfer in kernel.transfers()}
    assert max(abs(entry) for entry in totals) == 2


def test_the_amplitude_floor_is_a_convergence_parameter(system):
    """Lowering it must not move the kernel."""
    basis = PairBasis.from_charges(system.charges)
    reference = second_order_kernel(
        system, basis, amplitude_floor=1e-30, counting=False
    ).total
    coarse = second_order_kernel(
        system, basis, amplitude_floor=1e-20, counting=False
    ).total
    scale = np.abs(reference).max()
    assert np.abs(coarse - reference).max() < 1e-10 * scale


def test_the_ladder_length_is_a_convergence_parameter_at_one_temperature(system):
    """``Im J`` is evaluated by the ladder sum of [explainer:eq:Qsum] whenever
    it is wanted at all -- including at one temperature, where a flux or
    counting asks for it. Its truncation is branch odd and cancels between
    branch partners, so a thirty-two-fold change in the sum length must not
    move the assembled kernel. ``tests/test_rtd_unequal.py`` asserts the same
    thing under a thermal bias and states why; this is the equal-temperature
    companion, which the dispatch in ``second_order._evaluate`` made
    reachable."""
    from qmeqng.rtd import unequal_integrals

    basis = PairBasis.from_charges(system.charges)
    reference = second_order_kernel(system, basis, counting=True).total
    short = functools.partial(unequal_integrals.diagram_integrals_with_shift, terms=8)
    with patch(
        "qmeqng.rtd.second_order.unequal_integrals.diagram_integrals_with_shift",
        short,
    ):
        coarse = second_order_kernel(system, basis, counting=True).total
    scale = np.abs(reference).max()
    assert np.abs(coarse - reference).max() < 1e-12 * scale


def test_the_pole_expansion_is_off_the_production_path(system):
    """``pole_integrals`` is kept as the independent evaluation of ``Im J``
    that grades [explainer:eq:imagpart] up to [explainer:eq:polecutoff], not as
    a way to compute a kernel. Nothing may reach it while assembling one, in
    any of the four quadrants."""
    basis = PairBasis.from_charges(system.charges)
    for counting in (False, True):
        with patch(
            "qmeqng.rtd.pole_integrals.imaginary_part",
            side_effect=AssertionError("pole expansion on the production path"),
        ):
            kernel = second_order_kernel(system, basis, counting=counting)
        assert np.all(np.isfinite(kernel.total))


def test_counting_off_gives_the_same_value_and_no_derivative(system):
    basis = PairBasis.from_charges(system.charges)
    counted = second_order_kernel(system, basis, counting=True)
    plain = second_order_kernel(system, basis, counting=False)
    scale = np.abs(counted.total).max()
    assert np.abs(counted.total - plain.total).max() < 1e-12 * scale
    assert np.abs(plain.total_derivative).max() == 0.0
    assert np.abs(counted.total_derivative).max() > 0.0


@pytest.mark.parametrize(("phases", "expected_calls"), [(False, 0), (True, 2)])
def test_only_a_physical_phase_pays_for_the_imaginary_half(
    monkeypatch, phases, expected_calls
):
    """``Im A`` is roundoff for a real Hamiltonian and physics for a flux, and
    it multiplies ``Im J``. With no counting the first case must therefore
    never *form* ``Im J``, not merely not use it -- which is the whole reason
    the equal-temperature closed forms stay on the production path. One call
    per topology when it is physics."""
    from qmeqng.rtd import unequal_integrals

    system = two_levels(phases=phases).at(0.4)
    basis = PairBasis.from_charges(system.charges)

    calls = []
    real_call = unequal_integrals.diagram_integrals

    def spy(*args, **kwargs):
        calls.append(1)
        return real_call(*args, **kwargs)

    monkeypatch.setattr(unequal_integrals, "diagram_integrals", spy)
    second_order_kernel(system, basis, counting=False)
    assert len(calls) == expected_calls


def test_a_roundoff_scale_phase_does_not_change_the_kernel():
    """A tunnel phase of 1e-18 is not physics, and the answer must not move."""
    from qmeqng.fockspace import FockSpace

    space = FockSpace(["a", "b"])

    def build(phase):
        hop = 0.18 + phase * 1j
        hamiltonian = (
            0.35 * space.n("a")
            - 0.22 * space.n("b")
            + hop * space.transfer("a", "b")
            + np.conj(hop) * space.transfer("b", "a")
        )
        return System.from_hamiltonian(
            space,
            hamiltonian,
            [
                Channel(
                    "L",
                    mu=0.6,
                    temperature=0.5,
                    coupling={"a": 0.9 * 0.6, "b": 0.35 * 0.6},
                ),
                Channel(
                    "R",
                    mu=-0.6,
                    temperature=0.5,
                    coupling={"a": 0.4 * 0.6, "b": 1.0 * 0.6},
                ),
            ],
        )

    clean = second_order_kernel(build(0.0), counting=False).total
    noisy = second_order_kernel(build(2e-18), counting=False).total
    scale = np.abs(clean).max()
    assert np.abs(noisy - clean).max() < 1e-12 * scale


def test_unequal_temperatures_take_the_other_integral_path():
    """A thermal bias is assembled, not refused, and by different mathematics.

    The equal-temperature closed forms rest on the Bose identity, which needs a
    shared exponential scale [explainer:sec:dTbreaks];
    :mod:`qmeqng.rtd.unequal_integrals` replaces them. Everything else about the
    assembly is blind to the bias [explainer:sec:dTsafe], so what this asserts
    is that the right module was called and the kernel it produced is a kernel:
    ``tests/test_rtd_unequal.py`` grades the numbers.
    """

    from qmeqng.fockspace import FockSpace

    space = FockSpace(["a"])
    system = System.from_hamiltonian(
        space,
        0.2 * space.n("a"),
        [
            Channel("L", mu=+0.3, temperature=0.09, coupling={"a": 0.2}),
            Channel("R", mu=-0.3, temperature=0.04, coupling={"a": 0.15}),
        ],
    )
    module = "qmeqng.rtd.pole_integrals.imaginary_part"
    with patch(module, side_effect=AssertionError("equal-temperature path")):
        kernel = second_order_kernel(system, counting=False)
    assert np.all(np.isfinite(kernel.total))
    # Trace preservation is structural and holds at any bias, so a path that
    # broke the insertion rather than the integrals would show up here.
    assert np.abs(kernel.total.sum(axis=0)).max() < 1e-12 * np.abs(kernel.total).max()


def test_an_interacting_dot_produces_cotunnelling(monkeypatch):
    """Deep in blockade the second-order block is what carries the current, so
    it must not be numerically empty there."""
    system = interacting_dot(scale=0.25)
    basis = PairBasis.from_charges(system.charges)
    kernel = second_order_kernel(system, basis, counting=False)
    difference = np.abs(system.charges[:, None] - system.charges[None, :])
    elastic = kernel.total[basis.populations, basis.populations]
    assert np.abs(np.asarray(elastic)[difference == 0]).max() > 0.0
    assert np.abs(np.asarray(elastic)[difference == 2]).max() > 0.0, (
        "pair tunnelling should be present"
    )
    assert second_order.AMPLITUDE_FLOOR_SCALE > 0.0


def test_explicit_enumeration_reproduces_the_four_partner_insertion():
    """Bypassing [explainer:eq:fourpartners] is legitimate, and this is why.

    The population block evaluates each family once with the outer branches
    fixed to ``+1`` and fills four kernel entries from the one value, which is
    the four-partner insertion. The coherence-indexed blocks cannot use it --
    the note states it only for population outer labels -- so they enumerate
    the four branch words explicitly instead.

    That substitution is only safe if the two agree, so here they are compared:
    the same kernel assembled both ways. They agree to roundoff, which makes
    the insertion a shortcut rather than an assumption, and means the new
    blocks are not relying on a rule nobody has written down.

    The agreement is a property of the continuum. Flipping ``p_0`` flips the
    diagram's sign and swaps line 0's occupation between ``f`` and ``1 - f``,
    and the two differ by a bare ``1`` whose integral vanishes on a wide band
    (``second_order.line_integrals`` gives the derivation). On a lead with
    finitely many levels it does not, which is why
    ``validation/bruteforce/discrete_second_order.py`` enumerates this block.
    """
    from itertools import product

    from qmeqng.rtd import diagrams

    system = interacting_dot(scale=0.05)
    basis = PairBasis.from_charges(system.charges)
    temperature = float(system.temperature[0])
    floor = second_order.AMPLITUDE_FLOOR_SCALE * temperature**2

    shipped, _ = second_order.population_block(
        system,
        basis,
        counting=False,
        amplitude_floor=floor,
        temperature=temperature,
    )

    # The same block, with every outer-branch word built as its own family and
    # inserted once at its own row, column and sign.
    explicit: dict[tuple[int, ...], np.ndarray] = {}
    rows = []
    for matching in diagrams.perfect_matchings(4):
        if not diagrams.is_irreducible(matching, 4):
            continue
        for branch in product((+1, -1), repeat=4):
            for rest in product((+1, -1), repeat=1):
                family = diagrams._build_family(2, matching, branch, (+1,) + rest)
                for channels in product(range(system.n_channels), repeat=2):
                    built = second_order._rows_for(
                        family,
                        system,
                        channels,
                        system.charge_sectors,
                        floor,
                        float(system.temperature[0]),
                    )
                    if built is not None:
                        rows.append(built)
    values, _ = second_order._evaluate(rows, temperature, counting=False)
    slot = {diagrams.DIRECT: 0, diagrams.EXCHANGE: 1}
    offsets = {diagrams.DIRECT: 0, diagrams.EXCHANGE: 0}
    for topology in (diagrams.DIRECT, diagrams.EXCHANGE):
        block = values[slot[topology]]
        for row in (r for r in rows if r.family.topology == topology):
            start, stop = offsets[topology], offsets[topology] + row.size
            offsets[topology] = stop
            family = row.family
            transfer = [0] * system.n_channels
            for line in range(len(family.matching)):
                transfer[row.channels[line]] += family.line_transfer(
                    line, (family.branch[0], family.branch[-1])
                )
            key = tuple(transfer)
            if key not in explicit:
                explicit[key] = np.zeros((basis.size, basis.size), dtype=complex)
            # `_evaluate` returns the bare diagram value, so the explicit side
            # applies the same pairing the shipped one does.
            second_order._add_value(
                explicit[key],
                row.states[family.row_ket],
                row.states[family.column_ket],
                float(family.branch[-1]) * block[start:stop],
                basis.conjugate_permutation,
            )

    assert set(explicit) == set(shipped)
    scale = max(np.abs(block).max() for block in shipped.values())
    for key, block in shipped.items():
        worst = np.abs(block - explicit[key]).max() / scale
        assert worst < 1e-12, f"transfer {key}: {worst:.2e}"


def test_the_coherence_blocks_leave_the_population_block_alone():
    """No entry is written twice.

    A diagram that ends on a fresh label sums it over the whole charge sector,
    which contains the state the other side is standing on -- and when the two
    coincide the diagram *is* one the population block already built. So the
    coinciding case is dropped at both ends, and the four blocks partition the
    kernel by whether each outer pair is diagonal.
    """
    system = interacting_dot(scale=0.05)
    basis = PairBasis.from_charges(system.charges)
    temperature = float(system.temperature[0])
    blocks, _ = second_order.coherence_blocks(
        system,
        basis,
        counting=False,
        retained=np.arange(basis.n_populations, basis.size),
        amplitude_floor=second_order.AMPLITUDE_FLOOR_SCALE * temperature**2,
        temperature=temperature,
    )
    total = sum(blocks.values())
    populations = basis.populations
    assert np.abs(total[populations, populations]).max() == 0.0
    assert np.abs(total).max() > 0.0


def _hermiticity_residual(kernel) -> float:
    """``max |C K C - K|``, relative to the kernel's own scale.

    ``C`` is the antilinear involution that conjugates and swaps ``(a, b)``
    with ``(b, a)``. A generator that preserves Hermiticity commutes with it.
    """
    mirror = kernel.basis.conjugate_permutation
    mirrored = np.conj(kernel.total[np.ix_(mirror, mirror)])
    scale = max(np.abs(kernel.total).max(), 1e-300)
    return float(np.abs(mirrored - kernel.total).max() / scale)


@pytest.mark.parametrize("splitting", [0.0, 1e-6, 0.3])
def test_retained_coherences_preserve_hermiticity(splitting):
    """``C K C = K``, which ``test_the_block_is_real`` cannot see.

    That test grades the population block, where the index-inverted partner
    lands back on the entry it came from and the pairing is ``2 Re v``. At a
    coherence entry the partner lands on ``(b, a) <- (d, c)`` instead, so
    adding ``2 Re v`` to each of the two entries writes the partner's value
    into the wrong one and discards ``Im v``. Nothing downstream repairs it:
    the reduction inherits the defect and the stationary state comes out
    non-Hermitian, which is what this regression is for.
    """
    system = quasi_degenerate(splitting=splitting, scale=0.05)
    basis = PairBasis.from_charges(system.charges)
    kernel = second_order_kernel(
        system,
        basis,
        counting=False,
        retained=np.arange(basis.n_populations, basis.size),
    )
    assert np.abs(kernel.total[basis.coherences, :]).max() > 0.0
    assert _hermiticity_residual(kernel) < 1e-12


def test_the_population_block_alone_already_preserved_it():
    """The bug above was confined to the coherence blocks; this pins that, so a
    regression in either one is attributed to the right block."""
    system = quasi_degenerate(splitting=0.0, scale=0.05)
    basis = PairBasis.from_charges(system.charges)
    kernel = second_order_kernel(system, basis, counting=False)
    assert _hermiticity_residual(kernel) < 1e-12


def test_a_retained_coherence_leaves_the_state_hermitian():
    """The observable consequence, through the public solver.

    Phased couplings, because with real ones the vertex product is real and a
    mispaired kernel can still deliver a Hermitian state.
    """
    system = quasi_degenerate(splitting=0.0, scale=0.05, phases=True)
    density = solve(
        system, RTD(order=2, coherences=reduce.KEEP), counting=False
    ).density
    assert np.abs(density - density.conj().T).max() < 1e-12
    assert np.abs(np.imag(np.diag(density))).max() < 1e-12


@pytest.mark.parametrize("splitting", [0.5])
def test_keeping_and_eliminating_coherences_converge(splitting):
    """The two reductions must agree once the coherence is fast.

    Eliminating a coherence drops content that is one power of ``Gamma``
    beyond the truncation [explainer:eq:K2], so the discrepancy against
    retaining it is ``O(Gamma^2)`` and must fall quadratically as the coupling
    does. Reducing ``scale`` by twenty therefore has to buy about four hundred.

    This is a consistency check between the reductions rather than a
    regression for any one defect: at these couplings a kernel that mispairs
    the coherence blocks still converges, and it is
    ``test_retained_coherences_preserve_hermiticity`` that catches that.
    """

    def discrepancy(scale):
        system = quasi_degenerate(splitting=splitting, scale=scale, phases=True)
        kept = solve(system, RTD(order=2, coherences=reduce.KEEP), counting=False)
        gone = solve(system, RTD(order=2, coherences=reduce.ELIMINATE), counting=False)
        return abs(kept.current_array[0] - gone.current_array[0]) / abs(
            gone.current_array[0]
        )

    strong = discrepancy(1.0)
    weak = discrepancy(0.05)
    assert weak < 1e-5
    assert strong / weak > 100.0


def test_the_coherence_blocks_are_built_only_when_they_are_needed():
    """They cost four times the families, so a split spectrum must not pay."""
    system = interacting_dot(scale=0.05)
    basis = PairBasis.from_charges(system.charges)
    without = second_order_kernel(system, basis, counting=False)
    with_them = second_order_kernel(
        system,
        basis,
        counting=False,
        retained=np.arange(basis.n_populations, basis.size),
    )
    assert np.abs(with_them.total - without.total).max() > 0.0
    populations = basis.populations
    np.testing.assert_allclose(
        with_them.total[populations, populations],
        without.total[populations, populations],
        atol=0.0,
        rtol=0.0,
    )


def _paths_taken(system) -> set[str]:
    """Which limit branches and block builders a system actually exercises."""
    from itertools import product

    from qmeqng.rtd import diagrams, integrals

    temperature = float(system.temperature[0])
    floor = second_order.AMPLITUDE_FLOOR_SCALE * temperature**2
    taken: set[str] = set()
    for label, families in (
        ("dd", diagrams.families(2)),
        ("coherence", diagrams.coherence_families(2)),
    ):
        for family in families:
            for channels in product(range(system.n_channels), repeat=2):
                rows = second_order._rows_for(
                    family,
                    system,
                    channels,
                    system.charge_sectors,
                    floor,
                    float(system.temperature[0]),
                )
                if rows is None:
                    continue
                taken.add(f"{label}:rows")
                x, g, y = rows.x, rows.g, rows.y
                floor_ = integrals.SERIES_REACH
                if family.topology == diagrams.DIRECT:
                    if np.any(np.abs(x - y) < floor_):
                        taken.add("direct:coincident")
                    if np.any(np.abs(g) < floor_):
                        taken.add("direct:resonant")
                    if np.any((np.abs(x - y) >= floor_) & (np.abs(g) >= floor_)):
                        taken.add("direct:generic")
                else:
                    if np.any(np.abs(g - x - y) < floor_):
                        taken.add("exchange:pinched")
                    if np.any(np.abs(g) < floor_):
                        taken.add("exchange:resonant")
                    if np.any(np.abs(x + y) < floor_):
                        taken.add("exchange:vanishing")
                    if np.any((np.abs(g - x - y) >= floor_) & (np.abs(g) >= floor_)):
                        taken.add("exchange:generic")
    return taken


def _probe(interaction: float, splitting: float):
    from qmeqng.fockspace import FockSpace

    space = FockSpace(["a", "b"])
    hamiltonian = (0.5 * splitting) * space.n("a") - (0.5 * splitting) * space.n("b")
    if interaction:
        hamiltonian = hamiltonian + interaction * space.n("a") * space.n("b")
    amplitude = np.sqrt(0.04) * np.array([[0.9, 0.35], [0.4, 1.0]])
    channels = [
        Channel(
            f"c{index}",
            mu=(+0.6 if index == 0 else -0.6),
            temperature=0.5,
            coupling={"a": amplitude[index, 0], "b": amplitude[index, 1]},
        )
        for index in range(2)
    ]
    return System.from_hamiltonian(space, hamiltonian, channels)


def test_the_ungradeable_corner_runs_nothing_new():
    """Interacting *and* degenerate is the one case no oracle can grade.

    The exact non-interacting reference is exact at any degeneracy but only at
    ``U = 0``; QmeQ agrees to machine precision at any ``U`` but cannot handle a
    degenerate spectrum at second order. Their union covers three corners of the
    ``(U, splitting)`` square and not the fourth.

    Trusting the fourth is then a question with an empirical answer: does it
    execute any code the other three do not? If not, it is interpolation between
    graded corners rather than extrapolation beyond them, and this test is what
    keeps that true -- a new branch reachable only there would fail it, and would
    be exactly the place to look for a silent error.
    """
    gradeable = (
        _paths_taken(_probe(0.0, 0.6))  # exact NEGF, and QmeQ
        | _paths_taken(_probe(0.0, 0.0))  # exact NEGF at degeneracy
        | _paths_taken(_probe(2.0, 0.6))  # QmeQ, interacting
    )
    ungradeable = _paths_taken(_probe(2.0, 0.0))
    assert ungradeable, "the probe exercised nothing at all"
    assert not (ungradeable - gradeable), sorted(ungradeable - gradeable)


def test_a_real_gauge_keeps_the_second_order_shift_of_the_coherences():
    """Rephasing one mode is a gauge, and RTD2 must not see it.

    With real amplitudes ``A`` is real, but at a coherence entry a diagram and
    its index-inverted partner land in different elements, so
    ``v = s A (J' + i J'')`` keeps ``i s A J''`` [explainer:eq:inversioncollapse].
    A kernel that forms ``J'`` alone for real amplitudes drops the coherences'
    second-order shift in the real gauge only. The doublet is degenerate, so its
    coherence is retained at ``Gamma^2``, and interacting and off the
    particle-hole symmetric point, where the dropped term cancels; there the
    real gauge was off by ``4e-4``.
    """
    import qmeqng as ng

    amplitudes = {
        "L0": (0.25, 0.12),
        "L1": (0.0, 0.18),
        "R0": (0.22, -0.10),
        "R1": (0.05, 0.20),
    }

    def left_current(phase: float) -> float:
        dot = ng.Hubbard(
            sites=("p", "m"),
            energy=-0.25,
            interaction={("p", "m"): 1.0},
            spinful=False,
        )
        rotation = np.exp(1j * phase) if phase else 1.0
        leads = [
            ng.Lead(
                name,
                mu=0.001 if name[0] == "L" else -0.001,
                temperature=0.05,
                coupling={"p": p, "m": m * rotation},
                spinful=False,
            )
            for name, (p, m) in amplitudes.items()
        ]
        problem = dot.wire(leads)
        counters = {"I_L": {n: 1.0 for n in problem.channel_names if n[0] == "L"}}
        result = ng.solve(problem, "RTD2", counters=counters, counting=False)
        return result.current["I_L"]

    real = left_current(0.0)
    assert left_current(0.3) == pytest.approx(real, rel=1e-10)
    assert left_current(0.5 * np.pi) == pytest.approx(real, rel=1e-10)
