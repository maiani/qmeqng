"""qmeq-ng: readable, generic, verifiable quantum master equation kernels.

Second-order generators and real-time diagrammatic kernels with full counting
statistics, for an arbitrary particle-number-conserving Hamiltonian coupled to
noninteracting leads.

The package has **two layers**, and which one to use is a real choice rather
than a matter of taste.

## The high-level layer: say what the model is

For a Hubbard model on any graph -- a dot, a double dot, a chain, a ring -- and
leads attached wherever you like::

    import qmeqng as ng

    # Three sites, spinful: six modes. Four sites would be eight, which is
    # past the basis wall documented in qmeqng.kernel.
    chain = ng.Hubbard.chain(3, hopping=0.3, energy=-0.5, charging=2.0)
    leads = ng.biased([
        ng.Lead("L", mu=0.0, temperature=0.05, coupling={"s1": 0.1}),
        ng.Lead("R", mu=0.0, temperature=0.05, coupling={"s3": 0.1}),
    ], bias=0.4)

    result = ng.solve(chain.wire(leads), "RTD1",
                      counters=ng.counters_of(leads))
    result.current["I_L"]

:class:`~qmeqng.hubbard.Hubbard`, :class:`~qmeqng.leads.Lead`,
:func:`~qmeqng.hubbard.biased`, :func:`~qmeqng.leads.counters_of` and
:func:`~qmeqng.leads.dark_mode_number` are all of it. They build nothing the
lower layer cannot, and they exist because writing four channels and a
Jordan--Wigner expression by hand for every sweep point is not clarifying.

## The low-level layer: say what the operators are

For a Hamiltonian the high-level layer cannot express -- a pair term, a
spin-orbit coupling, anything at all -- build the operator directly and hand
the core an eigensystem::

    space = ng.FockSpace(["a", "b"])
    hamiltonian = (
        0.3 * space.n("a")
        + (0.2 + 0.1j) * space.transfer("a", "b")
        + (0.2 - 0.1j) * space.transfer("b", "a")
    )
    channels = [
        ng.Channel("L", mu=+0.2, temperature=0.05, coupling={"a": 0.1}),
        ng.Channel("R", mu=-0.2, temperature=0.05, coupling={"b": 0.1}),
    ]
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    result = ng.solve(system, ng.RTD(order=2, coherences="auto"))

A BCS lead is one :class:`~qmeqng.system.SuperconductingChannel` in that list:
two components tied by a gap, which ``Lead(..., delta=...)`` also builds. No
method solves one yet, and every method says so rather than dropping the gap.

:class:`~qmeqng.system.System` is the contract every kernel consumes, and it
also takes plain arrays -- ``System(energies=..., charges=..., amplitudes=...,
mu=..., temperature=..., channel_names=...)`` -- so a kernel can be tested with
no model at all. The high-level layer is a way of producing one of these; it is
never in the path of the physics.

The API and the reasoning behind it are in ``docs/api.md``; the derivations of
record are the ``qmeq-explainer`` note, which the source cites by LaTeX label so
the references cannot rot.
"""
# -- high-level layer: models, leads, and the observables they suggest -------
from .hubbard import Hubbard, biased
from .leads import Lead, channels_of, counters_of, dark_mode_number

# -- low-level layer: the operator algebra and the kernel contract -----------
from .fockspace import FockSpace, Operator, spin_orbital_names
from .kernel import BasisTooLargeError, Kernel, PairBasis
from .system import Channel, SuperconductingChannel, System, SystemError

# -- methods and the front door ---------------------------------------------
from .methods import (
    NEGF, Davies, MethodError, RTD, Redfield, Result, ULE, solve,
)
from .observables import StationaryStateError
from .sweep import solve_coupling_sweep

__version__ = "0.0.1.dev0"

__all__ = [
    # high level
    "Hubbard",
    "Lead",
    "biased",
    "channels_of",
    "counters_of",
    "dark_mode_number",
    # low level
    "BasisTooLargeError",
    "Channel",
    "FockSpace",
    "Kernel",
    "Operator",
    "PairBasis",
    "SuperconductingChannel",
    "System",
    "SystemError",
    "spin_orbital_names",
    # methods
    "Davies",
    "MethodError",
    "RTD",
    "NEGF",
    "Redfield",
    "Result",
    "StationaryStateError",
    "ULE",
    "solve",
    "solve_coupling_sweep",
    "__version__",
]
