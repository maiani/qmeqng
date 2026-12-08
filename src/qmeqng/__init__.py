"""Stationary quantum transport and zero-frequency counting statistics.

First- and second-order master equations describe interacting devices with
normal leads. The quadratic NEGF solver also supports finite-gap superconducting
leads at a common chemical potential. Static pairing in the device is supported
by the first-order methods with normal leads and by quadratic NEGF.

## The high-level layer: say what the model is

For a Hubbard model on any graph -- a dot, a double dot, a chain, a ring -- and
leads attached wherever you like::

    import qmeqng as ng

    # Three sites, spinful: six modes. Four sites would be eight, which is
    # past the basis wall documented in qmeqng.kernel.
    chain = ng.Hubbard.chain(3, spinful=True, hopping=0.3, energy=-0.5,
                             charging=2.0)
    leads = ng.biased([
        ng.Lead("L", mu=0.0, temperature=0.05, coupling={1: 0.03},
                spinful=True),
        ng.Lead("R", mu=0.0, temperature=0.05, coupling={3: 0.03},
                spinful=True),
    ], bias=0.4)

    result = ng.solve(chain.wire(leads), "RTD1",
                      counters=ng.counters_of(leads))
    result.current["I_L"]

:class:`~qmeqng.hubbard.Hubbard`, :class:`~qmeqng.leads.Lead`,
:func:`~qmeqng.leads.biased`, :func:`~qmeqng.leads.counters_of` and
:func:`~qmeqng.hubbard.dark_mode_number` are all of it. They build nothing the
lower layer cannot, and they exist because writing four channels and a
Jordan--Wigner expression by hand for every sweep point is not clarifying.

``chain.wire(leads)`` is a :class:`~qmeqng.problem.Problem`: the Hamiltonian as
one-body and two-body terms, and the channels. Defining one diagonalises
nothing, so a model of any size can be wired; each method builds what it needs
when it solves it, and a size limit is met there.

## The low-level layer: say what the terms are, or the operators

A :class:`~qmeqng.problem.Problem` can be written directly, from a one-body
matrix, two-body terms and channels, at any size::

    import numpy as np

    channels = [
        ng.Channel("L", mu=+0.2, temperature=0.05, coupling={"a": 0.1}),
        ng.Channel("R", mu=-0.2, temperature=0.05, coupling={"b": 0.1}),
    ]
    problem = ng.Problem(
        modes=("a", "b"),
        one_body=np.array([[0.3, 0.2 + 0.1j], [0.2 - 0.1j, 0.0]]),
        channels=channels,
    )
    exact = ng.solve(problem, "NEGF")

For a Hamiltonian that is not a sum of such terms, build the operator
directly and hand the core an eigensystem::

    space = ng.FockSpace(["a", "b"])
    hamiltonian = (
        0.3 * space.n("a")
        + (0.2 + 0.1j) * space.transfer("a", "b")
        + (0.2 - 0.1j) * space.transfer("b", "a")
    )
    system = ng.System.from_hamiltonian(space, hamiltonian, channels)
    result = ng.solve(system, ng.RTD(order=2, coherences="auto"))

A BCS lead is one :class:`~qmeqng.system.SuperconductingChannel` in a channel
list: two components tied by a gap, which ``Lead(..., delta=...)`` also builds.
``"NEGF"`` solves it for a non-interacting device, and every other method says
it cannot rather than dropping the gap.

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
from .hubbard import Hubbard, dark_mode_number
from .leads import Lead, biased, channels_of, counters_of

# -- low-level layer: the operator algebra and the kernel contract -----------
from .fockspace import FockSpace, Operator, SingleParticleBasis, spin_orbital_names
from .kernel import BasisTooLargeError, Kernel, PairBasis
from .problem import Problem
from .system import Channel, SuperconductingChannel, System, SystemError

# -- methods and the front door ---------------------------------------------
from .methods import (
    NEGF,
    Davies,
    MethodError,
    RTD,
    Redfield,
    RelaxationSpectrum,
    Result,
    ULE,
    relaxation_spectrum,
    solve,
)
from .observables import StationaryStateError
from .sweep import solve_coupling_sweep
from .exact import ScatteringMatrix, greens_function, scattering_matrix

# From git through setuptools-scm: "X.Y.devN+g<hash>" between releases, "X.Y.Z" on
# a commit tagged vX.Y.Z. A build writes ``_version.py``; a source checkout that
# was never built falls back to the installed metadata, then to "0+unknown".
try:
    from ._version import version as __version__
except ImportError:
    from importlib.metadata import PackageNotFoundError, version as _version

    try:
        __version__ = _version("qmeq-ng")
    except PackageNotFoundError:
        __version__ = "0+unknown"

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
    "Problem",
    "SingleParticleBasis",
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
    "RelaxationSpectrum",
    "Result",
    "StationaryStateError",
    "ULE",
    "relaxation_spectrum",
    "solve",
    "solve_coupling_sweep",
    # exact single-particle quantities
    "ScatteringMatrix",
    "greens_function",
    "scattering_matrix",
    "__version__",
]
