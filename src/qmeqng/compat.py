"""Reading QmeQ's model vocabulary, one way only.

This package does not implement QmeQ's API and does not intend to: the friction
points catalogued in ``docs/api.md`` -- the packed ``phi0``, integer lead
indices, an ``indexing`` argument whose value depends on the approach, results
routed through an attribute map -- all live in that interface, and adopting it
would re-import what the rewrite was for.

Migration is a different matter. A model already written for QmeQ is a real
thing a user has, so this module reads that vocabulary --
``nsingle, hsingle, coulomb, nleads, tleads, mulst, tlst`` -- and returns a
:class:`~qmeqng.system.System`. One direction, no QmeQ import, no shared state.
``validation/negf/negf_solver.py`` does the same for the exact reference and for
the same reason: a convention bug in a shared layer is exactly the class of bug
a comparison through that layer cannot detect.

## The one conversion that matters

QmeQ's ``tleads`` entry ``t`` and this package's ``coupling`` entry ``g`` differ
by normalisation only:

    g = sqrt(2 pi) * t

QmeQ's golden-rule rate is ``2 pi |t|^2 f`` and this package's is ``|g|^2 f``,
so a QmeQ model written with ``t0 = sqrt(gam / 2 pi)`` has ``g = sqrt(gam)``.

**No conjugation.** Both packages put the amplitude on the operator that
*creates* a dot electron: QmeQ's ``construct_Tba`` adds ``t`` to the matrix
element that adds an electron, and this package's ``g`` is the coefficient of
``d^dag`` [qmeqng.system]. The conventions agree, so the conversion is the
normalisation alone.

There is still a transpose, and it is in ``hsingle`` rather than here; see
:func:`hamiltonian_from_qmeq`.

Getting either wrong is unusually hard to notice. Conjugating every amplitude
maps a model to its **time reverse**: same spectrum, same ``|M|^2``, and
therefore the same golden-rule rates, so every Pauli and first-order current
still agrees to machine precision. It shows up only in an observable that feels
a loop phase no gauge can remove -- which needs a closed loop of complex
amplitudes (two modes with complex ``hsingle``, or two leads each reaching both
modes) *and* a method that keeps coherences. A model with real amplitudes, or
with each lead on a single mode, cannot see it at all, which is why a fluxed
comparison against QmeQ's Pauli current once looked clean while both conversions
were wrong. ``tests/test_qmeq_crosscheck.py`` pins them against QmeQ's
nonsecular Lindblad on a fluxed model, since no rate-level check can.

## What is deliberately not converted

* **``dband``**, ``itype``, ``bandwidth``, ``principal_part``. These kernels are
  cutoff free, with the bandwidth logarithm dropped analytically because it is
  proportional to the identity in each charge sector
  [explainer:eq:identitycollapse]. There is nothing to set, and accepting the
  argument in order to ignore it is how QmeQ ended up with options that do
  nothing for some approaches.
* **``indexing``**. There is one state order here, documented in
  :mod:`qmeqng.system`.
* **``kerntype``**. Methods are objects; see :mod:`qmeqng.methods`.

Passing any of them raises rather than being ignored.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .fockspace import FockSpace, Operator
from .system import Channel, System

SQRT_TWO_PI = float(np.sqrt(2.0 * np.pi))

# Arguments that exist in QmeQ and have no counterpart here, with the reason.
# Accepting and ignoring them is the failure mode this dictionary prevents.
UNSUPPORTED = {
    "dband": "these kernels are cutoff free; there is no bandwidth to set",
    "itype": "there is one principal-value convention, not four",
    "bandwidth": "these kernels are cutoff free",
    "principal_part": "there is one principal-value convention",
    "indexing": "there is one state order; see qmeqng.system",
    "kerntype": "methods are objects; pass one to solve()",
    "symq": "the stationary solve is not a least-squares problem here",
    "norm_row": "normalisation is imposed after the null vector, not as a row",
    "mfreeq": "there is no matrix-free path",
}


class CompatError(ValueError):
    """Raised for a QmeQ model this module will not silently reinterpret."""


def _rows(value: Any, name: str) -> dict[tuple[int, ...], complex]:
    """QmeQ's ``[i, j, ..., value]`` rows, or a dict, into a dict.

    QmeQ reads a ``list`` of rows for every argument, and for ``coulomb`` an
    ``ndarray`` of rows too (``qdot.make_coulomb_dict``).
    """
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {tuple(np.atleast_1d(key).tolist()): complex(entry)
                for key, entry in value.items()}
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] < 2:
        raise CompatError(f"cannot read {name} of shape {array.shape} as rows")
    return {
        tuple(int(index) for index in row[:-1]): complex(row[-1])
        for row in array
    }


def _matrix(
    value: Any, name: str, *, upper_triangle: bool = False
) -> dict[tuple[int, ...], complex]:
    """``hsingle`` or ``tleads``: a dict, a ``list`` of rows, or a dense array.

    QmeQ tells the forms apart by type, not by shape (``qdot.make_hsingle_dict``,
    ``leadstun.make_tleads_dict``): a ``list`` is rows and an ``ndarray`` is the
    matrix itself. Reading an array by its shape instead misreads a dense
    three-mode ``hsingle`` as three ``[i, j, value]`` rows, silently. For a dense
    ``hsingle`` under ``herm_hs`` QmeQ keeps the upper triangle and the diagonal
    only, and completes the rest by conjugation; ``upper_triangle`` does the
    first half, and :func:`hamiltonian_from_qmeq` the second.
    """
    if not isinstance(value, np.ndarray):
        return _rows(value, name)
    if value.ndim != 2:
        raise CompatError(f"a dense {name} is a matrix; got shape {value.shape}")
    return {
        (row, column): complex(value[row, column])
        for row in range(value.shape[0])
        for column in range(row if upper_triangle else 0, value.shape[1])
        if value[row, column] != 0.0
    }


def _lead_values(value: Any, n_leads: int, name: str) -> np.ndarray:
    if isinstance(value, Mapping):
        out = np.zeros(n_leads, dtype=float)
        for lead, entry in value.items():
            out[int(lead)] = float(entry)
        return out
    array = np.asarray(value, dtype=float).ravel()
    if array.size == 1:
        return np.full(n_leads, float(array[0]))
    if array.size != n_leads:
        raise CompatError(
            f"{name} has {array.size} entries for {n_leads} leads"
        )
    return array


def hamiltonian_from_qmeq(
    space: FockSpace,
    hsingle: Any,
    coulomb: Any = None,
    *,
    herm_hs: bool = True,
    herm_c: bool = False,
) -> Operator:
    """Build ``H_dot`` from QmeQ's ``hsingle`` and ``coulomb``.

    ``hsingle[(i, j)]`` is the single-particle matrix element
    ``h_ij d^dag_i d_j``; with ``herm_hs`` the Hermitian partner of each
    off-diagonal entry is added, which is QmeQ's default.

    ``coulomb[(m, n, k, l)]`` is ``U d^dag_m d^dag_n d_k d_l`` -- note the
    ordering. QmeQ's docstring says ``d_l d_k``, but its implementation carries
    two explicit sign corrections (``-1 if k > l`` and ``+1 if n > m``) whose net
    effect is the order written here: for the standard charging key
    ``(0, 1, 1, 0)`` it yields ``+U n_0 n_1``, and QmeQ's own ``Ea`` puts the
    doubly occupied state at ``+U``. Taken from the docstring instead, the sign
    comes out negative -- an attractive interaction, silently.
    ``tests/test_qmeq_crosscheck.py`` pins this against QmeQ's own eigenvalues
    rather than against either reading.

    ``herm_c`` follows QmeQ's default of ``False``: Coulomb partners are *not*
    auto-added, because the standard keys are already Hermitian and adding a
    partner would double them.

    Parameters
    ----------
    space
        The Fock space to build on.
    hsingle
        QmeQ's ``hsingle``: ``(i, j)`` to ``h_ij``.
    coulomb
        QmeQ's ``coulomb``: ``(m, n, k, l)`` to ``U``. ``None`` for none.
    herm_hs
        Add the Hermitian partner of each off-diagonal ``hsingle`` entry,
        which is QmeQ's default.
    herm_c
        Add the Hermitian partner of each ``coulomb`` entry.

    Returns
    -------
    Operator
        ``H_dot`` on ``space``.
    """
    single = _matrix(hsingle, "hsingle", upper_triangle=herm_hs)
    interaction = _rows(coulomb, "coulomb")
    modes = space.modes
    for name, entries in (("hsingle", single), ("coulomb", interaction)):
        for key in entries:
            if not all(0 <= index < len(modes) for index in key):
                raise CompatError(
                    f"{name} entry {key} names a mode outside 0..{len(modes) - 1}"
                )

    hamiltonian = space.zero
    for (first, second), value in single.items():
        # QmeQ's ``construct_ham_hopping`` reads ``hsingle[(j2, j3)]`` and
        # *removes* an electron from ``j2`` to *add* one at ``j3``, so the
        # entry multiplies ``d^dag_second d_first`` -- the transpose of the
        # ``h_ij d^dag_i d_j`` its own docstring suggests. For a Hermitian
        # single-particle matrix the two readings are conjugates, so only a
        # model with a closed loop of complex amplitudes can tell them apart.
        hamiltonian = hamiltonian + value * space.transfer(
            modes[second], modes[first]
        )
        if herm_hs and first != second:
            hamiltonian = hamiltonian + np.conj(value) * space.transfer(
                modes[first], modes[second]
            )

    for key, value in interaction.items():
        if len(key) != 4:
            raise CompatError(
                f"a Coulomb key is four indices (m, n, k, l); got {key}"
            )
        first, second, third, fourth = (modes[index] for index in key)
        term = (
            space.cdag(first) * space.cdag(second)
            * space.c(third) * space.c(fourth)
        )
        hamiltonian = hamiltonian + value * term
        if herm_c and key[:2] != (key[3], key[2]):
            hamiltonian = hamiltonian + np.conj(value) * term.dag()
    return hamiltonian


def channels_from_qmeq(
    space: FockSpace,
    n_leads: int,
    tleads: Any,
    mulst: Any,
    tlst: Any,
    *,
    names: Sequence[str] | None = None,
) -> list[Channel]:
    """One :class:`~qmeqng.system.Channel` per QmeQ lead index.

    QmeQ's "leads" are already the independent reservoir species -- spin is
    counted as a separate lead there too -- so the mapping is one to one, and
    the only work is the amplitude conversion documented above.

    Parameters
    ----------
    space
        The Fock space the modes live on.
    n_leads
        How many QmeQ lead indices there are.
    tleads
        QmeQ's ``tleads``: ``(lead, mode)`` to the amplitude.
    mulst, tlst
        QmeQ's per-lead chemical potential and temperature.
    names
        Channel names, or ``None`` to number them.

    Returns
    -------
    list of Channel
        One per lead index, in that order.
    """
    amplitudes = _matrix(tleads, "tleads")
    potentials = _lead_values(mulst, n_leads, "mulst")
    temperatures = _lead_values(tlst, n_leads, "tlst")
    labels = tuple(names) if names is not None else tuple(
        f"lead{index}" for index in range(n_leads)
    )
    if len(labels) != n_leads:
        raise CompatError(f"{len(labels)} names for {n_leads} leads")

    coupling: list[dict[str, complex]] = [{} for _ in range(n_leads)]
    for (lead, state), value in amplitudes.items():
        if not 0 <= lead < n_leads:
            raise CompatError(f"tleads names lead {lead} of {n_leads}")
        if not 0 <= state < space.n_modes:
            raise CompatError(f"tleads names mode {state} of {space.n_modes}")
        coupling[lead][space.modes[state]] = SQRT_TWO_PI * value

    return [
        Channel(
            name=labels[index],
            mu=float(potentials[index]),
            temperature=float(temperatures[index]),
            coupling=coupling[index],
        )
        for index in range(n_leads)
        if coupling[index]
    ]


def system_from_qmeq(
    nsingle: int,
    hsingle: Any = None,
    coulomb: Any = None,
    nleads: int = 0,
    tleads: Any = None,
    mulst: Any = None,
    tlst: Any = None,
    *,
    modes: Sequence[str] | None = None,
    lead_names: Sequence[str] | None = None,
    herm_hs: bool = True,
    herm_c: bool = False,
    **unsupported: Any,
) -> System:
    """A :class:`~qmeqng.system.System` from QmeQ's constructor arguments.

    The positional order matches ``qmeq.Builder`` so an existing call can be
    copied across. Arguments QmeQ has and this package does not are refused by
    name, with the reason, rather than accepted and ignored.

    Examples
    --------
    >>> system = system_from_qmeq(
    ...     nsingle=2,
    ...     hsingle={(0, 0): 0.0, (1, 1): 0.0},
    ...     coulomb={(0, 1, 1, 0): 20.0},
    ...     nleads=4,
    ...     tleads={(0, 0): 0.28, (1, 0): 0.28, (2, 1): 0.28, (3, 1): 0.28},
    ...     mulst={0: 0.25, 1: -0.25, 2: 0.25, 3: -0.25},
    ...     tlst={index: 1.0 for index in range(4)},
    ... )
    >>> system.n_states, system.n_channels
    (4, 4)

    Parameters
    ----------
    nsingle
        How many single-particle modes.
    hsingle, coulomb
        As :func:`hamiltonian_from_qmeq`.
    nleads, tleads, mulst, tlst
        As :func:`channels_from_qmeq`.
    modes
        Mode names, or ``None`` to number them.
    lead_names
        Channel names, or ``None`` to number them.
    herm_hs, herm_c
        As :func:`hamiltonian_from_qmeq`.

    Returns
    -------
    System
        Diagonalised, ready for :func:`qmeqng.solve`.
    """
    if unsupported:
        lines = [
            f"  {name}: {UNSUPPORTED.get(name, 'no counterpart in qmeq-ng')}"
            for name in sorted(unsupported)
        ]
        raise CompatError(
            "these QmeQ arguments have no counterpart here and are refused "
            "rather than ignored:\n" + "\n".join(lines)
        )
    if modes is None:
        modes = tuple(f"m{index}" for index in range(nsingle))
    if len(modes) != nsingle:
        raise CompatError(f"{len(modes)} mode names for nsingle={nsingle}")

    space = FockSpace(modes)
    hamiltonian = hamiltonian_from_qmeq(
        space, hsingle, coulomb, herm_hs=herm_hs, herm_c=herm_c
    )
    channels = channels_from_qmeq(
        space, nleads, tleads, mulst, tlst, names=lead_names
    )
    if not channels:
        raise CompatError("no lead couples to anything")
    return System.from_hamiltonian(space, hamiltonian, channels)
