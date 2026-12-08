# The kernel at finite Laplace variable: plan

Version 1.0 provides stationary cumulants and a linearised relaxation spectrum.
The full finite-frequency kernel described below is proposed work.

A temporary coordination document for step 7 of `AGENTS.md` ("What is open").
Delete it once the phases below have landed and what they settled is recorded
in the code, the tests, `docs/derivations.md` and the explainer.

Evidence grades: **[source]** = read in the
literature; **[derived]** = derived here and checked numerically; and
**[inferred]** = neither.

## Why

Every kernel in the package is evaluated at `z = 0`, with its first derivative
`dK/dz` alongside, built exactly by dual numbers [explainer:eq:cohdz]. That is
all the stationary state needs, at every order, and all the zero-frequency
cumulants need [explainer:sec:poleexpansion]. `relaxation_spectrum` uses the
same two pieces: it solves the linearized pole problem

    K(0) v = lambda (1 - K_z) v,

which is consistent through `O(Gamma^2)` because `lambda^2 K_zz` is
`O(Gamma^3)`. **[derived]** For the altdot doublet, the linearized first-order
poles agree with the full `z` dependence to `1e-4` relative on slow modes, and
to `6e-3` on a mode near resonance, where the scale is `pi T`.

Three things need `K(z)` itself, at finite `z`:

1. **Finite-frequency quantities.** The noise `S(Omega)` at `hbar Omega ~ T`
   or `~ Delta`, and the response to anything driven at that frequency, read
   `K(i Omega)`, not a Taylor series about zero.
2. **Transients.** `rho(t)` by numerical inverse Laplace transform of
   `[z - K(z)]^{-1} rho(0)`, short times included, with the initial slip.
3. **Poles that are not slow.** The nonlinear problem
   `det[lambda - K(lambda)] = 0` without the linearization, for modes with
   `|lambda|` comparable to `pi T` or a resonance distance. This does not
   extend the method's range: where `pi T ~ Gamma` the expansion in `Gamma / T`
   is failing anyway. It does remove one approximation from the comparison
   with a time-domain experiment.

## Where z enters

- **First order.** Each vertex weight is a function of the cut energy shifted
  by `-i z`; with a flat band it is a digamma function of complex argument,
  `ln(beta D / 2 pi) - psi(1/2 + beta w / 2 pi i)` for `Im w > 0`, continued
  analytically below the axis. Cheap. **[derived]** An independent
  closed-form Born kernel of this kind reproduces RTD1's `K(0)` and its `K_z`
  to `1e-12` on an interacting two-orbital dot with non-collinear contacts
  (`tests/test_relaxation_spectrum.py`).
- **Second order.** `z` shifts all three cut arguments of
  `D(s; x, g, y)` and `X(s; x, g, y)` by the same `-i z / T`
  (`rtd/second_order.py`, "Where z enters"). The closed forms are written in
  real functions -- `phi = Re psi`, `f`, `f'`, `b` -- with masked
  removable-singularity branches at `x = y`, `g = 0`, `g = x + y`, so they
  cannot simply be evaluated at a complex argument: `Re psi` is not analytic.
  **[inferred]** Each closed form is the boundary value of an analytic
  combination of `psi`, `psi'`, `f` and `b`; recovering it is the derivation
  this plan turns on.
- **Unequal temperatures.** `rtd/unequal_integrals.py` replaces the Bose
  identity with pole sums, and needs the same treatment separately.

## Phases

### Phase 0 -- the analytic forms, in the explainer first

- Rewrite `D` and `X`, and every degenerate limit, as analytic functions of
  the shifted cut arguments. State the continuation to `Re z < 0` and where its
  nearest singularities sit (Matsubara poles at distance `~ pi T`, and the
  removable lines once continued).
- Done when: the analytic forms reproduce the real-axis closed forms to
  rounding over the test grids of `tests/test_rtd_integrals.py`, and their
  complex derivative at `z = 0` reproduces the dual-number one.

### Phase 1 -- `K^(1)(z)`

- Evaluate the first-order blocks at a given complex `z`, through the same
  insertion code as `z = 0`.
- Grade: `z -> 0` reproduces today's blocks bitwise; the finite-difference
  derivative matches `K_z`; `U = 0` is `z` independent; the closed-form Born
  kernel of `tests/test_relaxation_spectrum.py` at finite complex `z`.

### Phase 2 -- `K^(2)(z)`, equal temperatures

- The Phase-0 forms over whole columns, masks included, on the existing
  diagram tables.
- Grade, each against something it shares no code with: continuity of every
  masked branch at complex arguments; `z -> 0` and `d/dz` against the existing
  path; the finite-mode kernel of `validation/bruteforce/` evaluated at the same
  complex `z`; at `U = 0`, the exact `"NEGF"` propagator.

### Phase 3 -- unequal temperatures

- The same for `rtd/unequal_integrals.py`; grade against Phase 2 at equal
  temperatures and against brute force.

### Phase 4 -- what it is for

- A public `kernel_at(system, method, z)`; `relaxation_spectrum(...,
  memory="exact")` solving the nonlinear problem by continuation from the
  linearized poles; finite-frequency noise `S(Omega)`, graded at `U = 0`
  against `"NEGF"` and in the `Omega -> 0` limit against today's noise.

## Constraints

1. **The `z = 0` path does not change.** Every phase re-runs the dump of the
   models in `tests/systems.py` and `scripts/benchmark.py` at both commits and
   quotes both in its commit message.
2. **No quadrature** where a closed form exists, as everywhere else.
3. **Consistency is stated, not assumed.** `K^(2)(z)` with `K^(1)(z)` is exact
   at `O(Gamma^2)` for every `z`; the poles it gives carry part of
   `O(Gamma^3)` and no more. The docs say so where the API offers it.
