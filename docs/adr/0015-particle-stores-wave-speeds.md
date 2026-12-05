# 0015 - `Particle` stores wave speeds and derives its compressibility

Status: accepted
Date: 2026-12-04

Related: 0003 (frozen geometry)

## Context

`Particle` held `radius`, `rho` and `kappa`, with no docstring and no
caller outside `__init__.py`. Milestone 5 is the first code to read it: the
Gor'kov monopole factor is `f1 = 1 - kappa_p / kappa_0`, with `kappa` the
compressibility, in 1/Pa.

The particles this package is meant for are described by their wave speeds,
not by a compressibility. Expanded polystyrene, the reference load of the
project, is given as `rho = 13.8`, `c_l = 900`, `c_t = 700`. For an
isotropic elastic solid the compressibility follows from the bulk modulus,
`K = lambda + 2 mu / 3 = rho * (c_l**2 - 4/3 * c_t**2)`, and `kappa = 1/K`.
For this sphere in air at 40 kHz it gives `f1 = 0.935`, not the `1` a rigid
particle would.

Two further facts bear on where that conversion lives. Milestone 6 (GLMT)
computes the scattering coefficients of an elastic sphere from `c_l` and
`c_t` separately, and `kappa` cannot be split back into them. And the
conversion is easy to get wrong in a way nothing flags: compressibility and
bulk modulus are inverses, and elasticity texts often write `kappa` or `K`
for the modulus. Inverting the ratio gives `f1 = -14.3` for the sphere
above, flips the sign of the force, and moves the trap from the pressure
node to the antinode, with a potential that still looks reasonable.

## Decision

**`Particle(radius, rho, c_l, c_t)`, frozen, with `kappa` a read-only
property**, `1 / (rho * (c_l**2 - 4/3 * c_t**2))`, recomputed on every
read. A fluid particle is `c_t = 0`, and the property reduces to
`1 / (rho * c_l**2)`: one class covers solids, droplets and bubbles.

**Construction rejects a non-positive bulk modulus**: `rho > 0`,
`c_t >= 0`, `c_l > 0`, and `c_l**2 > 4/3 * c_t**2`, each a `ValueError`
naming the values received. The last check also catches `c_l` and `c_t`
passed in swapped order: a real solid has `c_l > c_t`, so the swapped ratio
falls below one, and therefore below `sqrt(4/3)`. It is evaluated as the
bulk modulus itself, with the expression `kappa` divides by: a comparison
of the squares rounds differently, and one ulp above the boundary it passed
while `kappa` divided by an exact zero. `radius > 0` is checked too. It does
not enter `kappa`, but it enters every force through the volume, and a
negative radius flips the sign of the Gor'kov potential.

**The monopole and dipole coefficients stay out of `Particle`.** `f1` and
`f2` belong to Gor'kov and live in `gorkov`, which takes a `Particle` and a
`Medium`. GLMT reads the same particle for other quantities, and a class
that served one force model's combination would be pulled two ways.

## Alternatives considered

- **Keep `kappa` as a field and let the script compute it.** Smallest
  change, and enough for Gor'kov. Rejected because GLMT needs the speeds
  anyway, and because it leaves the compressibility/modulus inversion to
  every script that builds a particle.
- **An alternate constructor, `Particle.from_elastic(radius, rho, c_l,
  c_t)`, over the `kappa` field.** Rejected: two ways to build the same
  object, and one of them produces particles GLMT cannot use.
- **Require a positive Poisson's ratio.** The common sanity check for
  elastic constants. Rejected because it rejects the reference load:
  `(c_l / c_t)**2 = 1.65` for the polystyrene above, between `4/3` and `2`,
  which is a Poisson's ratio of `-0.27`. The physical bound is
  `-1 < nu <= 1/2`, which is exactly `K > 0` together with `c_t >= 0`.

## Consequences

- The public signature of `Particle` changes. Nothing outside `__init__.py`
  used it when this was decided.
- `kappa` costs one division per read and cannot fall out of step with the
  speeds, since the object is frozen.
- `c_l` is checked for sign as well as through its square. Gor'kov alone
  would not notice a negative `c_l`, but GLMT forms a wavenumber from it.
- Losses, viscosity and thermal effects in the particle are outside this
  model. A lossy particle would need complex speeds, which the checks above
  do not admit.
