# 0016 - `Radiator` binds steps two to four in one frozen object

Status: accepted
Date: 2026-12-05
Amended by: ADR 0020 (several surfaces, solved coupled)

Related: 0003 (frozen geometry), 0004 (mesh owns the frame; `piston.py`
deleted), 0008 (assembly lives in `influence`, as functions; supersedes its
rejection of a class holding the strengths, see below), 0010 (naming of
constructors), 0014 (`field` holds its tables in a class)

## Context

Every script that wants a field from a surface writes the same five calls.
The three benchmarks in `validation/` write them by hand:

    layer = Source(disc.points, disc.normals, disc.tangents, disc.cell_area)
    matrix = compute_euler_gradn_green_TS(
        layer.collocation, layer.normals, layer.positions, kf, c, rho
    )
    strengths = solve_strength(matrix, np.full(len(disc), v0, dtype=complex))
    field = Field(targets, layer.positions, kf, medium)
    p = field.pressure(strengths)

Each of these lines can go wrong in a way that raises nothing.
`Field(targets, disc.points, ...)` radiates from the surface instead of the
retreated layer and gives a field that looks right. The baffled branch
called with a scalar `v0` and the scalar `cell_area` returns one number
instead of one strength per source; `Source.cell_areas` exists only to
avoid that. A `kf` or a `medium` that differs between the assembly and the
`Field` mixes two experiments. Nothing ties the strengths to the surface,
velocity and frequency they were computed for.

ADR 0004 deleted `piston.py` because its class only unpacked what the
caller already had. It recorded the counter-argument: a future transducer
needing something a mesh cannot express, such as per-element phase, might
justify a class again. That ADR was about a class that held a surface. The
gap now is a class that holds the solved state.

## Decision

**`Radiator(mesh, v0, kf, medium, *, solver="solved", alpha=0.25)`**, a
frozen dataclass with `eq=False`, following `Source` (ADR 0003).

**Everything is computed at construction.** `__post_init__` runs the
sequence above and nothing else. It validates `solver`, brings `v0` to a
read-only `(N,)` complex128 copy, builds the `Source` from the mesh with
`alpha`, obtains the strengths through the chosen branch, and stores
`source` and `strengths`. The strengths are read-only. There is no new
physics, and the tests hold `strengths` to the manual sequence with
`np.array_equal`, on both branches.

**`field(targets)` is the only method.** It returns a `Field` radiating
from `source.positions`, with the radiator's `kf` and `medium`. The caller
evaluates it with `strengths`. That keeps `Field` the single route to
step five (ADR 0014) and leaves the radiator holding no table and no
targets.

**`solver` names the route: `"solved"` or `"baffled"`.** The names follow
`solve_strength` and `baffled_strength`. `"rayleigh"` is refused, not
aliased, because "Rayleigh" is reserved for the Rayleigh limit of
Gor'kov against GLMT. An unknown name raises `ValueError` before anything
is assembled.

**`solver` and `alpha` are keyword-only**, through `dataclasses.KW_ONLY`.
A fifth positional argument would otherwise be read as a solver name.

**`v0` is a scalar or one value per node.** Any other shape raises
`ValueError` naming the expected `(N,)`, instead of a NumPy broadcast
error. The array passed in is copied, not frozen in place, so the caller's
array stays writable.

**The step-by-step route stays public and primary for anything beyond a
field.** `Source`, `compute_euler_gradn_green_TS`, `solve_strength`,
`baffled_strength` and `Field` keep their exports. `Radiator` is exported
beside them, and the package docstring presents it as the short route.

## Why this is not the class ADR 0004 deleted

`Piston` held three arrays the caller already had. `Radiator` holds what
the caller does not have until a linear system is solved, and ties it to
the inputs that produced it. Its value is the coupling it prevents, not
the typing it saves. Per-element `v0`, the case ADR 0004 named, is also
supported here.

## Relation to ADR 0008

ADR 0008 rejected a `Solver` class that held the `Source`, assembled the
influence matrix, solved, and kept the strengths `A` in `self.A`. Its first
reason was that `A` already travels as an argument to `field.pressure`, so
`self.A` would be a second copy of the same truth with nothing keeping the
two in step. `Radiator` holds the strengths in a class all the same, so it
partly supersedes that rejection. The first two paragraphs below say why
that is sound; the third records what it changes in the dependencies.

**The copy cannot fall out of step.** `strengths` is derived in
`__post_init__` from the radiator's own inputs, which are frozen, and the
array is read-only. Nothing can rebind or rewrite either side after
construction. `Field` still holds no strengths: `field(targets)` returns a
`Field` without them, and the caller passes `rad.strengths` to
`pressure`. So `A` still travels as an argument at step five, as ADR 0008
decided, and the one place that holds it is immutable.

**ADR 0008's other two reasons still hold and are untouched.** Assembly
stays in `influence`, as functions; `Radiator` calls
`compute_euler_gradn_green_TS` like any script, and `field` reaches the
kernel as before. (`gorkov`, which ADR 0008 also had in mind, works on the
evaluated field since ADR 0014 and needs no kernel.) Targets stay free:
they belong to `field`, not to the radiator.

**`radiator.py` is the first module of the library that calls `solver`.**
Until now only scripts did; `solver` was a leaf that the package
re-exported and nothing inside used. `radiator` now depends on `mesh`,
`source`, `influence`, `solver` and `field` together, which no other
module does, and nothing in the package depends on `radiator` except
`__init__.py`. The direction is unchanged where ADR 0008 fixed it:
`solver` still imports nothing from the package, `influence` and `field`
do not import `solver`, and no class lives in `solver.py` or
`influence.py`. What changes is that the binding sequence, which ADR 0008
left to scripts, now also exists as one module at the top of the graph.

## Alternatives considered

- **A function returning `(source, strengths)`.** Same computation, no
  class. Rejected because the caller still has to pass the right
  positions, `kf` and `medium` to `Field`, which is the mistake this is
  meant to remove.
- **Lazy strengths, as a cached property.** Rejected: the solve is the
  reason to build a radiator. Deferring it only moves the cost to the
  first `field` call and lets an invalid configuration survive
  construction.
- **The radiator owns a `Field` for a fixed cloud of targets.** Rejected:
  targets belong to the evaluation, not to the surface, and one radiator
  is commonly evaluated on several clouds, such as an axis, an arc and a
  plane.
- **`solver` as a callable.** More general, but the two routes take
  different arguments: a matrix against areas and fluid constants. A
  callable would need an adapter for each, and there are only two.
- **Keep the matrix, or its LU factorization, on the object.** Deferred,
  not rejected. `solve_strength` calls `np.linalg.solve`, which factors the
  matrix, solves, and drops the factors. For one `v0` that is optimal. The
  factorization will be needed when many velocities are solved over one
  geometry, `alpha` and frequency, as when a phased array sweeps its phase
  patterns or a trap is optimized. Each new `v0` would then cost `O(N**2)`
  instead of `O(N**3)`. It is not implemented now because nothing calls
  for it yet, and it costs memory: `N**2` complex values, about 270 MB at
  the 4106 sources of the finest benchmark mesh.

  The design leaves room for it without changing the constructor. A
  radiator is frozen with its `v0`, so the reuse would be a method that
  builds the radiator for a new `v0` and hands it the factors already
  computed, such as `rad.with_v0(v0)`, keeping a private factorization on
  the solved branch. The baffled branch has no matrix and is unaffected.
  One test will need attention then. The solved branch is compared to the
  manual sequence with `np.array_equal`. `scipy.linalg.lu_factor` and
  `lu_solve` call the same LAPACK routines as `np.linalg.solve`, but
  bit-for-bit equality is not guaranteed, and the comparison may have to
  become one to rounding.

## Consequences

- A user script goes from five calls to two:
  `rad = Radiator(disc, v0, kf, medium)` and
  `rad.field(targets).pressure(rad.strengths)`.
- There are two routes to the same strengths. This is survivable for the
  same reason as the wrappers in ADR 0014: one implementation behind both,
  and tests that hold them equal bit for bit.
- The benchmarks in `validation/` keep the manual route. They need the
  matrix for its condition number and compare both branches over one
  `Source`, which a `Radiator` with one `solver` does not provide.
- Construction costs one `N x N` assembly and solve on the solved branch.
  A radiator is built once per surface, velocity and frequency. To change
  any of them, build another instance. Until the factorization is kept,
  a sweep over many `v0` refactors the matrix each time; a script that
  needs the sweep now uses the step-by-step route.
- One surface radiating into one fluid, as in the rest of the package.
  Several surfaces that see each other would need coupled assembly, and
  this class makes no claim about it.
