# 0020 - Several surfaces radiate as one `Radiator`, joined by `from_surfaces`

Status: accepted
Date: 2026-12-10

Related: 0002 (array shape and naming), 0008 (assembly lives in
`influence`, as functions), 0010 (`assemble_` reserved), 0016 (`Radiator`
binds steps two to four; amended here), 0017 (one mesh type with per-node
fields).

## Context

A levitator has two surfaces or more: two facing transducers, a transducer
and a reflector, an array of emitters. ADR 0016 closed with the remark that
several surfaces that see each other would need coupled assembly, and that
`Radiator` made no claim about it.

The coupled system is Eq. 2.49 of Placko and Kundu, chapter 2, without the
inclusion. For K surfaces it is one block per pair of surfaces,

    sum_j M_ij A_j = V_i,    i = 1 .. K,

where `M_ij` is the normal velocity at the collocation points of surface `i`
due to the sources of surface `j`. The uncoupled approximation keeps only the
diagonal blocks: each surface is solved as if it were alone, and the fields
are added.

Two facts, measured on 10 Dec 2026, settled the design.

**A joined mesh already is the coupled system.** Proposed by the author,
after a block-assembly design had been discussed. Since ADR 0017, normals,
tangents and areas are per node, so the points of several surfaces
concatenated form a valid `Mesh`. `Radiator` builds the matrix of all its
sources against all its collocation points, which on a joined mesh contains
every block `M_ij`. On two facing discs of 124 nodes, 30 mm apart, the
strengths of `Radiator` on the joined mesh agreed with the four blocks
assembled and solved by hand to 4e-16, relative.

**The coupling is not negligible at levitator distances.** On the same pair
(radius 5 mm, rings at lambda/10, 40 kHz in air, both `v0 = 0.5` m/s), the
coupled strengths differed from the uncoupled ones by 27 % (L2, relative to
the uncoupled), and `|p|` on 50 points of the axis from 2 to 28 mm by 14 %
(L2, relative to the coupled field). On two 23-node discs the difference falls
roughly as one over the gap: 26 % at 30 mm, 9.0 % at 100 mm, 3.3 % at 300 mm,
0.98 % at 1 m.

The uncoupled case needs nothing new. A `Field` over the concatenated source
layers, evaluated with the concatenated strengths, equals the sum of one
`Field` per radiator: 6e-16, 8e-16 and 9e-16 relative in pressure, velocity
and velocity gradient.

## Decision

**`Radiator.from_surfaces(surfaces, kf, medium, *, solver="solved",
alpha=0.25)`**, a class method that returns an ordinary `Radiator`.

**`surfaces` is a list of `(mesh, v0)` pairs.** Each velocity travels with
its mesh until the moment they are joined, so the caller never writes the
concatenated `v0` and cannot misalign it. Each `v0` is a scalar, extended to
every node of its own mesh, or one value per node of its own mesh; the rule
is the one of the constructor, applied surface by surface.

**The method joins and calls the constructor, nothing else.** Points,
normals, tangents and cell areas are concatenated in the order of the list,
and `cls(joined_mesh, joined_v0, kf, medium, solver=solver, alpha=alpha)`
does the rest. The strengths are therefore coupled by construction, and the
tests hold the method to the constructor on a mesh joined by hand, bit for
bit.

**The joined mesh** has `grid_shape=None`, always: the points of two grids
are not one grid, and a `grid_shape` that only matched the total count would
make a later `reshape` mix the surfaces. `exact_area` is the sum of the
exact areas when every piece has one, and `None` otherwise.

**Validation before anything is joined, naming the surface.** `solver` is
checked first. Then an empty list, a piece that is not a `Mesh`, a curve,
and a `v0` of the wrong shape each raise with the index of the surface, from
0, as in `surfaces[i]`.

**`solver="baffled"` is allowed** and joins the meshes in the same way. It
holds only if every surface lies in the plane of one rigid infinite baffle,
as a flat array does; it does not hold for surfaces that face each other.
As with the constructor, nothing can check it.

**The uncoupled solution has no method.** It is one `Radiator` per surface,
with the fields added. That is two or three lines in a script and involves
no ordering that can go wrong, since each radiator carries its own strengths.

**`mesh` does not change.** Joining lives in `radiator.py`, next to the
velocities, because `mesh` knows only geometry and the order of `v0` is not
geometry.

## Alternatives considered

- **A `coupled=True | False` flag on one assembly that zeroes the cross
  blocks.** Correct physics, but a dense factorization does not exploit the
  zeros. Two surfaces of 3000 nodes: `LU(6000)` takes 11.75 s and 576 MB
  whether or not the cross blocks are zero, against 3.06 s and 2 x 144 MB
  for two `LU(3000)`. Paying the coupled price for the uncoupled answer.
- **An `assemble_` function in `influence` that places the blocks.** Not
  needed: on a joined mesh `compute_euler_gradn_green_TS` produces every
  block in one call. The name stays reserved (ADR 0010) for the day blocks
  must be placed explicitly, for instance to reuse one factorization across
  identical emitters.
- **A sibling class (`RadiatorGroup`) holding several radiators.** It would
  duplicate `strengths` and `field` and bring a second public type, for a
  result that the joined mesh already is.
- **Widening `Radiator` to accept a list in `mesh`.** Every attribute would
  mean two things depending on the type of `mesh`, the annotation would lie,
  and the baffled branch would have to be refused for one type only. A
  prototype also showed the body of `__post_init__` copied into a loop: two
  copies of the same physics, of which only one is held bit for bit.
- **A joining function in `mesh`.** Rejected by the author: the caller would
  concatenate `v0` by hand, in an order nothing checks.
- **Two parallel sequences, one of meshes and one of velocities.** A
  forgotten entry changes a length and can be detected; two swapped
  velocities cannot.
- **Loose pairs, `from_surfaces(pair_0, pair_1, ..., kf=..., medium=...)`.**
  Reads well, but a variable number of positional arguments forces `kf` and
  `medium` to be keywords, unlike the constructor.
- **A sparse block matrix for the uncoupled case.** Each block is dense:
  on a disc of 1110 nodes, 0 of 1 232 100 entries are zero, and the smallest
  is 3e-5 of the largest. On two such discs: separate blocks 0.16 s and
  39 MB, SuperLU on the block-diagonal matrix 0.38 s and 49 MB before
  factorization, dense with zero blocks 0.63 s and 79 MB.

## Deferred

- **One factorization for identical emitters.** The diagonal block of a
  surface does not change under a rigid motion: a disc moved and turned to
  axes `(0, 0, -1)`, `(1, 0, 0)` and `(1, 1, 1)` kept its matrix to 7e-16,
  8e-15 and 2e-14, relative. In the uncoupled case, N identical emitters
  need one factorization and N right-hand sides. Not implemented: nothing
  calls for it yet.
- **The node count of each surface on the result**, to split strengths or
  velocities back by surface. Not needed yet; it would be a new attribute of
  `Radiator`, `None` for a single mesh.

## Consequences

- ADR 0016's closing statement, that `Radiator` makes no claim about
  several surfaces, no longer holds: through `from_surfaces` it solves them
  coupled. The constructor, its tests and the rest of ADR 0016 are
  unchanged.
- The cost is the one of the joined system: one factorization of
  `(sum N_i)^3`, paid at construction, as for any `Radiator`.
- The default of `alpha` is written twice, in the constructor and in the
  method. The test of one surface calls the method without `alpha`, so a
  change in one default and not the other fails it.
- A rigid reflector would be a surface with `v0 = 0`, as `solve_strength`
  already says. No benchmark of a reflector exists yet: that is the
  reflection milestone, and the docstring does not claim it.
- The method was written by the author; the tests and this record by Claude
  (Opus 5.5), reviewed by the author.
