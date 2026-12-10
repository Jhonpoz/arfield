# 0017 - One `Mesh` type, every field per node, `None` where a field means nothing

Status: accepted
Date: 2026-12-10

Related: 0003 (frozen geometry), 0004 (the mesh owns the frame), 0016
(`Radiator`). Supersedes the part of 0004 that lets `normal` and `tangent` be
either `(3,)` or `(K, 3)`, and the rule that paths return a bare `(K, 3)`.

## Context

`mesh.py` at `v0.2.0` was the largest module of the package: 627 lines of code
out of 1019 in `src/` (docstrings and comments excluded), and 33 public names.
After this change it is 551 lines of code and 14 public names. Every constructor had its
own way of storing the frame: flat shapes stored one `normal` and one
`tangent` of shape `(3,)` and exposed per-node views through the properties
`normals` and `tangents`; curved shapes stored `(K, 3)`. `cell_area` was a
scalar everywhere, so a mesh with unequal cells could not be expressed, and
the experiments of 9 Dec 2026 that needed one built `Source` by hand. Paths
(`line`, `arc`) returned a bare `(K, 3)` array, so a script that used a disc
to radiate and a line to observe handled two kinds of object.

The same geometry is used both ways. A disc is a source and an observation
plane; a rectangle is a piston or the `xz` plane of a field map; a sphere is
the pulsating sphere or the surface around a particle. The role is decided
by the consumer: `Field` reads only points, `Source` reads points, normals,
tangents and areas.

## Decision

**One frozen `Mesh` type for every shape, with six fields, all per node:**
`points (K, 3)`; `normals (K, 3) | None`; `tangents (K, 3) | None`;
`cell_areas (K,) | None`; `exact_area float | None`; `grid_shape (n1, n2) |
None`. A surface fills the first four; a curve fills `points` only, and the
other three are `None`, together or not at all. `exact_area` is `None` on a
curve and wherever no closed form is known; `grid_shape` is set only when the
nodes form a grid. `area_ratio` is `None` when either of its two inputs is.

Every array is copied on construction and marked read-only, which closes the
aliasing that ADR 0003 prevents for `Source` and that `Source.cell_area`
still had.

**`Source` refuses `None`** in normals, tangents or areas, with a message that
names the curve constructors. Without that check, `np.array(None,
dtype=float)` is a 0-d NaN that broadcasts and yields NaN source positions
silently. `Radiator` inherits the check.

**The public surface of `mesh` is `Mesh`, `rotation`, `Profile`,
`profile_from_points` and the constructors.** Lattices, node counts and
closed-form areas are private.

## Alternatives considered

- **Two types by role**, one for sources and one for observation. Rejected:
  the same disc would have to be built twice or converted, and the role is
  acoustic knowledge the geometry module should not carry.
- **Two types by dimension**, `Surface` and `Curve` (the `Cloud` / `Path` /
  `Mesh` split delivered on 28 Oct 2026 and never merged). No `None`, and the
  error appears at attribute access. Rejected: one object to learn serves the
  dual use better, and the check in `Source` puts the error in a clear place.
- **Keep `(3,)` fields with per-node views.** Rejected: two spellings of one
  field, and a scalar `cell_area` that cannot express unequal cells.

## Consequences

- Public API change. `vogel_circle`, `polygon`, `cylinder` and the lattice,
  count and area helpers are gone; `cell_area` becomes `cell_areas`; `line`
  and `arc` return a `Mesh` and callers read `.points`.
- Memory is seven floats per node, against `16 N**2` bytes for the matrix.
- A curve passed where a surface is needed fails in `Source`, not in `mesh`.
- `polygon` is replaced by `plane_from_points(uv, cell_areas)`: the caller
  decides which nodes are inside and how much area each one holds. There is
  no closed form to compare against, so `area_ratio` is `None` there.
