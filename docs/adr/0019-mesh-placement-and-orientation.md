# 0019 - Every surface is placed by `center` and `axis`; caps and cones are concave by default

Status: accepted
Date: 2026-12-10

Related: 0004 (the mesh owns the frame), 0017 (one mesh type).

## Context

At `v0.2.0` flat shapes were placed with `plane="xy" | "xz" | "yz"` and
`center`, an exact permutation of axes; curved shapes with `center`, `axis`
and the minimal rotation taking `+z` to `axis`. Two placement paths, two
private helpers (`_embed`, `_placed`), and every flat shape tested in three
planes. `sphere`, `cone` and `surface_of_revolution` took `outward=True` by
default, so the concave face of a cap -- the face of a focused transducer and
of every levitator bowl -- needed an argument on every call.

The author set the priority for placement on ease of use from outside and on
efficiency: one call that leaves the mesh where it goes, with no intermediate
object.

## Decision

**Every surface is built in a canonical frame -- flat ones in `z = 0`, the rest
about the `z` axis, centered on the origin -- and placed by the same two
arguments, `center` and `axis`.** `Mesh.rotated` and `Mesh.translated` remain
for moving a mesh afterwards. One private helper places every surface.

**The frame `axis` defines.** `axis` is where `+z` goes. The first in-plane
axis `u` is `+x` projected onto the plane perpendicular to `axis`, or `+y`
projected when `axis` lies along `x`; `v = axis x u`. The three coordinate
planes come out with their natural axes and with every matrix entry exactly
0 or 1:

| `axis` | `u`, `v` | normal |
|---|---|---|
| `(0, 0, 1)` | `x`, `y` | `+z` |
| `(0, -1, 0)` | `x`, `z` | `-y` |
| `(1, 0, 0)` | `y`, `z` | `+x` |

**Orientation.** `cone` takes `concave=True` by default: normals towards the
axis. `sphere` takes `concave=None`: a closed sphere points its normals
outwards, an open one (cap, zone) towards its center, and an explicit `True`
or `False` overrides either. `surface_of_revolution` keeps
`outward`, tied to the direction the profile is traversed, because a profile
can be concave in one stretch and convex in another.

## Alternatives considered

- **Canonical pose only, placed with `rotated` and `translated`.** One way to
  place and the least code to read. Rejected on the author's priority: two
  extra objects per placement and two extra calls in every script, although
  the cost measured is small (2.2 ms and 2.3 MB for a sphere of 31 574 nodes).
- **Keep `plane` for flat shapes.** Exact and familiar, but a second placement
  path and a string argument that covers only three orientations.
- **The minimal rotation from `+z` to `axis`** for the in-plane axes, as
  `v0.2.0` did for curved shapes. Proposed in discussion and replaced while
  writing the code: it puts `v` along `-z` for `axis = (0, 1, 0)` and `u`
  along `-z` for `axis = (1, 0, 0)`, so a field map in `xz` or `yz` would come
  out with a reversed or swapped axis. The projection rule gives the natural
  axes for the three coordinate planes and is exact there.
- **`concave=True` for every sphere.** One rule, and the first choice; the
  alternative was rejected then as a hidden rule. Reversed by the author on
  10 Dec 2026: a closed sphere built without the argument solved the wrong
  problem in silence. Measured on a pulsating sphere, in air at 40 kHz and
  `lambda/10`, the inward normals gave 1.13 times the exact pressure
  magnitude, some 85 degrees out of phase, at a radius of 0.6 `lambda`, and
  0.14-0.16 times at 1.0 `lambda`.
- **`concave` as a required argument.** Explicit, but it has to be written on
  every cap.

## Consequences

- `plane=` and `outward=` disappear from `circle`, `rectangle`, `sphere` and
  `cone`; scripts that used `outward=False` drop it. The pulsating sphere
  passes `concave=False`, which is also what a closed sphere gets by default.
- For `axis` exactly along `+x` the rule switches to `+y`; near it the frame
  turns quickly with `axis`. Only the in-plane orientation is affected, which
  matters for `rectangle` and `hex_rectangle`, and `rotated` turns a mesh
  within its plane when needed.
- `outward` on `surface_of_revolution` is the one orientation argument left
  that fails silently when wrong; its docstring says how to choose it.
