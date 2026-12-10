# 0018 - The tangent is azimuthal on every surface; the disc defaults to rings

Status: proposed (validation choice decided 10 Dec 2026)
Date: 2026-12-10

Related: 0004 (the mesh owns the frame), 0007 (`xi*` displaces the
collocation points), 0017 (one mesh type).

## Context

The tangent exists for one reason: `Source` offsets each collocation point by
`xi*` along it. At `v0.2.0` every constructor chose it differently: the first
in-plane axis on flat shapes, the spiral tangent on the sphere, the
generatrix on the cone, the meridian on a surface of revolution.

Measured in the sandbox on 9 Dec 2026, against the closed form, BEM and the
Gor'kov force on the axis (`bitacora_2026-12-09.md` and its annexes):

- On the closed cone, the generatrix gave 9-23 % error, rings with an
  azimuthal tangent 2.9 % at `lambda/12`.
- On the disc, the fixed `x` tangent leaves a spurious lateral force on the
  axis of `1e-2` to `1e-1` of `F_z`; rings with an azimuthal tangent bring it
  to `1e-5`-`1e-7`.
- The sphere's spiral tangent is already azimuthal: measured on 10 Dec, the
  median angle to the exact azimuthal direction is 0.00-0.02 degrees, the
  95th percentile at most 0.22, and only the node nearest each pole reaches
  22.6 degrees.

## Decision

**The tangent of every surface is the azimuthal direction about the axis the
surface was built around**, `z x r / |z x r|` in the canonical frame. A node on
the axis, where that direction does not exist, gets the first in-plane axis.
Flat shapes without an axis of revolution (`rectangle`, `hex_rectangle`,
`plane_from_points`) use their center. **No constructor puts a node where the
normal is undefined**: the tip of a cone is left empty and its first band is a
ring of at least three nodes. A smooth pole on a surface of revolution keeps
one node, with the axis as normal.

**`circle` covers the disc with equal-area rings by default**; `"vogel"`,
`"hex"` and `"rect"` remain as options. **The cone and every surface of
revolution use the same rings.** The sphere keeps its Fibonacci spiral.

## Measured, `validation/`, sandbox, 10 Dec 2026

Three columns: `v0.2.0` (Vogel disc, `x` tangent), the Vogel disc with the
azimuthal tangent, and the new default (rings, azimuthal tangent). Meshes
`lambda/10`, `/20`, `/40`; `alpha = 0.25` unless stated; per cent.

| Figure | `v0.2.0` | Vogel + `phi` | rings + `phi` |
|---|---|---|---|
| Piston axis, solved L2 | 2.62 / 2.41 / 2.34 | 2.62 / 2.62 / 2.69 | 2.56 / 2.22 / **1.92** |
| Piston axis, solved Linf | 3.40 / 1.90 / 1.97 | 2.59 / 2.11 / 2.30 | **9.49 / 4.51** / 2.25 |
| Piston axis, Rayleigh L2* | 0.119 / 0.056 / 0.028 | same | **0.778 / 0.297 / 0.116** |
| Piston axis, cond | 2.04 / 2.10 / 2.14 | 2.01 / 2.03 / 2.03 | 2.21 / 2.04 / 2.07 |
| `alpha` 0.10, `lambda/20`, L2 / Linf | 1.90 / 1.61 | 1.94 / 1.65 | 2.60 / **13.01** |
| Directivity L2, `lambda/20`, `/40` | 1.52 / 0.93 | 1.52 / 0.95 | **1.25 / 0.81** |
| Gor'kov piston, baffled U* | 7.7e-4 / 5.4e-5 / 3.7e-6 | same | **6.3e-1 / 1.7e-1 / 4.6e-2** |
| Gor'kov piston, solved U far | 0.939 / 0.844 / 0.724 | 0.954 / 0.922 / 0.808 | 1.044 / 0.730 / **0.478** |
| Gor'kov piston, solved U near | 0.99 / 1.60 / 2.18 | 0.76 / 2.02 / 2.57 | 0.97 / 1.05 / **1.09** |
| Gor'kov piston, solved F near | 1.66 / 1.36 / 2.03 | 1.40 / 1.81 / 2.50 | **0.96 / 1.01 / 0.94** |
| Pulsating sphere, L2 (`/6`, `/10`, `/14`) | 1.74 / 1.70 / 1.54 | -- | 1.75 / 1.70 / 1.54 |
| Pulsating sphere, phase, degrees | 2.86 / 1.50 / 1.28 | -- | 2.72 / 1.42 / 1.22 |

Where the losses come from, separated by building `Source` by hand with each
combination of mesh and tangent:

- **The `Linf` peak is at `z = 0`, on the face, and belongs to the ring mesh,
  not to the tangent**: with rings and the `x` tangent it is 8.66 / 4.35 / 2.21
  per cent. The ring disc has a node on the center, and the first point of
  the axis line sits exactly on it. The Vogel disc has none.
- **The baffled branch on the axis is a quadrature in `r**2`.** Vogel puts
  every node at its own radius, a midpoint rule with `N` nodes; rings put
  them on about `sqrt(N)` radii. Same mesh effect with either tangent.
- **The azimuthal tangent on the Vogel disc** loses 0.2-0.35 points of axial
  L2 at `lambda/20` and `/40` and stops converging, as on 9 Dec.

## Alternatives considered

- **Keep each constructor's own tangent.** Rejected on the cone figures above.
- **Vogel as the default disc, with the azimuthal tangent.** Keeps the
  baffled branch's quadrature, loses axial accuracy on the solved branch.
- **Rings without a center node** on the disc. Not measured; it would remove
  the node under the axis that produces the `Linf` peak, and it would change
  the disc that the 9 Dec measurements validated.
- **Averaging four collocation points** for shapes with no axis. Kept for
  later; it costs four times the assembly.

## Consequences

- Two `validation/` assertions were calibrated on Vogel and fail with the
  ring disc: `RAYLEIGH_TOL = 1e-3` (measured 1.16e-3 at `lambda/40`) and
  `PISTON_BAFFLED_TOL = 1e-6` (measured 4.6e-4). **Decided by the author on
  10 Dec 2026: those two checks pin `lattice="vogel"`, and everything else
  runs on the default rings.** They test that the baffled sum reproduces the
  Rayleigh integral, and the Vogel disc is the one that does so on the axis;
  the tolerances stay where they were. All 24 `validation/` tests pass.
- Users of the baffled branch on a disc get better on-axis accuracy from
  `lattice="vogel"`; the `circle` docstring says so.
- The rectangle's azimuthal tangent is not measured.
