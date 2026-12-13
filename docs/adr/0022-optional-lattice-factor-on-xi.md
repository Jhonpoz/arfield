# 0022 - An optional factor on `xi`, tabulated by lattice

Status: accepted
Date: 2026-12-13

Related: 0004 (the mesh owns the frame; it describes `xi` as the one-source
closed form, which stays as `xi*`), 0007 (`xi` displaces the collocation
points; unchanged), 0018 (the azimuthal tangent and the ring disc, whose
figures are the baseline here).

## Context

`tangent_displacement` gives `xi*`, the offset at which the field of a cell's
own source equals its mean over the disc of the cell's area. The neighbors
are left out, and they carry about 40 percent of the mean at
`alpha = 0.25`. At `xi*` they sit below their own mean, so on a hexagonal
lattice the boundary condition is imposed 2.9 percent low
(`xi_deduccion.pdf`). The bias is a plateau: it does not fall with the mesh.

The offset that zeroes it, `xi0 = f * xi*`, has `f = 0.9728` on the infinite
hexagonal lattice at `alpha = 0.25`. On the other lattices of `arfield`:

- The Fibonacci sphere: the hexagonal factor takes the bias from -1.6 to
  -0.1 percent. Measured, not derived.
- Rings: integrated over the real cells, the factor follows the aspect ratio
  of the cells, 0.981 to 1.000 at `alpha = 0.25` depending on the mesh. No
  single number.
- Vogel: no calibration of its own.

Measured on 13 Dec 2026, Ryzen 5 5600X, `OPENBLAS_NUM_THREADS=6`, `main` at
aeeafbb against the factor applied by lattice, solved branch,
`alpha = 0.25`, errors in percent. Scripts and outputs are in
`docs/xi_factor_runs/` (`b5_main.txt`, `b5_branch.txt`, `linf_where.txt`):

| Case | Factor 1 | With factor |
|---|---|---|
| Pulsating sphere, L2, lambda/6, /10, /14 | 1.75 / 1.70 / 1.54 | 0.51 / 0.40 / 0.20 |
| Rigid sphere, L2, lambda/32 | 2.12 | 0.16 |
| Piston axis, `hex`, lambda/40, L2 / L-inf | 2.83 / 2.44 | 0.83 / 2.79 |
| Piston axis, `vogel`, lambda/40, L2 / L-inf | 2.69 / 2.30 | 1.02 / 1.88 |
| Piston axis, `hex`, lambda/10, L2 / L-inf | 2.04 / 7.33 | 2.40 / 8.15 |
| Piston axis, `vogel`, lambda/10, L2 / L-inf | 2.62 / 2.59 | 2.66 / 4.46 |

The ring disc does not change: its factor is 1. On `hex` the L-inf with the
factor falls at `z = 0`, on the surface itself; beyond one pitch it goes
from 2.44 to 1.38 at lambda/40, but from 1.35 to 3.16 at lambda/10. On
`vogel` it falls 1.75 to 4 pitches from the surface. On coarse discs the
near field gets worse with the factor.

On a fictitious resonance (`docs/xi_factor_runs/peak_probe.py` and
`resonance_cond.txt`): the peak is set by `k a_s`,
not by `ka`. With `k a_s` on the first zero of `j_0`, rigid sphere at
lambda/16, the error goes from 39.2 to 40.4 percent and `cond` from 60 to
291. The factor does not remove the resonance, since it does not move
`a_s`. On the flank, `k a_s = 3.13`, it goes from 28.0 to 10.8 percent and
`cond` from 42 to 76: there the error was mostly the bias of `xi`
amplified by `cond`.

## Decision

**A factor on `xi`, tabulated by lattice and optional.**

- `Source` takes it as a number, `xi_factor`, scalar or one per node,
  default 1. With the default, `xi`, `collocation` and `positions` are those
  of the one-source rule, bit for bit.
- `lattice_factor(alpha, lattice)` holds the table: hexagonal, alpha 0 to 1,
  PCHIP. `fibonacci` and `vogel` take it, `ring` and `rect` return 1.
- The mesh carries the name of its lattice in `Mesh.lattice`, set by the
  constructors.
- `Radiator` and `from_surfaces` take `xi_factor=1` by default, so they give
  what they gave before. `xi_factor=None` takes the factor of each mesh's
  lattice, surface by surface.

Optional, not automatic, because it helps on closed Fibonacci spheres and
fine discs but makes the near field worse on coarse hexagonal and Vogel
discs, and an open Fibonacci surface with an edge is not validated.

## Alternatives

- **One hexagonal factor, automatic** (#44). Rejected: it worsens coarse
  discs, and it would apply to rings, whose factor is not that number.
- **Automatic only on Fibonacci.** Strong evidence on the closed sphere.
  Not taken: the cap, Fibonacci with an edge, is not validated, and the
  only reference at hand (O'Neil, which assumes a baffle) does not converge
  to the open cap.
- **A factor per node.** `Source` already takes one, so nothing in this
  decision prevents it. No rule to compute it near the edge.
- **A factor from the mean aspect of the ring cells.** The spread within one
  mesh is about 2 percent; no single number.
- **A flux correction**, imposing the mean velocity over the cell by
  quadrature. Exact for the cell, but each row of the matrix becomes a
  quadrature.
- **Nyström**, collocation on the cell with a corrected self term. A
  different method.

## Deferred

- Rings of fixed aspect in `_ring_lattice`, which would make one factor
  hold for the ring disc.
- Vogel calibrated with exact cells.
- The cap against the BEM of the closed body (scripts of 9 Dec 2026, kept
  by the author).
- Making the factor automatic, once that evidence exists.

## Consequences

- Code that does not pass `xi_factor` sees no change, and the tables of
  `validation/` assert on factor 1. The case with factor is printed beside
  them.
- The resonance test of the rigid sphere measures on the peak of `k a_s`.
- `tangent_displacement` stays as it is: it gives `xi*`. ADR 0004 and 0007
  still describe it correctly.

Written with the assistance of Claude (Anthropic); decided and reviewed by the
author.
