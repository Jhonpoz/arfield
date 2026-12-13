# 0021 - `Radiator` takes K velocity columns, solved with one factorization

Status: proposed
Date: 2026-12-13

Related: 0002 (array shape and naming), 0016 (`Radiator` binds steps two to
four; amended here), 0020 (several surfaces radiate as one `Radiator`;
amended here, and its deferred "one factorization, N right-hand sides").

## Context

Phase optimization, and any sweep of delay laws over one geometry, asks for
the field of the same surfaces under many velocity distributions. The
influence matrix depends on the geometry, `kf`, the medium and `alpha`, not
on `v0`. Building one `Radiator` per distribution repeats the
factorization, which is almost all of the cost.

The problem is linear in `v0`, coupling included. With one basis column per
transducer (1 on its nodes, 0 elsewhere), the solution for weights
`w_k = a_k exp(i phi_k)` is `strengths @ w`, and the field follows by the
same sum. Measured on two facing discs and a rigid plate, solved coupled:
`strengths @ w` matched the direct solve with those phases to 1e-12, and so
did the velocity built from it.

Measured on a sphere of 2309 nodes, 13 Dec 2026, on a Ryzen 5 5600X with
`OPENBLAS_NUM_THREADS=6`, at 6de95cb (this change on `main`):

| K | one factorization, K columns | K `Radiator`s |
|---|---|---|
| 1 | 0.33 s | 0.33 s |
| 8 | 0.34 s | 2.65 s |
| 32 | 0.34 s | 10.6 s |

`Field` already evaluates `(N, K)` strengths with one `(M, N)` temporary
whatever K is (#47). Same machine, threads and commit, `M = 10000`, K = 32:
the velocity gradient takes 0.84 s against 20.9 s looping over columns, and
the velocity 0.28 s against 6.8 s, with the same peak (426 and 416 MB).

## Decision

**`v0` may be `(N, K)`.** Column k is one complete case. `strengths` comes
out `(N, K)`, column for column, and `v0` is stored `(N, K)`, read-only,
like the `(N,)` one. A scalar and `(N,)` behave as before.

**One factorization, K right-hand sides, at construction.** Nothing else in
`__post_init__` changes: the solved route hands `(N, K)` to
`solve_strength`, which solves every column with one factorization; the
baffled route multiplies by the cell areas as a column. ADR 0016's
"everything is computed at construction" holds.

**`from_surfaces` takes `(n_i, K)` per surface.** Every surface given as
`(n_i, K)` must share K, or `ValueError` names the values. A scalar or
`(n_i,)` surface holds in every column, which is what a rigid reflector
(`v0 = 0`) needs: its effect is in the matrix, not in `v0`.

**One rule, written once.** A private `_as_v0` validates and normalizes
`v0` for the constructor and for each surface of `from_surfaces`, so the
two cannot drift apart.

**`gorkov` does not take the K axis.** `p`, `v` and `dv` are linear in the
strengths and carry K; `U` and the force are quadratic in the field, so
the caller combines `p`, `v` and `dv` with the weights first. The
`Radiator` docstring says so.

**The axis of K goes after the node axis.** `(N, K)` in, `(N, K)` out, and
`Field` puts it after the target axis, `(M, K, 3)`, keeping the component
axis last (ADR 0002).

## Alternatives considered

- **A loop of `Radiator`s.** Needs nothing new; costs K factorizations,
  11.5 s against 0.36 s at K = 32 above.
- **Keeping the factorization in `Radiator` and a method to solve a new
  `v0` later.** Breaks ADR 0016 (everything at construction, frozen) and
  keeps an `(N, N)` array alive for the life of the object. With the basis
  columns, superposition already gives any later combination without a
  solve.
- **A `v0="basis"` shortcut in `from_surfaces`** that writes the one-hot
  columns itself. Easier to write, and the caller cannot misplace an index,
  but a special value in an array argument. Rejected by the author in
  favor of a separate function (deferred, below).
- **A separate `factor` / `solve` pair of public functions.** The
  step-by-step route already allows it with `scipy.linalg`; `Radiator` is
  the short route and stays one call.

## Deferred

- **A function that builds the basis columns**, one block of ones and
  zeros per emitter, to pass as the `(n_i, K)` velocities of
  `from_surfaces`. A separate function, not a special value of `v0`.
  Decided by the author; not in this change.
- **Gor'kov with K columns.** Not linear in the field, so it would mean a
  potential per column (K independent cases), not a combination; nothing
  calls for it yet.
- **The node count of each surface on the result** (ADR 0020, deferred
  there too): with basis columns it would also say which column belongs to
  which surface.

## Consequences

- ADR 0016's rule that `v0` is a scalar or one value per node, and ADR
  0020's per-surface version of it, widen to `(N, K)` and `(n_i, K)`. The
  test that refused `(N, 1)` now refuses wrong row counts instead.
- Code that only passes `(N,)` sees no change.
- The deferred item of ADR 0020, one factorization for N right-hand sides,
  is done for the coupled case. The uncoupled one, identical emitters
  sharing a diagonal block, is still open.

Written with the assistance of Claude (Anthropic); decided and reviewed by the
author.
