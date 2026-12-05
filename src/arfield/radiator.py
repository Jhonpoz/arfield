"""A radiating surface with its source strengths already obtained."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

import numpy as np
from numpy.typing import ArrayLike

from .field import Field
from .influence import compute_euler_gradn_green_TS
from .medium import Medium
from .mesh import Mesh
from .solver import baffled_strength, solve_strength
from .source import Source

__all__ = ["Radiator"]

SOLVERS = ("solved", "baffled")


@dataclass(frozen=True, eq=False)
class Radiator:
    """A surface, its velocity, and the strengths that reproduce it.

    Steps two to four of the method in one call: the mesh becomes a `Source`
    layer, the layer gets its strengths, and `field` hands both to step five.
    Nothing here is new. It is the sequence every benchmark in
    ``validation/`` writes by hand, run once at construction, and the tests
    hold it to that sequence bit for bit. The pieces stay public; this class
    is for the script that wants a field and not the matrix behind it.

    ``solver="solved"`` imposes the normal velocity at the collocation
    points and solves the linear system; it holds for any geometry.
    ``solver="baffled"`` assigns each element its strength through
    `solver.baffled_strength`, the discretized Rayleigh integral, and is
    valid only for a surface in a rigid infinite baffle. Nothing here can
    check that hypothesis: on a surface radiating into free space the
    baffled branch returns plausible numbers and warns about nothing.

    Frozen, for the same reason as `Source`: ``strengths`` is derived, and
    rebinding any input afterwards would leave a radiator whose strengths
    belong to another surface, velocity or frequency. ``v0`` and
    ``strengths`` are also marked read-only. ``eq=False`` because a
    generated ``__eq__`` on a class holding arrays raises.

    Parameters
    ----------
    mesh : Mesh
        The radiating surface, already placed and oriented.
    v0 : complex or array_like, shape (N,)
        Normal velocity of the surface, in m/s, peak, complex. A scalar is
        a uniform piston; an array of one value per mesh node carries the
        per-element phase of a phased array. Stored as a read-only
        ``(N,)`` complex128 copy; the array passed in is left untouched.
    kf : float
        Wavenumber of the fluid, in rad/m.
    medium : Medium
        The fluid the surface radiates into.
    solver : {"solved", "baffled"}, optional, keyword-only
        Which route obtains the strengths. Default ``"solved"``.
    alpha : float, optional, keyword-only
        Retreat of the sources behind the surface, as a fraction of the
        element size, passed to `Source`. Default 0.25.

    Attributes
    ----------
    source : Source
        The layer of point sources built from ``mesh`` with ``alpha``.
    strengths : ndarray, shape (N,)
        Complex128, read-only. Source strengths in Pa*m, one per node, in
        mesh order.

    Raises
    ------
    ValueError
        If ``solver`` is not one of the two names, or ``v0`` is neither a
        scalar nor of shape ``(N,)``. Both are checked before anything is
        assembled.

    Examples
    --------
    >>> disc = mesh.vogel_circle(radius, pitch)  # doctest: +SKIP
    >>> rad = Radiator(disc, 0.5, kf, Medium(c=343.0, rho=1.2))  # doctest: +SKIP
    >>> p = rad.field(targets).pressure(rad.strengths)  # doctest: +SKIP
    """

    mesh: Mesh
    v0: ArrayLike
    kf: float
    medium: Medium
    _: KW_ONLY
    solver: str = "solved"
    alpha: float = 0.25

    def __post_init__(self) -> None:
        if self.solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {self.solver!r}")

        n = len(self.mesh)
        v0 = np.asarray(self.v0, dtype=np.complex128)
        if v0.ndim > 1 or v0.size not in (1, n):
            raise ValueError(f"v0 must be a scalar or shape ({n},), got {v0.shape}")
        v0 = np.array(np.broadcast_to(v0, n), dtype=np.complex128)

        source = Source(
            self.mesh.points,
            self.mesh.normals,
            self.mesh.tangents,
            self.mesh.cell_area,
            alpha=self.alpha,
        )

        if self.solver == "solved":
            matrix = compute_euler_gradn_green_TS(
                source.collocation,
                source.normals,
                source.positions,
                self.kf,
                self.medium.c,
                self.medium.rho,
            )
            strengths = solve_strength(matrix, v0)
        else:
            strengths = baffled_strength(
                v0, source.cell_areas, self.kf, self.medium.c, self.medium.rho
            )

        v0.flags.writeable = False
        strengths.flags.writeable = False
        object.__setattr__(self, "v0", v0)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "strengths", strengths)

    def field(self, targets: np.ndarray) -> Field:
        """Tables of ``targets`` against this radiator's source layer.

        The `Field` radiates from ``source.positions``, the layer behind
        the surface, not from the mesh points, and shares ``kf`` and
        ``medium``. Evaluate it with ``strengths``.
        """
        return Field(targets, self.source.positions, self.kf, self.medium)
