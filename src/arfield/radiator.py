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
    >>> disc = mesh.circle(radius, pitch)  # doctest: +SKIP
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
        if v0.ndim == 2 and v0.shape[0] == n:
            # Experiment: K right-hand sides, one column per case, one LU.
            v0 = np.array(v0, dtype=np.complex128)
        elif v0.ndim > 1 or v0.size not in (1, n):
            raise ValueError(
                f"v0 must be a scalar or shape ({n},) or ({n}, K), got {v0.shape}"
            )
        else:
            v0 = np.array(np.broadcast_to(v0, n), dtype=np.complex128)

        source = Source(
            self.mesh.points,
            self.mesh.normals,
            self.mesh.tangents,
            self.mesh.cell_areas,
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
            strengths = solve_strength(matrix, v0, overwrite=True)
        else:
            cell_areas = source.cell_areas
            if v0.ndim == 2:
                cell_areas = cell_areas[:, None]
            strengths = baffled_strength(
                v0, cell_areas, self.kf, self.medium.c, self.medium.rho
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

    @classmethod
    def from_surfaces(
        cls,
        surfaces: list[tuple[Mesh, ArrayLike]],
        kf: float,
        medium: Medium,
        *,
        solver: str = "solved",
        alpha: float = 0.25,
    ) -> Radiator:
        """One radiator out of several surfaces, solved together.

        The meshes are joined into one, in the order given, so
        ``solver="solved"`` is coupled: the matrix includes the cross blocks,
        and each surface sees the others. For the uncoupled solution, build
        one `Radiator` per surface and add the fields.

        ``solver="baffled"`` ignores the coupling, and holds only if every
        surface lies in the plane of the same rigid infinite baffle, with the
        same normal, as in a flat array. It does not hold for surfaces that
        face each other.

        Parameters
        ----------
        surfaces : list of (Mesh, v0) pairs
            Each surface with its normal velocity, in m/s, peak, complex: a
            scalar, which extends to every node of that mesh, or one value
            per node of that mesh.
        kf : float
            Wavenumber of the fluid, in rad/m, the same for every surface.
        medium : Medium
            The fluid the surfaces radiate into.
        solver : {"solved", "baffled"}, optional, keyword-only
            As in `Radiator`. Default ``"solved"``.
        alpha : float, optional, keyword-only
            As in `Radiator`, the same for every surface. Default 0.25.

        Returns
        -------
        Radiator
            Its ``mesh``, ``v0`` and ``strengths`` follow the order of
            ``surfaces``: first the nodes of surface 0, then those of
            surface 1, and so on. ``mesh.exact_area`` is the sum of their
            exact areas, or ``None`` if any of them is unknown, and
            ``mesh.grid_shape`` is always ``None``.

        Raises
        ------
        ValueError
            If ``surfaces`` is empty, ``solver`` is not one of the two names,
            a mesh is a curve, or a ``v0`` is neither a scalar nor one value
            per node.
        TypeError
            If a mesh is not a `Mesh`.

        Notes
        -----
        The error messages name the surface by its index from 0: "surface 1" is
        ``surfaces[1]``, the second one.

        Examples
        --------
        Two pistons facing each other. Each ``v0`` is along the normal of its
        own mesh, so with equal values both push into the gap at once:

        >>> bottom = mesh.circle(radius, pitch)  # doctest: +SKIP
        >>> top = mesh.circle(  # doctest: +SKIP
        ...     radius, pitch, center=(0, 0, gap), axis=(0, 0, -1)
        ... )
        >>> rad = Radiator.from_surfaces(  # doctest: +SKIP
        ...     [(bottom, 0.5), (top, 0.5)], kf, Medium(c=343.0, rho=1.2)
        ... )
        >>> p = rad.field(targets).pressure(rad.strengths)  # doctest: +SKIP
        """
        # Radiator checks it too, but only once the meshes are joined.
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")

        points_list = []
        normals_list = []
        tangents_list = []
        cell_areas_list = []
        exact_area_list = []
        v0_list = []

        if not surfaces:
            raise ValueError("surfaces list is empty")

        for i, (mesh, v0) in enumerate(surfaces):
            if not isinstance(mesh, Mesh):
                raise TypeError(
                    f"mesh from surface {i} must be a Mesh, got {type(mesh).__name__}"
                )
            if mesh.normals is None or mesh.tangents is None or mesh.cell_areas is None:
                raise ValueError(
                    f"mesh from surface {i} is a curve, which can be observed but "
                    "cannot radiate"
                )
            n = len(mesh)
            v0 = np.asarray(v0, dtype=np.complex128)
            if not (v0.ndim == 2 and v0.shape[0] == n) and (
                v0.ndim > 1 or v0.size not in (1, n)
            ):
                raise ValueError(
                    f"v0 from surface {i} must be a scalar or shape ({n},) "
                    f"or ({n}, K), got {v0.shape}"
                )
            if v0.ndim < 2:
                v0 = np.array(np.broadcast_to(v0, n), dtype=np.complex128)

            v0_list.append(v0)
            points_list.append(mesh.points)
            normals_list.append(mesh.normals)
            tangents_list.append(mesh.tangents)
            cell_areas_list.append(mesh.cell_areas)
            exact_area_list.append(mesh.exact_area)

        # Experiment: with K columns anywhere, a (n,) velocity holds in every
        # column, which is what a rigid reflector (v0 = 0) needs.
        ks = {v.shape[1] for v in v0_list if v.ndim == 2}
        if len(ks) > 1:
            raise ValueError(f"every (n, K) v0 must share K, got {sorted(ks)}")
        if ks:
            k = ks.pop()
            v0_list = [
                v if v.ndim == 2 else np.repeat(v[:, None], k, axis=1) for v in v0_list
            ]

        if None in exact_area_list:
            exact_area = None
        else:
            exact_area = sum(exact_area_list)

        mesh_coupled = Mesh(
            np.concatenate(points_list),
            np.concatenate(normals_list),
            np.concatenate(tangents_list),
            np.concatenate(cell_areas_list),
            exact_area=exact_area,
        )

        return cls(
            mesh_coupled,
            np.concatenate(v0_list),
            kf,
            medium,
            solver=solver,
            alpha=alpha,
        )
