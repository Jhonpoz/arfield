"""Geometry for radiating surfaces and observation sets.

Every constructor here returns a `Mesh`, and every `Mesh` has the same fields.
A surface fills all of them. A curve -- `line`, `arc`, `curve_from_points` --
has points only, and the fields that mean nothing on a curve are ``None``. The
same object therefore serves to radiate and to observe: a consumer that needs a
surface reads the frame and the areas, and one that only evaluates a field
reads ``points``.

This module knows geometry and nothing else. It does not know what the points
will be used for.

Conventions
-----------
Per node
    On a surface, ``normals`` and ``tangents`` are ``(K, 3)`` and
    ``cell_areas`` is ``(K,)``, always, whatever the shape.

Placement
    Every surface is built in a canonical frame -- flat ones in the plane
    ``z = 0``, the rest about the ``z`` axis -- centered on the origin, and
    placed by two arguments, ``center`` and ``axis``. ``axis`` is where the
    canonical ``+z`` goes. The canonical ``+x``, the first in-plane axis
    ``u``, goes to ``+x`` projected onto the plane perpendicular to ``axis``,
    or to ``+y`` projected when ``axis`` lies along ``x``; the canonical
    ``+y``, the second in-plane axis ``v``, completes a right-handed frame.
    The three coordinate planes come out with their natural axes, exactly:

    ================  ===========  ===========
    ``axis``          ``u``, ``v``  normal
    ================  ===========  ===========
    ``(0, 0, 1)``     ``x``, ``y``  ``+z``
    ``(0, -1, 0)``    ``x``, ``z``  ``-y``
    ``(1, 0, 0)``     ``y``, ``z``  ``+x``
    ================  ===========  ===========

    `Mesh.rotated` and `Mesh.translated` move a mesh after construction.

Tangent
    The tangent of every surface is the azimuthal direction about the
    canonical axis, ``z x r / |z x r|`` in the canonical frame, carried along
    by the placement. A node on the axis, where that direction does not exist,
    gets the first in-plane axis ``u``. No constructor puts a node where the
    normal itself is undefined: the tip of a cone is never a node.

Node count
    ``pitch`` is read through the area of a hexagonal cell,
    ``sqrt(3) / 2 * pitch ** 2``. Every construction that takes a ``pitch``
    aims at that area per node, so meshes of the same ``pitch`` carry
    comparable cells whatever their shape.

Boundary nodes
    ``circle`` with ``lattice="hex"`` or ``"rect"``, ``rectangle`` and
    ``hex_rectangle`` cut a lattice with an outline and keep the nodes on it,
    within a relative tolerance of 1e-9. Their border cells count whole, so
    `Mesh.area_ratio` departs from 1 by roughly half a cell per unit of
    perimeter. The ring, Vogel and Fibonacci constructions build the outline
    into the sampling and have ``area_ratio`` equal to 1.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "Mesh",
    "Profile",
    "arc",
    "circle",
    "cone",
    "curve_from_points",
    "hex_rectangle",
    "line",
    "plane_from_points",
    "profile_from_points",
    "rectangle",
    "rotation",
    "sphere",
    "surface_of_revolution",
]

# Relative tolerance for a node lying on an outline or on the axis.
_RTOL = 1e-9

# Golden angle, pi * (3 - sqrt(5)) radians, about 137.5 degrees. The angular
# step of the Vogel and Fibonacci spirals: an irrational fraction of a turn, so
# the spiral never closes into spokes, and the worst-approximable one, so it
# takes longest to line up at any order.
_GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))

# Absolute tolerance on the cosine between normal and tangent. Large enough to
# absorb the round-off of a chain of rotations, small enough to refuse a
# genuinely skewed frame.
_ATOL_ORTHOGONAL = 1e-9

# Samples in t for the tables of a surface of revolution. The trapezoid rule
# gives the area exactly for a flat disc and a cone, whose integrands are
# linear in t, and to about 1e-9 relative on a curved meridian.
_TABLE_SAMPLES = 20_001

_LATTICES = ("ring", "vogel", "hex", "rect")
# What Mesh.lattice may hold: the lattices of circle, and the spiral of sphere.
_MESH_LATTICES = (*_LATTICES, "fibonacci")


# --------------------------------------------------------------------------
# the mesh object
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Mesh:
    """Points in space, with the frame and the areas of a surface when they apply.

    One type for every shape. On a surface all six fields are filled; on a
    curve only ``points``, and the rest are ``None``, because a curve has no
    normal, no tangent plane and no area.

    Frozen, and every array is a read-only copy of what was passed in. Points,
    normals and tangents only mean something together: rebinding one, or
    writing into it, would leave a frame that no longer describes its points
    without raising anything. To move a mesh, use `rotated` or `translated`,
    which move the whole frame. ``eq=False`` because a generated ``__eq__`` on
    a class holding arrays raises.

    Parameters
    ----------
    points : array_like, shape (K, 3)
        Node coordinates, in meters.
    normals : array_like, shape (K, 3), optional
        Unit normal at each node. ``None`` on a curve.
    tangents : array_like, shape (K, 3), optional
        Unit vector in the tangent plane at each node, perpendicular to its
        normal. ``None`` on a curve. The constructors here set it azimuthal;
        see the module docstring.
    cell_areas : array_like, shape (K,), optional
        Area each node stands for, in square meters, positive. ``None`` on a
        curve.
    exact_area : float, optional
        Area of the surface in closed form, in square meters. ``None`` on a
        curve and when no closed form is known, as for `plane_from_points`.
    grid_shape : tuple of int, optional
        ``(n1, n2)`` with ``n1 * n2 == K`` when the nodes form a grid, so that
        a per-node quantity ``q`` comes back as ``q.reshape(*grid_shape)``.
        ``None`` otherwise.
    lattice : {"ring", "vogel", "hex", "rect", "fibonacci"}, optional
        How the nodes were laid out: the ``lattice`` of `circle`, ``"rect"``
        for `rectangle`, ``"hex"`` for `hex_rectangle`, ``"fibonacci"`` for
        `sphere`, ``"ring"`` for `cone` and `surface_of_revolution`. ``None``
        on a curve and for nodes given by hand, as in `plane_from_points`.
        `Radiator` reads it to choose the factor on ``xi``
        (`source.lattice_factor`).

    Raises
    ------
    ValueError
        If any shape is wrong; if only some of ``normals``, ``tangents`` and
        ``cell_areas`` are given, since a surface needs all three and a curve
        none; if a normal or a tangent is not unit length, or a tangent is
        not perpendicular to its normal; if an area is not positive; if
        ``grid_shape`` does not multiply to ``K``; or if ``lattice`` is not
        one of the names, or is given on a curve.
    """

    points: np.ndarray
    normals: np.ndarray | None = None
    tangents: np.ndarray | None = None
    cell_areas: np.ndarray | None = None
    exact_area: float | None = None
    grid_shape: tuple[int, int] | None = None
    lattice: str | None = None

    def __post_init__(self) -> None:
        # np.array copies, so the mesh never shares memory with the caller and
        # the read-only flag below never lands on someone else's array.
        points = np.array(self.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
            raise ValueError(f"points must be (K, 3) with K > 0, got {points.shape}")
        if not np.all(np.isfinite(points)):
            raise ValueError("points must be finite")
        k = points.shape[0]

        frame = (self.normals, self.tangents, self.cell_areas)
        given = [field is not None for field in frame]
        if any(given) and not all(given):
            raise ValueError(
                "normals, tangents and cell_areas go together: all three for a "
                "surface, none for a curve"
            )
        is_surface = all(given)

        normals = tangents = cell_areas = None
        if is_surface:
            normals = np.array(self.normals, dtype=np.float64)
            tangents = np.array(self.tangents, dtype=np.float64)
            cell_areas = np.array(self.cell_areas, dtype=np.float64)
            for name, vectors in (("normals", normals), ("tangents", tangents)):
                if vectors.shape != (k, 3):
                    raise ValueError(
                        f"{name} must have shape ({k}, 3), got {vectors.shape}"
                    )
                norm = np.linalg.norm(vectors, axis=1)
                if not np.allclose(norm, 1.0):
                    worst = float(norm[np.argmax(np.abs(norm - 1.0))])
                    raise ValueError(f"{name} must be unit vectors, got norm {worst!r}")
            # Absolute and never == 0.0: both are unit vectors, so this is a
            # direction cosine, and a rotation leaves residues of 1e-16.
            cosine = np.abs(np.sum(normals * tangents, axis=1)).max()
            if cosine > _ATOL_ORTHOGONAL:
                raise ValueError(
                    f"tangents must be perpendicular to normals, got cosine {cosine!r}"
                )
            if cell_areas.shape != (k,):
                raise ValueError(
                    f"cell_areas must have shape ({k},), got {cell_areas.shape}"
                )
            if not np.all(cell_areas > 0.0) or not np.all(np.isfinite(cell_areas)):
                raise ValueError("cell_areas must be positive and finite")

        exact_area = self.exact_area
        if exact_area is not None:
            if not is_surface:
                raise ValueError("exact_area means nothing on a curve; leave it None")
            exact_area = float(exact_area)
            if not exact_area > 0.0:
                raise ValueError(f"exact_area must be positive, got {exact_area!r}")

        grid_shape = self.grid_shape
        if grid_shape is not None:
            n_1, n_2 = (int(n) for n in grid_shape)
            if n_1 < 1 or n_2 < 1 or n_1 * n_2 != k:
                raise ValueError(f"grid_shape {grid_shape} does not match {k} points")
            grid_shape = (n_1, n_2)

        lattice = self.lattice
        if lattice is not None:
            if not is_surface:
                raise ValueError("lattice means nothing on a curve; leave it None")
            if lattice not in _MESH_LATTICES:
                raise ValueError(
                    f"lattice must be one of {_MESH_LATTICES}, got {lattice!r}"
                )

        for array in (points, normals, tangents, cell_areas):
            if array is not None:
                array.flags.writeable = False
        # object.__setattr__ is `self.x = y` as a frozen dataclass allows it.
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "tangents", tangents)
        object.__setattr__(self, "cell_areas", cell_areas)
        object.__setattr__(self, "exact_area", exact_area)
        object.__setattr__(self, "grid_shape", grid_shape)
        object.__setattr__(self, "lattice", lattice)

    def __len__(self) -> int:
        return self.points.shape[0]

    def __repr__(self) -> str:
        if self.normals is None:
            kind = "curve"
        else:
            ratio = self.area_ratio
            kind = "surface" + ("" if ratio is None else f", area_ratio={ratio:.4f}")
        return f"Mesh(K={len(self)}, {kind}, grid_shape={self.grid_shape})"

    @property
    def area_ratio(self) -> float | None:
        """Sum of ``cell_areas`` over ``exact_area``; ``None`` if either is missing.

        One when the discretization loses no area. Away from one by the border
        cells of a lattice cut by an outline; see the module docstring.
        """
        if self.cell_areas is None or self.exact_area is None:
            return None
        return float(np.sum(self.cell_areas)) / self.exact_area

    def rotated(self, matrix: ArrayLike) -> Mesh:
        """Return a new mesh rotated about the origin by a ``(3, 3)`` matrix.

        Points, normals and tangents turn together. Areas and ``grid_shape`` do
        not change under a rotation. To rotate about another point, translate
        it to the origin, rotate, and translate back.
        """
        matrix = np.asarray(matrix, dtype=np.float64)
        # A scaling matrix is the silent failure: the nodes would move apart
        # and cell_areas would go on describing the cells they used to span.
        if matrix.shape != (3, 3) or not np.allclose(
            matrix @ matrix.T, np.eye(3), atol=1e-9
        ):
            raise ValueError("matrix must be orthogonal, or areas stop being areas")
        if self.normals is None:
            return replace(self, points=self.points @ matrix.T)
        return replace(
            self,
            points=self.points @ matrix.T,
            normals=self.normals @ matrix.T,
            tangents=self.tangents @ matrix.T,
        )

    def translated(self, offset: ArrayLike) -> Mesh:
        """Return a new mesh shifted by a ``(3,)`` offset. Directions do not move."""
        offset = np.asarray(offset, dtype=np.float64)
        if offset.shape != (3,):
            raise ValueError(f"offset must have shape (3,), got {offset.shape}")
        return replace(self, points=self.points + offset)


def rotation(axis: ArrayLike, angle: float) -> np.ndarray:
    """Rotation matrix about an axis through the origin, by Rodrigues' formula.

    ``axis`` need not be normalized; ``angle`` is in radians, positive by the
    right-hand rule.
    """
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    # A zero axis divides into NaN, which travels far before anyone sees it.
    if axis.shape != (3,) or norm == 0.0:
        raise ValueError(f"axis must be a nonzero (3,) vector, got {axis!r}")
    k_1, k_2, k_3 = axis / norm
    cross = np.array([[0.0, -k_3, k_2], [k_3, 0.0, -k_1], [-k_2, k_1, 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)


# --------------------------------------------------------------------------
# placement and frame
# --------------------------------------------------------------------------


def _as_center(center: ArrayLike | None) -> np.ndarray:
    """``center`` as a ``(3,)`` float64 array; ``None`` is the origin."""
    if center is None:
        return np.zeros(3)
    center = np.asarray(center, dtype=np.float64)
    if center.shape != (3,):
        raise ValueError(f"center must have shape (3,), got {center.shape}")
    return center


def _frame(axis: ArrayLike | None) -> np.ndarray | None:
    """Rotation taking the canonical frame to the one ``axis`` defines.

    Columns ``u``, ``v`` and ``axis``: the images of the canonical ``x``,
    ``y`` and ``z``. ``u`` is ``+x`` projected onto the plane perpendicular to
    ``axis``, or ``+y`` projected when ``axis`` lies along ``x``; ``v`` is
    ``axis x u``. ``None`` for the canonical ``+z``, which needs no rotation.
    Every entry is exact for the six coordinate directions.
    """
    if axis is None:
        return None
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if axis.shape != (3,) or norm == 0.0:
        raise ValueError(f"axis must be a nonzero (3,) vector, got {axis!r}")
    axis = axis / norm
    if axis[0] == 0.0 and axis[1] == 0.0 and axis[2] > 0.0:
        return None
    u = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
    u = u / np.linalg.norm(u)
    return np.stack([u, np.cross(axis, u), axis], axis=1)


def _azimuthal(points: np.ndarray) -> np.ndarray:
    """Azimuthal unit vectors about the canonical ``z`` axis, one per node.

    ``(-y, x, 0) / rho``. A node on the axis, within `_RTOL` of the largest
    distance to it, gets ``+x`` instead, the first in-plane axis.
    """
    rho = np.hypot(points[:, 0], points[:, 1])
    tangents = np.zeros_like(points)
    off_axis = rho > _RTOL * rho.max()
    tangents[off_axis, 0] = -points[off_axis, 1] / rho[off_axis]
    tangents[off_axis, 1] = points[off_axis, 0] / rho[off_axis]
    tangents[~off_axis, 0] = 1.0
    return tangents


def _surface(
    points: np.ndarray,
    normals: np.ndarray,
    cell_areas: ArrayLike,
    exact_area: float | None,
    center: ArrayLike | None,
    axis: ArrayLike | None,
    grid_shape: tuple[int, int] | None = None,
    lattice: str | None = None,
) -> Mesh:
    """Build a surface from its canonical points and normals, and place it.

    The tangent is set here, the same way for every surface, before the
    placement turns the frame: azimuthal about the canonical axis.
    """
    tangents = _azimuthal(points)
    frame = _frame(axis)
    if frame is not None:
        points = points @ frame.T
        normals = normals @ frame.T
        tangents = tangents @ frame.T
    cell_areas = np.broadcast_to(np.asarray(cell_areas, dtype=np.float64), len(points))
    return Mesh(
        points + _as_center(center),
        normals,
        tangents,
        cell_areas,
        exact_area,
        grid_shape,
        lattice,
    )


def _flat_normals(k: int) -> np.ndarray:
    """``+z`` for every node: the canonical normal of a flat surface."""
    return np.tile([0.0, 0.0, 1.0], (k, 1))


# --------------------------------------------------------------------------
# lattices
# --------------------------------------------------------------------------


def _hex_cell_area(pitch: float) -> float:
    """Area of one hexagonal cell, ``sqrt(3) / 2 * pitch ** 2``."""
    return float(np.sqrt(3.0) / 2.0 * pitch**2)


def _count(area: float, pitch: float) -> int:
    """Nodes on ``area`` at the area per node of a hexagonal cell of ``pitch``."""
    if not pitch > 0.0:
        raise ValueError(f"pitch must be positive, got {pitch!r}")
    return max(round(float(area / _hex_cell_area(pitch))), 1)


def _hex_lattice(a: float, b: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Hexagonal lattice nodes in the box ``[-a, a] x [-b, b]``, one on the origin.

    Rows are ``sqrt(3) / 2 * pitch`` apart and offset by half a pitch from one
    to the next. The index box is generated wider than needed and trimmed: the
    shear ``u = pitch * (q + r / 2)`` maps a symmetric index box to a
    parallelogram, which would leave the upper rows short on one side.
    """
    row_spacing = np.sqrt(3.0) / 2.0 * pitch
    n_r = int(np.ceil(b / row_spacing)) + 1
    n_q = int(np.ceil(a / pitch + n_r / 2.0)) + 1
    q, r = np.mgrid[-n_q : n_q + 1, -n_r : n_r + 1]
    u = pitch * (q + 0.5 * r)
    v = row_spacing * r
    atol = _RTOL * max(a, b, pitch)
    inside = (np.abs(u) <= a + atol) & (np.abs(v) <= b + atol)
    return u[inside], v[inside]


def _rect_lattice(
    a: float, b: float, du: float, dv: float
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Rectangular lattice nodes in ``[-a, a] x [-b, b]``, one on the origin.

    Returns the two coordinates and the grid shape. The first coordinate
    varies slowest, so ``u.reshape(*shape)`` is a grid with ``u`` along
    axis 0. ``floor`` because no node may fall outside the box; the tolerance
    keeps ``a / du = 5.0000000000000001`` from flooring to 4.
    """
    n_u = int(np.floor(a / du + _RTOL))
    n_v = int(np.floor(b / dv + _RTOL))
    q, r = np.mgrid[-n_u : n_u + 1, -n_v : n_v + 1]
    return (q * du).ravel(), (r * dv).ravel(), (2 * n_u + 1, 2 * n_v + 1)


def _vogel_lattice(radius: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Vogel spiral of ``n`` nodes on a disc, one per annulus of equal area.

    Annulus ``i`` runs from ``radius * sqrt(i / n)`` to
    ``radius * sqrt((i + 1) / n)``; the node sits at ``sqrt((i + 0.5) / n)``,
    the radius that halves its annulus in area, and the azimuth advances by
    the golden angle. No node is on the center.
    """
    index = np.arange(n, dtype=np.float64)
    r = radius * np.sqrt((index + 0.5) / n)
    angle = index * _GOLDEN_ANGLE
    return r * np.cos(angle), r * np.sin(angle)


# --------------------------------------------------------------------------
# surfaces of revolution: profile and ring lattice
# --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Profile:
    """A meridian ``(rho(t), z(t))``, to be turned about the ``z`` axis.

    Four functions of the parameter ``t``, each taking an array and returning
    one of the same shape: the distance from the axis ``rho``, the height
    ``z``, and their derivatives ``drho`` and ``dz``. The derivatives are
    passed rather than differenced so that every normal is exact.

    The direction of travel sets the orientation. The normal is the tangent
    ``(drho, dz)`` turned a quarter turn, ``(-dz, drho)``: away from the axis
    for a profile that runs from the top, or the pole, down towards the base.

    Parameters
    ----------
    rho, z : callable
        ``rho(t)`` and ``z(t)``, in meters. ``rho`` must not be negative.
    drho, dz : callable
        ``d rho / dt`` and ``d z / dt``.
    t_range : tuple of float, optional
        The interval the profile is defined on, if it has one of its own.
        `profile_from_points` sets it; `surface_of_revolution` uses it when it
        is not given one.
    """

    rho: Callable[[np.ndarray], np.ndarray]
    z: Callable[[np.ndarray], np.ndarray]
    drho: Callable[[np.ndarray], np.ndarray]
    dz: Callable[[np.ndarray], np.ndarray]
    t_range: tuple[float, float] | None = None


def profile_from_points(rho: ArrayLike, z: ArrayLike) -> Profile:
    """A smooth profile through given points, parametrized by chord length.

    ``t`` is the cumulative length of the straight segments between
    consecutive points, so ``t_range`` is ``(0, total length)``. ``rho(t)``
    and ``z(t)`` are natural cubic splines through the points
    (`scipy.interpolate.CubicSpline`, ``bc_type="natural"``), with their own
    derivatives. Two points give a straight segment, hence a cone.

    Parameters
    ----------
    rho, z : array_like, shape (P,)
        Points of the meridian, in meters, ordered as the profile is to be
        traversed. At least two, no two consecutive ones equal.

    Notes
    -----
    A spline can leave the range of its points between them, and on a
    profile that approaches the axis it can dip below ``rho = 0``.
    `surface_of_revolution` refuses such a profile rather than meshing it.
    """
    # Imported here so that `import arfield` does not pay for SciPy's
    # interpolation package unless a tabulated profile is built.
    from scipy.interpolate import CubicSpline

    rho = np.asarray(rho, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if rho.ndim != 1 or rho.shape != z.shape:
        raise ValueError(
            f"rho and z must be 1-D of the same length, got {rho.shape} and {z.shape}"
        )
    if rho.size < 2:
        raise ValueError(f"a profile needs at least two points, got {rho.size}")
    chords = np.hypot(np.diff(rho), np.diff(z))
    if not np.all(chords > 0.0):
        raise ValueError("consecutive profile points must be distinct")
    t = np.concatenate([[0.0], np.cumsum(chords)])
    rho_t = CubicSpline(t, rho, bc_type="natural")
    z_t = CubicSpline(t, z, bc_type="natural")
    return Profile(
        rho_t, z_t, rho_t.derivative(), z_t.derivative(), (0.0, float(t[-1]))
    )


def _ring_lattice(
    profile: Profile, t_start: float, t_end: float, pitch: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rings of equal area on a surface of revolution about the canonical axis.

    Returns the canonical points and normals, ``(n, 3)`` each, and the area
    of the surface by the trapezoid rule on `_TABLE_SAMPLES` points.

    Construction, in four steps.

    1. Tables. Arc length ``L(t)`` along the meridian and swept area ``A(t)``
       are integrated on a fine grid in ``t``.
    2. Bands. The meridian is cut into bands about ``sqrt(cell)`` long, with
       ``cell`` the area of a hexagonal cell of ``pitch``, so cells come out
       close to square. Each band gets ``round(band area / cell)`` nodes, at
       least one.
    3. Equal areas. With ``n`` the total, the band edges are moved so that
       band ``j`` holds exactly ``n_j`` of ``n`` equal shares of the area.
       Each ring sits at the ``A`` that halves its band, and its ``n_j``
       nodes at azimuths ``2 pi (k + offset) / n_j``, the offset alternating
       between 0 and 1/2 so that neighboring rings interleave.
    4. Ends on the axis. An end of the profile on the axis with a horizontal
       tangent is a smooth pole: it gets one node, on the pole, standing for a
       cap of one cell, and its normal is the axis. An end on the axis with
       any other tangent -- the tip of a cone -- has no normal; there the
       first band is a ring of at least three nodes and the tip is left empty.
    """
    if not pitch > 0.0:
        raise ValueError(f"pitch must be positive, got {pitch!r}")
    t = np.linspace(t_start, t_end, _TABLE_SAMPLES)
    rho = profile.rho(t)
    if np.min(rho) < 0.0:
        raise ValueError(
            f"rho must be >= 0 over t_range; the profile crosses the axis "
            f"(min rho {float(np.min(rho))!r})"
        )
    drho, dz = profile.drho(t), profile.dz(t)
    speed = np.hypot(drho, dz)
    dt = np.diff(t)
    length = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * dt)])
    swept = 2.0 * np.pi * rho * speed
    area = np.concatenate([[0.0], np.cumsum(0.5 * (swept[1:] + swept[:-1]) * dt)])
    total = float(area[-1])

    # Ends on the axis, and which of them are smooth poles.
    scale = max(float(rho.max()), float(length[-1]))
    on_axis = [bool(rho[0] <= _RTOL * scale), bool(rho[-1] <= _RTOL * scale)]
    pole = [
        on_axis[0] and bool(abs(dz[0]) <= _RTOL * speed[0]),
        on_axis[1] and bool(abs(dz[-1]) <= _RTOL * speed[-1]),
    ]

    cell = _hex_cell_area(pitch)
    # Area left for rings once a polar cap of one cell is taken at each pole.
    a_low = cell if pole[0] else 0.0
    a_high = total - cell if pole[1] else total
    counts = []
    if a_high > a_low:
        l_low, l_high = np.interp([a_low, a_high], area, length)
        n_bands = max(round(float((l_high - l_low) / np.sqrt(cell))), 1)
        edges = np.interp(np.linspace(l_low, l_high, n_bands + 1), length, area)
        counts = [max(round(float(c)), 1) for c in np.diff(edges) / cell]
        if on_axis[0] and not pole[0]:
            counts[0] = max(counts[0], 3)
        if on_axis[1] and not pole[1]:
            counts[-1] = max(counts[-1], 3)
    counts = [1] * pole[0] + counts + [1] * pole[1]
    n = sum(counts)
    share = total / n

    a_nodes, phi_nodes = [], []
    before = 0
    for j, n_j in enumerate(counts):
        is_pole = (j == 0 and pole[0]) or (j == len(counts) - 1 and pole[1])
        if is_pole:
            a_nodes.append([0.0 if j == 0 else total])
            phi_nodes.append([0.0])
        else:
            a_nodes.append(np.full(n_j, (before + 0.5 * n_j) * share))
            offset = 0.5 * (j % 2)
            phi_nodes.append(2.0 * np.pi * (np.arange(n_j) + offset) / n_j)
        before += n_j
    t_nodes = _invert_area(np.concatenate(a_nodes), t, swept, area)
    # The poles sit exactly on the ends, not where the table inverts to.
    if pole[0]:
        t_nodes[0] = t_start
    if pole[1]:
        t_nodes[-1] = t_end
    phi = np.concatenate(phi_nodes)

    rho_n, z_n = profile.rho(t_nodes), profile.z(t_nodes)
    drho_n, dz_n = profile.drho(t_nodes), profile.dz(t_nodes)
    speed_n = np.hypot(drho_n, dz_n)
    n_rho, n_z = -dz_n / speed_n, drho_n / speed_n
    cos_p, sin_p = np.cos(phi), np.sin(phi)
    points = np.stack([rho_n * cos_p, rho_n * sin_p, z_n], axis=1)
    normals = np.stack([n_rho * cos_p, n_rho * sin_p, n_z], axis=1)
    return points, normals, total


def _invert_area(
    targets: np.ndarray, t: np.ndarray, swept: np.ndarray, area: np.ndarray
) -> np.ndarray:
    """The ``t`` at which the tabulated area reaches each target.

    The trapezoid table integrates a piecewise linear integrand, so within
    each interval the area is a quadratic in ``t`` and is inverted exactly
    rather than interpolated: exact for a disc and a cone, and free of the
    error linear interpolation makes near the axis, where the area is most
    curved in ``t``.
    """
    i = np.clip(np.searchsorted(area, targets, side="right") - 1, 0, t.size - 2)
    step = t[i + 1] - t[i]
    start = swept[i]
    slope = (swept[i + 1] - start) / step
    excess = targets - area[i]
    # Root of slope / 2 * tau**2 + start * tau = excess, in the form that is
    # stable for either sign of the slope and for start = 0 on the axis. A
    # zero denominator means zero excess on an interval of zero area: tau = 0.
    root = np.sqrt(np.maximum(start**2 + 2.0 * slope * excess, 0.0))
    denominator = start + root
    safe = np.where(denominator > 0.0, denominator, 1.0)
    tau = np.where(denominator > 0.0, 2.0 * excess / safe, 0.0)
    return t[i] + np.clip(tau, 0.0, step)


def _t_range_of(
    profile: Profile, t_range: tuple[float, float] | None
) -> tuple[float, float]:
    """The interval to sweep: the one passed, else the profile's own."""
    if t_range is None:
        t_range = profile.t_range
    if t_range is None:
        raise ValueError(
            "no t_range: pass one, or build the profile with one, "
            "as profile_from_points does"
        )
    t_start, t_end = (float(value) for value in t_range)
    if not t_end > t_start:
        raise ValueError(f"t_range must be increasing, got {t_range!r}")
    return t_start, t_end


# --------------------------------------------------------------------------
# flat surfaces
# --------------------------------------------------------------------------


def circle(
    radius: float,
    pitch: float,
    *,
    lattice: str = "ring",
    center: ArrayLike | None = None,
    axis: ArrayLike | None = None,
) -> Mesh:
    """Disc of radius ``radius``.

    Parameters
    ----------
    radius
        Disc radius, in meters.
    pitch
        Node spacing, in meters. Sets the area per node through a hexagonal
        cell of side ``pitch``, for every ``lattice``.
    lattice
        How the disc is covered:

        - ``"ring"``, the default: concentric rings of equal area, one node
          on the center. Every node has the same area and ``area_ratio`` is
          1; the point set is symmetric under ``y -> -y``.
        - ``"vogel"``: a Vogel spiral, one node per annulus of equal area.
          Same area per node, ``area_ratio`` 1, no node on the center, no
          mirror symmetry.
        - ``"hex"`` and ``"rect"``: a hexagonal or square lattice of
          ``pitch`` cut by the circle. Border cells count whole, so
          ``area_ratio`` departs from 1 by a few percent on coarse meshes.
    center
        ``(3,)`` position of the center. Defaults to the origin.
    axis
        Normal of the disc, needing no normalization. Defaults to ``+z``.

    Returns
    -------
    Mesh
        A surface with ``exact_area = pi * radius ** 2`` and no grid shape.

    Notes
    -----
    The rings put the nodes on about ``sqrt(K)`` distinct radii and the spiral
    on ``K``. Anything that sums over the nodes as a quadrature in the radius,
    such as an on-axis Rayleigh sum, converges faster on the spiral: measured
    on 10 Dec 2026 against the closed form on the axis of a piston, 0.12 /
    0.056 / 0.028 percent on the spiral against 0.78 / 0.30 / 0.12 on the
    rings, at a wavelength over 10 / 20 / 40. The center node of the rings
    also sits under any point on the axis.
    """
    if not radius > 0.0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    if lattice not in _LATTICES:
        raise ValueError(f"lattice must be one of {_LATTICES}, got {lattice!r}")
    area = np.pi * radius**2

    if lattice == "ring":
        flat = Profile(
            rho=lambda t: t,
            z=np.zeros_like,
            drho=np.ones_like,
            dz=np.zeros_like,
        )
        points, normals, _ = _ring_lattice(flat, 0.0, radius, pitch)
        return _surface(
            points, normals, area / len(points), area, center, axis, lattice="ring"
        )

    if lattice == "vogel":
        n = _count(area, pitch)
        u, v = _vogel_lattice(radius, n)
        cell = area / n
    else:
        if not pitch > 0.0:
            raise ValueError(f"pitch must be positive, got {pitch!r}")
        if lattice == "hex":
            u, v = _hex_lattice(radius, radius, pitch)
            cell = _hex_cell_area(pitch)
        else:
            u, v, _ = _rect_lattice(radius, radius, pitch, pitch)
            cell = pitch**2
        inside = u**2 + v**2 <= (radius * (1.0 + _RTOL)) ** 2
        u, v = u[inside], v[inside]
    points = np.column_stack([u, v, np.zeros_like(u)])
    return _surface(
        points, _flat_normals(len(u)), cell, area, center, axis, lattice=lattice
    )


def rectangle(
    width: float,
    height: float,
    du: float,
    dv: float,
    *,
    center: ArrayLike | None = None,
    axis: ArrayLike | None = None,
) -> Mesh:
    """Rectangle on a rectangular grid, with its grid shape.

    ``width`` runs along the first in-plane axis ``u`` and ``height`` along
    the second, ``v``, both full side lengths. Nodes sit at multiples of
    ``du`` and ``dv`` from the center, one on it, none outside the rectangle.

    Returns
    -------
    Mesh
        A surface with ``grid_shape = (n_u, n_v)``: a per-node quantity ``q``
        is the grid ``q.reshape(*grid_shape)``, with ``u`` along axis 0. The
        constructor for an observation plane. ``exact_area`` is
        ``width * height``; the cell area is ``du * dv``.
    """
    for name, value in (("width", width), ("height", height), ("du", du), ("dv", dv)):
        if not value > 0.0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    u, v, shape = _rect_lattice(0.5 * width, 0.5 * height, du, dv)
    points = np.column_stack([u, v, np.zeros_like(u)])
    return _surface(
        points,
        _flat_normals(len(u)),
        du * dv,
        width * height,
        center,
        axis,
        shape,
        lattice="rect",
    )


def hex_rectangle(
    width: float,
    height: float,
    pitch: float,
    *,
    center: ArrayLike | None = None,
    axis: ArrayLike | None = None,
) -> Mesh:
    """Rectangle on a hexagonal lattice, with no grid shape.

    Same placement as `rectangle`. Rows run along ``u`` and are offset by
    half a pitch from one to the next, so the nodes do not form a grid. One
    node is on the center.

    Returns
    -------
    Mesh
        A surface with ``exact_area = width * height`` and the cell area of a
        hexagon of side ``pitch``.
    """
    for name, value in (("width", width), ("height", height), ("pitch", pitch)):
        if not value > 0.0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    u, v = _hex_lattice(0.5 * width, 0.5 * height, pitch)
    points = np.column_stack([u, v, np.zeros_like(u)])
    return _surface(
        points,
        _flat_normals(len(u)),
        _hex_cell_area(pitch),
        width * height,
        center,
        axis,
        lattice="hex",
    )


def plane_from_points(
    uv: ArrayLike,
    cell_areas: ArrayLike,
    *,
    grid_shape: tuple[int, int] | None = None,
    center: ArrayLike | None = None,
    axis: ArrayLike | None = None,
) -> Mesh:
    """Flat surface from points and areas given by the caller.

    For any outline the other constructors do not cover: the caller decides
    which nodes are inside and how much area each one stands for, and this
    builds the frame. The points are taken in the canonical plane, with the
    origin as the center for the azimuthal tangent, and then placed.

    Parameters
    ----------
    uv : array_like, shape (K, 2)
        In-plane coordinates, in meters.
    cell_areas : float or array_like, shape (K,)
        Area each node stands for, in square meters. A scalar is the same for
        all. Nothing checks that they tile the outline.
    grid_shape : tuple of int, optional
        Pass it when the nodes form a grid, to reshape per-node results.

    Returns
    -------
    Mesh
        A surface with ``exact_area`` and ``area_ratio`` of ``None``: there is
        no closed form to compare against.
    """
    uv = np.asarray(uv, dtype=np.float64)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError(f"uv must have shape (K, 2), got {uv.shape}")
    k = uv.shape[0]
    cell_areas = np.asarray(cell_areas, dtype=np.float64)
    if cell_areas.shape not in ((), (k,)):
        raise ValueError(
            f"cell_areas must be a scalar or of shape ({k},), got {cell_areas.shape}"
        )
    points = np.column_stack([uv, np.zeros(k)])
    return _surface(
        points, _flat_normals(k), cell_areas, None, center, axis, grid_shape
    )


# --------------------------------------------------------------------------
# curved surfaces
# --------------------------------------------------------------------------


def sphere(
    radius: float,
    pitch: float,
    half_angle: float = np.pi,
    *,
    inner_angle: float = 0.0,
    center: ArrayLike | None = None,
    axis: ArrayLike | None = None,
    concave: bool | None = None,
) -> Mesh:
    """Sphere, spherical cap, or the zone between two polar angles.

    A Fibonacci spiral: the surface is split into ``n`` bands of equal height,
    which on a sphere have equal area (Archimedes), one node per band at the
    height that halves it, the azimuth advancing by the golden angle. No node
    is on the axis.

    Parameters
    ----------
    radius
        Sphere radius, in meters.
    pitch
        Node spacing, in meters, read through the area of a hexagonal cell.
    half_angle
        Outer polar angle, in radians, from ``axis``. ``pi``, the default, is
        the closed sphere.
    inner_angle
        Inner polar angle, in radians, default 0. A positive value removes a
        cap around the axis: a truncated cap, or a zone.
    center
        ``(3,)`` position of the center of the sphere, not a point on it.
    axis
        Direction the cap points, needing no normalization. Default ``+z``.
    concave
        Orientation of the normals. ``True`` points them at ``center``: the
        concave face of a cap. ``False`` points them away: the convex face,
        and the closed sphere seen from outside. ``None``, the default, is
        ``False`` for the closed sphere and ``True`` for any open one, the
        face that radiates in the usual use of each.

    Returns
    -------
    Mesh
        A surface with ``exact_area = 2 pi radius**2 (cos inner - cos half)``
        and ``area_ratio`` equal to 1.
    """
    if not radius > 0.0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    if not 0.0 <= inner_angle < half_angle <= np.pi:
        raise ValueError(
            "need 0 <= inner_angle < half_angle <= pi, got "
            f"inner_angle={inner_angle!r}, half_angle={half_angle!r}"
        )
    if concave is None:
        is_closed = inner_angle == 0.0 and half_angle == np.pi
        concave = not is_closed
    z_top, z_bottom = np.cos(inner_angle), np.cos(half_angle)
    area = float(2.0 * np.pi * radius**2 * (z_top - z_bottom))
    n = _count(area, pitch)

    index = np.arange(n, dtype=np.float64)
    z = z_top - (z_top - z_bottom) * (index + 0.5) / n
    rho = np.sqrt(np.maximum(1.0 - z**2, 0.0))
    angle = index * _GOLDEN_ANGLE
    unit = np.stack([rho * np.cos(angle), rho * np.sin(angle), z], axis=1)
    normals = -unit if concave else unit
    return _surface(
        radius * unit, normals, area / n, area, center, axis, lattice="fibonacci"
    )


def cone(
    radius: float,
    height: float,
    pitch: float,
    *,
    top_radius: float = 0.0,
    center: ArrayLike | None = None,
    axis: ArrayLike | None = None,
    concave: bool = True,
) -> Mesh:
    """Lateral surface of a cone or a truncated cone, on rings of equal area.

    A surface of revolution with a straight meridian, from the tip, or the
    top rim, down to the base. The caps are not meshed. The tip of a full
    cone is not a node: the first ring has at least three.

    Parameters
    ----------
    radius
        Base radius, the wide end, in meters.
    height
        Distance from the base to the tip, or to the top rim, along the axis,
        in meters.
    pitch
        Node spacing, in meters, read through the area of a hexagonal cell.
    top_radius
        Radius of the top rim, in meters. ``0``, the default, is a full cone.
        Must be smaller than ``radius``: equal radii are a cylinder, which
        `surface_of_revolution` builds.
    center
        ``(3,)`` position of the center of the base.
    axis
        Direction from the base towards the tip. Default ``+z``.
    concave
        ``True``, the default, points the normals towards the axis, the
        inside of the cone. ``False`` points them away.

    Returns
    -------
    Mesh
        A surface with ``exact_area = pi (radius + top_radius) * slant`` and
        ``area_ratio`` equal to 1.
    """
    if not radius > 0.0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    if not height > 0.0:
        raise ValueError(f"height must be positive, got {height!r}")
    if not 0.0 <= top_radius < radius:
        raise ValueError(
            f"need 0 <= top_radius < radius, got top_radius={top_radius!r}, "
            f"radius={radius!r}; turn the cone over with axis, or build a "
            "cylinder with surface_of_revolution"
        )
    drop = radius - top_radius
    straight = Profile(
        rho=lambda t: top_radius + drop * t,
        z=lambda t: height * (1.0 - t),
        drho=lambda t: np.full_like(t, drop),
        dz=lambda t: np.full_like(t, -height),
    )
    points, normals, _ = _ring_lattice(straight, 0.0, 1.0, pitch)
    area = float(np.pi * (radius + top_radius) * np.hypot(height, drop))
    # The straight meridian runs downwards, so its normals point away from
    # the axis: the convex face.
    if concave:
        normals = -normals
    return _surface(
        points, normals, area / len(points), area, center, axis, lattice="ring"
    )


def surface_of_revolution(
    profile: Profile,
    pitch: float,
    *,
    t_range: tuple[float, float] | None = None,
    center: ArrayLike | None = None,
    axis: ArrayLike | None = None,
    outward: bool = True,
) -> Mesh:
    """A meridian turned about an axis, on rings of equal area.

    For any profile: a horn, a curved reflector, a cylinder, an outline
    measured and passed through `profile_from_points`. The rings are those of
    `cone`; an end of the profile on the axis is a pole with one node when the
    profile meets the axis horizontally, and an empty tip otherwise.

    Parameters
    ----------
    profile
        The meridian, ``rho`` and ``z`` in the frame where the axis is ``+z``.
    pitch
        Node spacing, in meters, read through the area of a hexagonal cell.
    t_range
        Interval of the profile parameter to sweep. Defaults to
        ``profile.t_range``; with neither, raises `ValueError`.
    center
        ``(3,)`` position of the point on the axis where ``z = 0``.
    axis
        Direction of the profile's ``+z``. Default ``+z``.
    outward
        ``True``, the default, keeps the normals the profile gives,
        ``(-dz, drho)``: away from the axis for a profile traversed from the
        top down. ``False`` reverses them. "Concave" is not used here because
        a profile can be concave in one stretch and convex in another.

    Returns
    -------
    Mesh
        A surface with ``exact_area`` from the tabulated area, about 1e-9
        from the true one on a curved meridian, and ``area_ratio`` 1 against
        it.
    """
    t_start, t_end = _t_range_of(profile, t_range)
    points, normals, area = _ring_lattice(profile, t_start, t_end, pitch)
    if not outward:
        normals = -normals
    return _surface(
        points, normals, area / len(points), area, center, axis, lattice="ring"
    )


# --------------------------------------------------------------------------
# curves
# --------------------------------------------------------------------------


def line(start: ArrayLike, end: ArrayLike, spacing: float) -> Mesh:
    """Straight segment between two points, both included, as a curve.

    The step is at most ``spacing``: the number of intervals is rounded up,
    so refining ``spacing`` never skips past the end.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    if start.shape != (3,) or end.shape != (3,):
        raise ValueError(
            f"start and end must have shape (3,), got {start.shape} and {end.shape}"
        )
    if not spacing > 0.0:
        raise ValueError(f"spacing must be positive, got {spacing!r}")
    length = float(np.linalg.norm(end - start))
    n_intervals = max(int(np.ceil(length / spacing)), 1)
    t = np.linspace(0.0, 1.0, n_intervals + 1)
    return Mesh(start + t[:, np.newaxis] * (end - start))


def arc(
    center: ArrayLike,
    radius: float,
    angle_start: float,
    angle_end: float,
    spacing: float,
) -> Mesh:
    """Circular arc in a plane parallel to ``x-z``, as a curve.

    Angles are in radians, from ``+x`` towards ``+z``, so ``pi / 2`` is the
    ``+z`` direction from ``center``. Both ends are included, and ``spacing``
    bounds the arc length between nodes, not the angle.
    """
    center = _as_center(center)
    if not radius > 0.0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    if not spacing > 0.0:
        raise ValueError(f"spacing must be positive, got {spacing!r}")
    arc_length = radius * abs(float(angle_end) - float(angle_start))
    n_intervals = max(int(np.ceil(arc_length / spacing)), 1)
    angle = np.linspace(float(angle_start), float(angle_end), n_intervals + 1)
    points = np.stack(
        [
            center[0] + radius * np.cos(angle),
            np.full(angle.shape, center[1]),
            center[2] + radius * np.sin(angle),
        ],
        axis=1,
    )
    return Mesh(points)


def curve_from_points(points: ArrayLike) -> Mesh:
    """A curve through points given by the caller, in the order given.

    For any curve that `line` and `arc` do not cover: compute the points with
    whatever rule fits and pass them here to get the same object every other
    constructor returns.
    """
    return Mesh(points)
