"""Point sources standing in for a radiating surface."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

__all__ = ["Source", "tangent_displacement"]


@dataclass(frozen=True, eq=False)
class Source:
    """A layer of point sources standing in for a radiating surface.

    Takes an already discretized surface -- points, normals, tangents and the
    area each point represents -- and places one point source behind each
    point, a short distance ``rs`` along the local inward normal. The offset
    keeps sources away from the points where the boundary condition is imposed
    and from any point where the field is later evaluated. Because it follows
    the normal at each point individually, flat and curved surfaces are
    handled the same way.

    Each collocation point is additionally displaced by ``xi`` along the local
    tangent. That distance is the one-point quadrature offset of
    `tangent_displacement`: it makes the boundary condition hold as an average
    over the cell, counting the neighboring sources, rather than at its
    center alone.

    The class holds geometry and computes nothing else. It does not build the
    mesh and does not know what shape the surface has: it takes four arrays,
    so ``Source(mesh.points, mesh.normals, mesh.tangents, mesh.cell_areas)``
    works without this module importing the mesh module. It does not move the
    surface either; a surface is placed and oriented before it becomes a
    source layer. Source strengths are unknown at this stage;
    `solver.solve_strength` finds them by imposing the surface velocity at
    ``collocation``, using ``positions`` as the origin of the field.
    SI units throughout.

    Frozen because ``positions`` is derived. Rebinding ``points`` on a mutable
    version leaves the sources radiating from where the surface used to be,
    with no error anywhere along the way: the solver still solves and a field
    still comes out. The arrays are also marked read-only, so writing into
    them in place is refused too. To change anything, build another instance.

    ``eq=False`` because a generated ``__eq__`` on a class holding arrays
    raises on comparison, and ``frozen=True`` would advertise a ``__hash__``
    that raises as well.

    Parameters
    ----------
    points : array_like, shape (N, 3)
        Points on the physical surface, where the boundary condition is
        imposed and where the surface areas below belong.
    normals : array_like, shape (N, 3)
        Unit normals at ``points``, pointing away from the surface into the
        fluid. Sources are placed on the opposite side, so a normal pointing
        the wrong way puts its source in the fluid rather than behind the
        surface.
    tangents : array_like, shape (N, 3)
        Unit vectors at ``points``, in the surface and perpendicular to
        ``normals``, giving the direction of the ``xi`` displacement. Which
        tangent of the circle of valid ones is irrelevant on a hexagonal
        lattice, where the representative point of a cell is a circle; on a
        square lattice it is not, and the wrong direction costs about 11
        percent. `Mesh.tangents` supplies these.
    cell_area : array_like, shape (N,) or scalar
        Surface area represented by each point. A scalar means every element
        has the same area and broadcasts against the other arrays. Use
        `cell_areas` for the per-node view that a consumer needing one value
        per source requires.
    alpha : float, optional
        Sets how far behind the surface the sources go, as a fraction of the
        element size: ``rs = alpha * sqrt(cell_area)``. Default 0.25. It also
        fixes ``xi``, which is a function of ``rs``, the cell area and
        ``alpha``, so the two offsets are never set independently.

    Attributes
    ----------
    rs : ndarray
        Retreat distance of each source along the inward normal, shape
        ``(N,)`` or zero-dimensional, following ``cell_area``.
    xi : ndarray
        Tangential offset of each collocation point, shape ``(N,)`` or
        zero-dimensional, following ``cell_area``.
    positions : ndarray, shape (N, 3)
        Where the sources radiate from,
        ``points - rs * normals``.
    collocation : ndarray, shape (N, 3)
        Points where the boundary condition is imposed,
        offset tangentially from the surface by ``xi``:
        ``points + xi * tangents``.

    Notes
    -----
    ``alpha`` is a starting value, not a constant. Raising it degrades both
    field accuracy and the conditioning of the linear system; lowering it too
    far makes individual sources unstable. Values around 0.2-0.3 avoid both,
    but each new geometry is worth checking rather than assuming.

    ``alpha=0`` places the sources on the surface itself. The geometry is
    then usable for evaluating a field from known strengths, but not for
    solving for them: sources and surface points coincide and the system is
    singular; ``tangent_displacement`` warns about the division.

    Inputs are barely validated. A ``cell_area`` whose length disagrees with
    ``points`` is the one mistake that stops here, and only as a side
    effect: the broadcast that builds ``collocation`` cannot be done and
    raises. A normal that is not unit length, and a tangent that is not
    perpendicular to its normal, both propagate silently. `Mesh` checks
    those two at construction; arrays assembled by hand are not checked
    anywhere.

    References
    ----------
    Placko, D. and Kundu, T., *DPSM for Modeling Engineering Problems*,
    Wiley (2007).
    """

    points: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    cell_area: np.ndarray
    alpha: float = 0.25

    def __post_init__(self) -> None:
        # np.array(None, dtype=float) is a 0-d NaN that broadcasts against
        # everything: a curve passed here would yield NaN positions, silently.
        missing = [
            name
            for name, value in (
                ("normals", self.normals),
                ("tangents", self.tangents),
                ("cell_area", self.cell_area),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                f"a source layer needs a surface, but {', '.join(missing)} is None; "
                "a curve (mesh.line, mesh.arc, mesh.curve_from_points) can be "
                "observed but cannot radiate"
            )
        points = np.array(self.points, dtype=np.float64, order="C")
        normals = np.array(self.normals, dtype=np.float64, order="C")
        tangents = np.array(self.tangents, dtype=np.float64, order="C")
        cell_area = np.asarray(self.cell_area, dtype=np.float64)

        # asarray, because alpha * sqrt(0-d array) comes back as a NumPy
        # scalar, and a scalar has no .flags to clear below.
        rs = np.asarray(self.alpha * np.sqrt(cell_area))
        # self.alpha is read here, inside the class, and passed on:
        # tangent_displacement is a module-level function and has no self.
        xi = np.asarray(tangent_displacement(rs, cell_area, self.alpha))

        collocation = points + xi[..., None] * tangents
        positions = points - rs[..., None] * normals

        for array in (
            points,
            normals,
            tangents,
            cell_area,
            rs,
            xi,
            positions,
            collocation,
        ):
            array.flags.writeable = False

        # object.__setattr__ is `self.x = y` written the way a frozen
        # dataclass allows: frozen blocks plain assignment even in here.
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "tangents", tangents)
        object.__setattr__(self, "cell_area", cell_area)
        object.__setattr__(self, "rs", rs)
        object.__setattr__(self, "xi", xi)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "collocation", collocation)

    @property
    def cell_areas(self) -> np.ndarray:
        """Per-node view of `cell_area`, shape ``(N,)``.

        A broadcast view, not a copy: it costs no memory and is read-only,
        exactly as `Mesh.normals` is. Widening ``cell_area`` to a genuine
        per-node field, which the first mesh with unequal cells will need,
        leaves every caller of this property untouched.

        It exists because a length has to come from somewhere.
        `solver.baffled_strength` broadcasts its arguments, so a scalar
        velocity and a scalar area give back a single number rather than one
        strength per source, and `field.pressure` refuses that: matmul will
        not take a zero-dimensional operand. Reading this instead of the
        field supplies the ``N`` that neither argument carries. Nothing is
        validated here that the constructor did not already refuse.
        """
        return np.broadcast_to(self.cell_area, self.points.shape[0])


# Unit hexagonal lattice used to calibrate the one-point rule. It is built
# once, when the module is imported. Its spacing is 1 and it never changes:
# the bias it measures is dimensionless and depends only on alpha, so the
# factor computed on it applies to a cell of any size.
_H = 1.0
_NMAX = 100
_i, _j = np.meshgrid(np.arange(-_NMAX, _NMAX + 1), np.arange(-_NMAX, _NMAX + 1))
_X = ((_i + _j / 2) * _H).ravel()
_Y = (_j * np.sqrt(3) / 2 * _H).ravel()
_RCUT = 0.95 * _NMAX * np.sqrt(3) / 2 * _H
_inside = np.hypot(_X, _Y) < _RCUT
_X, _Y = _X[_inside], _Y[_inside]
_DS = np.sqrt(3) / 2 * _H**2  # area of one cell of the unit lattice
_RC = np.sqrt(_DS / np.pi)  # radius of the disc of equal area
# The lattice repeats every 30 degrees (60-degree rotation plus a mirror),
# so these directions cover every orientation of the tangent.
_THETAS = np.linspace(0, np.pi / 6, 7)
del _i, _j, _inside


def _vn_hex_grid(px: float, py: float, rs: float) -> float:
    """Normal velocity at (px, py) from every source of the unit lattice.

    Unit strengths, constant factors dropped. Sources beyond ``_RCUT`` are
    replaced by the continuous tail ``2*pi*rs / (sqrt(RCUT**2 + rs**2) * DS)``.
    """
    d2 = (px - _X) ** 2 + (py - _Y) ** 2
    tail = 2 * np.pi * rs / np.sqrt(_RCUT**2 + rs**2) / _DS
    return (rs / (d2 + rs**2) ** 1.5).sum() + tail


def _bias_hex_grid(xi: float, rs: float) -> float:
    """Relative error of the one-point rule at offset ``xi``, lattice units.

    Averaged over tangent directions. The exact cell average of the normal
    velocity of an infinite uniform layer is ``2*pi / DS``.
    """
    mean = 2 * np.pi / _DS
    values = [_vn_hex_grid(xi * np.cos(t), xi * np.sin(t), rs) for t in _THETAS]
    return np.mean(values) / mean - 1


def _xi_one_source(rs: ArrayLike, r_c: ArrayLike) -> np.ndarray:
    """Offset that reproduces the cell average of the source's own field.

    Closed form of ``(xi**2 + rs**2)**(3/2) = B``.
    """
    R = np.sqrt(r_c**2 + rs**2)
    # The right-hand side of the equation; the unknown is not in it.
    B = r_c**2 / (2.0 * (1.0 / rs - 1.0 / R))
    return np.sqrt(B ** (2.0 / 3.0) - rs**2)


@cache
def _lattice_factor(alpha: float) -> float:
    """``xi0 / xi*`` on the hexagonal lattice, for one ``alpha``.

    ``xi0`` is the offset with zero bias counting every source; ``xi*`` the
    one that counts only the source's own. Cached, because a mesh uses one
    alpha and the root search takes about 10 ms.
    """
    rs = alpha * np.sqrt(_DS)
    xi0 = brentq(lambda x: _bias_hex_grid(x, rs), 0.1 * _RC, 0.9 * _RC, xtol=1e-9)
    return xi0 / float(_xi_one_source(rs, _RC))


def tangent_displacement(
    rs: ArrayLike, cell_area: ArrayLike, alpha: float | None = None
) -> np.ndarray:
    """Offset that makes a one-point rule reproduce the cell-averaged velocity.

    A point source at a retreat distance ``rs`` behind the surface does not
    produce the same normal velocity everywhere on its cell: the velocity
    peaks right above the source and falls off across the cell. Imposing the
    boundary condition at the cell center therefore imposes the peak, not the
    average, and the assembled system asks every source for too little
    strength. Evaluating instead at a point offset tangentially by the
    returned distance reproduces the average over the cell, neighboring
    sources included, with a single evaluation and no quadrature.

    The result is ``xi = factor(alpha) * xi*``. The first part, ``xi*``, makes
    the rule exact for the source's own field alone; it is the root of

    .. math::

        (\\xi^*{}^2 + r_s^2)^{3/2} = B,
        \\qquad B = \\frac{r_c^2}{2\\,(1/r_s - 1/R)}

    with ``r_c = sqrt(cell_area / pi)`` the radius of the disc of equal area
    and ``R = sqrt(r_c**2 + rs**2)`` the distance from the source to the rim
    of that disc. ``B`` does not contain the unknown, so the root is closed
    form: ``xi* = sqrt(B ** (2 / 3) - rs ** 2)``.

    ``xi*`` alone leaves a bias of about -2.9 percent at ``alpha = 0.25``,
    because the neighboring sources also contribute to the field on the cell
    and do not average to the same value at that point. ``factor(alpha)``
    removes it: it is the ratio ``xi0 / xi*``, where ``xi0`` is the offset
    with zero bias on a uniform hexagonal lattice of sources, found by root
    search on a unit lattice. The factor is dimensionless and depends only
    on ``alpha``, so it is computed once per alpha and cached.

    Parameters
    ----------
    rs : array_like
        Retreat distance of the source behind the surface, in meters.
        Typically ``alpha * sqrt(cell_area)``.
    cell_area : array_like
        Surface area the point stands for, in square meters. Broadcasts
        against ``rs``.
    alpha : float, optional
        ``rs / sqrt(cell_area)``, one value for the whole layer. `Source`
        passes its own. When omitted it is recovered from the first element
        of ``rs / sqrt(cell_area)``, which assumes the same alpha everywhere.

    Returns
    -------
    ndarray
        The offset, in meters, in the same shape the inputs broadcast to.

    Notes
    -----
    The result scales with the cell, not with the wavelength. In units of
    ``r_c`` it is 0.551 at the default ``alpha = 0.25`` (``xi*`` is 0.567 and
    the factor 0.9728). The factor runs from 0.9945 at ``alpha = 0.05`` to
    0.948 at ``alpha = 0.5``.

    The factor is calibrated on a hexagonal lattice, which also fits
    Fibonacci meshes. On the annular disc of `mesh.circle` the correct factor
    at ``alpha = 0.25`` is about 0.983, not 0.973, so the offset there comes
    out about 1 percent short.

    Any tangential direction gives the same result on a hexagonal lattice,
    where the locus of valid offsets is a circle. On a square lattice the
    direction matters, and choosing it badly costs about 11 percent.

    ``rs = 0`` divides by zero, which raises a NumPy warning and then returns
    0.0: with the source on the surface there is nothing to correct for. The
    warning is worth reading anyway, because that geometry is singular for
    solving.

    References
    ----------
    Derived for this project; see ``HALLAZGOS_hito1.md``, section 2, and the
    derivation of the lattice factor in ``xi_deduccion.pdf``.
    """
    rs = np.asarray(rs, dtype=np.float64)
    cell_area = np.asarray(cell_area, dtype=np.float64)
    r_c = np.sqrt(cell_area / np.pi)

    xi1 = _xi_one_source(rs, r_c)

    if alpha is None:
        alpha = float(np.ravel(rs / np.sqrt(cell_area))[0])
    if alpha == 0.0:
        # Sources on the surface: xi1 is already 0 (after the warning).
        return np.nan_to_num(xi1)
    return xi1 * _lattice_factor(float(alpha))
