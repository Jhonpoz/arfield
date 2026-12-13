"""Point sources standing in for a radiating surface."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["Source", "lattice_factor", "tangent_displacement"]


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

    Each collocation point is additionally displaced by ``xi`` along the local tangent.
    That distance is the one-point quadrature offset of `tangent_displacement`:
    it makes the boundary condition hold as an average over the cell rather
    than at its center alone, which is what brings the solved branch from a
    34 percent error down to a few percent.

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
        fixes ``xi``, which is a function of ``rs`` and the cell area, so the
        two offsets are never set independently.
    xi_factor : float or array_like, shape (N,), optional
        Multiplies the one-source offset of `tangent_displacement`:
        ``xi = xi_factor * tangent_displacement(rs, cell_area)``. Default 1,
        the one-source rule as it stands. A value below 1 corrects the bias
        that the neighboring sources leave at that offset, which depends on
        ``alpha`` and on the lattice; `lattice_factor` gives it for the
        lattices where it is calibrated. One value per node is accepted too.
        The layer does not know what lattice its points come from: the
        caller chooses the number.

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
    xi_factor: float | np.ndarray = 1.0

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
        xi_factor = np.asarray(self.xi_factor, dtype=np.float64)
        if xi_factor.shape not in ((), (len(points),)):
            raise ValueError(
                f"xi_factor must be a scalar or shape ({len(points)},), "
                f"got {xi_factor.shape}"
            )
        if not np.all(np.isfinite(xi_factor) & (xi_factor > 0.0)):
            raise ValueError("xi_factor must be positive and finite")
        # Multiplying by 1.0 is exact: the default leaves xi as it was.
        xi = np.asarray(tangent_displacement(rs, cell_area) * xi_factor)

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


def tangent_displacement(rs: ArrayLike, cell_area: ArrayLike) -> np.ndarray:
    """Offset that makes a one-point rule reproduce the cell-averaged velocity.

    A point source at a retreat distance ``rs`` behind the surface does not
    produce the same normal velocity everywhere on its cell: the velocity
    peaks right above the source and falls off across the cell. Imposing the
    boundary condition at the cell center therefore imposes the peak, not the
    average, and the assembled system asks every source for too little
    strength. Evaluating instead at a point offset by the returned distance,
    tangentially, reproduces the average of the source's own field over a
    disc of the cell's area, with a single evaluation and no quadrature. It
    is exact only for that field on that disc (``xi_deduccion.pdf``, section
    4.4): the neighboring sources and the real shape of the cell are left
    out.

    The offset ``xi`` is the root of

    .. math::

        (\\xi^*{}^2 + r_s^2)^{3/2} = B,
        \\qquad B = \\frac{r_c^2}{2\\,(1/r_s - 1/R)}

    with ``r_c = sqrt(cell_area / pi)`` the radius of the disc of equal area
    and ``R = sqrt(r_c**2 + rs**2)`` the distance from the source to the rim
    of that disc. ``B`` does not contain the unknown, so the root is closed
    form: ``xi = sqrt(B ** (2 / 3) - rs ** 2)``.

    Symbols follow ``notacion.md`` section 2, which is the author's own
    notation from the derivation; ``xi`` is written there as ``xi*``.

    Parameters
    ----------
    rs : array_like
        Retreat distance of the source behind the surface, in meters.
        Typically ``alpha * sqrt(cell_area)``.
    cell_area : array_like
        Surface area the point stands for, in square meters. Broadcasts
        against ``rs``.

    Returns
    -------
    ndarray
        The offset, in meters, in the same shape the inputs broadcast to.

    Notes
    -----
    The result scales with the cell, not with the wavelength: it depends on
    ``rs`` and ``cell_area`` only. In units of ``r_c`` it runs from about
    0.44 at ``alpha = 0.1`` to a ceiling near 0.70 for large ``alpha``, and
    is 0.567 at the default ``alpha = 0.25``.

    Any tangential direction gives the same result on a hexagonal lattice,
    where the locus of valid offsets is a circle. On a square lattice the
    direction matters, and choosing it badly costs about 11 percent.

    ``rs = 0`` divides by zero, which raises a NumPy warning and then returns
    0.0: with the source on the surface there is nothing to correct for. The
    warning is worth reading anyway, because that geometry is singular for
    solving.

    References
    ----------
    Derived for this project; see ``HALLAZGOS_hito1.md``, section 2.
    """
    rs = np.asarray(rs, dtype=np.float64)
    cell_area = np.asarray(cell_area, dtype=np.float64)

    r_c = np.sqrt(cell_area / np.pi)
    R = np.sqrt(r_c**2 + rs**2)
    # The right-hand side of the equation above; the unknown is not in it.
    B = r_c**2 / (2.0 * (1.0 / rs - 1.0 / R))

    return np.sqrt(B ** (2.0 / 3.0) - rs**2)


# (alpha, xi0 / xi*) on the infinite hexagonal lattice, printed by
# docs/xi_lattice_table.py (method of xi_deduccion.pdf, sections 5 and 6).
# alpha = 0 is the limit, not a root: the bias vanishes with rs.
_HEX_TABLE = (
    (0.000, 1.00000),
    (0.025, 0.99722),
    (0.050, 0.99455),
    (0.075, 0.99188),
    (0.100, 0.98920),
    (0.125, 0.98650),
    (0.150, 0.98378),
    (0.175, 0.98105),
    (0.200, 0.97830),
    (0.225, 0.97556),
    (0.250, 0.97283),
    (0.275, 0.97011),
    (0.300, 0.96742),
    (0.325, 0.96477),
    (0.350, 0.96216),
    (0.375, 0.95960),
    (0.400, 0.95710),
    (0.425, 0.95465),
    (0.450, 0.95227),
    (0.475, 0.94996),
    (0.500, 0.94772),
    (0.525, 0.94554),
    (0.550, 0.94345),
    (0.575, 0.94142),
    (0.600, 0.93947),
    (0.625, 0.93759),
    (0.650, 0.93579),
    (0.675, 0.93405),
    (0.700, 0.93238),
    (0.725, 0.93078),
    (0.750, 0.92925),
    (0.775, 0.92777),
    (0.800, 0.92635),
    (0.825, 0.92499),
    (0.850, 0.92368),
    (0.875, 0.92242),
    (0.900, 0.92120),
    (0.925, 0.92002),
    (0.950, 0.91887),
    (0.975, 0.91775),
    (1.000, 0.91666),
)

# Lattices that take the hexagonal factor, and lattices left at 1.
_HEXAGONAL = ("hex", "fibonacci", "vogel")
_UNCORRECTED = ("ring", "rect")


def lattice_factor(alpha: float, lattice: str) -> float:
    """Factor on `tangent_displacement` that removes the bias of the neighbors.

    The one-source offset ``xi*`` makes a single evaluation reproduce the
    cell average of the source's own field. The neighboring sources also
    contribute, about 40 percent of the mean at ``alpha = 0.25``, and at
    ``xi*`` they sit below their average, so the boundary condition is
    imposed about 2.9 percent low on a hexagonal lattice. The offset ``xi0``
    that zeroes that bias, counting every source, is ``factor * xi*``.
    Pass the result to `Source` as ``xi_factor``.

    Parameters
    ----------
    alpha : float
        ``rs / sqrt(cell_area)``, as in `Source`. From 0 to 1.
    lattice : {"hex", "fibonacci", "vogel", "ring", "rect"}
        The lattice the points come from, with the names of `mesh.circle`
        plus ``"fibonacci"`` for `mesh.sphere`.

    Returns
    -------
    float
        Between 0.92 and 1. Exactly 1 for ``"ring"`` and ``"rect"``, and at
        ``alpha = 0``.

    Raises
    ------
    ValueError
        If ``lattice`` is not one of the names, or ``alpha`` is outside
        [0, 1] on a lattice with a tabulated factor. Above 1 nothing is
        tabulated; pass ``xi_factor`` by hand. ``"ring"`` and ``"rect"``
        return 1 for any ``alpha``.

    Notes
    -----
    ``"hex"`` is computed: the mean over a cell of a periodic lattice is
    exact (``2 pi / cell_area``, by Gauss), and ``xi0`` is the root of the
    bias averaged over tangent directions, on a lattice of 24 523 sources
    with a continuous tail. The table holds alpha from 0 to 1 in steps of
    0.025 and is interpolated with a monotone cubic (PCHIP). At
    ``alpha = 0.25`` it is 0.9728.

    The useful range is the usual one, ``alpha`` from 0.2 to 0.3. Above 0.5
    the factor is poorly determined: the bias at ``xi*`` is small (-1.27
    percent at 0.5, -0.075 at 1) and barely moves with ``xi``, so at
    ``alpha = 1`` the factor, 0.917, shifts ``xi`` by 8 percent to correct
    almost nothing. It does no harm.

    ``"fibonacci"`` takes the hexagonal factor as a measured result, not a
    derived one: on the Fibonacci sphere of `mesh.sphere` at
    ``alpha = 0.25``, where the mean is exact too (``N / a**2``), it takes
    the bias from -1.6 to -0.1 percent and falls with refinement.

    ``"vogel"`` takes it as well, without a calibration of its own.

    ``"ring"`` and ``"rect"`` are left at 1. Integrated over the real cells
    of the ring lattice, the factor follows the aspect ratio of the cells
    and runs from 0.981 to 1.000 at ``alpha = 0.25`` depending on the mesh,
    so no single number holds; on the square lattice the bias depends on
    the direction of the tangent.

    The factor is optional: nothing applies it by default. Measured on 13
    Dec 2026, ``alpha = 0.25``, solved branch, against the closed forms of
    ``validation/``; scripts and outputs in ``docs/xi_factor_runs/``:

    - Where it helps. Pulsating sphere, L2 1.75 / 1.70 / 1.54 percent at
      lambda/6, /10, /14 becomes 0.51 / 0.40 / 0.20; rigid sphere at
      lambda/32, 2.12 becomes 0.16; piston axis at lambda/40, L2 2.83
      becomes 0.83 on ``"hex"`` and 2.69 becomes 1.02 on ``"vogel"``.
    - Where it does not. On coarse discs the near field gets worse: at
      lambda/10 the L-infinity error on the axis goes from 7.33 to 8.15
      percent on ``"hex"`` and from 2.59 to 4.46 on ``"vogel"``, and both
      norms grow.
    - On a fictitious resonance it does not help. With ``k a_s`` on the
      first zero of ``j_0``, rigid sphere at lambda/16, the error goes from
      39.2 to 40.4 percent and ``cond`` from 60 to 291. On the flank of the
      peak, ``k a_s = 3.13``, it goes from 28.0 to 10.8 percent, with
      ``cond`` from 42 to 76.

    References
    ----------
    ``xi_deduccion.pdf`` (12 Dec 2026), sections 5 to 7;
    ``docs/xi_lattice_table.py``.
    """
    if lattice not in _HEXAGONAL + _UNCORRECTED:
        raise ValueError(
            f"lattice must be one of {_HEXAGONAL + _UNCORRECTED}, got {lattice!r}"
        )
    if lattice in _UNCORRECTED:
        return 1.0
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(
            f"alpha must be in [0, 1] for the factor of {lattice!r}, got "
            f"{alpha!r}; pass xi_factor by hand"
        )
    return float(_hex_interpolant()(alpha))


@functools.cache
def _hex_interpolant():
    # Imported here: scipy.interpolate is only needed once a factor is asked.
    from scipy.interpolate import PchipInterpolator

    table = np.array(_HEX_TABLE)
    return PchipInterpolator(table[:, 0], table[:, 1])
