"""Generate the figures of the README.

Run from anywhere with ``python docs/figures/make_readme_figures.py``. Uses
only ``arfield``, NumPy and matplotlib; nothing is random, so every run gives
the same figures. The parameters are those of the README examples: air at
40 kHz, a 4.95 mm piston, and a 30 mm cap with a 30 degree half-angle that
radiates from its concave face.

No evaluation point lies closer than one mesh cell to its surface: the field
of a point-source layer is not meaningful closer than that.
"""

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.patches import Circle, Wedge

import arfield as arf
from arfield import gorkov, mesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  backend must be set first

OUT = Path(__file__).parent
DPI = 110
BACKGROUND = {"facecolor": "white"}

AIR = arf.Medium(c=343.0, rho=1.2)
KF = 2 * np.pi * 40e3 / AIR.c
WAVELENGTH = 2 * np.pi / KF

PISTON_RADIUS = 4.95e-3
PISTON_PITCH = WAVELENGTH / 20

CAP_RADIUS = 30e-3
CAP_HALF_ANGLE = np.deg2rad(30)
CAP_PITCH = WAVELENGTH / 15

EPS = arf.Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)

MAP_STEP = 0.2e-3  # grid spacing of the xz maps

CHUNK = 1000  # targets per Field, to bound the (M, N) tables


def axial_pressure_baffled_piston(z, a, v0, kf, c, rho):
    """On-axis pressure of a circular piston in a rigid baffle, Eq. (1.16b).

    Copied from ``validation/test_piston_axis.py``.
    """
    return rho * c * v0 * (np.exp(1j * kf * z) - np.exp(1j * kf * np.hypot(z, a)))


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=DPI, **BACKGROUND)
    plt.close(fig)
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


def piston_axis():
    piston = mesh.vogel_circle(PISTON_RADIUS, PISTON_PITCH)
    z = np.linspace(PISTON_PITCH, 60e-3, 400)
    axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

    fig, ax = plt.subplots(figsize=(6.4, 3.8), **BACKGROUND)
    closed = axial_pressure_baffled_piston(z, PISTON_RADIUS, 1.0, KF, AIR.c, AIR.rho)
    ax.plot(z * 1e3, np.abs(closed), color="black", lw=2.5, label="closed form")
    for solver, style in (("solved", "-"), ("baffled", "--")):
        rad = arf.Radiator(piston, 1.0, KF, AIR, solver=solver)
        p = rad.field(axis).pressure(rad.strengths)
        ax.plot(z * 1e3, np.abs(p), style, lw=1.5, label=f'solver="{solver}"')
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("|p| (Pa)")
    ax.set_title("Piston, radius 4.95 mm, 40 kHz in air, v0 = 1 m/s")
    ax.set_xlim(0, 60)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save(fig, "piston_axis.png")


def distance_to_cap(points):
    """Exact distance from each point to the cap around +z, centered at 0."""
    r = np.linalg.norm(points, axis=1)
    rho = np.hypot(points[:, 0], points[:, 1])
    theta = np.arctan2(rho, points[:, 2])
    to_sphere = np.abs(r - CAP_RADIUS)
    rim = CAP_RADIUS * np.array([np.sin(CAP_HALF_ANGLE), np.cos(CAP_HALF_ANGLE)])
    to_rim = np.hypot(rho - rim[0], points[:, 2] - rim[1])
    return np.where(theta <= CAP_HALF_ANGLE, to_sphere, to_rim)


def cap_plane():
    """Pressure, Gor'kov potential and F_z of the cap on the xz plane."""
    bowl = mesh.sphere(CAP_RADIUS, CAP_PITCH, half_angle=CAP_HALF_ANGLE, outward=False)
    rad = arf.Radiator(bowl, 1.0, KF, AIR)

    x = np.arange(-17e-3, 17e-3 + MAP_STEP / 2, MAP_STEP)
    z = np.arange(-12e-3, 31e-3 + MAP_STEP / 2, MAP_STEP)
    X, Z = np.meshgrid(x, z, indexing="ij")
    plane = np.stack([X, np.zeros_like(X), Z], axis=-1).reshape(-1, 3)
    keep = distance_to_cap(plane) >= CAP_PITCH

    p = np.full(len(plane), np.nan, dtype=complex)
    U = np.full(len(plane), np.nan)
    Fz = np.full(len(plane), np.nan)
    index = np.flatnonzero(keep)
    for start in range(0, len(index), CHUNK):
        rows = index[start : start + CHUNK]
        f = rad.field(plane[rows])
        pc = f.pressure(rad.strengths)
        vc = f.velocity(rad.strengths)
        dvc = f.velocity_gradient(rad.strengths)
        p[rows] = pc
        U[rows] = gorkov.potential(pc, vc, EPS, AIR)
        Fz[rows] = gorkov.force(pc, vc, dvc, KF, EPS, AIR)[:, 2]

    return X, Z, p.reshape(X.shape), U.reshape(X.shape), Fz.reshape(X.shape)


def mark_cap(ax):
    """The cap's trace on the plane, and its center of curvature.

    The trace is a band as wide as the strip left unevaluated around the
    cap, one cell on each side, widened by one grid step so that no masked
    pixel shows past it. The ends are round, like the strip around the rim.
    """
    half_width = (CAP_PITCH + MAP_STEP) * 1e3
    radius = CAP_RADIUS * 1e3
    spread = np.rad2deg(CAP_HALF_ANGLE)
    style = {"facecolor": "0.55", "edgecolor": "none", "zorder": 3}
    ax.add_patch(
        Wedge(
            (0, 0),
            radius + half_width,
            90 - spread,
            90 + spread,
            width=2 * half_width,
            **style,
        )
    )
    for side in (-1, 1):
        rim = radius * np.array([side * np.sin(CAP_HALF_ANGLE), np.cos(CAP_HALF_ANGLE)])
        ax.add_patch(Circle(rim, half_width, **style))
    ax.plot(0, 0, "+", color="white", ms=12, mew=2)
    ax.plot(0, 0, "+", color="black", ms=9, mew=1)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_aspect("equal")


def cap_pressure_figure(X, Z, p):
    fig, ax = plt.subplots(figsize=(4.6, 5.0), **BACKGROUND)
    mesh_ = ax.pcolormesh(X * 1e3, Z * 1e3, np.abs(p), shading="nearest", cmap="magma")
    fig.colorbar(mesh_, ax=ax, label="|p| (Pa)")
    mark_cap(ax)
    ax.set_title("Focused cap, |p| on the xz plane\n+ center of curvature", fontsize=10)
    fig.tight_layout()
    save(fig, "cap_pressure_xz.png")


def cap_gorkov_figure(X, Z, U, Fz):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 5.0), **BACKGROUND)
    m = left.pcolormesh(X * 1e3, Z * 1e3, U, shading="nearest", cmap="viridis")
    fig.colorbar(m, ax=left, label="U (J)")
    mark_cap(left)
    left.set_title("Gor'kov potential U", fontsize=10)

    limit = np.nanmax(np.abs(Fz))
    m = right.pcolormesh(
        X * 1e3, Z * 1e3, Fz, shading="nearest", cmap="RdBu_r", vmin=-limit, vmax=limit
    )
    fig.colorbar(m, ax=right, label="F_z (N)")
    mark_cap(right)
    right.set_title("Gor'kov force, z component", fontsize=10)

    fig.suptitle("Focused cap, 1 mm expanded-polystyrene bead", fontsize=11)
    fig.tight_layout()
    save(fig, "cap_gorkov_xz.png")


def spread_sample(surface, coarse):
    """Nodes of ``surface`` nearest to the nodes of a coarser copy of it.

    A deterministic subset spread over the whole surface, for drawing a few
    normals without crowding.
    """
    d = np.linalg.norm(surface.points[None, :, :] - coarse.points[:, None, :], axis=2)
    return np.unique(d.argmin(axis=1))


def meshes_figure():
    cap = {"half_angle": CAP_HALF_ANGLE, "outward": False}
    shapes = [
        (
            "Disc (vogel_circle)",
            mesh.vogel_circle(PISTON_RADIUS, PISTON_PITCH),
            mesh.vogel_circle(PISTON_RADIUS, PISTON_RADIUS / 2.5),
        ),
        (
            "Spherical cap (sphere)",
            mesh.sphere(CAP_RADIUS, CAP_PITCH, **cap),
            mesh.sphere(CAP_RADIUS, CAP_RADIUS / 5, **cap),
        ),
        (
            "Cone (cone)",
            mesh.cone(10e-3, 10e-3, WAVELENGTH / 10),
            mesh.cone(10e-3, 10e-3, 10e-3 / 2.5),
        ),
    ]
    fig = plt.figure(figsize=(10.5, 3.9), **BACKGROUND)
    for i, (title, surface, coarse) in enumerate(shapes, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        pts = surface.points * 1e3
        middle = (pts.max(axis=0) + pts.min(axis=0)) / 2
        half = np.ptp(pts, axis=0).max() / 2
        ax.scatter(*pts.T, s=0.6, color="tab:blue", depthshade=False)
        chosen = spread_sample(surface, coarse)
        ax.quiver(
            *pts[chosen].T,
            *surface.normals[chosen].T,
            length=0.35 * half,
            color="tab:red",
            linewidth=0.9,
        )
        for setter, c in zip(
            (ax.set_xlim, ax.set_ylim, ax.set_zlim), middle, strict=True
        ):
            setter(c - half, c + half)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=22, azim=-60)
        ax.set_title(f"{title}, {len(surface)} nodes", fontsize=9)
        ax.tick_params(labelsize=6)
        for label in (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel):
            label("mm", fontsize=7)
    fig.suptitle("Meshes built on the surface, with some of their normals", fontsize=10)
    fig.tight_layout()
    save(fig, "meshes.png")


def main():
    piston_axis()
    X, Z, p, U, Fz = cap_plane()
    cap_pressure_figure(X, Z, p)
    cap_gorkov_figure(X, Z, U, Fz)
    meshes_figure()


if __name__ == "__main__":
    main()
