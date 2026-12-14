"""Generate the figures of the README and the user guide.

Run from anywhere with ``python docs/figures/make_readme_figures.py``. Uses
only ``arfield``, NumPy and matplotlib; nothing is random, so every run gives
the same figures. The parameters are those of the examples of the guide:

* the flat piston of Placko and Kundu, Fig. 1.35: 5 mm^2 in water at 5 MHz,
  with 259 sources, the solved branch on rings and the baffled one on Vogel;
* air at 40 kHz for the rest: a 5 mm piston facing a 30 mm rigid plate at
  20 mm, two 30 mm caps with a 30 degree half-angle facing each other, and the
  pressure of the single cap of the section "A single focused cap".

The field of a point-source layer is not meaningful closer than one mesh cell
to its surface. Surfaces are drawn as solid bodies behind the face that
radiates. Where a map reaches a surface, as around the single cap, the body
is widened to cover that strip and the strip sets no color limit; elsewhere
the grid stays one cell away, so the drawing hides none of the field.

Colors: one map for pressure, one for the potential, and a diverging one for
the force. The figures in the repository were drawn with the author's own maps,
which are not part of it. Point ``ARFIELD_COLORMAPS`` at that module, which
names them in Spanish (see `load_colormaps`), to use them; without it the script
falls back to matplotlib maps of the same kind: ``Greens``, ``bone`` and
``PuOr_r``.
"""

import importlib.util
import os
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.patches import Circle, Rectangle, Wedge

import arfield as arf
from arfield import gorkov, mesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  backend must be set first


def load_colormaps():
    """Pressure, potential and force maps: the author's, or matplotlib's."""
    path = os.environ.get("ARFIELD_COLORMAPS")
    if not path:
        print("colormaps: matplotlib equivalents (ARFIELD_COLORMAPS not set)")
        return "Greens", "bone", "PuOr_r"
    spec = importlib.util.spec_from_file_location("author_colormaps", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"colormaps: {path}")
    return module.presion, module.potencial, module.fuerza  # codespell:ignore


PRESSURE, POTENTIAL, FORCE = load_colormaps()

OUT = Path(__file__).parent
DPI = 300  # publication quality
BACKGROUND = {"facecolor": "white"}
SURFACE = {"facecolor": "0.35", "edgecolor": "none", "zorder": 3}

# Example 1: Placko and Kundu, Fig. 1.35, at the 5 MHz its profile shows
WATER = arf.Medium(c=1500.0, rho=1000.0)
KF_WATER = 2 * np.pi * 5.0e6 / WATER.c
WAVELENGTH_WATER = 2 * np.pi / KF_WATER
DISC_AREA = 5.0e-6
DISC_RADIUS = np.sqrt(DISC_AREA / np.pi)
DISC_NODES = 259  # as in the book
DISC_PITCH = np.sqrt(2 * DISC_AREA / (np.sqrt(3) * DISC_NODES))
DISC_LATTICE = {"solved": "ring", "baffled": "vogel"}
DISC_Z_MAX = 15e-3
DISC_MAP_STEP = WAVELENGTH_WATER / 10

# Everything else: air at 40 kHz
AIR = arf.Medium(c=343.0, rho=1.2)
KF = 2 * np.pi * 40e3 / AIR.c
WAVELENGTH = 2 * np.pi / KF

# Example 2: piston facing a rigid plate
PISTON_RADIUS = 5e-3
PLATE_RADIUS = 30e-3
GAP = 20e-3
PLATE_PITCH = WAVELENGTH / 8
PLATE_WIDTH = 40e-3  # of the observation plane

# Example 3 and the single cap
CAP_RADIUS = 30e-3
CAP_HALF_ANGLE = np.deg2rad(30)
CAP_PITCH = WAVELENGTH / 15  # single cap
FACING_PITCH = WAVELENGTH / 10  # two facing caps

MAP_STEP = WAVELENGTH / 20  # grid spacing of the xz maps in air

# Example 4: a phased array of pistons, as in examples/05
ARRAY_SIDE = 4
ARRAY_RADIUS = 4.95e-3
ARRAY_SPACING = 10.5e-3
ARRAY_PITCH = WAVELENGTH / 8
ARRAY_FOCUS = np.array([0.0, 0.0, 40e-3])
ARRAY_SHIFTED = np.array([10e-3, 0.0, 40e-3])

# The meshes figure keeps the disc it always had: 4.95 mm, lambda / 20 in air.
MESH_DISC_RADIUS = 4.95e-3
MESH_DISC_PITCH = WAVELENGTH / 20

EPS = arf.Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)

CHUNK = 1000  # targets per Field, to bound the (M, N) tables


def axial_pressure_baffled_piston(z, a, v0, kf, c, rho):
    """On-axis pressure of a circular piston in a rigid baffle, Eq. (1.16b).

    Copied from ``validation/test_piston_axis.py``.
    """
    return rho * c * v0 * (np.exp(1j * kf * z) - np.exp(1j * kf * np.hypot(z, a)))


def l2_of_magnitude(p_num, p_ref):
    """Relative L2 error of |p|, the norm of ``validation/test_piston_axis.py``."""
    return np.linalg.norm(np.abs(p_num) - np.abs(p_ref)) / np.linalg.norm(p_ref)


def save(fig, name, dpi=DPI, optimize=False):
    """Write the figure as PNG.

    ``optimize`` drops the alpha channel, opaque anyway on a white
    background, and lets Pillow compress harder: lossless, and smaller.
    """
    path = OUT / name
    if optimize:
        from io import BytesIO

        from PIL import Image

        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, **BACKGROUND)
        buffer.seek(0)
        with Image.open(buffer) as drawn:
            drawn.convert("RGB").save(path, optimize=True, dpi=(dpi, dpi))
    else:
        fig.savefig(path, dpi=dpi, **BACKGROUND)
    plt.close(fig)
    print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


def evaluate(rad, points, gorkov_too=False):
    """Pressure, and optionally U and F_z, at ``points``, in chunks.

    Rows of ``points`` that hold NaN are left NaN: those are the masked ones.
    """
    keep = np.flatnonzero(np.isfinite(points).all(axis=1))
    p = np.full(len(points), np.nan, dtype=complex)
    U = np.full(len(points), np.nan)
    Fz = np.full(len(points), np.nan)
    for start in range(0, len(keep), CHUNK):
        rows = keep[start : start + CHUNK]
        f = rad.field(points[rows])
        pc = f.pressure(rad.strengths)
        p[rows] = pc
        if gorkov_too:
            vc = f.velocity(rad.strengths)
            dvc = f.velocity_gradient(rad.strengths)
            U[rows] = gorkov.potential(pc, vc, EPS, AIR)
            Fz[rows] = gorkov.force(pc, vc, dvc, KF, EPS, AIR)[:, 2]
    return p, U, Fz


def xz_plane(width, height, step, z_center):
    """The observation grid of the examples: a rectangle whose normal is -y."""
    plane = mesh.rectangle(
        width, height, step, step, center=(0, 0, z_center), axis=(0, -1, 0)
    )
    X = plane.points[:, 0].reshape(plane.grid_shape)
    Z = plane.points[:, 2].reshape(plane.grid_shape)
    return plane.points, X, Z


def image(ax, X, Z, data, cmap, **limits):
    """Draw a map on an 'ij' grid, as in the author's scripts.

    ``imshow`` draws axis 0 as rows, and here axis 0 is x: hence the ``.T``.
    The extent reaches half a step past the first and last nodes, so each
    pixel is centered on its node. Bilinear interpolation runs on the data,
    not on the colors. NaN marks points never evaluated; they stay blank.
    """
    step_x = X[1, 0] - X[0, 0]
    step_z = Z[0, 1] - Z[0, 0]
    extent = [
        (X[0, 0] - step_x / 2) * 1e3,
        (X[-1, 0] + step_x / 2) * 1e3,
        (Z[0, 0] - step_z / 2) * 1e3,
        (Z[0, -1] + step_z / 2) * 1e3,
    ]
    return ax.imshow(
        np.ma.masked_invalid(data).T,
        origin="lower",
        extent=extent,
        interpolation="bilinear",
        interpolation_stage="data",
        cmap=cmap,
        **limits,
    )


def show_map(fig, ax, X, Z, data, cmap, label, symmetric=False, vmax=None):
    limits = {} if vmax is None else {"vmax": vmax}
    if symmetric:
        limit = np.nanmax(np.abs(data))
        limits = {"vmin": -limit, "vmax": limit}
    m = image(ax, X, Z, data, cmap, **limits)
    fig.colorbar(m, ax=ax, label=label)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_aspect("equal")


def draw_slab(ax, half_width, z_face, thickness):
    """A flat surface seen edge-on, as a body behind its face.

    ``thickness`` carries the side: negative puts the body below ``z_face``.
    """
    z0 = min(z_face, z_face + thickness)
    ax.add_patch(
        Rectangle(
            (-half_width * 1e3, z0 * 1e3),
            2 * half_width * 1e3,
            abs(thickness) * 1e3,
            **SURFACE,
        )
    )


# --------------------------------------------------------------------------
# caps
# --------------------------------------------------------------------------


def cap_thickness():
    return 0.05 * CAP_RADIUS


def cap_mask(points, pitch, side=1):
    """True where a point is within one cell of a cap, or inside its body.

    The cap is the one around ``side * z``, centered at the origin, radiating
    from its concave face. The body is a shell behind it, of the thickness
    drawn by `draw_cap`.
    """
    z = side * points[:, 2]
    r = np.linalg.norm(points, axis=1)
    rho = np.hypot(points[:, 0], points[:, 1])
    theta = np.arctan2(rho, z)
    inside = theta <= CAP_HALF_ANGLE
    rim = CAP_RADIUS * np.array([np.sin(CAP_HALF_ANGLE), np.cos(CAP_HALF_ANGLE)])
    to_rim = np.hypot(rho - rim[0], z - rim[1])
    near = np.where(inside, np.abs(r - CAP_RADIUS), to_rim) < pitch
    behind = inside & (r >= CAP_RADIUS) & (r <= CAP_RADIUS + cap_thickness())
    return near | behind


def draw_cap(ax, side=1, cover=0.0):
    """The cap around ``side * z`` as a solid shell behind its concave face.

    ``cover`` widens the shell by that distance in front of the face, with
    round ends at the rim: drawn over a field evaluated everywhere, it hides
    the strip closer than one cell to the surface, where the field of the
    source layer means nothing, instead of leaving it blank.
    """
    spread = np.rad2deg(CAP_HALF_ANGLE)
    middle = 90 if side > 0 else 270
    ax.add_patch(
        Wedge(
            (0, 0),
            (CAP_RADIUS + cap_thickness()) * 1e3,
            middle - spread,
            middle + spread,
            width=(cap_thickness() + cover) * 1e3,
            **SURFACE,
        )
    )
    if cover:
        for end in (-1, 1):
            rim = CAP_RADIUS * np.array(
                [end * np.sin(CAP_HALF_ANGLE), side * np.cos(CAP_HALF_ANGLE)]
            )
            ax.add_patch(Circle(rim * 1e3, cover * 1e3, **SURFACE))


def mark_center(ax):
    ax.plot(0, 0, "+", color="white", ms=12, mew=2.5, zorder=4)
    ax.plot(0, 0, "+", color="black", ms=9, mew=1, zorder=5)


# --------------------------------------------------------------------------
# example 1: the piston of Placko and Kundu
# --------------------------------------------------------------------------


def disc(solver):
    return mesh.circle(DISC_RADIUS, DISC_PITCH, lattice=DISC_LATTICE[solver])


def piston_axis():
    z = np.linspace(DISC_PITCH, DISC_Z_MAX, 1500)
    axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])

    exact = axial_pressure_baffled_piston(
        z, DISC_RADIUS, 1.0, KF_WATER, WATER.c, WATER.rho
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.8), **BACKGROUND)
    ax.plot(z * 1e3, np.abs(exact) / 1e6, color="black", lw=2.5, label="closed form")
    print(f"piston axis, 5 MHz, {DISC_NODES} sources, relative L2 of |p|:")
    for solver, style in (("solved", "-"), ("baffled", "--")):
        surface = disc(solver)
        rad = arf.Radiator(surface, 1.0, KF_WATER, WATER, solver=solver)
        p = rad.field(axis).pressure(rad.strengths)
        error = 100 * l2_of_magnitude(p, exact)
        print(
            f"  {solver:>8}, {DISC_LATTICE[solver]}, N = {len(surface)}: {error:.2f} %"
        )
        ax.plot(z * 1e3, np.abs(p) / 1e6, style, lw=1.5, label=f'solver="{solver}"')
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("|p| (MPa)")
    ax.set_title("Piston of 5 mm², 5 MHz in water, 259 sources, v0 = 1 m/s")
    ax.set_xlim(0, DISC_Z_MAX * 1e3)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save(fig, "piston_axis.png")


def piston_plane():
    rad = arf.Radiator(disc("solved"), 1.0, KF_WATER, WATER)
    points, X, Z = xz_plane(
        6e-3, DISC_Z_MAX - DISC_PITCH, DISC_MAP_STEP, (DISC_Z_MAX + DISC_PITCH) / 2
    )
    p, _, _ = evaluate(rad, points)

    fig, ax = plt.subplots(figsize=(4.4, 7.0), **BACKGROUND)
    show_map(fig, ax, X, Z, np.abs(p).reshape(X.shape) / 1e6, PRESSURE, "|p| (MPa)")
    thickness = 0.015 * DISC_Z_MAX
    draw_slab(ax, DISC_RADIUS, 0.0, -thickness)
    ax.set_ylim(-1.5 * thickness * 1e3, DISC_Z_MAX * 1e3)
    ax.set_title("Piston of 5 mm², 5 MHz in water", fontsize=10)
    fig.tight_layout()
    save(fig, "piston_plane.png")


# --------------------------------------------------------------------------
# example 2: reflection
# --------------------------------------------------------------------------


def reflection_maps():
    piston = mesh.circle(PISTON_RADIUS, PLATE_PITCH)
    plate = mesh.circle(PLATE_RADIUS, PLATE_PITCH, center=(0, 0, GAP), axis=(0, 0, -1))
    rad = arf.Radiator.from_surfaces([(piston, 1.0), (plate, 0.0)], KF, AIR)
    points, X, Z = xz_plane(PLATE_WIDTH, GAP - 2 * PLATE_PITCH, MAP_STEP, GAP / 2)
    p, U, Fz = evaluate(rad, points, gorkov_too=True)
    print(f"reflection, piston N = {len(piston)}, plate N = {len(plate)}")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), **BACKGROUND)
    panels = (
        (np.abs(p), PRESSURE, "|p| (Pa)", False, "Pressure |p|"),
        (U, POTENTIAL, "U (J)", False, "Gor'kov potential U"),
        (Fz, FORCE, "F_z (N)", True, "Gor'kov force, z component"),
    )
    thickness = 1.2e-3
    for ax, (data, cmap, label, symmetric, title) in zip(axes, panels, strict=True):
        show_map(fig, ax, X, Z, data.reshape(X.shape), cmap, label, symmetric)
        draw_slab(ax, PISTON_RADIUS, 0.0, -thickness)
        draw_slab(ax, PLATE_WIDTH / 2, GAP, thickness)
        ax.set_xlim(-PLATE_WIDTH / 2 * 1e3, PLATE_WIDTH / 2 * 1e3)
        ax.set_ylim(-1.5 * thickness * 1e3, (GAP + 1.5 * thickness) * 1e3)
        ax.set_title(title, fontsize=10)
    fig.suptitle(
        "Piston (bottom) facing a rigid plate (top), 40 kHz in air, "
        "2 mm expanded-polystyrene bead",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, "reflection_maps.png")


# --------------------------------------------------------------------------
# example 3: two facing caps, uncoupled
# --------------------------------------------------------------------------


def facing_caps_uncoupled():
    """|p| on the left half of the plane and F_z on the right half.

    The field is symmetric about the axis, so each half shows all of its
    quantity. Fields of the two radiators are added first and Gor'kov is
    taken once, on the sums.
    """
    caps = [
        mesh.sphere(CAP_RADIUS, FACING_PITCH, half_angle=CAP_HALF_ANGLE, axis=axis)
        for axis in ((0, 0, 1), (0, 0, -1))
    ]
    radiators = [arf.Radiator(cap, 1.0, KF, AIR) for cap in caps]
    # An even number of columns puts no node on x = 0: the two halves then
    # meet there exactly, each half a step past its last node.
    width = 2 * round(15e-3 / MAP_STEP) * MAP_STEP
    points, X, Z = xz_plane(width, 40e-3, MAP_STEP, 0.0)

    p = np.zeros(len(points), dtype=complex)
    Fz = np.zeros(len(points))
    for start in range(0, len(points), CHUNK):
        rows = slice(start, start + CHUNK)
        fields = [rad.field(points[rows]) for rad in radiators]
        pc, vc, dvc = (
            sum(
                getattr(f, name)(rad.strengths)
                for f, rad in zip(fields, radiators, strict=True)
            )
            for name in ("pressure", "velocity", "velocity_gradient")
        )
        p[rows] = pc
        Fz[rows] = gorkov.force(pc, vc, dvc, KF, EPS, AIR)[:, 2]
    print(f"facing caps, N = {len(caps[0])} each")

    pressure = np.abs(p).reshape(X.shape)
    force = Fz.reshape(X.shape)
    left = X[:, 0] < 0  # columns of the left half; the right half is the rest
    limit = np.abs(force[~left]).max()

    fig = plt.figure(figsize=(5.0, 7.0), layout="constrained", **BACKGROUND)
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.03))
    ax = fig.add_subplot(grid[0, :])
    # Each half is interpolated on its own data and drawn over its own extent,
    # then the two are laid side by side, as overlaid axes do in MATLAB.
    mp = image(ax, X[left], Z[left], pressure[left], PRESSURE)
    mf = image(ax, X[~left], Z[~left], force[~left], FORCE, vmin=-limit, vmax=limit)
    for cax, drawn, label in (
        (fig.add_subplot(grid[1, 0]), mp, "|p| (Pa)"),
        (fig.add_subplot(grid[1, 1]), mf, "F_z (N)"),
    ):
        fig.colorbar(drawn, cax=cax, orientation="horizontal", label=label)
        cax.xaxis.get_offset_text().set_fontsize(8)
        cax.tick_params(labelsize=8)
    for side in (1, -1):
        draw_cap(ax, side)
    mark_center(ax)
    edge = (CAP_RADIUS + cap_thickness()) * 1e3 + 1
    ax.set_xlim(-17, 17)
    ax.set_ylim(-edge, edge)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_aspect("equal")
    ax.set_title("Two facing caps, without coupling\n|p|  |  F_z", fontsize=10)
    save(fig, "facing_caps_uncoupled.png")


# --------------------------------------------------------------------------
# example 4: a phased array with preset focal laws
# --------------------------------------------------------------------------


def mark_point(ax, h, v, hollow=False, scale=1.0):
    """A cross on the point, or a ring around it that leaves a null visible.

    ``scale`` shrinks the marker with the figure.
    """
    style = {"marker": "o", "mfc": "none"} if hollow else {"marker": "+"}
    ax.plot(
        h * 1e3,
        v * 1e3,
        color="white",
        ms=12 * scale,
        mew=2.5 * scale,
        zorder=4,
        **style,
    )
    size = (12 if hollow else 9) * scale
    ax.plot(h * 1e3, v * 1e3, color="black", ms=size, mew=scale, zorder=5, **style)


def phased_array():
    """Offsets, centers and discs of the 4 x 4 array, and its focal law."""
    offsets = ARRAY_SPACING * (np.arange(ARRAY_SIDE) - (ARRAY_SIDE - 1) / 2)
    cx, cy = np.meshgrid(offsets, offsets, indexing="ij")
    centers = np.column_stack([cx.ravel(), cy.ravel(), np.zeros(cx.size)])
    discs = [mesh.circle(ARRAY_RADIUS, ARRAY_PITCH, center=c) for c in centers]

    def focal_law(point):
        return np.exp(-1j * KF * np.linalg.norm(point - centers, axis=1))

    return offsets, centers, discs, focal_law


def phased_array_laws():
    """The array and its phases on top, |p| of each law below.

    Top: the point sources of every piston, seen from +z and colored by the
    phase of their element. Bottom: |p| on the xz plane, or on z = 40 mm for
    the vortex. ``+`` marks the focus F, ``x`` the real maximum of |p| on the
    map of each focal law, and a dashed line joins the center of the array to
    the shifted F.
    """
    offsets, centers, discs, focal_law = phased_array()
    on_axis = focal_law(ARRAY_FOCUS)
    laws = (
        ("Focus on the axis", on_axis, ARRAY_FOCUS),
        ("Shifted focus", focal_law(ARRAY_SHIFTED), ARRAY_SHIFTED),
        ("Twin trap", on_axis * np.where(centers[:, 0] > 0, -1.0, 1.0), ARRAY_FOCUS),
        (
            "Vortex, z = 40 mm",
            on_axis * np.exp(1j * np.arctan2(centers[:, 1], centers[:, 0])),
            ARRAY_FOCUS,
        ),
    )
    points, X, Z = xz_plane(80e-3, 75e-3, MAP_STEP, 42.5e-3)
    top = mesh.rectangle(60e-3, 60e-3, MAP_STEP, MAP_STEP, center=(0, 0, 40e-3))
    Xt = top.points[:, 0].reshape(top.grid_shape)
    Yt = top.points[:, 1].reshape(top.grid_shape)
    print(f"phased array, {len(discs)} pistons, N = {sum(len(d) for d in discs)}")

    # Publication size: a double column, 7.2 in wide, at 300 dpi, with the
    # fonts and markers to match
    plt.rcParams.update({"font.size": 6, "axes.titlesize": 6.5})
    marks = 0.5
    fig = plt.figure(figsize=(7.0, 3.5), layout="constrained", **BACKGROUND)
    axes = fig.subplots(2, 4, height_ratios=(0.7, 1))
    edge = (offsets[-1] + ARRAY_RADIUS) * 1e3 + 1
    for column, (title, weights, point) in enumerate(laws):
        surfaces = list(zip(discs, weights, strict=True))
        rad = arf.Radiator.from_surfaces(surfaces, KF, AIR)

        ax = axes[0, column]
        sources = rad.source.positions * 1e3
        dots = ax.scatter(
            sources[:, 0],
            sources[:, 1],
            c=np.angle(rad.v0),
            s=0.8,
            cmap="twilight",
            vmin=-np.pi,
            vmax=np.pi,
            linewidths=0,
        )
        ax.set_xlim(-edge, edge)
        ax.set_ylim(-edge, edge)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title)

        ax = axes[1, column]
        vortex = title.startswith("Vortex")
        grid, H, V = (top.points, Xt, Yt) if vortex else (points, X, Z)
        p, _, _ = evaluate(rad, grid)
        magnitude = np.abs(p).reshape(H.shape)
        drawn = image(ax, H, V, magnitude, PRESSURE)
        fig.colorbar(drawn, ax=ax, location="bottom", label="|p| (Pa)", shrink=0.9)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("z (mm)")
        ax.set_aspect("equal")
        if title.startswith("Shifted"):
            # From the center of the array to F, cut at the edge of the map
            ax.plot([0, point[0] * 1e3], [0, point[2] * 1e3], "--", color="0.2", lw=0.6)
            ax.set_ylim(V.min() * 1e3, V.max() * 1e3)
        if title in ("Focus on the axis", "Shifted focus"):
            peak = np.unravel_index(np.argmax(magnitude), magnitude.shape)
            for color, size, width in (("white", 10, 2.5), ("black", 8, 1)):
                size, width = size * marks, width * marks
                ax.plot(
                    H[peak] * 1e3,
                    V[peak] * 1e3,
                    "x",
                    color=color,
                    ms=size,
                    mew=width,
                    zorder=4 if color == "white" else 5,
                )
            print(
                f"{title}: maximum of |p| at x = {H[peak] * 1e3:.1f} mm, "
                f"z = {V[peak] * 1e3:.1f} mm"
            )
        mark_point(
            ax, point[0], point[1] if vortex else point[2], hollow=vortex, scale=marks
        )
        if vortex:
            ax.set_ylabel("y (mm)")
    # One bar of phase for the whole top row
    bar = fig.colorbar(
        dots, ax=axes[0, :], label="phase (rad)", ticks=[-np.pi, 0, np.pi], shrink=0.8
    )
    bar.ax.set_yticklabels(["-π", "0", "π"])
    fig.suptitle(
        f"{ARRAY_SIDE} x {ARRAY_SIDE} pistons in z = 0, 40 kHz in air", fontsize=7
    )
    save(fig, "phased_array_laws.png", dpi=250, optimize=True)
    plt.rcdefaults()


# --------------------------------------------------------------------------
# the single cap
# --------------------------------------------------------------------------


def cap_plane():
    """Pressure of the cap on the xz plane."""
    bowl = mesh.sphere(CAP_RADIUS, CAP_PITCH, half_angle=CAP_HALF_ANGLE)
    rad = arf.Radiator(bowl, 1.0, KF, AIR)

    step = 0.2e-3
    x = np.arange(-17e-3, 17e-3 + step / 2, step)
    z = np.arange(-12e-3, 33e-3 + step / 2, step)
    X, Z = np.meshgrid(x, z, indexing="ij")
    plane = np.stack([X, np.zeros_like(X), Z], axis=-1).reshape(-1, 3)
    # Evaluated everywhere; the points under the drawn cap set no color limit.
    hidden = cap_mask(plane, CAP_PITCH).reshape(X.shape)

    p, _, _ = evaluate(rad, plane)
    return X, Z, p.reshape(X.shape), hidden


def cap_pressure_figure(X, Z, p, hidden):
    fig, ax = plt.subplots(figsize=(4.6, 5.0), **BACKGROUND)
    vmax = np.abs(p)[~hidden].max()
    show_map(fig, ax, X, Z, np.abs(p), PRESSURE, "|p| (Pa)", vmax=vmax)
    draw_cap(ax, cover=CAP_PITCH)
    mark_center(ax)
    ax.set_title("Focused cap, |p| on the xz plane\n+ center of curvature", fontsize=10)
    fig.tight_layout()
    save(fig, "cap_pressure_xz.png")


# --------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------


def spread_sample(surface, coarse):
    """Nodes of ``surface`` nearest to the nodes of a coarser copy of it.

    A deterministic subset spread over the whole surface, for drawing a few
    normals without crowding.
    """
    d = np.linalg.norm(surface.points[None, :, :] - coarse.points[:, None, :], axis=2)
    return np.unique(d.argmin(axis=1))


def meshes_figure():
    cap = {"half_angle": CAP_HALF_ANGLE}
    shapes = [
        (
            "Disc (circle)",
            mesh.circle(MESH_DISC_RADIUS, MESH_DISC_PITCH),
            mesh.circle(MESH_DISC_RADIUS, MESH_DISC_RADIUS / 2.5),
        ),
        (
            "Spherical cap (sphere)",
            mesh.sphere(CAP_RADIUS, CAP_PITCH, **cap),
            mesh.sphere(CAP_RADIUS, CAP_RADIUS / 5, **cap),
        ),
        (
            "Cone (cone)",
            mesh.cone(10e-3, 10e-3, WAVELENGTH / 10, concave=False),
            mesh.cone(10e-3, 10e-3, 10e-3 / 2.5, concave=False),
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
    # Thousands of points: at 300 dpi the file passes the 500 KB the
    # pre-commit hook allows.
    save(fig, "meshes.png", dpi=250)


# --------------------------------------------------------------------------
# the overview figure of the README
# --------------------------------------------------------------------------

# A single-axis levitator: a cap of 36 emitters, like one half of TinyLev
# (Marzo et al., 2017), facing a flat rigid reflector, on a geometry of this
# script's own: the paper could not be read, so no number below is taken from
# it. The cap, in rings of 6, 12 and 18, faces +z; ring radii make the arc
# between the centers of neighboring discs LEV_SPACING. The emitters with
# x > 0 are driven in antiphase with the rest: a stationary twin trap. The
# reflector faces the cap above its center. Height and radius of the
# reflector were chosen on runs kept out of this script (PR #66): 13, 15 and
# 17 mm, contrast of the fringes on the trap 0.33, 0.48 and 0.31; radius 30
# against 40 mm, |p| and U within 3 and 4 percent in L2 and the minima of U
# in the same places.
LEV_CURVATURE = 60e-3  # radius of the sphere the disc centers sit on
LEV_DISC_RADIUS = 5e-3  # a 10 mm transducer
LEV_RINGS = (6, 12, 18)
LEV_SPACING = 11e-3
LEV_PITCH = WAVELENGTH / 8
REFLECTOR_Z = 15e-3  # above the center of curvature of the cap
REFLECTOR_RADIUS = 30e-3
# The xz plane of the maps: the trap of the emitters alone peaks at z = -8 mm,
# and the plane stops 1 mm short of the reflector.
LEV_HALF_WIDTH = 15e-3
LEV_Z = (-33e-3, REFLECTOR_Z - 1e-3)


def levitator_emitters():
    """Centers and axes of the 36 discs; each axis points at the center."""
    centers = []
    for count in LEV_RINGS:
        polar = np.arcsin(count * LEV_SPACING / (2 * np.pi * LEV_CURVATURE))
        # No disc on the plane x = 0, so that the twin trap splits the
        # emitters in two mirror halves: a ring whose count is a multiple of
        # 4 would put one at 90 degrees, so it turns half a step.
        turn = np.pi / count if count % 4 == 0 else 0.0
        azimuth = 2 * np.pi * np.arange(count) / count + turn
        centers.append(
            LEV_CURVATURE
            * np.column_stack(
                [
                    np.sin(polar) * np.cos(azimuth),
                    np.sin(polar) * np.sin(azimuth),
                    -np.full(count, np.cos(polar)),
                ]
            )
        )
    centers = np.concatenate(centers)
    return centers, -centers / LEV_CURVATURE


def levitator():
    """The 36 emitters and the reflector, solved as one coupled system.

    Returns the surfaces, the phase of each emitter, the radiator, and the
    slice of the sources of each surface, in the order of the surfaces.
    """
    centers, axes = levitator_emitters()
    discs = [
        mesh.circle(LEV_DISC_RADIUS, LEV_PITCH, center=center, axis=axis)
        for center, axis in zip(centers, axes, strict=True)
    ]
    plate = mesh.circle(
        REFLECTOR_RADIUS, LEV_PITCH, center=(0, 0, REFLECTOR_Z), axis=(0, 0, -1)
    )
    phases = np.where(centers[:, 0] > 0, -1.0, 1.0).astype(complex)  # twin trap
    surfaces = [*zip(discs, phases, strict=True), (plate, 0.0)]
    rad = arf.Radiator.from_surfaces(surfaces, KF, AIR)
    edges = np.cumsum([0] + [len(s) for s, _ in surfaces])
    parts = [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    print(
        f"levitator: {len(discs)} discs of N = {len(discs[0])} and a reflector "
        f"of N = {len(plate)}, {len(rad.strengths)} sources, coupled"
    )
    return discs, plate, phases, rad, parts


def summed_fields(sources, strengths, points):
    """p, U and F_z of all the sources at once, Gor'kov on the summed field."""
    p = np.empty(len(points), dtype=complex)
    U = np.empty(len(points))
    Fz = np.empty(len(points))
    for start in range(0, len(points), CHUNK // 4):
        rows = slice(start, start + CHUNK // 4)
        f = arf.Field(points[rows], sources, KF, AIR)
        pc, vc = f.pressure(strengths), f.velocity(strengths)
        dvc = f.velocity_gradient(strengths)
        p[rows] = pc
        U[rows] = gorkov.potential(pc, vc, EPS, AIR)
        Fz[rows] = gorkov.force(pc, vc, dvc, KF, EPS, AIR)[:, 2]
    return p, U, Fz


def minima_of_u(X, Z, U):
    """Local minima of U on the plane, deepest first: (U, x, z)."""
    from scipy.ndimage import minimum_filter

    lowest = (U == minimum_filter(U, size=5, mode="nearest")) & (U < 0)
    return sorted((U[i, j], X[i, j], Z[i, j]) for i, j in np.argwhere(lowest))


def overview():
    """The levitator in 3D, |p| on its xz plane, and F_z | U there."""
    discs, plate, phases, rad, parts = levitator()
    sources, strengths = rad.source.positions, rad.strengths

    # Gor'kov is not linear: the sum of the potentials of each surface is not
    # U of the summed field
    probe = np.array([[2e-3, 0.0, 1e-3]])
    f = arf.Field(probe, sources, KF, AIR)
    U_sum = gorkov.potential(f.pressure(strengths), f.velocity(strengths), EPS, AIR)
    U_each = 0.0
    for part in parts:
        one = arf.Field(probe, sources[part], KF, AIR)
        U_each += gorkov.potential(
            one.pressure(strengths[part]), one.velocity(strengths[part]), EPS, AIR
        )
    print(
        f"U at (2, 0, 1) mm: of the summed field {1e9 * U_sum[0]:.2f} nJ, "
        f"sum of the {len(parts)} potentials {1e9 * U_each[0]:.2f} nJ"
    )

    width = 2 * round(LEV_HALF_WIDTH / MAP_STEP) * MAP_STEP
    height = LEV_Z[1] - LEV_Z[0]
    points, X, Z = xz_plane(width, height, MAP_STEP, (LEV_Z[0] + LEV_Z[1]) / 2)
    p, U, Fz = summed_fields(sources, strengths, points)
    pressure = np.abs(p).reshape(X.shape)
    potential = 1e9 * U.reshape(X.shape)  # nJ
    force = 1e6 * Fz.reshape(X.shape)  # uN
    left = X[:, 0] < 0
    found = minima_of_u(X, Z, potential)
    print("deepest minima of U, nJ at (x, z) mm:")
    for u, x, z in found[:6]:
        print(f"  {u:7.2f} at ({1e3 * x:6.2f}, {1e3 * z:6.2f})")
    axis = [row for row in found if abs(row[1]) < MAP_STEP]
    print(
        f"  deepest on the axis: {axis[0][0]:.2f} nJ at z = {1e3 * axis[0][2]:.2f} mm"
    )

    # Publication size: a double column, 7.2 in wide, at the 300 dpi of the
    # other figures, with the fonts to match
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5})
    fig = plt.figure(figsize=(7.2, 3.15), layout="constrained", **BACKGROUND)
    fig.get_layout_engine().set(wspace=0.08)
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 0.04), width_ratios=(1.5, 1, 1))

    # 1. the point sources: the emitters' by phase, the reflector's in gray.
    # Two phases only, so two colors from the ends of the map of F_z, far from
    # the gray of the reflector, rather than a cyclic map.
    ax = fig.add_subplot(grid[:, 0], projection="3d")
    emitter = np.concatenate(
        [np.full(len(d), ph) for d, ph in zip(discs, phases, strict=True)]
    )
    at = 1e3 * sources
    for value, label, color in (
        (1.0, "phase 0", FORCE(0.08)),
        (-1.0, "phase π", FORCE(0.92)),
    ):
        rows = np.flatnonzero(np.isclose(emitter, value))
        ax.scatter(
            *at[rows].T, s=1.2, color=color, linewidths=0, label=label, depthshade=False
        )
    ax.scatter(
        *at[parts[-1]].T,
        s=0.8,
        color="0.35",
        alpha=0.6,
        linewidths=0,
        label="reflector",
        depthshade=False,
    )
    hw = 1e3 * LEV_HALF_WIDTH
    z0, z1 = 1e3 * LEV_Z[0], 1e3 * LEV_Z[1]
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    ax.add_collection3d(
        Poly3DCollection(
            [[(-hw, 0, z0), (hw, 0, z0), (hw, 0, z1), (-hw, 0, z1)]],
            facecolor=(0.3, 0.6, 0.4, 0.25),
            edgecolor="0.3",
        )
    )
    reach = 40.0  # mm, past the outer ring of discs
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_zlim(-1e3 * LEV_CURVATURE, 1e3 * REFLECTOR_Z + 5)
    ax.set_box_aspect((1, 1, 1.2))
    ax.set_xticks([-40, 0, 40])
    ax.set_yticks([-40, 0, 40])
    ax.set_zticks([-60, -30, 0])
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)", labelpad=-2)
    ax.view_init(elev=18, azim=-60)
    ax.legend(loc="upper left", markerscale=4, frameon=False)
    ax.set_title("36 emitters as a twin trap, and a reflector")

    # 2. |p| on the whole plane
    ax = fig.add_subplot(grid[0, 1])
    mp = image(ax, X, Z, pressure, PRESSURE, vmin=0)
    fig.colorbar(
        mp, cax=fig.add_subplot(grid[1, 1]), orientation="horizontal", label="|p| (Pa)"
    )
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_aspect("equal")
    ax.set_title("xz plane: |p|")

    # 3. F_z on the left of the axis, U on the right; the field is symmetric
    ax = fig.add_subplot(grid[0, 2])
    limit = np.abs(force[left]).max()
    mf = image(ax, X[left], Z[left], force[left], FORCE, vmin=-limit, vmax=limit)
    limit = np.abs(potential[~left]).max()
    mu = image(
        ax, X[~left], Z[~left], potential[~left], POTENTIAL, vmin=-limit, vmax=limit
    )
    # Two bars, close together under the map
    bars = grid[1, 2].subgridspec(1, 5, width_ratios=(0.35, 1, 0.08, 1, 0.35))
    for cax, drawn, label in (
        (fig.add_subplot(bars[1]), mf, "F_z (µN)"),
        (fig.add_subplot(bars[3]), mu, "U (nJ)"),
    ):
        fig.colorbar(drawn, cax=cax, orientation="horizontal", label=label)
        cax.tick_params(labelsize=6)
    ax.set_xlim(-hw, hw)
    ax.set_ylim(z0, z1)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_aspect("equal")
    ax.set_title("EPS bead: F_z  |  Gor'kov U")
    save(fig, "overview.png", optimize=True)
    plt.rcdefaults()


def main():
    piston_axis()
    piston_plane()
    reflection_maps()
    facing_caps_uncoupled()
    phased_array_laws()
    overview()
    cap_pressure_figure(*cap_plane())
    meshes_figure()


if __name__ == "__main__":
    main()
