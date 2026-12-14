"""Example 4 of the user guide: a phased array with preset focal laws.

A square array of pistons in the plane z = 0, each one its own mesh, solved
together. The phase of each element comes from a formula, not from an
optimization: with the convention of the package, exp(-i omega t) and
G = exp(ikR) / (4 pi R), the weights

    w_k = exp(-1j * kf * |F - c_k|)

bring every contribution to the point F in phase. The twin trap and the vortex
add to that law the holographic signatures of Marzo et al. (2015).

The checks at the end are consistency checks of the phase laws, not a
comparison against an external reference.
"""

import matplotlib.pyplot as plt
import numpy as np

import arfield as arf
from arfield import mesh

N_SIDE = 4  # elements per side; 8 gives 4928 nodes and a 390 MB matrix

air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c
wavelength = 2 * np.pi / kf  # 8.575 mm

radius = 4.95e-3  # of each piston
spacing = 10.5e-3  # between centers
pitch = wavelength / 8  # node spacing on each piston

offsets = spacing * (np.arange(N_SIDE) - (N_SIDE - 1) / 2)
cx, cy = np.meshgrid(offsets, offsets, indexing="ij")
centers = np.column_stack([cx.ravel(), cy.ravel(), np.zeros(cx.size)])
discs = [mesh.circle(radius, pitch, center=c) for c in centers]

# --- before solving: the memory -------------------------------------------
step = wavelength / 10  # of the maps
xz = mesh.rectangle(60e-3, 75e-3, step, step, center=(0, 0, 42.5e-3), axis=(0, -1, 0))
xy = mesh.rectangle(60e-3, 60e-3, step, step, center=(0, 0, 40e-3))
n = sum(len(d) for d in discs)
print(f"{len(discs)} pistons, N = {n} nodes")
print(f"matrix: {16 * n**2 / 1e6:.0f} MB")
print(f"pressure tables of the maps: {16 * (len(xz) + len(xy)) * n / 1e6:.0f} MB")

# --- the four laws ----------------------------------------------------------
focus = np.array([0.0, 0.0, 40e-3])
shifted = np.array([10e-3, 0.0, 40e-3])


def focal_law(point):
    """In phase at ``point``: one complex weight per element."""
    return np.exp(-1j * kf * np.linalg.norm(point - centers, axis=1))


laws = {
    "focus on the axis": focal_law(focus),
    "shifted focus": focal_law(shifted),
    # Marzo et al. (2015): pi on one half of the array, and the azimuth
    "twin trap": focal_law(focus) * np.where(centers[:, 0] > 0, -1.0, 1.0),
    "vortex": focal_law(focus) * np.exp(1j * np.arctan2(centers[:, 1], centers[:, 0])),
}
foci = {"shifted focus": shifted}

# Each surface carries its weight as v0; one from_surfaces per law.
arrays = {
    name: arf.Radiator.from_surfaces(list(zip(discs, w, strict=True)), kf, air)
    for name, w in laws.items()
}

z = np.linspace(5e-3, 80e-3, 751)
axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
x = np.linspace(-20e-3, 30e-3, 501)
lateral = np.column_stack([x, np.zeros_like(x), np.full_like(x, 40e-3)])


def pressure(rad, points):
    return rad.field(points).pressure(rad.strengths)


p_focus = {name: pressure(rad, focus[None, :])[0] for name, rad in arrays.items()}
p_axis = {name: pressure(rad, axis) for name, rad in arrays.items()}

# The geometric focus is at 40 mm; with this aperture the maximum on the axis
# sits closer to the array. That is the focal shift of a small aperture.
z_max = z[np.argmax(np.abs(p_axis["focus on the axis"]))]
print(f"\nfocus on the axis: |p| peaks at z = {1e3 * z_max:.1f} mm on the axis")

# --- the same four laws from one solve --------------------------------------
# One column per element: ones on its own nodes in column k, zeros elsewhere.
# The base is built by hand. One factorization serves every law, and each law
# is then a product with its weights: worth it for many laws on one geometry.
K = len(discs)
base = arf.Radiator.from_surfaces(
    [(d, np.eye(K)[k] * np.ones((len(d), 1))) for k, d in enumerate(discs)],
    kf,
    air,
)
p_base = base.field(focus[None, :]).pressure(base.strengths)[0]  # (K,)

# --- checks -----------------------------------------------------------------
# Measured with N_SIDE = 4: 1.1e-15; 4.5 deg against 210 without a law; 0.9996;
# 1.3e-5; 1.1e-5; 9.70 mm. The tolerances leave room around those numbers.
w = laws["focus on the axis"]
same = np.max(np.abs(base.strengths @ w - arrays["focus on the axis"].strengths))
same /= np.max(np.abs(arrays["focus on the axis"].strengths))

contributions = p_base * w
spread = np.ptp(np.angle(contributions * np.conj(contributions.sum()), deg=True))
spread_none = np.ptp(np.angle(p_base * np.conj(p_base.sum()), deg=True))
bound = np.abs(p_focus["focus on the axis"]) / np.abs(contributions).sum()

twin = np.abs(p_focus["twin trap"]) / np.abs(p_focus["focus on the axis"])
vortex = np.abs(p_axis["vortex"]).max() / np.abs(p_axis["focus on the axis"]).max()
x_peak = x[np.argmax(np.abs(pressure(arrays["shifted focus"], lateral)))]

print(f"one solve against one per law, focus on the axis: {same:.1e}")
print(
    f"phase spread of the contributions at F: {spread:.1f} deg (no law: "
    f"{spread_none:.0f} deg)"
)
print(f"|p(F)| over the sum of |p_k(F)|: {bound:.4f}")
print(f"twin trap, |p(F)| over the focus: {twin:.1e}")
print(f"vortex, largest |p| on the axis over the focus: {vortex:.1e}")
print(f"shifted focus, lateral maximum at z = 40 mm: x = {1e3 * x_peak:.2f} mm")

assert same < 1e-12
assert spread < 10.0 < 90.0 < spread_none
assert bound > 0.995
assert twin < 1e-3
assert vortex < 1e-3
assert abs(x_peak - shifted[0]) < 1e-3

# --- maps -------------------------------------------------------------------
# Top: the point sources of each law, colored by the phase of their element.
# Bottom: |p|; + marks F (a ring on the vortex), x the maximum of |p| for the
# two focal laws, and a dashed line joins the center of the array to the
# shifted F.
fig, axes = plt.subplots(
    2, 4, figsize=(16, 8.4), height_ratios=(0.62, 1), constrained_layout=True
)
for column, (name, rad) in enumerate(arrays.items()):
    ax = axes[0, column]
    sources = 1e3 * rad.source.positions
    dots = ax.scatter(
        sources[:, 0],
        sources[:, 1],
        c=np.angle(rad.v0),
        s=3,
        cmap="twilight",  # cyclic: -pi and pi share a color
        vmin=-np.pi,
        vmax=np.pi,
        linewidths=0,
    )
    fig.colorbar(dots, ax=ax, label="phase (rad)")
    ax.set_title(name)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_aspect("equal")

    ax = axes[1, column]
    plane, (h, v) = (xy, (0, 1)) if name == "vortex" else (xz, (0, 2))
    data = np.abs(pressure(rad, plane.points)).reshape(plane.grid_shape)
    H = plane.points[:, h].reshape(plane.grid_shape)
    V = plane.points[:, v].reshape(plane.grid_shape)
    extent = 1e3 * np.array(
        [H.min() - step / 2, H.max() + step / 2, V.min() - step / 2, V.max() + step / 2]
    )
    m = ax.imshow(
        data.T,
        origin="lower",
        extent=extent,
        interpolation="bilinear",
        interpolation_stage="data",
        cmap="Greens",
    )
    point = foci.get(name, focus)
    if name == "shifted focus":
        ax.plot(1e3 * np.array([0, point[0]]), 1e3 * np.array([0, point[2]]), "k--")
        ax.set_ylim(extent[2], extent[3])
    if name in ("focus on the axis", "shifted focus"):
        # The maximum sits nearer the array than F: the focal shift
        peak = np.unravel_index(np.argmax(data), data.shape)
        ax.plot(1e3 * H[peak], 1e3 * V[peak], "kx", ms=10)
    # A ring around F on the vortex, whose null a cross would hide
    marker = {"marker": "o", "mfc": "none"} if name == "vortex" else {"marker": "+"}
    ax.plot(1e3 * point[h], 1e3 * point[v], color="k", ms=10, **marker)
    fig.colorbar(m, ax=ax, label="|p| (Pa)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)" if name == "vortex" else "z (mm)")
    ax.set_aspect("equal")

plt.show()
