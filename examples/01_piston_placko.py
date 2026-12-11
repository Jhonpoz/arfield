"""Example 1 of the README: a flat piston in water, on the axis and on a plane.

The case of Placko and Kundu (2007), Fig. 1.35, with the 259 sources of the
book. Run it as it is.
"""

import matplotlib.pyplot as plt
import numpy as np

import arfield as arf
from arfield import mesh

water = arf.Medium(c=1500.0, rho=1000.0)
kf = 2 * np.pi * 5.0e6 / water.c  # 5 MHz
wavelength = 2 * np.pi / kf  # 0.3 mm
area = 5.0e-6  # 5 mm^2
a = np.sqrt(area / np.pi)  # radius, 1.26 mm
v0 = 1.0  # normal velocity, m/s
pitch = np.sqrt(2 * area / (np.sqrt(3) * 259))  # node spacing for 259 nodes

rings = mesh.circle(a, pitch)  # for the solved branch
spiral = mesh.circle(a, pitch, lattice="vogel")  # for the baffled branch

# --- on the axis: both solvers against the closed form ---------------------
z = np.linspace(pitch, 15e-3, 1500)
axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])  # (M, 3)

exact = (
    water.rho * water.c * v0 * (np.exp(1j * kf * z) - np.exp(1j * kf * np.hypot(z, a)))
)

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(z * 1e3, np.abs(exact) / 1e6, color="black", lw=2.5, label="closed form")
for disc, solver, style in ((rings, "solved", "-"), (spiral, "baffled", "--")):
    rad = arf.Radiator(disc, v0, kf, water, solver=solver)
    p = rad.field(axis).pressure(rad.strengths)  # (M,) complex, Pa
    ax.plot(z * 1e3, np.abs(p) / 1e6, style, lw=1.5, label=f'solver="{solver}"')
ax.set_xlabel("z (mm)")
ax.set_ylabel("|p| (MPa)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

# --- on the xz plane --------------------------------------------------------
rad = arf.Radiator(rings, v0, kf, water)  # solver="solved", the default

# An observation grid is a mesh too: a rectangle whose normal is -y lies on
# the xz plane, and its grid_shape turns per-point results back into a map.
step = wavelength / 10
plane = mesh.rectangle(
    6e-3,  # width, along x
    15e-3 - pitch,  # height, along z
    step,
    step,
    center=(0, 0, (15e-3 + pitch) / 2),
    axis=(0, -1, 0),
)
p = rad.field(plane.points).pressure(rad.strengths)

X = plane.points[:, 0].reshape(plane.grid_shape)  # (nx, nz)
Z = plane.points[:, 2].reshape(plane.grid_shape)
P = np.abs(p).reshape(plane.grid_shape)

fig, ax = plt.subplots(figsize=(3.6, 7.0))
m = ax.pcolormesh(X * 1e3, Z * 1e3, P / 1e6, shading="nearest", cmap="Greens")
fig.colorbar(m, ax=ax, label="|p| (MPa)")
ax.set_xlabel("x (mm)")
ax.set_ylabel("z (mm)")
ax.set_aspect("equal")
fig.tight_layout()

plt.show()
