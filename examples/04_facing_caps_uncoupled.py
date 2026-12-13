"""Example 3 of the user guide: two facing caps, without coupling."""

import matplotlib.pyplot as plt
import numpy as np

import arfield as arf
from arfield import gorkov, mesh

air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c
wavelength = 2 * np.pi / kf  # 8.575 mm
bead = arf.Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)

half_angle = np.deg2rad(30)
pitch = wavelength / 10

# A cap around +z and its mirror image, sharing the center of curvature
top = mesh.sphere(30e-3, pitch, half_angle=half_angle)
bottom = mesh.sphere(30e-3, pitch, half_angle=half_angle, axis=(0, 0, -1))

rad_top = arf.Radiator(top, 1.0, kf, air)
rad_bottom = arf.Radiator(bottom, 1.0, kf, air)

# The xz plane around the common center
step = wavelength / 20
plane = mesh.rectangle(30e-3, 40e-3, step, step, center=(0, 0, 0), axis=(0, -1, 0))

# Add the fields of the two radiators, then take Gor'kov once, on the sums
f_top = rad_top.field(plane.points)
f_bottom = rad_bottom.field(plane.points)
p = f_top.pressure(rad_top.strengths) + f_bottom.pressure(rad_bottom.strengths)
v = f_top.velocity(rad_top.strengths) + f_bottom.velocity(rad_bottom.strengths)
dv = f_top.velocity_gradient(rad_top.strengths) + f_bottom.velocity_gradient(
    rad_bottom.strengths
)
F = gorkov.force(p, v, dv, kf, bead, air)  # (M, 3) N

# --- the base figures, one per quantity -----------------------------------
# imshow draws axis 0 as rows and here axis 0 is x: hence the .T. The extent
# reaches half a step past the edge nodes, so each pixel sits on its node.
X = plane.points[:, 0].reshape(plane.grid_shape)
Z = plane.points[:, 2].reshape(plane.grid_shape)
extent = 1e3 * np.array(
    [X.min() - step / 2, X.max() + step / 2, Z.min() - step / 2, Z.max() + step / 2]
)
for data, label, cmap, symmetric in (
    (np.abs(p), "|p| (Pa)", "Greens", False),
    (F[:, 2], "F_z (N)", "PuOr_r", True),
):
    limit = np.abs(data).max()
    fig, ax = plt.subplots(figsize=(4.4, 5.6))
    m = ax.imshow(
        data.reshape(plane.grid_shape).T,
        origin="lower",
        extent=extent,
        interpolation="bilinear",
        interpolation_stage="data",  # interpolate the values, not the colors
        cmap=cmap,
        vmin=-limit if symmetric else None,  # zero at the center of the map
        vmax=limit if symmetric else None,
    )
    fig.colorbar(m, ax=ax, label=label)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_aspect("equal")
    fig.tight_layout()

# --- a single focused cap (user guide, More of the API) ----------------------
bowl = mesh.sphere(30e-3, wavelength / 15, half_angle=np.deg2rad(30))
rad = arf.Radiator(bowl, 1.0, kf, air)

z = np.linspace(-10e-3, 25e-3, 351)  # from beyond the center to near the cap
axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
p = rad.field(axis).pressure(rad.strengths)

# The maximum is not at the center of curvature: the focal shift
print(f"single cap: |p| peaks at z = {1e3 * z[np.argmax(np.abs(p))]:.1f} mm")

plt.show()
