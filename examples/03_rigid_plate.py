"""Example 2 of the user guide: a piston facing a rigid plate, solved coupled."""

import matplotlib.pyplot as plt
import numpy as np

import arfield as arf
from arfield import gorkov, mesh

air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c
wavelength = 2 * np.pi / kf  # 8.575 mm
pitch = wavelength / 8
gap = 20e-3

piston = mesh.circle(5e-3, pitch)  # at z = 0, facing +z
# The plate faces the piston: its normal points to -z.
plate = mesh.circle(30e-3, pitch, center=(0, 0, gap), axis=(0, 0, -1))

rad = arf.Radiator.from_surfaces([(piston, 1.0), (plate, 0.0)], kf, air)

# The xz plane between the two, one node spacing away from each
step = wavelength / 20
plane = mesh.rectangle(
    40e-3, gap - 2 * pitch, step, step, center=(0, 0, gap / 2), axis=(0, -1, 0)
)

f = rad.field(plane.points)
A = rad.strengths
p = f.pressure(A)  # (M,)
v = f.velocity(A)  # (M, 3)
dv = f.velocity_gradient(A)  # (M, 3, 3)

# A 2 mm bead of expanded polystyrene
bead = arf.Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)
U = gorkov.potential(p, v, bead, air)  # (M,) J
F = gorkov.force(p, v, dv, kf, bead, air)  # (M, 3) N

U_map = U.reshape(plane.grid_shape)  # (nx, nz)
Fz_map = F[:, 2].reshape(plane.grid_shape)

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
    (U, "U (J)", "bone", False),
    (F[:, 2], "F_z (N)", "PuOr_r", True),
):
    limit = np.abs(data).max()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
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

# --- phase and amplitude per node (user guide, More of the API) --------------
# The piston alone, split in two halves driven in antiphase
v0 = np.where(piston.points[:, 0] > 0, np.exp(1j * np.pi), 1.0)
rad = arf.Radiator(piston, v0, kf, air)

plt.show()
