"""Two ways to describe a surface: a square piston built from your own arrays.

The code of the user guide section of that name, in order.
"""

import numpy as np

import arfield as arf
from arfield import mesh

# With arfield.mesh: one call per surface, placed in space
disc = mesh.circle(5e-3, 0.4e-3)  # radius, node spacing
cap = mesh.sphere(30e-3, 0.6e-3, half_angle=np.deg2rad(30))  # focused cap
plate = mesh.circle(30e-3, 0.4e-3, center=(0, 0, 20e-3), axis=(0, 0, -1))

# With your own arrays
air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c
d = 2 * np.pi / kf / 10  # node spacing, lambda / 10

x = np.arange(-5e-3 + d / 2, 5e-3, d)  # cell centers
X, Y = np.meshgrid(x, x, indexing="ij")
points = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])  # (N, 3)
normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))  # into the fluid
tangents = np.tile([1.0, 0.0, 0.0], (len(points), 1))  # in the surface
areas = np.full(len(points), d * d)  # (N,)

# The five steps of the method, written out
source = arf.Source(points, normals, tangents, areas)  # sources behind the surface
matrix = arf.compute_euler_gradn_green_TS(
    source.collocation, source.normals, source.positions, kf, air.c, air.rho
)
strengths = arf.solve_strength(matrix, np.full(len(points), 1.0 + 0j))  # v0 = 1 m/s

z = np.linspace(5e-3, 40e-3, 200)
targets = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
p = arf.Field(targets, source.positions, kf, air).pressure(strengths)

own = mesh.Mesh(points, normals, tangents, areas)
rad = arf.Radiator(own, 1.0, kf, air)  # same result as above
p = rad.field(targets).pressure(rad.strengths)
