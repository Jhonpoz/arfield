"""Optional features of the user guide, each one as the guide writes it.

Several velocity cases solved at once, the factor on xi tabulated by
lattice, and solving in place on the step-by-step route.
"""

import numpy as np

import arfield as arf
from arfield import mesh
from arfield.source import lattice_factor

air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c
wavelength = 2 * np.pi / kf  # 8.575 mm

# --- several velocity cases at once -------------------------------------------
surface = mesh.circle(5e-3, wavelength / 8)
z = np.linspace(5e-3, 40e-3, 200)
points = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
v_first = np.ones(len(surface))  # uniform
v_second = np.where(surface.points[:, 0] > 0, -1.0, 1.0)  # halves in antiphase
v_third = np.exp(1j * kf * 0.5 * surface.points[:, 0])  # a tilted front

v0 = np.stack([v_first, v_second, v_third], axis=1)  # (N, 3): three cases
rad = arf.Radiator(surface, v0, kf, air)  # one factorization for the three
p = rad.field(points).pressure(rad.strengths)  # (M, 3), a column per case

# Each column is the case solved alone
alone = arf.Radiator(surface, v_second, kf, air)
assert np.allclose(p[:, 1], alone.field(points).pressure(alone.strengths))

# --- the factor on xi ---------------------------------------------------------
sphere = mesh.sphere(5e-3, wavelength / 10)  # closed: a Fibonacci lattice

factor = lattice_factor(0.25, "hex")  # 0.9728; "fibonacci" and "vogel" take it too
rad = arf.Radiator(sphere, 1.0, kf, air, xi_factor=None)  # the mesh's lattice

assert round(factor, 4) == 0.9728
assert np.allclose(rad.source.xi, factor * arf.Radiator(sphere, 1.0, kf, air).source.xi)

# --- solving in place ---------------------------------------------------------
layer = arf.Source(
    surface.points, surface.normals, surface.tangents, surface.cell_areas
)
matrix = arf.compute_euler_gradn_green_TS(
    layer.collocation, layer.normals, layer.positions, kf, air.c, air.rho
)
v0 = np.ones(len(surface), dtype=complex)

strengths = arf.solve_strength(matrix, v0, overwrite=True)  # matrix is lost

assert np.allclose(strengths, arf.Radiator(surface, 1.0, kf, air).strengths)
