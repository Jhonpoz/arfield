# Measured 13 Dec 2026 at 94c99ff, Ryzen 5 5600X, OPENBLAS_NUM_THREADS=6:
#   OPENBLAS_NUM_THREADS=6 python docs/xi_factor_runs/cap_oneil.py
# Run from the root of the repository: it imports from validation/.
# ruff: noqa: E501  kept as it ran; only reformatted
"""Fibonacci cap (open, with an edge) against O'Neil on the axis."""

import sys

import numpy as np

import arfield as arf
from arfield import mesh

sys.path.insert(0, "validation")
from test_piston_axis import (
    KF,
    RADIUS,
    RHO,
    V0,
    WAVELENGTH,
    C,
    axial_pressure_baffled_piston,
)


def oneil(z, a, R):
    h = R - np.sqrt(R**2 - a**2)
    re = np.sqrt((z - h) ** 2 + a**2)
    return 2 * RHO * C * V0 * np.abs(np.sin(KF * (re - z) / 2)) / np.abs(1 - z / R)


# sanity: a very flat bowl is the piston
z = np.linspace(1e-4, 10e-3, 50)
flat = oneil(z, RADIUS, 1e3)
pist = np.abs(axial_pressure_baffled_piston(z, RADIUS, V0, KF, C, RHO))
print(
    f"sanity, R = 1 km against the piston: {np.max(np.abs(flat - pist)) / pist.max():.1e}"
)

med = arf.Medium(c=C, rho=RHO)
print(f"ka = {KF * RADIUS:.2f}, aperture a = {RADIUS * 1e3:.3f} mm")
print(
    f"{'R/a':>4} {'mesh':>9} {'N':>5} {'L2 (1)':>7} {'Linf (1)':>9} {'L2':>6} {'Linf':>6} {'Linf>1p (1)':>12} {'Linf>1p':>8} {'zmax/R':>7}"
)
for ratio in (4.0, 2.0):
    R = ratio * RADIUS
    z = np.linspace(0.0, 3 * R, 900)
    targets = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    ref = oneil(z, RADIUS, R)
    for density in (10, 20, 40):
        pitch = WAVELENGTH / density
        cap = mesh.sphere(
            R, pitch, np.arcsin(RADIUS / R), center=(0, 0, R), axis=(0, 0, -1)
        )
        assert cap.lattice == "fibonacci"
        row = []
        for xf in (1.0, None):
            rad = arf.Radiator(
                cap, V0, KF, med, xi_factor=xf
            )  # None: the factor of the lattice
            p = np.abs(rad.field(targets).pressure(rad.strengths))
            err = p - ref
            far = z > pitch
            row.append(
                (
                    np.linalg.norm(err) / np.linalg.norm(ref),
                    np.abs(err).max() / ref.max(),
                    np.abs(err[far]).max() / ref.max(),
                    z[np.argmax(np.abs(err))] / R,
                )
            )
        (l2a, lia, lfa, _), (l2b, lib, lfb, zb) = row
        print(
            f"{ratio:>4.0f} lambda/{density:<2d} {len(cap):>5d} {100 * l2a:>7.2f} {100 * lia:>9.2f} {100 * l2b:>6.2f} {100 * lib:>6.2f} {100 * lfa:>12.2f} {100 * lfb:>8.2f} {zb:>7.2f}"
        )
