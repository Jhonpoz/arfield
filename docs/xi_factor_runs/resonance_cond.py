# Measured 13 Dec 2026 at 94c99ff, Ryzen 5 5600X, OPENBLAS_NUM_THREADS=6:
#   OPENBLAS_NUM_THREADS=6 python docs/xi_factor_runs/resonance_cond.py
# Run from the root of the repository: it imports from validation/.
# ruff: noqa: E501  kept as it ran; only reformatted
"""cond(M) and field error of the rigid sphere against ka, with and without the factor."""

import sys

import numpy as np

import arfield as arf

sys.path.insert(0, "validation")
import test_rigid_sphere as t

from arfield import mesh


def case(ka, density, xf):
    a = ka / t.KF
    d = t.SOURCE_RATIO * a
    s = mesh.sphere(a, t.WAVELENGTH / density)
    v_n = -np.sum(t.incident_gradient(s.points, d) * s.normals, axis=1) / (
        1j * t.OMEGA * t.RHO
    )
    rad = arf.Radiator(
        s, v_n, t.KF, t.MEDIUM, xi_factor=xf
    )  # None: the factor of the lattice
    L = rad.source
    M = arf.compute_euler_gradn_green_TS(
        L.collocation, L.normals, L.positions, t.KF, t.C, t.RHO
    )
    errs = []
    for shell in t.SHELLS:
        tg = t.arc(shell * a)
        errs.append(
            t.relative_l2(
                rad.field(tg).pressure(rad.strengths), t.scattered_series(tg, a, d)
            )
        )
    return len(s), np.linalg.cond(M), max(errs), t.KF * (a - float(L.rs.mean()))


print(
    f"{'ka':>6} {'mesh':>9} {'N':>5} {'k a_s':>6} {'cond (1)':>9} {'cond':>9} {'L2 (1)':>7} {'L2':>6}"
)
for center in (np.pi, 4.4934):
    for density in (8, 16):
        for ka in center + np.array([-0.3, -0.15, -0.08, -0.04, 0.0, 0.04, 0.08, 0.15]):
            n, c1, e1, kas = case(ka, density, 1.0)
            _, c2, e2, _ = case(ka, density, None)
            print(
                f"{ka:>6.3f} lambda/{density:<2d} {n:>5d} {kas:>6.3f} {c1:>9.3g} {c2:>9.3g} {100 * e1:>7.2f} {100 * e2:>6.2f}"
            )
        print()
