# ruff: noqa
# Error and cond on the peak of k a_s, the measurement behind the rewritten
# resonance test, 13 Dec 2026 at ed0baef, Ryzen 5 5600X:
#   OPENBLAS_NUM_THREADS=6 python docs/xi_factor_runs/peak_probe.py
import sys
import numpy as np
import arfield as arf
from arfield import mesh

sys.path.insert(0, "validation")
import test_rigid_sphere as t


def a_on_zero(zero, density):
    a = zero / t.KF
    for _ in range(20):
        s = mesh.sphere(a, t.WAVELENGTH / density)
        rs = 0.25 * np.sqrt(s.cell_areas.mean())
        new = zero / t.KF + rs
        if abs(new - a) < 1e-15:
            break
        a = new
    return a


def case(a, density, xf):
    d = t.SOURCE_RATIO * a
    s = mesh.sphere(a, t.WAVELENGTH / density)
    v_n = -np.sum(t.incident_gradient(s.points, d) * s.normals, axis=1) / (
        1j * t.OMEGA * t.RHO
    )
    rad = arf.Radiator(s, v_n, t.KF, t.MEDIUM, xi_factor=xf)
    L = rad.source
    M = arf.compute_euler_gradn_green_TS(
        L.collocation, L.normals, L.positions, t.KF, t.C, t.RHO
    )
    e = max(
        t.relative_l2(
            rad.field(t.arc(sh * a)).pressure(rad.strengths),
            t.scattered_series(t.arc(sh * a), a, d),
        )
        for sh in t.SHELLS
    )
    return len(s), t.KF * (a - float(L.rs.mean())), np.linalg.cond(M), e


for zero in (np.pi, 4.4934):
    for density in (8, 16):
        a = a_on_zero(zero, density)
        for xf in (1.0, None):
            n, kas, c, e = case(a, density, xf)
            print(
                f"zero {zero:.4f} lambda/{density:<2d} ka {t.KF * a:.4f} N {n} k a_s {kas:.5f} xf {xf} cond {c:.3g} L2 {100 * e:.2f}"
            )
for ka in (2.0, t.KA):
    for xf in (1.0, None):
        n, kas, c, e = case(ka / t.KF, 16, xf)
        print(
            f"regular ka {ka:.3f} lambda/16 N {n} cond {c:.3g} xf {xf} L2 {100 * e:.2f}"
        )
