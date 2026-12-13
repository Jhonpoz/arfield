# ruff: noqa
# Ring calibration with exact cells (B1, Stop 1), 13 Dec 2026, Ryzen 5 5600X,
# OPENBLAS_NUM_THREADS=6. Rerun at ed0baef for the saved output; Source and
# mesh are those of main there with the default factor.
#   cd docs/xi_factor_runs && OPENBLAS_NUM_THREADS=6 python ring_sweep.py
import sys, numpy as np

sys.argv = ["x"]
from ring_calib import calibrate, ring_cells
from arfield import mesh

o = calibrate("hex", 20.0, 0.25, nq=12)
print(f"hex R=20 mesh tangent: f={o['f']:.4f}", flush=True)
for R in (8, 10, 12, 14, 16, 18, 20, 24, 28):
    m = mesh.circle(float(R), 1.0, lattice="ring")
    r, phi, rings, keys, counts = ring_cells(m.points, 0)
    share = np.pi * R**2 / len(m)
    edges = np.sqrt(np.cumsum([0] + counts) * share / np.pi)
    mid = np.array(counts[1:])
    width = np.diff(edges)[1:]
    arc = 2 * np.pi * np.sqrt(0.5 * (edges[1:-1] ** 2 + edges[2:] ** 2)) / mid
    aspect = np.median(width / arc)
    o = calibrate("ring", float(R), 0.25, nq=12)
    print(
        f"ring R={R:2d} N={o['n']:5d} rings={len(counts):2d} aspect(radial/azimuthal)={aspect:.3f}  f={o['f']:.4f}  b*={100 * o['b_star']:+.3f}%",
        flush=True,
    )
