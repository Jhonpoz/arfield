# ruff: noqa
# Ring calibration with exact cells (B1, Stop 1), 13 Dec 2026, Ryzen 5 5600X,
# OPENBLAS_NUM_THREADS=6. Rerun at ed0baef for the saved output; Source and
# mesh are those of main there with the default factor.
#   cd docs/xi_factor_runs && OPENBLAS_NUM_THREADS=6 python bench_meshes.py
import sys, numpy as np

sys.path.insert(0, "../../validation")
sys.argv = ["x"]
import test_piston_axis as T
from ring_calib import calibrate, ring_cells
from arfield import mesh

for density in T.DENSITIES:
    pitch = T.WAVELENGTH / density
    R = T.RADIUS / pitch
    m = mesh.circle(R, 1.0, lattice="ring")
    r, phi, rings, keys, counts = ring_cells(m.points, 0)
    share = np.pi * R**2 / len(m)
    edges = np.sqrt(np.cumsum([0] + counts) * share / np.pi)
    arc = (
        2
        * np.pi
        * np.sqrt(0.5 * (edges[1:-1] ** 2 + edges[2:] ** 2))
        / np.array(counts[1:])
    )
    aspect = np.median(np.diff(edges)[1:] / arc)
    o = calibrate("ring", R, 0.25, nq=12, margin=2.0)
    print(
        f"lambda/{density}: R/pitch={R:.2f} N={o['n']} inner={o['inner']} aspect={aspect:.3f} f={o['f']:.4f} b*={100 * o['b_star']:+.3f}%",
        flush=True,
    )
