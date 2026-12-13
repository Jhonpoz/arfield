# ruff: noqa
# 13 Dec 2026 at 55cfb1c, Ryzen 5 5600X, run from the repository root:
#   OPENBLAS_NUM_THREADS=6 python docs/xi_factor_runs/linf_where.py
"""Where the L-inf of the piston axis falls, hex and vogel, with the factor."""

import sys
import numpy as np

sys.path.insert(0, "validation")
import test_piston_axis as T

for lattice in ("hex", "vogel"):
    for density in T.DENSITIES:
        pitch = T.WAVELENGTH / density
        row = []
        for xf in (1.0, None):
            r = T.three_curves(density, lattice=lattice, xi_factor=xf)
            err = (
                np.abs(np.abs(r["p_solved"]) - np.abs(r["p_ref"]))
                / np.abs(r["p_ref"]).max()
            )
            far = r["z"] > pitch
            row.append((err.max(), r["z"][err.argmax()] / pitch, err[far].max()))
        (a, za, fa), (b, zb, fb) = row
        print(
            f"{lattice:>5} lambda/{density:<2d} Linf {100 * a:.2f} -> {100 * b:.2f}  "
            f"at z/pitch {za:.2f} -> {zb:.2f}  beyond 1 pitch {100 * fa:.2f} -> {100 * fb:.2f}"
        )
