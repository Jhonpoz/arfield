# ruff: noqa
# Bias at xi* and how much it moves with xi, on the hexagonal lattice of
# docs/xi_lattice_table.py. 13 Dec 2026, Ryzen 5 5600X:
#   python docs/xi_factor_runs/alpha_sensitivity.py
"""Why the factor is poorly determined above alpha = 0.5."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xi_lattice_table as t

for a in (0.1, 0.2, 0.25, 0.3, 0.5, 0.7, 1.0):
    rs = a * np.sqrt(t.DS)
    xs = t.xi_one_source(rs)
    d = t.bias(xs * 1.01, rs) - t.bias(xs, rs)
    print(
        f"alpha {a:.2f}  bias(xi*) {100 * t.bias(xs, rs):+.3f}%  factor {t.factor(a):.4f}  "
        f"xi*/RC {xs / t.RC:.3f}  dbias per +1% xi {100 * d:+.4f}%"
    )
