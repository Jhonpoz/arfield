"""Generate the table of `source.lattice_factor` for the hexagonal lattice.

Not part of the package and not run on import: it prints the table that
`source.py` stores. Rerun it only to change the table, and paste the output.

Method, as in ``xi_deduccion.pdf`` (12 Dec 2026), sections 5 and 6. Static
kernel ``g = rs / (rho**2 + rs**2)**1.5``, equal strengths, an infinite
hexagonal lattice of unit spacing. The exact mean of the normal velocity
over any cell is ``2 pi / dS`` (Gauss), with no approximation of the cell.
``xi0`` is the offset at which the value, averaged over tangent directions
in [0, 30] degrees, equals that mean; the factor is ``xi0 / xi*``, with
``xi*`` the one-source offset of `source.tangent_displacement`.

- Lattice: nodes ``h (i + j/2, sqrt(3)/2 j)``, ``|i|, |j| <= NMAX``, kept
  inside the largest circle that fits the rhombus of indices.
- Beyond that circle, a continuous layer of density ``1/dS``.
- At alpha = 0 the factor is 1 by its limit, not computed: the share of
  the neighbors in the mean, ``rs / R``, vanishes with ``rs``, and so does
  the bias. The root search would need ``rs > 0``.

Usage::

    python docs/xi_lattice_table.py

Needs numpy and scipy. About a second per row.
"""

import numpy as np
from scipy.optimize import brentq

NMAX = 100
DIRECTIONS = 13
ALPHAS = np.round(np.arange(0.0, 1.0001, 0.025), 3)

H = 1.0
DS = np.sqrt(3) / 2 * H**2  # area of one cell
RC = np.sqrt(DS / np.pi)  # radius of the disc of equal area, for xi* only
_i, _j = np.meshgrid(np.arange(-NMAX, NMAX + 1), np.arange(-NMAX, NMAX + 1))
X = ((_i + _j / 2) * H).ravel()
Y = (_j * np.sqrt(3) / 2 * H).ravel()
RCUT = 0.95 * NMAX * np.sqrt(3) / 2 * H
_inside = np.hypot(X, Y) < RCUT
X, Y = X[_inside], Y[_inside]
THETAS = np.linspace(0.0, np.pi / 6, DIRECTIONS)
MEAN = 2 * np.pi / DS


def normal_velocity(px, py, rs):
    """Every source of the lattice at (px, py), plus the continuous tail."""
    d2 = (px - X) ** 2 + (py - Y) ** 2
    tail = 2 * np.pi * rs / np.sqrt(RCUT**2 + rs**2) / DS
    return (rs / (d2 + rs**2) ** 1.5).sum() + tail


def bias(xi, rs):
    """Relative error of the one-point rule at offset xi, direction-averaged."""
    values = [normal_velocity(xi * np.cos(t), xi * np.sin(t), rs) for t in THETAS]
    return np.mean(values) / MEAN - 1.0


def xi_one_source(rs):
    """xi* of `source.tangent_displacement`, for a cell of area DS."""
    big_r = np.sqrt(RC**2 + rs**2)
    b = RC**2 / (2.0 * (1.0 / rs - 1.0 / big_r))
    return np.sqrt(b ** (2.0 / 3.0) - rs**2)


def factor(alpha):
    if alpha == 0.0:
        return 1.0
    rs = alpha * np.sqrt(DS)
    xi0 = brentq(lambda x: bias(x, rs), 0.05 * RC, 0.95 * RC, xtol=1e-10)
    return xi0 / xi_one_source(rs)


if __name__ == "__main__":
    print(f"# NMAX = {NMAX}, {DIRECTIONS} directions, docs/xi_lattice_table.py")
    print("_HEX_ALPHA = (")
    for a in ALPHAS:
        print(f"    {a:.3f},")
    print(")")
    print("_HEX_FACTOR = (")
    for a in ALPHAS:
        print(f"    {factor(float(a)):.5f},  # alpha = {a:.3f}")
    print(")")
