# ruff: noqa
# Ring calibration with exact cells (B1, Stop 1), 13 Dec 2026, Ryzen 5 5600X,
# OPENBLAS_NUM_THREADS=6. Rerun at ed0baef for the saved output; Source and
# mesh are those of main there with the default factor.
#   cd docs/xi_factor_runs && OPENBLAS_NUM_THREADS=6 python ring_calib.py hex-check|ring-check
"""Static lattice factor of xi on the real cells of an arfield mesh.

For each interior cell m, compare the normal velocity of all sources at the
collocation point x_m + f xi* t_m with its exact mean over the real cell
(annular sector for rings, hexagon for hex), both with the static kernel
g = rs / (rho^2 + rs^2)^1.5 and equal strengths, as in xi_deduccion.pdf.
f is the factor that zeroes the mean bias over the interior cells.

No disc of equal area anywhere: the cells are integrated as they are.
"""

import sys

import numpy as np
from scipy.optimize import brentq

from arfield import mesh
from arfield.source import tangent_displacement  # main: closed form, xi*


def gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def ring_cells(points, nq):
    """Quadrature of each annular-sector cell of a flat ring disc."""
    r = np.hypot(points[:, 0], points[:, 1])
    phi = np.arctan2(points[:, 1], points[:, 0])
    n = len(points)
    radius_total = None
    # rings: group by radius
    keys = np.round(r / r.max(), 9)
    rings = np.unique(keys)
    counts = [int(np.sum(keys == k)) for k in rings]
    return r, phi, rings, keys, counts


def build_ring_quadrature(points, radius, nq):
    n = len(points)
    share = np.pi * radius**2 / n
    r, phi, rings, keys, counts = ring_cells(points, nq)
    edges = np.sqrt(np.cumsum([0] + counts) * share / np.pi)
    qx, qw, ring_of = [], [], np.empty(n, int)
    for m in range(n):
        j = int(np.searchsorted(rings, keys[m]))
        ring_of[m] = j
        r_in, r_out, n_j = edges[j], edges[j + 1], counts[j]
        if n_j == 1:  # pole: a full disc
            rr, wr = gl(nq, 0.0, r_out)
            pp, wp = gl(2 * nq, 0.0, 2 * np.pi)
        else:
            rr, wr = gl(nq, r_in, r_out)
            half = np.pi / n_j
            pp, wp = gl(nq, phi[m] - half, phi[m] + half)
        R, P = np.meshgrid(rr, pp, indexing="ij")
        W = np.outer(wr, wp) * R
        qx.append(np.stack([R * np.cos(P), R * np.sin(P)], -1).reshape(-1, 2))
        qw.append(W.ravel())
    return qx, qw, share, ring_of


def build_hex_quadrature(points, pitch, nq):
    """Hexagonal Voronoi cells, each as six triangles, collapsed Gauss."""
    xy = points[:, :2]
    d = xy[None] - xy[:, None]
    dist = np.hypot(d[..., 0], d[..., 1])
    np.fill_diagonal(dist, np.inf)
    i0 = np.argmin(dist[0])
    base = np.arctan2(*d[0, i0][::-1])
    circ = pitch / np.sqrt(3)
    ang = base + np.pi / 6 + np.pi / 3 * np.arange(7)
    verts = circ * np.stack([np.cos(ang), np.sin(ang)], -1)  # relative
    u, wu = gl(nq, 0, 1)
    v, wv = gl(nq, 0, 1)
    U, V = np.meshgrid(u, v, indexing="ij")
    Wt = np.outer(wu, wv) * (1 - U)  # Duffy: (u, v) -> (u, (1-u) v)
    S, T = U, (1 - U) * V
    local, weights = [], []
    for k in range(6):
        a, b = verts[k], verts[k + 1]
        pts = S[..., None] * a + T[..., None] * b  # origin at node
        area2 = abs(a[0] * b[1] - a[1] * b[0])
        local.append(pts.reshape(-1, 2))
        weights.append((Wt * area2).ravel())
    local = np.concatenate(local)
    weights = np.concatenate(weights)
    area = 1.5 * np.sqrt(3) * circ**2
    qx = [xy[m] + local for m in range(len(points))]
    qw = [weights for _ in range(len(points))]
    return qx, qw, area


def field(x, src, rs):
    d2 = (x[:, None, 0] - src[None, :, 0]) ** 2 + (x[:, None, 1] - src[None, :, 1]) ** 2
    return (rs / (d2 + rs**2) ** 1.5).sum(1)


def calibrate(lattice, radius, alpha, nq=16, margin=3.0, rotations=None):
    pitch = 1.0
    m = mesh.circle(radius, pitch, lattice=lattice)
    pts, tan = m.points, m.tangents
    src = pts[:, :2]
    if lattice == "ring":
        qx, qw, area, ring_of = build_ring_quadrature(pts, radius, nq)
    else:
        qx, qw, area = build_hex_quadrature(pts, pitch, nq)
        ring_of = None
    rs = alpha * np.sqrt(area)
    xi_star = float(tangent_displacement(rs, area))
    r = np.hypot(pts[:, 0], pts[:, 1])
    inner = np.flatnonzero(r < radius - margin * np.sqrt(area))
    means = np.array(
        [(field(qx[i], src, rs) * qw[i]).sum() / qw[i].sum() for i in inner]
    )
    tangents = [tan[inner, :2]]
    if rotations is not None:  # direction average, for hex against the PDF
        tangents = []
        for th in rotations:
            c, s = np.cos(th), np.sin(th)
            t = tan[inner, :2]
            tangents.append(
                np.stack([c * t[:, 0] - s * t[:, 1], s * t[:, 0] + c * t[:, 1]], -1)
            )

    def bias_cells(f):
        vals = [field(pts[inner, :2] + f * xi_star * t, src, rs) for t in tangents]
        return np.mean(vals, axis=0) / means - 1

    f = brentq(lambda f: bias_cells(f).mean(), 0.8, 1.1, xtol=1e-7)
    out = dict(
        n=len(m),
        inner=len(inner),
        f=f,
        b_star=bias_cells(1.0).mean(),
        spread=np.ptp(bias_cells(f)),
    )
    if ring_of is not None:
        rings = ring_of[inner]
        per = {}
        for j in np.unique(rings):
            sel = rings == j
            try:
                per[j] = brentq(
                    lambda f: bias_cells(f)[sel].mean(), 0.7, 1.3, xtol=1e-6
                )
            except ValueError:
                per[j] = np.nan
        out["per_ring"] = per
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "hex-check":
        for nq in (12, 20):
            o = calibrate(
                "hex", 14.0, 0.25, nq=nq, rotations=np.linspace(0, np.pi / 6, 7)
            )
            print(
                f"hex dir-avg nq={nq}: N={o['n']} inner={o['inner']} f={o['f']:.4f} b*={100 * o['b_star']:+.3f}%"
            )
        o = calibrate("hex", 14.0, 0.25, nq=16)
        print(
            f"hex mesh tangent: f={o['f']:.4f} b*={100 * o['b_star']:+.3f}% spread {100 * o['spread']:.3f}%"
        )
    elif what == "ring-check":
        for nq, R in ((12, 14.0), (20, 14.0), (16, 20.0)):
            o = calibrate("ring", R, 0.25, nq=nq)
            print(
                f"ring nq={nq} R={R}: N={o['n']} inner={o['inner']} f={o['f']:.4f} b*={100 * o['b_star']:+.3f}% spread {100 * o['spread']:.3f}%"
            )
            print("   per ring:", " ".join(f"{v:.3f}" for v in o["per_ring"].values()))
    elif what == "table":
        lat = sys.argv[2]
        R = float(sys.argv[3])
        for a in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
            o = calibrate(lat, R, a, nq=16)
            print(
                f"{lat} R={R} alpha={a:.2f}  b(xi*)={100 * o['b_star']:+.3f}%  factor={o['f']:.4f}"
            )
