"""Milestone 5 benchmark: the whole chain from a mesh to the Gor'kov force.

`tests/test_gorkov.py` checks the Gor'kov formulas on analytic fields
injected by hand, to machine precision. What it cannot check is the chain
that produces those fields in practice: mesh, `Radiator`, `Field` (pressure,
velocity and velocity gradient), then `gorkov.potential` and `gorkov.force`.
This is the first place `Field.velocity_gradient` is exercised on a DPSM
field, and the force is the quantity that depends on it.

The reference is a field with a closed form for ``p`` and its first two
derivatives along a line. The exact ``p``, ``v`` and ``dv`` are written out
in this file and fed to the same `gorkov.potential` and `gorkov.force`, so
both curves go through one formula and the comparison isolates the field.
This benchmark validates the chain, not Gor'kov's formula.

Two geometries, air at 40 kHz and the expanded-polystyrene bead of the
README:

* **Pulsating sphere**, on a radius along ``x``. The field is radial,

      p      = rho c v0 a * (i k a) / (i k a - 1) * exp(i k (r - a)) / r
      dp/dr  = p q,                 q = i k - 1/r
      d2p/dr2 = p (q**2 + 1/r**2)

  with ``v_r = (dp/dr) / (i omega rho)`` and ``dv_r/dr`` likewise. In
  Cartesian components the gradient of a radial field is
  ``v_r' e e + (v_r / r) (I - e e)``; on the ``x`` axis only its ``[0, 0]``
  entry meets a nonzero velocity, so only that one reaches the force, but
  the whole tensor is built. The force is radial. Only the solved branch is
  compared: the baffled branch is twice the pressure on a sphere by design
  (see `test_pulsating_sphere.py`).

* **Flat piston, on its axis**, Eq. (1.16b) of Placko and Kundu, with
  ``s = sqrt(z**2 + a**2)``:

      p      = rho c v0 [exp(i k z) - exp(i k s)]
      dp/dz  = rho c v0 i k [exp(i k z) - (z / s) exp(i k s)]
      d2p/dz2 = rho c v0 i k [i k exp(i k z)
                              - (a**2 / s**3 + i k z**2 / s**2) exp(i k s)]

  On the axis ``v = (0, 0, v_z)`` by symmetry, and only ``d v_z / dz``
  reaches the force; the transverse entries multiply a zero velocity and are
  left at zero. Eq. (1.16b) assumes a baffle, so both branches are shown.
  The baffled branch is compared with the closed form on the plane of its
  sources, ``z + rs``, as in `test_piston_axis.py`, where it is the Rayleigh
  sum and agrees to about 1e-7. The solved branch is compared on the
  surface, in two stretches of the axis:

  - Beyond ``NEAR_END`` (6 mm, 1.2 radii), its error falls with the mesh.
  - Closer than that, it sits on a near floor of about 1 per cent on the
    ring disc that does not fall with the mesh and is not explained. On
    the Vogel disc of v0.2.0 the floor was about 2 per cent, and the
    diagnosis that follows was made there. It is **not** the
    difference between a baffled and an unbaffled piston: emulating a
    baffle with a rigid ring of up to four radii around the piston, in the
    same `Radiator`, halves the error far away and leaves the near floor at
    about 2 per cent. It is open in ``HALLAZGOS_hito1.md``, section 14.
    The floor reaches past ``z = a``: between ``a`` and 1.2 ``a`` the error
    of ``F_z`` still grows from lambda/10 to lambda/40, and the stretch
    boundary is set where it stops doing so. That stretch gets a ceiling,
    not a convergence test.

  ``F_x`` and ``F_y`` vanish on the axis in the continuum. On the solved
  branch, on rings with an azimuthal tangent, they are at most 1.4e-5 of the
  largest force at every density. The baffled branch runs on the Vogel
  spiral, which is not axially symmetric, and gives 2.3 per cent at lambda/10
  and 0.12 at lambda/40. Both are checked against a ceiling per density.

The error is the L2 norm of the difference over the line, normalized by the
largest value of the reference: ``rms(num - ref) / max|ref|``. Not point by
point: ``F`` crosses zero, and a relative error at each point diverges at
the nulls. ``U`` goes with ``|p|**2`` and ``F`` carries one more derivative,
so both errors are expected above those of the pressure.

Run with ``pytest validation/ -m slow -s``. Figures go to ``figures/``.

References
----------
Placko, D. and Kundu, T., *DPSM for Modeling Engineering Problems*, Wiley
(2007), Eq. (1.16b).
Bruus, H., *Lab Chip* 12, 1014 (2012), Eqs. 22 and 27.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pytest

import arfield as arf
from arfield import gorkov, mesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  backend must be set first

pytestmark = pytest.mark.slow

FIGURES = Path(__file__).parent / "figures"

# --------------------------------------------------------------------------
# the case: air at 40 kHz and the bead of the user guide
# --------------------------------------------------------------------------

C = 343.0
RHO = 1.2
AIR = arf.Medium(c=C, rho=RHO)
FREQUENCY = 40.0e3
KF = 2.0 * np.pi * FREQUENCY / C
WAVELENGTH = 2.0 * np.pi / KF
OMEGA = KF * C
V0 = 1.0

BEAD = arf.Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)

# Sphere: ka = 2.2, well below the first interior resonance of the source
# layer at k a_s = pi, at about 2800 nodes on the finest mesh.
SPHERE_RADIUS = 3.0e-3
# Piston: the one of the user guide.
PISTON_RADIUS = 4.95e-3

DENSITIES = (10, 20, 40)  # nodes per wavelength; the finest is the benchmark
LINE_SPACING = WAVELENGTH / 40
LINE_END = 60.0e-3
SPHERE_START = 1.5 * SPHERE_RADIUS
PISTON_START = PISTON_RADIUS / 2
# End of the near stretch of the piston axis, about 1.2 radii; see the
# module docstring.
NEAR_END = 6.0e-3

# --------------------------------------------------------------------------
# tolerances -- provisional, [C]. Set 6 Dec 2026 on the meshes of v0.2.0;
# the figures below are of 10 Dec 2026, with the solved piston on rings and
# the baffled one on a Vogel disc (ADR 0018), as rms(num - ref) / max|ref|,
# from lambda/10 to lambda/40:
#   sphere            U 0.57 / 0.35 / 0.28 %   F_r 0.48 / 0.29 / 0.22 %
#                     transverse F 1.9e-3 / 3.6e-4 / 4.8e-4 of max|F|
#   piston, baffled   U 7.7e-6 / 5.4e-7 / 3.7e-8   F_z 1.7e-5 / 1.3e-6 / 9.2e-8
#   piston, solved,   U 1.04 / 0.73 / 0.48 %   F_z 0.097 / 0.079 / 0.059 %
#     z >= NEAR_END
#   piston, solved,   U 0.97 / 1.05 / 1.09 %   F_z 0.96 / 1.01 / 0.94 %
#     z < NEAR_END    (the near floor; it does not fall with the mesh)
#   piston, transverse F on the axis, solved 5.4e-6 / 1.4e-5 / 2.0e-6,
#     baffled 2.3e-2 / 5.2e-3 / 1.2e-3 of max|F|
# Error tolerances apply to the finest mesh, except the near ceiling, which
# applies to every mesh because the floor does not fall.
# --------------------------------------------------------------------------

SPHERE_TOL = 5.0e-3  # U and F_r
SPHERE_TRANSVERSE_TOL = 2.0e-3  # of max|F|
PISTON_BAFFLED_TOL = 1.0e-6  # U and F_z, whole line
PISTON_FAR_TOL = {"U": 1.5e-2, "F": 2.0e-3}  # solved, z >= NEAR_END
PISTON_NEAR_CEILING = 3.0e-2  # solved, z < NEAR_END, U and F_z, every mesh
PISTON_TRANSVERSE_TOL = {10: 0.10, 20: 0.05, 40: 0.03}  # of max|F|, by density

# --------------------------------------------------------------------------
# closed forms
# --------------------------------------------------------------------------


def sphere_exact(r: np.ndarray) -> tuple[np.ndarray, ...]:
    """Exact p, v and dv of the pulsating sphere at (r, 0, 0)."""
    ka = KF * SPHERE_RADIUS
    p = (
        RHO
        * C
        * V0
        * SPHERE_RADIUS
        * (1j * ka / (1j * ka - 1.0))
        * np.exp(1j * KF * (r - SPHERE_RADIUS))
        / r
    )
    q = 1j * KF - 1.0 / r
    dp = p * q
    d2p = p * (q**2 + 1.0 / r**2)
    v_r = dp / (1j * OMEGA * RHO)
    dv_r = d2p / (1j * OMEGA * RHO)

    e = np.array([1.0, 0.0, 0.0])
    radial = np.outer(e, e)
    transverse = np.eye(3) - radial
    v = v_r[:, None] * e
    dv = dv_r[:, None, None] * radial + (v_r / r)[:, None, None] * transverse
    return p, v, dv


def piston_exact(z: np.ndarray) -> tuple[np.ndarray, ...]:
    """Exact p, v and the dv entries that reach the force, on the axis."""
    s = np.hypot(z, PISTON_RADIUS)
    near, edge = np.exp(1j * KF * z), np.exp(1j * KF * s)
    scale = RHO * C * V0
    p = scale * (near - edge)
    dp = scale * 1j * KF * (near - (z / s) * edge)
    d2p = (
        scale
        * 1j
        * KF
        * (1j * KF * near - (PISTON_RADIUS**2 / s**3 + 1j * KF * z**2 / s**2) * edge)
    )
    v = np.zeros((len(z), 3), dtype=complex)
    v[:, 2] = dp / (1j * OMEGA * RHO)
    dv = np.zeros((len(z), 3, 3), dtype=complex)
    dv[:, 2, 2] = d2p / (1j * OMEGA * RHO)
    return p, v, dv


def gorkov_of(p, v, dv) -> tuple[np.ndarray, np.ndarray]:
    return gorkov.potential(p, v, BEAD, AIR), gorkov.force(p, v, dv, KF, BEAD, AIR)


def error(num: np.ndarray, ref: np.ndarray, where=None) -> float:
    """rms(num - ref) / max|ref|.

    The rms is taken over the points ``where`` selects, the whole line by
    default; the maximum is always that of the whole line, so the errors of
    two stretches of one line are on one scale.
    """
    where = np.ones(len(ref), dtype=bool) if where is None else where
    rms = np.sqrt(np.mean((num[where] - ref[where]) ** 2))
    return float(rms / np.abs(ref).max())


# --------------------------------------------------------------------------
# the chain
# --------------------------------------------------------------------------


def through_the_chain(radiator: arf.Radiator, targets: np.ndarray):
    f = radiator.field(targets)
    a = radiator.strengths
    return gorkov_of(f.pressure(a), f.velocity(a), f.velocity_gradient(a))


def sphere_case(density: int) -> dict:
    surface = mesh.sphere(SPHERE_RADIUS, WAVELENGTH / density, concave=False)
    rad = arf.Radiator(surface, V0, KF, AIR)
    r = np.arange(SPHERE_START, LINE_END, LINE_SPACING)
    targets = np.column_stack([r, np.zeros_like(r), np.zeros_like(r)])
    U, F = through_the_chain(rad, targets)
    U_ref, F_ref = gorkov_of(*sphere_exact(r))
    rs = float(rad.source.rs.mean())
    return {
        "density": density,
        "n": len(surface),
        "k_as": KF * (SPHERE_RADIUS - rs),
        "r": r,
        "U": U,
        "F": F,
        "U_ref": U_ref,
        "F_ref": F_ref,
        "err_U": error(U, U_ref),
        "err_F": error(F[:, 0], F_ref[:, 0]),
        "transverse": float(np.abs(F[:, 1:]).max() / np.abs(F).max()),
    }


def piston_case(density: int) -> dict:
    pitch = WAVELENGTH / density
    # Each branch on its own disc (ADR 0018). The solved branch uses the
    # default rings. On the axis the baffled branch is a quadrature over the
    # radius, and the Vogel spiral puts every node at its own radius; that is
    # the disc PISTON_BAFFLED_TOL was set with.
    surfaces = {
        "solved": mesh.circle(PISTON_RADIUS, pitch),
        "baffled": mesh.circle(PISTON_RADIUS, pitch, lattice="vogel"),
    }
    z = np.arange(PISTON_START, LINE_END, LINE_SPACING)
    targets = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    near = z < NEAR_END
    row = {"density": density, "n": len(surfaces["solved"]), "z": z}
    for solver, surface in surfaces.items():
        rad = arf.Radiator(surface, V0, KF, AIR, solver=solver)
        U, F = through_the_chain(rad, targets)
        rs = float(rad.source.rs.mean())
        # The baffled branch is the Rayleigh sum over the plane of its
        # sources, so its closed form is taken there; the solved branch
        # imposes the velocity on the surface itself.
        shift = rs if solver == "baffled" else 0.0
        U_ref, F_ref = gorkov_of(*piston_exact(z + shift))
        result = {"U": U, "F": F, "U_ref": U_ref, "F_ref": F_ref}
        for stretch, where in (("all", None), ("near", near), ("far", ~near)):
            result[f"err_U_{stretch}"] = error(U, U_ref, where)
            result[f"err_F_{stretch}"] = error(F[:, 2], F_ref[:, 2], where)
        result["transverse"] = float(np.abs(F[:, :2]).max() / np.abs(F).max())
        row[solver] = result
    return row


@pytest.fixture(scope="module")
def sphere_table() -> list[dict]:
    return [sphere_case(d) for d in DENSITIES]


@pytest.fixture(scope="module")
def piston_table() -> list[dict]:
    return [piston_case(d) for d in DENSITIES]


# --------------------------------------------------------------------------
# the benchmark
# --------------------------------------------------------------------------


def test_gorkov_on_pulsating_sphere(sphere_table):
    """U(r) and F_r(r) of the solved sphere against the closed form."""
    print("\npulsating sphere, solved branch, rms error / max, per cent")
    print(f"{'mesh':>8} {'N':>6} {'k a_s':>7} {'U':>8} {'F_r':>8} {'F_t/F':>9}")
    for row in sphere_table:
        print(
            f"lambda/{row['density']:<2d} {row['n']:>6d} {row['k_as']:>7.3f} "
            f"{row['err_U'] * 100:>8.3f} {row['err_F'] * 100:>8.3f} "
            f"{row['transverse']:>9.1e}"
        )
    finest = sphere_table[-1]
    assert finest["err_U"] < SPHERE_TOL, finest["err_U"]
    assert finest["err_F"] < SPHERE_TOL, finest["err_F"]


def test_sphere_force_is_radial(sphere_table):
    """On the x axis, F_y and F_z vanish in the continuum.

    What remains is mesh asymmetry, relative to the largest force.
    """
    finest = sphere_table[-1]
    assert finest["transverse"] < SPHERE_TRANSVERSE_TOL, finest["transverse"]


def test_gorkov_on_piston_axis(piston_table):
    """U(z) and F_z(z) on the axis, both branches against Eq. (1.16b).

    The baffled branch is the Rayleigh sum and must agree on the plane of
    its sources. The solved branch must stay under its tolerance beyond
    NEAR_END and under a ceiling inside it, where it sits on the near floor
    of the module docstring.
    """
    print("\npiston axis, rms error / max, per cent")
    print(
        f"{'mesh':>8} {'N':>6} {'Baf U*':>9} {'Baf F*':>9} "
        f"{'Sol U far':>10} {'Sol F far':>10} {'Sol U near':>11} {'Sol F near':>11}"
    )
    for row in piston_table:
        b, s = row["baffled"], row["solved"]
        print(
            f"lambda/{row['density']:<2d} {row['n']:>6d} "
            f"{b['err_U_all'] * 100:>9.1e} {b['err_F_all'] * 100:>9.1e} "
            f"{s['err_U_far'] * 100:>10.3f} {s['err_F_far'] * 100:>10.3f} "
            f"{s['err_U_near'] * 100:>11.2f} {s['err_F_near'] * 100:>11.2f}"
        )
    print("  * against the closed form on the source plane, z + rs")
    print(f"  near: z < {NEAR_END * 1e3:.0f} mm; far: z >= {NEAR_END * 1e3:.0f} mm")

    b, s = piston_table[-1]["baffled"], piston_table[-1]["solved"]
    assert b["err_U_all"] < PISTON_BAFFLED_TOL, b["err_U_all"]
    assert b["err_F_all"] < PISTON_BAFFLED_TOL, b["err_F_all"]
    assert s["err_U_far"] < PISTON_FAR_TOL["U"], s["err_U_far"]
    assert s["err_F_far"] < PISTON_FAR_TOL["F"], s["err_F_far"]
    for row in piston_table:
        near = row["solved"]
        assert near["err_U_near"] < PISTON_NEAR_CEILING, (row["density"], near)
        assert near["err_F_near"] < PISTON_NEAR_CEILING, (row["density"], near)


def test_piston_axis_force_is_axial(piston_table):
    """F_x and F_y on the axis, against a ceiling per density.

    They vanish in the continuum. On the solved branch, on rings with an
    azimuthal tangent, they are at most 1.4e-5 of the largest force. The
    baffled branch runs on a Vogel spiral, which is not axially symmetric:
    2.3 per cent at lambda/10 and 0.12 at lambda/40. The ceilings were set on
    the Vogel disc for both branches.
    """
    print("\npiston axis, transverse force: max|F_x| / max|F_z|, max|F_y| / max|F_z|")
    print(
        f"{'mesh':>8} {'N':>6} {'Sol F_x':>9} {'Sol F_y':>9} "
        f"{'Baf F_x':>9} {'Baf F_y':>9}"
    )
    for row in piston_table:
        ratios = []
        for solver in ("solved", "baffled"):
            F = row[solver]["F"]
            Fz = np.abs(F[:, 2]).max()
            ratios += [np.abs(F[:, 0]).max() / Fz, np.abs(F[:, 1]).max() / Fz]
        print(
            f"lambda/{row['density']:<2d} {row['n']:>6d} "
            + " ".join(f"{q:>9.2e}" for q in ratios)
        )

    for row in piston_table:
        ceiling = PISTON_TRANSVERSE_TOL[row["density"]]
        for solver in ("solved", "baffled"):
            transverse = row[solver]["transverse"]
            assert transverse < ceiling, (row["density"], solver, transverse)


def test_gorkov_error_does_not_grow_with_refinement(sphere_table, piston_table):
    """From lambda/10 to lambda/40, where the reference is the same problem.

    An error that stalls is qualitatively different from one that falls.
    This holds for the sphere, for the baffled piston, and for the solved
    piston beyond NEAR_END. Inside it the solved branch sits on the near
    floor and is held to a ceiling instead (test_gorkov_on_piston_axis).
    """
    pairs = {
        "sphere U": [r["err_U"] for r in sphere_table],
        "sphere F_r": [r["err_F"] for r in sphere_table],
        "piston baffled U": [r["baffled"]["err_U_all"] for r in piston_table],
        "piston baffled F_z": [r["baffled"]["err_F_all"] for r in piston_table],
        "piston solved U far": [r["solved"]["err_U_far"] for r in piston_table],
        "piston solved F_z far": [r["solved"]["err_F_far"] for r in piston_table],
    }
    grown = {name: e for name, e in pairs.items() if not e[-1] <= e[0]}
    assert not grown, grown


def test_the_gorkov_chain_figure(sphere_table, piston_table):
    """U and F along each line, chain against closed form. Visual."""
    FIGURES.mkdir(exist_ok=True)
    sphere, piston = sphere_table[-1], piston_table[-1]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)

    r_mm = sphere["r"] * 1e3
    axes[0, 0].plot(r_mm, sphere["U_ref"], "-k", label="closed form")
    axes[0, 0].plot(r_mm, sphere["U"], "--m", label="solved branch")
    axes[1, 0].plot(r_mm, sphere["F_ref"][:, 0], "-k")
    axes[1, 0].plot(r_mm, sphere["F"][:, 0], "--m")
    axes[0, 0].set_title(f"Pulsating sphere, a = {SPHERE_RADIUS * 1e3:.0f} mm")
    axes[1, 0].set_xlabel("r (mm)")
    axes[0, 0].set_ylabel("U (J)")
    axes[1, 0].set_ylabel("F_r (N)")

    z_mm = piston["z"] * 1e3
    s, b = piston["solved"], piston["baffled"]
    axes[0, 1].plot(z_mm, s["U_ref"], "-k", label="Eq. (1.16b)")
    axes[0, 1].plot(z_mm, b["U"], ":b", label="baffled branch")
    axes[0, 1].plot(z_mm, s["U"], "--m", label="solved branch")
    axes[1, 1].plot(z_mm, s["F_ref"][:, 2], "-k")
    axes[1, 1].plot(z_mm, b["F"][:, 2], ":b")
    axes[1, 1].plot(z_mm, s["F"][:, 2], "--m")
    for ax in axes[:, 1]:
        ax.axvline(NEAR_END * 1e3, color="0.6", lw=0.8)
    axes[0, 1].set_title(f"Piston axis, a = {PISTON_RADIUS * 1e3:.2f} mm")
    axes[1, 1].set_xlabel("z (mm)")
    axes[1, 1].set_ylabel("F_z (N)")

    for ax in axes.flat:
        ax.grid(alpha=0.4)
    axes[0, 0].legend()
    axes[0, 1].legend()
    fig.suptitle(
        f"Gor'kov chain, 40 kHz in air, 1 mm EPS bead, lambda/{DENSITIES[-1]} mesh"
    )
    fig.savefig(FIGURES / "gorkov_chain.png", dpi=150)
    plt.close(fig)
