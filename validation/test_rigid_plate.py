"""Benchmark: a piston facing a rigid plate, against the piston and its image.

The first benchmark of `Radiator.from_surfaces`. A piston at ``z = 0`` faces
a rigid disc (``v0 = 0``) at ``z = h``. If the plate were infinite, the field
would be the one of two equal pistons facing each other at ``2h``, both with
velocity ``v0`` into the gap: by symmetry ``v_z = 0`` on ``z = h``, which is
the rigid wall. A finite plate differs from it through its rim, so the error
on the axis must fall as the plate grows.

**The reference comes from the package, and that is an exception.** The rule
in ``README.md`` is a closed form written in the file; no closed form has the
unbaffled piston of the solved branch together with its multiple reflections.
What makes the comparison informative is that the reference contains no wall:
an error in how a passive surface reflects is absent from it. An error common
to every piston is *not* seen here; `test_piston_axis` is where it shows.
The wall condition of the reference is checked in this file.

The error does not fall to zero. At lambda/8 it flattens at about 0.7 per cent
past 40 mm, a numerical remainder whose cause has not been isolated: it moves
a little with the mesh (0.80 to 0.71 at 40 mm, lambda/8 to lambda/12) and with
``alpha``.

Run with ``pytest validation/ -m slow -s``. Figures go to ``figures/``.
"""

from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
import pytest

import arfield as arf
from arfield import mesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  backend must be set first

pytestmark = pytest.mark.slow

FIGURES = Path(__file__).parent / "figures"

# --------------------------------------------------------------------------
# the case: 40 kHz in air, 5 mm piston, 20 mm gap
# --------------------------------------------------------------------------

C = 343.0
RHO = 1.2
MEDIUM = arf.Medium(c=C, rho=RHO)
FREQUENCY = 40.0e3
WAVELENGTH = C / FREQUENCY
KF = 2.0 * np.pi / WAVELENGTH

PISTON_RADIUS = 5.0e-3
GAP = 20.0e-3
V0 = 1.0
PITCH = WAVELENGTH / 8
PLATE_RADII = (10.0e-3, 20.0e-3, 30.0e-3, 40.0e-3)

# The axis, kept a quarter wavelength away from both surfaces.
Z = np.linspace(0.25 * WAVELENGTH, GAP - 0.25 * WAVELENGTH, 300)

# --------------------------------------------------------------------------
# tolerances -- provisional, [C]. Measured 11 Dec 2026, complex L2 on the axis:
# 35.7 per cent without plate; 14.6 / 4.1 / 1.4 / 0.80 with plates of 10 to
# 40 mm. The wall ratio of the reference is 1.4e-15: exact mirror symmetry.
# --------------------------------------------------------------------------

LARGE_PLATE_TOL = 0.01  # largest plate
NO_PLATE_MIN = 0.25  # the plate must matter, or the benchmark shows nothing
WALL_TOL = 1.0e-10  # |v_z| of the reference on the wall, over that of one piston


def relative_l2(p_num: np.ndarray, p_ref: np.ndarray) -> float:
    """Relative error of the complex pressure: modulus and phase together."""
    return float(np.linalg.norm(p_num - p_ref) / np.linalg.norm(p_ref))


# --------------------------------------------------------------------------
# the case, assembled
# --------------------------------------------------------------------------


def piston() -> mesh.Mesh:
    return mesh.circle(PISTON_RADIUS, PITCH)


def piston_and_image() -> arf.Radiator:
    image = mesh.circle(
        PISTON_RADIUS, PITCH, center=(0.0, 0.0, 2.0 * GAP), axis=(0.0, 0.0, -1.0)
    )
    return arf.Radiator.from_surfaces([(piston(), V0), (image, V0)], KF, MEDIUM)


def piston_and_plate(plate_radius: float) -> arf.Radiator:
    plate = mesh.circle(
        plate_radius, PITCH, center=(0.0, 0.0, GAP), axis=(0.0, 0.0, -1.0)
    )
    return arf.Radiator.from_surfaces([(piston(), V0), (plate, 0.0)], KF, MEDIUM)


def axis_pressure(radiator: arf.Radiator) -> np.ndarray:
    targets = np.column_stack([np.zeros_like(Z), np.zeros_like(Z), Z])
    return radiator.field(targets).pressure(radiator.strengths)


@pytest.fixture(scope="module")
def curves() -> dict:
    p_ref = axis_pressure(piston_and_image())
    p_free = axis_pressure(arf.Radiator(piston(), V0, KF, MEDIUM))
    plates = {radius: axis_pressure(piston_and_plate(radius)) for radius in PLATE_RADII}
    return {
        "p_ref": p_ref,
        "p_free": p_free,
        "plates": plates,
        "free_error": relative_l2(p_free, p_ref),
        "errors": [relative_l2(p, p_ref) for p in plates.values()],
    }


# --------------------------------------------------------------------------
# the benchmark
# --------------------------------------------------------------------------


def test_the_reference_has_a_rigid_wall():
    """No normal velocity on the mid-plane of the piston and its image."""
    x = np.linspace(0.0, max(PLATE_RADII), 100)
    wall = np.column_stack([x, np.zeros_like(x), np.full_like(x, GAP)])
    pair = piston_and_image()
    alone = arf.Radiator(piston(), V0, KF, MEDIUM)
    v_pair = pair.field(wall).velocity(pair.strengths)[:, 2]
    v_alone = alone.field(wall).velocity(alone.strengths)[:, 2]
    ratio = np.linalg.norm(v_pair) / np.linalg.norm(v_alone)
    print(f"\nreference: |v_z| on the wall, pair / one piston = {ratio:.1e}")
    assert ratio < WALL_TOL, ratio


def test_the_plate_changes_the_field(curves):
    assert curves["free_error"] > NO_PLATE_MIN, curves["free_error"]


def test_error_falls_as_the_plate_grows(curves):
    print(f"\npiston and rigid plate, gap {GAP * 1e3:.0f} mm, complex L2 on the axis")
    print(f"  no plate      {100 * curves['free_error']:>6.2f} %")
    for radius, error in zip(PLATE_RADII, curves["errors"], strict=True):
        print(f"  R = {radius * 1e3:>4.0f} mm   {100 * error:>6.2f} %")

    errors = [curves["free_error"], *curves["errors"]]
    assert all(large < small for small, large in pairwise(errors)), errors


def test_a_large_plate_reflects_like_the_image(curves):
    assert curves["errors"][-1] < LARGE_PLATE_TOL, curves["errors"]


def test_rigid_plate_figure(curves):
    FIGURES.mkdir(exist_ok=True)
    z_mm = Z * 1e3
    radii_mm = [radius * 1e3 for radius in PLATE_RADII]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    left.plot(z_mm, np.abs(curves["p_ref"]), "-k", lw=2, label="piston and image")
    left.plot(z_mm, np.abs(curves["p_free"]), ":k", label="piston alone")
    for radius, p in zip(radii_mm, curves["plates"].values(), strict=True):
        left.plot(z_mm, np.abs(p), "--", label=f"plate, R = {radius:.0f} mm")
    left.set_xlabel("z (mm)")
    left.set_ylabel("|p| (Pa)")
    left.set_title(f"Axis, gap {GAP * 1e3:.0f} mm, λ/8")
    left.grid()
    left.legend(fontsize=8)

    right.loglog(radii_mm, 100 * np.array(curves["errors"]), "o-")
    right.set_xlabel("plate radius (mm)")
    right.set_ylabel("complex L2 error on the axis (%)")
    right.set_title("Convergence with the plate size")
    right.grid(which="both")
    fig.savefig(FIGURES / "rigid_plate.png", dpi=150)
    plt.close(fig)
