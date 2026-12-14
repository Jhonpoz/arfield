"""Benchmark: two baffled pistons facing each other, in phase, on their axis.

Two pistons of radius 4.95 mm, the one of `test_gorkov_chain`, at ``z = 0``
and ``z = g = 60 mm``, each with ``v0 = 1`` into the gap, in air at 40 kHz.
The reference is the sum of two exact baffled solutions on the axis, Eq.
(1.16b) of Placko and Kundu (2007), the one `test_piston_axis` uses:
``p(z) + p(g - z)``. It is compared on the axis between 10 and 90 per cent of
the gap, with meshes of lambda/10, lambda/20 and lambda/40.

The two waves make a standing pattern: a maximum on the mid plane, where they
arrive equal, and minima every half wavelength from it, the first two a
quarter wavelength either side. Those two are deep: ``|p|`` falls to 7 per
cent of the neighboring maximum. Toward the pistons the minima close less,
20, 33, 44, 53 and 89 per cent, because the two amplitudes stop being equal:
the nearer piston dominates.

What is asserted, on the baffled branch, each piston a `Radiator` on its own
and the two fields added, which is what the reference is:

- the L2 error of ``|p|`` against the reference, and that it falls with the
  mesh. It is the retreat ``rs`` of the sources behind each piston, as on the
  single piston of `test_piston_axis`, and falls as the cell size;
- the positions of the minima of ``|p|`` against those of the reference;
- the symmetry of ``|p|`` about the mid plane, to machine precision: the
  second piston is the first one mirrored, so any difference is a fault of
  the mesh or of the placement.

Printed, not asserted: the solved branch, summed and coupled, against the
reference, and the complex difference between coupling and summing. Neither
has a closed form here: the solved piston has no baffle (`test_piston_axis`)
and coupling adds the reflections between the two faces, which the
reference does not hold.

Run with ``pytest validation/ -m slow -s``. Figures go to ``figures/``.

References
----------
Placko, D. and Kundu, T., *DPSM for Modeling Engineering Problems*, Wiley
(2007), Eq. (1.16b).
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
# the case: 40 kHz in air, two 4.95 mm pistons 60 mm apart, in phase
# --------------------------------------------------------------------------

C = 343.0
RHO = 1.2
MEDIUM = arf.Medium(c=C, rho=RHO)
FREQUENCY = 40.0e3
WAVELENGTH = C / FREQUENCY
KF = 2.0 * np.pi / WAVELENGTH

RADIUS = 4.95e-3
GAP = 60.0e-3
V0 = 1.0
DENSITIES = (10, 20, 40)

# The axis from 10 to 90 per cent of the gap. An odd count puts a point on
# the mid plane and makes the samples their own mirror image.
AXIS_POINTS = 2401

# --------------------------------------------------------------------------
# tolerances -- proposed, pending the author's review. Measured on the
# author's machine on 13 Dec 2026, lambda/10, /20, /40: baffled L2 1.41 /
# 0.73 / 0.38 per cent; minima within 0.002 / 0.001 / 0.001 mm of the
# reference; symmetry 3.5e-15 / 4.9e-15 / 6.9e-15. Printed only: solved
# summed 5.32 / 3.81 / 2.55 per cent, coupled 7.14 / 5.31 / 3.89, coupled
# against summed 15.9 / 15.5 / 15.3.
# --------------------------------------------------------------------------

BAFFLED_TOL = 0.006  # L2 of |p|, finest mesh
MINIMA_TOL = 1.0e-5  # m, largest shift of a minimum, finest mesh
SYMMETRY_TOL = 1.0e-13  # largest | |p(z)| - |p(g - z)| | over max |p|, any mesh


# --------------------------------------------------------------------------
# reference and metrics
# --------------------------------------------------------------------------


def axial_pressure_baffled_piston(z: np.ndarray) -> np.ndarray:
    """On-axis pressure of a circular piston in a rigid baffle, Eq. (1.16b)."""
    return RHO * C * V0 * (np.exp(1j * KF * z) - np.exp(1j * KF * np.hypot(z, RADIUS)))


def axis() -> np.ndarray:
    """Points on the axis between 10 and 90 per cent of the gap."""
    z = np.linspace(0.1 * GAP, 0.9 * GAP, AXIS_POINTS)
    return np.column_stack([np.zeros_like(z), np.zeros_like(z), z])


def reference(z: np.ndarray) -> np.ndarray:
    """The two baffled pistons, summed."""
    return axial_pressure_baffled_piston(z) + axial_pressure_baffled_piston(GAP - z)


def l2_of_magnitude(p_num: np.ndarray, p_ref: np.ndarray) -> float:
    """Relative L2 error of |p|; a global phase is not observable."""
    ref = np.abs(p_ref)
    return float(np.linalg.norm(np.abs(p_num) - ref) / np.linalg.norm(ref))


def minima(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Positions of the local minima of |p|, refined by a parabola.

    The parabola goes through |p|^2, which is smooth at a node where |p| has
    a corner.
    """
    power = np.abs(p) ** 2
    inner = np.flatnonzero((power[1:-1] < power[:-2]) & (power[1:-1] < power[2:]))
    i = inner + 1
    left, middle, right = power[i - 1], power[i], power[i + 1]
    shift = 0.5 * (left - right) / (left - 2 * middle + right)
    return z[i] + shift * (z[1] - z[0])


def depths(z: np.ndarray, p: np.ndarray) -> list[tuple[float, float]]:
    """Each minimum of |p| and its depth: |p| there over the larger neighbor max."""
    magnitude = np.abs(p)
    low = np.flatnonzero(
        (magnitude[1:-1] < magnitude[:-2]) & (magnitude[1:-1] < magnitude[2:])
    )
    high = np.flatnonzero(
        (magnitude[1:-1] > magnitude[:-2]) & (magnitude[1:-1] > magnitude[2:])
    )
    rows = []
    for i in low + 1:
        before = high[high + 1 < i] + 1
        after = high[high + 1 > i] + 1
        peaks = list(before[-1:]) + list(after[:1])
        rows.append((float(z[i]), float(magnitude[i] / magnitude[peaks].max())))
    return rows


# --------------------------------------------------------------------------
# the pistons
# --------------------------------------------------------------------------


def pistons(density: int) -> tuple[mesh.Mesh, mesh.Mesh]:
    """The piston at z = 0 facing +z and its mirror at z = g facing -z."""
    pitch = WAVELENGTH / density
    first = mesh.circle(RADIUS, pitch)
    second = mesh.circle(RADIUS, pitch, center=(0, 0, GAP), axis=(0, 0, -1))
    return first, second


def summed(density: int, solver: str, targets: np.ndarray) -> np.ndarray:
    """Each piston a Radiator on its own, the two fields added."""
    total = np.zeros(len(targets), dtype=complex)
    for surface in pistons(density):
        rad = arf.Radiator(surface, V0, KF, MEDIUM, solver=solver)
        total += rad.field(targets).pressure(rad.strengths)
    return total


def coupled(density: int, targets: np.ndarray) -> np.ndarray:
    """The two pistons solved as one system."""
    first, second = pistons(density)
    rad = arf.Radiator.from_surfaces([(first, V0), (second, V0)], KF, MEDIUM)
    return rad.field(targets).pressure(rad.strengths)


@pytest.fixture(scope="module")
def table() -> list[dict]:
    """One row per mesh density, every branch on the same axis."""
    targets = axis()
    z = targets[:, 2]
    p_ref = reference(z)
    rows = []
    for density in DENSITIES:
        baffled = summed(density, "baffled", targets)
        solved = summed(density, "solved", targets)
        joint = coupled(density, targets)
        found, expected = minima(z, baffled), minima(z, p_ref)
        assert len(found) == len(expected), (found, expected)
        rows.append(
            {
                "density": density,
                "n": sum(len(s) for s in pistons(density)),
                "z": z,
                "p_ref": p_ref,
                "baffled": baffled,
                "solved": solved,
                "coupled": joint,
                "baffled_l2": l2_of_magnitude(baffled, p_ref),
                "minima_shift": float(np.abs(found - expected).max()),
                "symmetry": float(
                    np.abs(np.abs(baffled) - np.abs(baffled[::-1])).max()
                    / np.abs(baffled).max()
                ),
                "solved_l2": l2_of_magnitude(solved, p_ref),
                "coupled_l2": l2_of_magnitude(joint, p_ref),
                "coupled_vs_summed": float(
                    np.linalg.norm(joint - solved) / np.linalg.norm(solved)
                ),
            }
        )
    return rows


# --------------------------------------------------------------------------
# the benchmark
# --------------------------------------------------------------------------


def test_the_table(table):
    """Every figure of the benchmark, for the log book."""
    print("\ntwo facing pistons, in phase, g = 60 mm; per cent unless stated")
    print(
        f"{'mesh':>9} {'N':>6} {'baffled L2':>11} {'minima (mm)':>12} "
        f"{'symmetry':>9} {'solved L2':>10} {'coupled L2':>11} "
        f"{'coupled-summed':>15}"
    )
    for row in table:
        print(
            f"lambda/{row['density']:<2d} {row['n']:>6d} "
            f"{100 * row['baffled_l2']:>11.2f} {1e3 * row['minima_shift']:>12.3f} "
            f"{row['symmetry']:>9.1e} {100 * row['solved_l2']:>10.2f} "
            f"{100 * row['coupled_l2']:>11.2f} "
            f"{100 * row['coupled_vs_summed']:>15.1f}"
        )
    print("  symmetry is a ratio, not a per cent")
    finest = table[-1]
    print("\ndepth of each minimum of the reference, |p| over its neighbor maxima")
    for z_min, depth in depths(finest["z"], finest["p_ref"]):
        print(f"  z = {1e3 * z_min:6.2f} mm  {100 * depth:5.1f} per cent")


def test_baffled_branch_converges_to_the_two_pistons(table):
    errors = [row["baffled_l2"] for row in table]
    assert all(later < earlier for earlier, later in pairwise(errors)), errors
    assert errors[-1] < BAFFLED_TOL, errors


def test_minima_sit_where_the_reference_puts_them(table):
    assert table[-1]["minima_shift"] < MINIMA_TOL, table[-1]["minima_shift"]


def test_the_field_is_symmetric_about_the_mid_plane(table):
    worst = max(row["symmetry"] for row in table)
    assert worst < SYMMETRY_TOL, worst


def test_the_figure(table):
    """|p| of the reference and of the three numerical branches. Visual."""
    FIGURES.mkdir(exist_ok=True)
    finest = table[-1]
    z_mm = 1e3 * finest["z"]
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(z_mm, np.abs(finest["p_ref"]), "-k", label="Eq. (1.16b), summed")
    ax.plot(z_mm, np.abs(finest["baffled"]), "--b", label="baffled, summed")
    ax.plot(z_mm, np.abs(finest["solved"]), "-.m", label="solved, summed")
    ax.plot(z_mm, np.abs(finest["coupled"]), ":g", label="solved, coupled")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("|p| (Pa)")
    ax.set_title(
        f"Two pistons facing each other, a = {1e3 * RADIUS} mm, "
        f"g = {1e3 * GAP:.0f} mm, 40 kHz, lambda/{finest['density']}"
    )
    ax.grid()
    ax.legend(fontsize=8)
    fig.savefig(FIGURES / "facing_pistons_axis.png", dpi=150)
    plt.close(fig)
