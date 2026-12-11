"""Benchmark: a rigid sphere lit by a point source, against the exact series.

The first reflection benchmark. A monopole ``G = exp(ikR) / (4 pi R)`` sits on
the ``+z`` axis at distance ``d`` from the center of a rigid sphere of radius
``a``. The sphere is solved as a radiator whose velocity cancels the incident
one, ``v_n = -v_inc . n``, so its field is the scattered pressure. With
``h_n = h_n^(1)`` and the ``exp(-i omega t)`` convention of ADR 0001, that is

    p_s = -(ik / 4 pi) sum_n (2n + 1) [j_n'(ka) / h_n'(ka)]
                              h_n(kd) h_n(kr) P_n(cos theta).

The pulsating sphere drives the monopolar mode alone. This case drives every
mode with a velocity that varies over the surface, and the errors below are of
the complex pressure, with neither scale nor phase fitted.

What to expect:

* **Slow convergence.** The error falls with the mesh, but from lambda/16 to
  lambda/32 by much less than half. The remainder depends on ``alpha``: at
  lambda/32 and ``2 a`` it is 2.3 per cent with 0.25 and 1.0 with 0.50.
  Measured here, not explained, and no reason by itself to move the default.
* **Fictitious resonances reach the field.** On the pulsating sphere they only
  show in ``cond``, because the boundary condition is monopolar. Here it has
  every mode. The source layer at ``a_s < a`` fails near the zeros of ``j_n(k
  a_s)``, and refining moves ``k a_s`` up towards ``ka``: with ``ka`` on a zero
  the finer mesh is the *worse* one. The sweep at the end prints it.

Only the solved branch appears: the Rayleigh branch needs a plane baffle.

Run with ``pytest validation/ -m slow -s``. Figures go to ``figures/``.
"""

from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from scipy.special import eval_legendre, spherical_jn, spherical_yn

import arfield as arf
from arfield import mesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  backend must be set first

pytestmark = pytest.mark.slow

FIGURES = Path(__file__).parent / "figures"

# --------------------------------------------------------------------------
# the case: 40 kHz in air, ka = 3.66, source at 3 a from the center
# --------------------------------------------------------------------------

C = 343.0
RHO = 1.2
MEDIUM = arf.Medium(c=C, rho=RHO)
FREQUENCY = 40.0e3
OMEGA = 2.0 * np.pi * FREQUENCY
WAVELENGTH = C / FREQUENCY
KF = OMEGA / C

RADIUS = 5.0e-3
KA = KF * RADIUS
SOURCE_RATIO = 3.0  # d / a
SHELLS = (1.3, 2.0)  # r / a of the two observation arcs
THETA = np.linspace(0.0, np.pi, 361)

N_TERMS = 60
DENSITIES = (8, 16, 32)

# ka of the sweep: on the first zeros of j_0 and j_1, and away from any.
KA_REGULAR = (2.0, KA)
KA_RESONANT = (np.pi, 4.4934)
SWEEP_DENSITIES = (8, 16)

# --------------------------------------------------------------------------
# tolerances -- provisional, [C]. Measured 11 Dec 2026, alpha 0.25, complex L2
# in per cent at lambda/8, /16, /32: 3.4 / 2.5 / 2.1 on 1.3 a and 3.5 / 2.6 /
# 2.3 on 2 a. Sweep, lambda/16, worse arc: 3.4 (ka 2), 7.4 (pi), 8.8-9.1 (4.49).
# --------------------------------------------------------------------------

FINE_TOL = 0.03  # on each arc, finest mesh
REGULAR_TOL = 0.04  # sweep, away from resonance, lambda/16
RESONANT_TOL = 0.12  # sweep, on a resonance: a ceiling
SERIES_TOL = 1.0e-10


# --------------------------------------------------------------------------
# closed form and metric
# --------------------------------------------------------------------------


def h1(n: int, x, derivative: bool = False):
    """Spherical Hankel function of the first kind."""
    return spherical_jn(n, x, derivative) + 1j * spherical_yn(n, x, derivative)


def scattered_series(
    points: np.ndarray, a: float, d: float, n_terms: int = N_TERMS
) -> np.ndarray:
    r = np.linalg.norm(points, axis=1)
    cos_theta = points[:, 2] / r
    total = np.zeros(len(points), dtype=np.complex128)
    for n in range(n_terms):
        total += (
            (2 * n + 1)
            * spherical_jn(n, KF * a, True)
            / h1(n, KF * a, True)
            * h1(n, KF * d)
            * h1(n, KF * r)
            * eval_legendre(n, cos_theta)
        )
    return -1j * KF / (4.0 * np.pi) * total


def incident_gradient(points: np.ndarray, d: float) -> np.ndarray:
    """Gradient of exp(ikR) / (4 pi R), R measured from (0, 0, d)."""
    offset = points - np.array([0.0, 0.0, d])
    r = np.linalg.norm(offset, axis=1)
    green = np.exp(1j * KF * r) / (4.0 * np.pi * r)
    return (green * (1j * KF * r - 1.0) / r**2)[:, None] * offset


def relative_l2(p_num: np.ndarray, p_ref: np.ndarray) -> float:
    """Relative error of the complex pressure: modulus and phase together."""
    return float(np.linalg.norm(p_num - p_ref) / np.linalg.norm(p_ref))


# --------------------------------------------------------------------------
# the case, assembled
# --------------------------------------------------------------------------


def arc(radius: float) -> np.ndarray:
    return radius * np.column_stack(
        [np.sin(THETA), np.zeros_like(THETA), np.cos(THETA)]
    )


def sphere_case(density: int, a: float = RADIUS) -> dict:
    d = SOURCE_RATIO * a
    surface = mesh.sphere(a, WAVELENGTH / density)
    gradient = incident_gradient(surface.points, d)
    v_n = -np.sum(gradient * surface.normals, axis=1) / (1j * OMEGA * RHO)
    radiator = arf.Radiator(surface, v_n, KF, MEDIUM)

    p_ref, p_num = [], []
    for shell in SHELLS:
        targets = arc(shell * a)
        p_ref.append(scattered_series(targets, a, d))
        p_num.append(radiator.field(targets).pressure(radiator.strengths))
    return {
        "n": len(surface),
        "ka_s": KF * (a - float(radiator.source.rs.mean())),
        "p_ref": p_ref,
        "p_num": p_num,
        "errors": [relative_l2(p, q) for p, q in zip(p_num, p_ref, strict=True)],
    }


@pytest.fixture(scope="module")
def density_table() -> dict[int, dict]:
    return {density: sphere_case(density) for density in DENSITIES}


# --------------------------------------------------------------------------
# the reference, checked before it is used
# --------------------------------------------------------------------------


def test_the_series_makes_the_sphere_rigid():
    """Its radial derivative at ``r = a`` cancels the incident one.

    The incident side is the closed-form gradient, not its expansion, so a
    wrong sign or a wrong prefactor in the series fails here.
    """
    d = SOURCE_RATIO * RADIUS
    series = sum(
        (2 * n + 1)
        * spherical_jn(n, KA, True)
        * h1(n, KF * d)
        * eval_legendre(n, np.cos(THETA))
        for n in range(N_TERMS)
    )
    scattered = -1j * KF**2 / (4.0 * np.pi) * series
    surface = arc(RADIUS)
    incident = np.sum(incident_gradient(surface, d) * surface / RADIUS, axis=1)
    assert relative_l2(scattered, -incident) < SERIES_TOL


def test_the_series_is_converged():
    targets = np.concatenate([arc(shell * RADIUS) for shell in SHELLS])
    d = SOURCE_RATIO * RADIUS
    short = scattered_series(targets, RADIUS, d)
    long = scattered_series(targets, RADIUS, d, N_TERMS + 20)
    assert relative_l2(short, long) < SERIES_TOL


# --------------------------------------------------------------------------
# the benchmark
# --------------------------------------------------------------------------


def test_scattered_field_matches_the_series(density_table):
    errors = density_table[DENSITIES[-1]]["errors"]
    assert max(errors) < FINE_TOL, errors


def test_error_falls_with_the_mesh(density_table):
    print(f"\nrigid sphere, ka = {KA:.2f}, complex L2 (%) on each arc")
    print(f"{'mesh':>9} {'N':>6} " + " ".join(f"{s:>5.1f} a" for s in SHELLS))
    for density, case in density_table.items():
        row = " ".join(f"{100 * e:>7.2f}" for e in case["errors"])
        print(f"lambda/{density:<2d} {case['n']:>6d} {row}")

    for i, shell in enumerate(SHELLS):
        errors = [density_table[density]["errors"][i] for density in DENSITIES]
        assert all(fine < coarse for coarse, fine in pairwise(errors)), (shell, errors)


def test_fictitious_resonances_reach_the_field():
    """Sweep of ka at fixed frequency, regular and resonant sizes.

    Asserted as it is: on a resonance refining makes the field worse. If a
    change to the solver removes the resonances this test fails, and that is
    the moment to rewrite it.
    """
    print("\nrigid sphere against ka, complex L2 (%), worse of the two arcs")
    print(f"{'ka':>6} {'':>8} {'mesh':>9} {'N':>6} {'k a_s':>6} {'L2':>6}")
    worst: dict[float, list[float]] = {}
    for ka in sorted(KA_REGULAR + KA_RESONANT):
        label = "resonant" if ka in KA_RESONANT else "regular"
        worst[ka] = []
        for density in SWEEP_DENSITIES:
            case = sphere_case(density, ka / KF)
            worst[ka].append(max(case["errors"]))
            print(
                f"{ka:>6.3f} {label:>8} lambda/{density:<2d} {case['n']:>6d} "
                f"{case['ka_s']:>6.3f} {100 * worst[ka][-1]:>6.2f}"
            )

    for ka in KA_REGULAR:
        assert worst[ka][-1] < REGULAR_TOL, (ka, worst[ka])
    for ka in KA_RESONANT:
        assert worst[ka][-1] > worst[ka][0], (ka, worst[ka])
        assert worst[ka][-1] < RESONANT_TOL, (ka, worst[ka])


def test_rigid_sphere_figure(density_table):
    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    theta_deg = np.degrees(THETA)
    p_ref = density_table[DENSITIES[0]]["p_ref"]
    for i, shell in enumerate(SHELLS):
        axes[i].plot(theta_deg, np.abs(p_ref[i]), "-k", lw=2, label="exact series")
        for density, case in density_table.items():
            p = np.abs(case["p_num"][i])
            axes[i].plot(theta_deg, p, "--", label=f"solved, λ/{density}")
        axes[i].set_xlabel("θ (deg), source at θ = 0")
        axes[i].set_ylabel("|p_s|")
        axes[i].set_title(f"Scattered field, r = {shell} a")
        axes[i].grid()
        axes[i].legend()

    for i, shell in enumerate(SHELLS):
        errors = [100 * case["errors"][i] for case in density_table.values()]
        axes[2].loglog(DENSITIES, errors, "o-", label=f"r = {shell} a")
    axes[2].set_xlabel("λ / pitch")
    axes[2].set_ylabel("complex L2 error (%)")
    axes[2].set_title(f"Convergence, ka = {KA:.2f}")
    axes[2].grid(which="both")
    axes[2].legend()
    fig.savefig(FIGURES / "rigid_sphere.png", dpi=150)
    plt.close(fig)
