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
  every mode. The source layer at ``a_s < a`` fails on the zeros of ``j_n(k
  a_s)``: the peak is set by ``k a_s``, not by ``ka``, and refining moves it
  as ``rs`` shrinks. The test at the end measures on the peak itself, with
  ``xi_factor`` 1 and with the factor of the lattice: ``xi`` does not move
  ``a_s``, so the factor does not remove the resonance. Until 13 Dec 2026 the
  test measured at ``ka`` on the zero, on the flank of the peak, where the
  error grew with the mesh; with the factor it no longer did, because there
  most of the error was the bias of ``xi`` amplified by ``cond``.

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
ALPHA = 0.25  # the default of Radiator, which sphere_case uses

# Away from any resonance, and the first zeros of j_0 and j_1, where k a_s is
# put to find the peak.
KA_REGULAR = (2.0, KA)
ZEROS = (np.pi, 4.4934)
SWEEP_DENSITIES = (8, 16)

# --------------------------------------------------------------------------
# tolerances -- provisional, [C]. Measured 11 Dec 2026, alpha 0.25, complex L2
# in per cent at lambda/8, /16, /32: 3.4 / 2.5 / 2.1 on 1.3 a and 3.5 / 2.6 /
# 2.3 on 2 a. Away from resonance, lambda/16, worse arc: 3.4 (ka 2), 2.6
# (3.66); 1.4 and 0.55 with the factor. On the peak, k a_s on a zero, measured
# 13 Dec 2026: 36-53 per cent with xi_factor 1 and 36-61 with the
# factor; cond 52-64 and 146-574, against 4.4-4.8 away from it, a ratio of
# 10.7 at least (docs/xi_factor_runs/peak_probe.py).
# --------------------------------------------------------------------------

FINE_TOL = 0.03  # on each arc, finest mesh
REGULAR_TOL = 0.04  # away from resonance, lambda/16, either factor
PEAK_FLOOR = 0.25  # on the peak the error stays above this: a floor
PEAK_COND = 5.0  # cond on the peak over cond away from it: a floor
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


def sphere_case(density: int, a: float = RADIUS, xi_factor: float | None = 1.0) -> dict:
    d = SOURCE_RATIO * a
    surface = mesh.sphere(a, WAVELENGTH / density)
    gradient = incident_gradient(surface.points, d)
    v_n = -np.sum(gradient * surface.normals, axis=1) / (1j * OMEGA * RHO)
    radiator = arf.Radiator(surface, v_n, KF, MEDIUM, xi_factor=xi_factor)
    layer = radiator.source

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
        "cond": float(
            np.linalg.cond(
                arf.compute_euler_gradn_green_TS(
                    layer.collocation, layer.normals, layer.positions, KF, C, RHO
                )
            )
        ),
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


def radius_on_zero(zero: float, density: int) -> float:
    """The sphere radius whose source layer has ``k a_s`` on ``zero``.

    ``a_s = a - rs`` and ``rs`` depends on ``a`` through the node count, so a
    fixed point: ``a = zero / k + rs(a)``. It settles in a few steps.
    """
    a = zero / KF
    for _ in range(50):
        surface = mesh.sphere(a, WAVELENGTH / density)
        rs = ALPHA * np.sqrt(float(surface.cell_areas.mean()))
        a_next = zero / KF + rs
        if abs(a_next - a) <= 1e-12 * a:
            return a_next
        a = a_next
    raise RuntimeError(f"no fixed point for k a_s = {zero}")


def test_fictitious_resonances_reach_the_field():
    """On the peak, ``k a_s`` on a zero of ``j_0`` or ``j_1``, and away from it.

    With ``xi_factor`` 1 and with the factor of the Fibonacci lattice. The
    peak is where the layer fails, so both factors must show it: ``cond``
    jumps and the error with it. Away from it both stay under
    ``REGULAR_TOL``. If a change removes the resonances this test fails, and
    that is the moment to rewrite it.
    """
    factors = {"1": 1.0, "lattice": None}
    print("\nrigid sphere, complex L2 (%) on the worse arc, and cond")
    print(
        f"{'':>8} {'ka':>6} {'mesh':>9} {'N':>6} {'k a_s':>7} "
        f"{'L2 (1)':>7} {'cond (1)':>9} {'L2':>6} {'cond':>7}"
    )
    regular_cond = []
    for ka in KA_REGULAR:
        density = SWEEP_DENSITIES[-1]
        cases = {k: sphere_case(density, ka / KF, f) for k, f in factors.items()}
        one, auto = cases["1"], cases["lattice"]
        print(
            f"{'regular':>8} {ka:>6.3f} lambda/{density:<2d} {one['n']:>6d} "
            f"{one['ka_s']:>7.4f} {100 * max(one['errors']):>7.2f} "
            f"{one['cond']:>9.3g} {100 * max(auto['errors']):>6.2f} "
            f"{auto['cond']:>7.3g}"
        )
        for case in cases.values():
            assert max(case["errors"]) < REGULAR_TOL, (ka, case["errors"])
            regular_cond.append(case["cond"])

    for zero in ZEROS:
        for density in SWEEP_DENSITIES:
            a = radius_on_zero(zero, density)
            cases = {k: sphere_case(density, a, f) for k, f in factors.items()}
            one, auto = cases["1"], cases["lattice"]
            print(
                f"{'peak':>8} {KF * a:>6.3f} lambda/{density:<2d} {one['n']:>6d} "
                f"{one['ka_s']:>7.4f} {100 * max(one['errors']):>7.2f} "
                f"{one['cond']:>9.3g} {100 * max(auto['errors']):>6.2f} "
                f"{auto['cond']:>7.3g}"
            )
            assert one["ka_s"] == pytest.approx(zero, rel=1e-9)
            for case in cases.values():
                assert max(case["errors"]) > PEAK_FLOOR, (zero, density)
                assert case["cond"] > PEAK_COND * max(regular_cond), (zero, density)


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
