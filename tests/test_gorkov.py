"""Unit tests for arfield.gorkov.

The potential and the force are a few lines each, and every mistake that
matters in them is silent: a conjugate dropped, an RMS coefficient used on
peak amplitudes, a pressure paired with the wrong target. Each test below
is chosen to catch one of those.

Two references. A plane standing wave, for which ``U`` and ``F`` have a
closed form written here by hand, pins the coefficients and the signs. A
field of random point sources, for which nothing is closed-form, checks
`force` against central differences of `potential`: a shared misreading of
the formula cannot satisfy both.
"""

import numpy as np
import pytest

from arfield.field import pressure, velocity, velocity_gradient
from arfield.gorkov import _f1_f2_coefficients, force, force_from_potential, potential
from arfield.medium import Medium
from arfield.particle import Particle

AIR = Medium(c=343.0, rho=1.2)
KF = 2.0 * np.pi * 40_000.0 / AIR.c
OMEGA = KF * AIR.c
EPS = Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)
P0 = 1000.0  # Pa, peak


def standing_wave(z):
    """``p = P0 cos(kz)`` along z, with v and grad(v) from Euler.

    Under ``exp(-i omega t)``, ``v = grad(p) / (i omega rho)``.
    """
    z = np.asarray(z, dtype=float)
    m = z.size
    p = P0 * np.cos(KF * z) + 0j
    v = np.zeros((m, 3), dtype=complex)
    v[:, 2] = -P0 * KF * np.sin(KF * z) / (1j * OMEGA * AIR.rho)
    dv = np.zeros((m, 3, 3), dtype=complex)
    dv[:, 2, 2] = -P0 * KF**2 * np.cos(KF * z) / (1j * OMEGA * AIR.rho)
    return p, v, dv


def closed_form(z):
    """U and F_z of the standing wave, written out with peak coefficients."""
    f1, f2 = _f1_f2_coefficients(EPS, AIR)
    volume = 4 / 3 * np.pi * EPS.radius**3
    scale = volume * P0**2 / (4 * AIR.rho * AIR.c**2)
    U = scale * (f1 * np.cos(KF * z) ** 2 - 1.5 * f2 * np.sin(KF * z) ** 2)
    Fz = scale * KF * (f1 + 1.5 * f2) * np.sin(2 * KF * z)
    return U, Fz


# --------------------------------------------------------------------------
# coefficients
# --------------------------------------------------------------------------


def test_f1_f2_of_expanded_polystyrene_in_air():
    """The values quoted in the docstring, and not those of a rigid sphere."""
    f1, f2 = _f1_f2_coefficients(EPS, AIR)
    assert f1 == pytest.approx(0.935, abs=5e-4)
    assert f2 == pytest.approx(0.875, abs=5e-4)


# --------------------------------------------------------------------------
# potential
# --------------------------------------------------------------------------


def test_potential_matches_the_standing_wave():
    """Pins 1/4 and 3/8: RMS coefficients would double the result."""
    z = np.linspace(0, 2 * np.pi / KF, 37)
    p, v, _ = standing_wave(z)
    U = potential(p, v, EPS, AIR)
    assert U.dtype == np.float64
    assert U == pytest.approx(closed_form(z)[0], rel=1e-12, abs=1e-25)


def test_the_trap_is_at_the_pressure_node():
    """EPS in air has ``f1 + 1.5 f2 > 0``: minimum of U where p = 0."""
    z = np.linspace(0, np.pi / KF, 2001)
    p, v, _ = standing_wave(z)
    z_min = z[np.argmin(potential(p, v, EPS, AIR))]
    assert z_min == pytest.approx(np.pi / (2 * KF), abs=z[1] - z[0])


def test_velocity_term_uses_the_modulus_not_the_dot_product():
    """``v = (1, 1j, 0)`` has ``v . v = 0`` but ``|v|**2 = 2``."""
    p = np.zeros(1, dtype=complex)
    v = np.array([[1.0, 1.0j, 0.0]])
    f1, f2 = _f1_f2_coefficients(EPS, AIR)
    volume = 4 / 3 * np.pi * EPS.radius**3
    expected = -volume * 3 / 8 * AIR.rho * f2 * 2
    assert potential(p, v, EPS, AIR)[0] == pytest.approx(expected)


# --------------------------------------------------------------------------
# force, closed form
# --------------------------------------------------------------------------


def test_force_matches_the_standing_wave():
    """Sign, size and direction: only F_z is non-zero."""
    z = np.linspace(0, 2 * np.pi / KF, 37)
    p, v, dv = standing_wave(z)
    F = force(p, v, dv, KF, EPS, AIR)
    assert F.shape == (z.size, 3)
    assert F.dtype == np.float64
    scale = np.max(np.abs(closed_form(z)[1]))
    assert F[:, 2] == pytest.approx(closed_form(z)[1], abs=1e-12 * scale)
    assert np.all(F[:, :2] == 0)


def test_force_matches_differences_of_the_potential():
    """On a field with no symmetry, where every conjugate matters.

    Random complex strengths give relative phases between sources, so
    ``v`` is elliptically polarized and ``|v|**2 != v . v`` everywhere. The
    number of targets is not 3, so a missing ``p[:, None]`` raises.
    """
    rng = np.random.default_rng(0)
    sources = rng.uniform(-0.005, 0.005, size=(40, 3))
    strengths = rng.normal(size=40) + 1j * rng.normal(size=40)
    targets = rng.uniform(-0.02, 0.02, size=(7, 3)) + np.array([0, 0, 0.03])

    def U_at(points):
        p = pressure(points, strengths, sources, KF)
        v = velocity(points, strengths, sources, KF, AIR.c, AIR.rho)
        return potential(p, v, EPS, AIR)

    p = pressure(targets, strengths, sources, KF)
    v = velocity(targets, strengths, sources, KF, AIR.c, AIR.rho)
    dv = velocity_gradient(targets, strengths, sources, KF, AIR.c, AIR.rho)
    F = force(p, v, dv, KF, EPS, AIR)

    h = 1e-6
    F_fd = np.empty_like(F)
    for i in range(3):
        step = np.zeros(3)
        step[i] = h
        F_fd[:, i] = -(U_at(targets + step) - U_at(targets - step)) / (2 * h)

    assert F == pytest.approx(F_fd, rel=1e-6, abs=1e-6 * np.max(np.abs(F)))


# --------------------------------------------------------------------------
# force, finite differences on a grid
# --------------------------------------------------------------------------


def test_force_from_potential_agrees_with_the_closed_form():
    """Central differences at wavelength / 100 read the peak 0.26 % low."""
    wavelength = 2 * np.pi / KF
    dz = wavelength / 100
    z = np.arange(0, wavelength, dz)
    U, Fz = closed_form(z)
    (F,) = force_from_potential(U, dz)
    inner = slice(1, -1)
    assert F[inner] == pytest.approx(Fz[inner], abs=4e-3 * np.max(np.abs(Fz)))


def test_force_from_potential_keeps_axis_order_on_a_2d_grid():
    """Axis 0 is x, axis 1 is z, with different spacings on each.

    The potential depends on z only, so axis 0 must come out zero; a swap
    of axes or spacings would put the force on the wrong component.
    """
    wavelength = 2 * np.pi / KF
    x = np.linspace(-0.01, 0.01, 11)
    z = np.arange(0, wavelength, wavelength / 200)
    _, Z = np.meshgrid(x, z, indexing="ij")
    U, Fz = closed_form(Z)
    Fx_grid, Fz_grid = force_from_potential(U, x[1] - x[0], z[1] - z[0])
    assert np.all(Fx_grid == 0)
    peak = np.max(np.abs(Fz))
    assert Fz_grid[:, 1:-1] == pytest.approx(Fz[:, 1:-1], abs=2e-3 * peak)


def test_force_from_potential_returns_a_tuple_in_1d():
    (F,) = force_from_potential(np.array([0.0, 1.0, 4.0]), 1.0)
    assert F == pytest.approx([-1.0, -2.0, -3.0])


def test_force_from_potential_requires_the_spacing():
    """Without it numpy.gradient assumes 1 and returns J per index, not N."""
    with pytest.raises(TypeError, match="spacing"):
        force_from_potential(np.array([0.0, 1.0, 4.0]))


def test_a_single_pressure_is_not_broadcast_over_many_velocities():
    """p at one target with v over several would pair it with every row."""
    p, v, dv = standing_wave(np.linspace(0.0, 1e-3, 4))
    with pytest.raises(ValueError, match="same M"):
        potential(p[:1], v, EPS, AIR)
    with pytest.raises(ValueError, match="same M"):
        force(p[:1], v, dv, KF, EPS, AIR)
    with pytest.raises(ValueError, match="dv must be"):
        force(p, v, dv[:1], KF, EPS, AIR)
