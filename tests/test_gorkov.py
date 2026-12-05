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


def traveling_wave(z):
    """``p = P0 exp(ikz)``: ``|p|`` and ``|v|`` are the same everywhere.

    Euler gives ``v_z = p / (rho c)``, in phase with ``p``.
    """
    z = np.asarray(z, dtype=float)
    m = z.size
    p = P0 * np.exp(1j * KF * z)
    v = np.zeros((m, 3), dtype=complex)
    v[:, 2] = p / (AIR.rho * AIR.c)
    dv = np.zeros((m, 3, 3), dtype=complex)
    dv[:, 2, 2] = 1j * KF * v[:, 2]
    return p, v, dv


def random_field(m=7):
    """40 point sources with random complex strengths, sampled at m targets.

    Relative phases between sources leave no symmetry to hide a mistake.
    """
    rng = np.random.default_rng(0)
    sources = rng.uniform(-0.005, 0.005, size=(40, 3))
    strengths = rng.normal(size=40) + 1j * rng.normal(size=40)
    targets = rng.uniform(-0.02, 0.02, size=(m, 3)) + np.array([0, 0, 0.03])
    p = pressure(targets, strengths, sources, KF)
    v = velocity(targets, strengths, sources, KF, AIR.c, AIR.rho)
    dv = velocity_gradient(targets, strengths, sources, KF, AIR.c, AIR.rho)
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


def test_a_particle_made_of_the_medium_feels_nothing():
    """Same density and compressibility as the fluid: no scattering at all."""
    same = Particle(radius=1e-3, rho=AIR.rho, c_l=AIR.c, c_t=0.0)
    f1, f2 = _f1_f2_coefficients(same, AIR)
    assert f1 == pytest.approx(0.0, abs=1e-12)
    assert f2 == pytest.approx(0.0, abs=1e-12)
    p, v, _ = random_field()
    assert potential(p, v, same, AIR) == pytest.approx(0.0, abs=1e-30)


def test_a_rigid_heavy_particle_tends_to_one_and_one():
    """``c_l -> inf`` sends f1 to 1; ``rho -> inf`` sends f2 to 1."""
    rigid = Particle(radius=1e-3, rho=1e12, c_l=1e9, c_t=0.0)
    f1, f2 = _f1_f2_coefficients(rigid, AIR)
    assert f1 == pytest.approx(1.0, abs=1e-12)
    assert f2 == pytest.approx(1.0, abs=1e-11)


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


def test_a_soft_light_particle_is_trapped_at_the_pressure_antinode():
    """``f1 + 1.5 f2 < 0``: the trap moves from the node to the antinode.

    A soft, light sphere (``f1 = -22.5``, ``f2 = -0.5``), as a bubble is in
    water. Both coefficients are negative, so a sign slip in either term of
    U breaks this test or the EPS one above.
    """
    soft = Particle(radius=1e-3, rho=0.6, c_l=100.0, c_t=0.0)
    f1, f2 = _f1_f2_coefficients(soft, AIR)
    assert f1 < 0 and f2 < 0
    z = np.linspace(-np.pi / (2 * KF), np.pi / (2 * KF), 2001)
    p, v, _ = standing_wave(z)
    z_min = z[np.argmin(potential(p, v, soft, AIR))]
    assert z_min == pytest.approx(0.0, abs=z[1] - z[0])


def test_potential_is_constant_in_a_traveling_wave():
    """``|p|`` is uniform; ``p**2`` in place of ``|p|**2`` would oscillate."""
    z = np.linspace(0, 2 * np.pi / KF, 37)
    p, v, _ = traveling_wave(z)
    U = potential(p, v, EPS, AIR)
    assert U == pytest.approx(np.full_like(U, U[0]), rel=1e-12)


def test_velocity_term_uses_the_modulus_not_the_dot_product():
    """``v = (1, 1j, 0)`` has ``v . v = 0`` but ``|v|**2 = 2``."""
    p = np.zeros(1, dtype=complex)
    v = np.array([[1.0, 1.0j, 0.0]])
    f1, f2 = _f1_f2_coefficients(EPS, AIR)
    volume = 4 / 3 * np.pi * EPS.radius**3
    expected = -volume * 3 / 8 * AIR.rho * f2 * 2
    assert potential(p, v, EPS, AIR)[0] == pytest.approx(expected)


def test_potential_scales_with_volume_and_with_pressure_squared():
    p, v, _ = random_field()
    U = potential(p, v, EPS, AIR)
    double = Particle(radius=2 * EPS.radius, rho=EPS.rho, c_l=EPS.c_l, c_t=EPS.c_t)
    assert potential(p, v, double, AIR) == pytest.approx(8 * U, rel=1e-12)
    assert potential(2 * p, 2 * v, EPS, AIR) == pytest.approx(4 * U, rel=1e-12)


# --------------------------------------------------------------------------
# phase convention
# --------------------------------------------------------------------------


def test_a_global_phase_changes_neither_potential_nor_force():
    """Only products with one conjugate survive; a stray Re or abs would not."""
    p, v, dv = random_field()
    U = potential(p, v, EPS, AIR)
    F = force(p, v, dv, KF, EPS, AIR)
    phase = np.exp(0.7j)
    scale = np.max(np.abs(F))
    assert potential(phase * p, phase * v, EPS, AIR) == pytest.approx(U, rel=1e-12)
    assert force(phase * p, phase * v, phase * dv, KF, EPS, AIR) == pytest.approx(
        F, abs=1e-12 * scale
    )


def test_conjugate_fields_are_the_other_time_convention():
    """Conjugating the fields is writing them under ``exp(+i omega t)``.

    U does not notice, since it depends only on ``|p|`` and ``|v|``. The
    force does: it rebuilds ``grad(p)`` from ``v`` through Euler under
    ``exp(-i omega t)``, so conjugate fields give the right force only with
    ``kf`` negated. With ``kf`` unchanged the pressure term flips sign.
    """
    p, v, dv = random_field()
    U = potential(p, v, EPS, AIR)
    F = force(p, v, dv, KF, EPS, AIR)
    pc, vc, dvc = np.conjugate(p), np.conjugate(v), np.conjugate(dv)
    scale = np.max(np.abs(F))
    assert potential(pc, vc, EPS, AIR) == pytest.approx(U, rel=1e-12)
    assert force(pc, vc, dvc, -KF, EPS, AIR) == pytest.approx(F, abs=1e-12 * scale)
    wrong = force(pc, vc, dvc, KF, EPS, AIR)
    assert np.max(np.abs(wrong - F)) > 0.1 * scale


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


def test_no_force_in_a_traveling_wave():
    """Gor'kov has no radiation pressure of a traveling wave: F = 0.

    The one test that catches ``p**2`` for ``|p|**2`` in the force: with
    the conjugate dropped, ``p * dp`` keeps a phase ``exp(2ikz)`` and its
    real part oscillates.
    """
    z = np.linspace(0, 2 * np.pi / KF, 37)
    p, v, dv = traveling_wave(z)
    F = force(p, v, dv, KF, EPS, AIR)
    standing_peak = np.max(np.abs(closed_form(z)[1]))
    assert F == pytest.approx(np.zeros_like(F), abs=1e-12 * standing_peak)


def test_force_scales_with_volume_and_with_pressure_squared():
    p, v, dv = random_field()
    F = force(p, v, dv, KF, EPS, AIR)
    double = Particle(radius=2 * EPS.radius, rho=EPS.rho, c_l=EPS.c_l, c_t=EPS.c_t)
    assert force(p, v, dv, KF, double, AIR) == pytest.approx(8 * F, rel=1e-12)
    assert force(2 * p, 2 * v, 2 * dv, KF, EPS, AIR) == pytest.approx(4 * F, rel=1e-12)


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


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_force_from_potential_in_any_dimension(ndim):
    """z is the last axis; the others have spacings of their own.

    One component per axis, each of the grid's shape, and the force only on
    z: a swap of axes or spacings would move it to another component.
    """
    wavelength = 2 * np.pi / KF
    z = np.arange(0, wavelength, wavelength / 200)
    others = [np.linspace(-0.01, 0.01, n) for n in (5, 7)[: ndim - 1]]
    axes = [*others, z]
    *_, Z = np.meshgrid(*axes, indexing="ij")
    U, Fz = closed_form(Z)
    F = force_from_potential(U, *(a[1] - a[0] for a in axes))
    assert len(F) == ndim
    assert all(Fk.shape == U.shape for Fk in F)
    assert all(np.all(Fk == 0) for Fk in F[:-1])
    inner = (..., slice(1, -1))
    peak = np.max(np.abs(Fz))
    assert F[-1][inner] == pytest.approx(Fz[inner], abs=2e-3 * peak)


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
