"""Unit tests for the cone and the general surface of revolution in arfield.mesh.

The cone has a closed form and the general surface is tabulated, so each is
the check on the other: a straight profile has to reproduce the cone, and a
circular one the sphere that `fibonacci_lattice` builds by another road.
Everything else pins what a curved mesh must not get wrong silently: the
area per node, the frame, and which way the normals point.
"""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from arfield import mesh
from arfield.mesh import (
    Profile,
    cone,
    cone_area,
    cone_cell_area,
    cone_count,
    cone_lattice,
    profile_from_points,
    revolution_area,
    revolution_count,
    sphere,
    surface_of_revolution,
)

R2 = 10e-3  # base radius, m
H = 10e-3  # height, m
R1 = 4e-3  # top radius of the truncated cone, m
PITCH = 0.8e-3


def generatrix_frame(r2, h, r1=0.0):
    """Slant length and half-angle ``beta`` of a cone, from the prompt's notation."""
    return np.hypot(h, r2 - r1), np.arctan2(r2 - r1, h)


def straight_profile(r2=R2, h=H, r1=0.0):
    """Tip (or top rim) to base, traversed at unit speed along the generatrix."""
    slant, _ = generatrix_frame(r2, h, r1)

    def rho(t):
        return r1 + (r2 - r1) * np.asarray(t) / slant

    def z(t):
        return h - h * np.asarray(t) / slant

    def drho(t):
        return np.full_like(np.asarray(t, dtype=float), (r2 - r1) / slant)

    def dz(t):
        return np.full_like(np.asarray(t, dtype=float), -h / slant)

    return Profile(rho, z, drho, dz), (0.0, slant)


def cap_profile(radius, half_angle):
    """A circle from the pole down to ``half_angle``, the sphere's own profile."""
    return (
        Profile(
            lambda t: radius * np.sin(t),
            lambda t: radius * np.cos(t),
            lambda t: radius * np.cos(t),
            lambda t: -radius * np.sin(t),
        ),
        (0.0, half_angle),
    )


def assert_orthonormal_frame(m):
    normals, tangents = m.normals, m.tangents
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.norm(tangents, axis=1) == pytest.approx(1.0, abs=1e-12)
    assert np.abs(np.sum(normals * tangents, axis=1)).max() < 1e-12


def radial_part(points, normals, axis, center):
    """Component of each normal along the outward radius from the axis."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    offset = points - center
    radial = offset - np.outer(offset @ axis, axis)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    return np.sum(normals * radial, axis=1)


# --------------------------------------------------------------------------
# 1, 2. area
# --------------------------------------------------------------------------


def test_area_ratio_is_one_for_cones_and_a_tabulated_profile():
    horn = profile_from_points(
        [0.5e-3, 2e-3, 5e-3, 9e-3, 12e-3], [15e-3, 11e-3, 7e-3, 3e-3, 0.0]
    )
    meshes = [
        cone(R2, H, PITCH),
        cone(R2, H, PITCH, top_radius=R1),
        surface_of_revolution(horn, PITCH),
    ]
    for m in meshes:
        assert m.area_ratio == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("r1", [0.0, R1], ids=["full", "truncated"])
def test_cone_area_matches_the_formula_and_the_cells(r1):
    slant, _ = generatrix_frame(R2, H, r1)
    area = cone_area(R2, H, top_radius=r1)
    assert area == pytest.approx(np.pi * (r1 + R2) * slant, rel=1e-15)
    n = cone_count(R2, H, PITCH, top_radius=r1)
    assert n * cone_cell_area(R2, H, PITCH, top_radius=r1) == pytest.approx(
        area, rel=1e-14
    )
    assert n == round(area / mesh.hex_cell_area(PITCH))


# --------------------------------------------------------------------------
# 3, 4. frame
# --------------------------------------------------------------------------


@pytest.mark.parametrize("r1", [0.0, R1], ids=["full", "truncated"])
def test_cone_frame_is_orthonormal_and_follows_the_generatrix(r1):
    points, normals, tangents = cone_lattice(R2, H, PITCH, top_radius=r1)
    m = cone(R2, H, PITCH, top_radius=r1)
    assert_orthonormal_frame(m)

    # The generatrix through each node, built from the outline alone.
    phi = np.arctan2(points[:, 1], points[:, 0])
    base = np.stack([R2 * np.cos(phi), R2 * np.sin(phi), np.zeros_like(phi)], 1)
    top = np.stack([r1 * np.cos(phi), r1 * np.sin(phi), np.full_like(phi, H)], 1)
    along = (base - top) / np.linalg.norm(base - top, axis=1, keepdims=True)

    assert np.abs(np.sum(normals * along, axis=1)).max() < 1e-12
    # Parallel, and pointing from the tip towards the base.
    assert np.sum(tangents * along, axis=1) == pytest.approx(1.0, abs=1e-12)


def test_cone_normals_point_away_from_the_axis_and_outward_false_flips_them():
    out = cone(R2, H, PITCH)
    into = cone(R2, H, PITCH, outward=False)
    assert radial_part(out.points, out.normals, (0, 0, 1), np.zeros(3)).min() > 0
    assert np.array_equal(into.points, out.points)
    assert np.array_equal(into.normals, -out.normals)
    assert np.array_equal(into.tangents, out.tangents)


# --------------------------------------------------------------------------
# 5. placement
# --------------------------------------------------------------------------


def test_cone_axis_minus_z_is_exact():
    up = cone(R2, H, PITCH)
    down = cone(R2, H, PITCH, axis=(0, 0, -1))
    flip = np.array([1.0, -1.0, -1.0])
    assert np.array_equal(down.points, up.points * flip)
    assert np.array_equal(down.normals, up.normals * flip)
    assert np.array_equal(down.tangents, up.tangents * flip)


def test_cone_on_an_arbitrary_axis_turns_the_whole_frame():
    axis = np.array([1.0, -2.0, 0.5])
    center = np.array([0.01, 0.02, -0.03])
    m = cone(R2, H, PITCH, center=center, axis=axis)
    assert_orthonormal_frame(m)
    assert radial_part(m.points, m.normals, axis, center).min() > 0
    # The tip is center + H * axis, and every tangent runs away from it.
    tip = center + H * axis / np.linalg.norm(axis)
    away = m.points - tip
    assert np.sum(m.tangents * away, axis=1).min() > 0


def test_cone_center_moves_only_the_points():
    center = np.array([0.1, -0.2, 0.3])
    here = cone(R2, H, PITCH)
    there = cone(R2, H, PITCH, center=center)
    assert np.array_equal(there.points, here.points + center)
    assert np.array_equal(there.normals, here.normals)
    assert np.array_equal(there.tangents, here.tangents)


# --------------------------------------------------------------------------
# 6. what is refused
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(top_radius=R2),
        dict(top_radius=1.5 * R2),
        dict(top_radius=-1e-3),
        dict(height=0.0),
        dict(height=-H),
        dict(radius=0.0),
        dict(pitch=0.0),
        dict(pitch=-PITCH),
    ],
    ids=[
        "equal radii",
        "top wider",
        "top negative",
        "height zero",
        "height negative",
        "radius zero",
        "pitch zero",
        "pitch negative",
    ],
)
def test_cone_rejects_a_degenerate_outline(kwargs):
    args = dict(radius=R2, height=H, pitch=PITCH) | kwargs
    with pytest.raises(ValueError):
        cone(**args)


def test_no_node_sits_on_the_tip():
    m = cone(R2, H, PITCH)
    tip = np.array([0.0, 0.0, H])
    assert np.linalg.norm(m.points - tip, axis=1).min() > 0.1 * PITCH


# --------------------------------------------------------------------------
# 7. the development
# --------------------------------------------------------------------------


def nearest_neighbour(points):
    distance, _ = cKDTree(points).query(points, k=2)
    return distance[:, 1]


def test_the_developed_cone_spaces_its_nodes_like_a_vogel_disc():
    """Unrolled, the cone is a Vogel spiral on a sector, spaced as on a disc.

    The development maps ``(rho, phi)`` to the plane at radius
    ``s = rho / sin(beta)`` and angle ``psi = phi * sin(beta)``. The Vogel
    disc of the same area and the same pitch has the same node count, so
    the median nearest-neighbour distances can be compared directly. Both
    medians are taken away from the tip, the rim and, on the cone, the seam
    where the sector was cut.
    """
    radius, height, pitch = 10e-3, 10e-3, 0.4e-3
    _, beta = generatrix_frame(radius, height)
    points, _, _ = cone_lattice(radius, height, pitch)
    rho = np.hypot(points[:, 0], points[:, 1])
    phi = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2 * np.pi)
    s, psi = rho / np.sin(beta), phi * np.sin(beta)
    developed = np.stack([s * np.cos(psi), s * np.sin(psi)], axis=1)
    sector = 2 * np.pi * np.sin(beta)
    s_max = s.max()
    interior = (s > 0.3 * s_max) & (s < 0.85 * s_max)
    interior &= (psi > 0.15 * sector) & (psi < 0.85 * sector)
    cone_median = np.median(nearest_neighbour(developed)[interior])

    disc_radius = np.sqrt(cone_area(radius, height) / np.pi)
    u, v = mesh.vogel_lattice(disc_radius, pitch)
    assert u.size == len(points)
    r = np.hypot(u, v)
    disc = (r > 0.3 * disc_radius) & (r < 0.85 * disc_radius)
    disc_median = np.median(nearest_neighbour(np.stack([u, v], axis=1))[disc])

    assert cone_median == pytest.approx(disc_median, rel=0.02)


# --------------------------------------------------------------------------
# 8, 9, 10. the general surface against the closed forms
# --------------------------------------------------------------------------


@pytest.mark.parametrize("r1", [0.0, R1], ids=["full", "truncated"])
def test_a_straight_profile_reproduces_the_cone(r1):
    """The cone's jacobian is linear in t, so the trapezoid is exact."""
    profile, t_range = straight_profile(r1=r1)
    assert revolution_area(profile, t_range=t_range) == pytest.approx(
        cone_area(R2, H, top_radius=r1), rel=1e-13
    )
    general = surface_of_revolution(profile, PITCH, t_range=t_range)
    closed = cone(R2, H, PITCH, top_radius=r1)
    assert len(general) == len(closed)
    assert np.abs(general.points - closed.points).max() < 1e-6 * PITCH
    assert np.abs(general.normals - closed.normals).max() < 1e-9
    assert np.abs(general.tangents - closed.tangents).max() < 1e-9


@pytest.mark.parametrize("half_angle", [np.pi / 3, np.pi / 2])
def test_a_circular_profile_reproduces_the_spherical_cap(half_angle):
    """Same points and normals; the tangent is another valid one.

    `sphere` takes the tangent of its generating spiral, the general surface
    the tangent of the meridian. Both are unit and perpendicular to the
    normal, which is all the frame asks of them.
    """
    radius = 10e-3
    profile, t_range = cap_profile(radius, half_angle)
    area = revolution_area(profile, t_range=t_range)
    assert area == pytest.approx(mesh.cap_area(radius, half_angle), rel=2e-9)
    general = surface_of_revolution(profile, PITCH, t_range=t_range)
    closed = sphere(radius, PITCH, half_angle)
    assert len(general) == len(closed)
    assert np.abs(general.points - closed.points).max() < 1e-6 * PITCH
    assert np.abs(general.normals - closed.normals).max() < 1e-7
    assert_orthonormal_frame(general)


def test_profile_from_points_measures_its_own_length():
    rho = np.array([1e-3, 3e-3, 4e-3, 8e-3])
    z = np.array([9e-3, 6e-3, 2e-3, 0.0])
    profile = profile_from_points(rho, z)
    chords = np.hypot(np.diff(rho), np.diff(z))
    assert profile.t_range == pytest.approx((0.0, chords.sum()), rel=1e-15)
    # The spline passes through the points it was given.
    t = np.concatenate([[0.0], np.cumsum(chords)])
    assert profile.rho(t) == pytest.approx(rho, abs=1e-15)
    assert profile.z(t) == pytest.approx(z, abs=1e-15)


@pytest.mark.parametrize("r1", [0.0, R1], ids=["full", "truncated"])
def test_two_points_on_a_straight_segment_give_the_cone(r1):
    profile = profile_from_points([r1, R2], [H, 0.0])
    general = surface_of_revolution(profile, PITCH)
    closed = cone(R2, H, PITCH, top_radius=r1)
    assert len(general) == len(closed)
    assert np.abs(general.points - closed.points).max() < 1e-6 * PITCH
    assert np.abs(general.normals - closed.normals).max() < 1e-9


# --------------------------------------------------------------------------
# 11. what the general surface refuses
# --------------------------------------------------------------------------


def test_a_profile_that_crosses_the_axis_raises():
    crossing = profile_from_points([2e-3, -1e-3, 5e-3], [6e-3, 3e-3, 0.0])
    with pytest.raises(ValueError, match="rho"):
        surface_of_revolution(crossing, PITCH)


def test_only_the_equal_area_rule_is_accepted():
    profile, t_range = straight_profile()
    with pytest.raises(ValueError, match="rule"):
        surface_of_revolution(profile, PITCH, t_range=t_range, rule="gauss")
    with pytest.raises(ValueError, match="rule"):
        mesh.revolution_lattice(profile, PITCH, t_range=t_range, rule="gauss")


def test_revolution_count_uses_the_hexagonal_reference():
    profile, t_range = straight_profile()
    n = revolution_count(profile, PITCH, t_range=t_range)
    assert n == cone_count(R2, H, PITCH)


# --------------------------------------------------------------------------
# where t_range comes from
# --------------------------------------------------------------------------


def test_without_t_range_the_profile_own_interval_is_swept():
    profile = profile_from_points([0.0, R2], [H, 0.0])
    implicit = surface_of_revolution(profile, PITCH)
    explicit = surface_of_revolution(profile, PITCH, t_range=profile.t_range)
    assert np.array_equal(implicit.points, explicit.points)
    assert implicit.exact_area == explicit.exact_area


def test_an_explicit_t_range_wins_and_meshes_part_of_the_profile():
    """Half the slant from the tip is a cone of half the size: a quarter area."""
    profile = profile_from_points([0.0, R2], [H, 0.0])
    _, slant = profile.t_range
    part = surface_of_revolution(profile, PITCH, t_range=(0.0, slant / 2))
    assert part.exact_area == pytest.approx(cone_area(R2, H) / 4, rel=1e-13)
    assert part.area_ratio == pytest.approx(1.0, abs=1e-14)
    assert np.hypot(part.points[:, 0], part.points[:, 1]).max() < R2 / 2


def test_t_range_is_keyword_only_across_the_family():
    """One spelling for the whole family, so no call reads t_range as pitch."""
    profile = profile_from_points([0.0, R2], [H, 0.0])
    t_range = profile.t_range
    with pytest.raises(TypeError):
        revolution_area(profile, t_range)  # type: ignore[misc]
    with pytest.raises(TypeError):
        revolution_count(profile, PITCH, t_range)  # type: ignore[misc]
    with pytest.raises(TypeError):
        surface_of_revolution(profile, PITCH, t_range)  # type: ignore[misc]


def test_without_t_range_anywhere_it_raises():
    profile, _ = straight_profile()
    assert profile.t_range is None
    with pytest.raises(ValueError, match="t_range"):
        surface_of_revolution(profile, PITCH)
    with pytest.raises(ValueError, match="t_range"):
        revolution_area(profile)
