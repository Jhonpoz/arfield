"""Unit tests for arfield.mesh.

Every test here is fast and runs on each push. Nothing in this file needs a
wavenumber, a medium or a solver: the module under test is geometry only.
"""

import numpy as np
import pytest

from arfield import mesh
from arfield.mesh import _frame

WAVELENGTH = 343.0 / 40e3
PITCHES = [WAVELENGTH / k for k in (4, 6, 10, 20)]
SQRT3_2 = np.sqrt(3.0) / 2.0


def hex_area(pitch):
    return SQRT3_2 * pitch**2


def nearest_neighbour_distance(points):
    """Smallest distance between two distinct points of a small cloud."""
    delta = points[:, None, :] - points[None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distance, np.inf)
    return float(distance.min())


def surfaces():
    """One instance of every surface constructor, at the default placement."""
    profile = mesh.profile_from_points([0.0, 4e-3, 7e-3], [6e-3, 4e-3, 0.0])
    return {
        "circle-ring": mesh.circle(5e-3, 1e-3),
        "circle-vogel": mesh.circle(5e-3, 1e-3, lattice="vogel"),
        "circle-hex": mesh.circle(5e-3, 1e-3, lattice="hex"),
        "circle-rect": mesh.circle(5e-3, 1e-3, lattice="rect"),
        "rectangle": mesh.rectangle(8e-3, 5e-3, 1e-3, 0.8e-3),
        "hex_rectangle": mesh.hex_rectangle(8e-3, 5e-3, 1e-3),
        "plane_from_points": mesh.plane_from_points(
            [[0.0, 0.0], [1e-3, 0.0], [0.0, 2e-3]], 1e-6
        ),
        "sphere": mesh.sphere(5e-3, 1e-3),
        "cap": mesh.sphere(5e-3, 1e-3, np.radians(60)),
        "zone": mesh.sphere(5e-3, 1e-3, np.radians(60), inner_angle=np.radians(20)),
        "cone": mesh.cone(5e-3, 8e-3, 1e-3),
        "truncated-cone": mesh.cone(5e-3, 8e-3, 1e-3, top_radius=2e-3),
        "revolution": mesh.surface_of_revolution(profile, 1e-3),
    }


SURFACES = surfaces()


def curves():
    return {
        "line": mesh.line([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.1),
        "arc": mesh.arc([0.0, 0.0, 0.0], 1.0, 0.0, np.pi, 0.1),
        "curve_from_points": mesh.curve_from_points([[0, 0, 0], [1, 0, 0], [1, 1, 0]]),
    }


CURVES = curves()


# --------------------------------------------------------------------------
# the Mesh object
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(SURFACES))
def test_surface_fields_are_per_node(name):
    m = SURFACES[name]
    k = len(m)
    assert m.points.shape == (k, 3)
    assert m.normals.shape == (k, 3)
    assert m.tangents.shape == (k, 3)
    assert m.cell_areas.shape == (k,)
    for array in (m.points, m.normals, m.tangents, m.cell_areas):
        assert array.dtype == np.float64
        assert not array.flags.writeable


@pytest.mark.parametrize("name", list(CURVES))
def test_curve_has_points_only(name):
    m = CURVES[name]
    assert m.points.shape == (len(m), 3)
    assert m.normals is None
    assert m.tangents is None
    assert m.cell_areas is None
    assert m.exact_area is None
    assert m.grid_shape is None
    assert m.area_ratio is None


@pytest.mark.parametrize("name", list(SURFACES))
def test_frame_is_orthonormal(name):
    m = SURFACES[name]
    np.testing.assert_allclose(np.linalg.norm(m.normals, axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(m.tangents, axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(np.sum(m.normals * m.tangents, axis=1), 0.0, atol=1e-12)


@pytest.mark.parametrize("name", list(SURFACES))
def test_no_duplicate_points(name):
    m = SURFACES[name]
    assert np.unique(np.round(m.points / 1e-9), axis=0).shape[0] == len(m)


def test_mesh_copies_its_inputs():
    points = np.zeros((2, 3))
    points[1, 0] = 1.0
    m = mesh.Mesh(points)
    points[0, 0] = 5.0
    assert m.points[0, 0] == 0.0
    assert points.flags.writeable


def test_partial_frame_is_refused():
    points = np.zeros((1, 3))
    with pytest.raises(ValueError, match="go together"):
        mesh.Mesh(points, normals=[[0.0, 0.0, 1.0]])


def test_area_on_a_curve_is_refused():
    with pytest.raises(ValueError, match="curve"):
        mesh.Mesh(np.zeros((1, 3)), exact_area=1.0)


@pytest.mark.parametrize(
    ("normals", "tangents", "areas", "match"),
    [
        ([[0.0, 0.0, 2.0]], [[1.0, 0.0, 0.0]], [1.0], "unit"),
        ([[0.0, 0.0, 1.0]], [[0.0, 0.6, 0.8]], [1.0], "perpendicular"),
        ([[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]], [0.0], "positive"),
        ([[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]], [1.0, 1.0], "shape"),
    ],
)
def test_bad_frame_is_refused(normals, tangents, areas, match):
    with pytest.raises(ValueError, match=match):
        mesh.Mesh(np.zeros((1, 3)), normals, tangents, areas)


@pytest.mark.parametrize("points", [np.zeros((0, 3)), np.zeros((3, 2)), np.zeros(3)])
def test_bad_points_are_refused(points):
    with pytest.raises(ValueError):
        mesh.Mesh(points)


def test_grid_shape_must_match():
    with pytest.raises(ValueError, match="grid_shape"):
        mesh.Mesh(np.zeros((6, 3)), grid_shape=(4, 2))


@pytest.mark.parametrize("name", ["circle-hex", "sphere", "cone", "revolution"])
def test_rotation_turns_the_whole_frame(name):
    m = SURFACES[name]
    matrix = mesh.rotation([1.0, 2.0, -0.5], 0.7)
    turned = m.rotated(matrix)
    np.testing.assert_allclose(turned.points, m.points @ matrix.T, atol=1e-15)
    np.testing.assert_allclose(turned.normals, m.normals @ matrix.T, atol=1e-15)
    np.testing.assert_allclose(turned.tangents, m.tangents @ matrix.T, atol=1e-15)
    np.testing.assert_array_equal(turned.cell_areas, m.cell_areas)
    assert turned.exact_area == m.exact_area


def test_rotation_of_a_curve_moves_points_only():
    m = CURVES["arc"]
    turned = m.rotated(mesh.rotation([0.0, 0.0, 1.0], np.pi / 2))
    np.testing.assert_allclose(turned.points[:, 1], m.points[:, 0], atol=1e-15)
    assert turned.normals is None


def test_scaling_is_not_a_rotation():
    with pytest.raises(ValueError, match="orthogonal"):
        SURFACES["sphere"].rotated(2.0 * np.eye(3))


def test_translation_moves_points_not_directions():
    m = SURFACES["cap"]
    moved = m.translated([1.0, -2.0, 3.0])
    np.testing.assert_allclose(
        moved.points - m.points, np.tile([1.0, -2.0, 3.0], (len(m), 1))
    )
    np.testing.assert_array_equal(moved.normals, m.normals)
    with pytest.raises(ValueError):
        m.translated([1.0, 2.0])


def test_rotation_matrix():
    matrix = mesh.rotation([0.0, 0.0, 2.0], np.pi / 2)
    np.testing.assert_allclose(matrix @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-15)
    with pytest.raises(ValueError):
        mesh.rotation([0.0, 0.0, 0.0], 1.0)


# --------------------------------------------------------------------------
# placement
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("axis", "u", "v"),
    [
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, 0, -1), (1, 0, 0), (0, -1, 0)),
    ],
)
def test_coordinate_planes_have_natural_axes(axis, u, v):
    m = mesh.rectangle(4.0, 2.0, 1.0, 1.0, axis=axis)
    grid = m.points.reshape(*m.grid_shape, 3)
    np.testing.assert_array_equal(grid[1, 0] - grid[0, 0], u)
    np.testing.assert_array_equal(grid[0, 1] - grid[0, 0], v)
    np.testing.assert_array_equal(m.normals, np.broadcast_to(axis, (len(m), 3)))


@pytest.mark.parametrize("axis", [(0, 0, 1), (0, 0, -1), (1, 0, 0), (0, -1, 0)])
def test_frame_is_exact_on_coordinate_axes(axis):
    frame = _frame(axis)
    if frame is not None:
        assert set(np.unique(frame)) <= {-1.0, 0.0, 1.0}


@pytest.mark.parametrize("axis", [(1.0, 2.0, 3.0), (1.0, 1e-8, 0.0), (-0.3, 0.1, -0.9)])
def test_frame_is_a_rotation(axis):
    frame = _frame(axis)
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(frame) == pytest.approx(1.0)
    np.testing.assert_allclose(frame[:, 2], np.asarray(axis) / np.linalg.norm(axis))


def test_center_and_axis_place_a_disc():
    axis = np.array([1.0, -2.0, 0.5])
    center = np.array([0.1, 0.2, -0.3])
    m = mesh.circle(5e-3, 1e-3, center=center, axis=axis)
    unit = axis / np.linalg.norm(axis)
    np.testing.assert_allclose(m.normals, np.broadcast_to(unit, (len(m), 3)))
    np.testing.assert_allclose((m.points - center) @ unit, 0.0, atol=1e-15)
    assert np.linalg.norm(m.points - center, axis=1).max() <= 5e-3 * (1 + 1e-12)


@pytest.mark.parametrize("bad", [(0.0, 0.0, 0.0), (1.0, 0.0)])
def test_bad_axis_or_center_is_refused(bad):
    with pytest.raises(ValueError):
        mesh.circle(5e-3, 1e-3, axis=bad)
    with pytest.raises(ValueError):
        mesh.circle(5e-3, 1e-3, center=bad[:2])


# --------------------------------------------------------------------------
# the tangent rule
# --------------------------------------------------------------------------


def azimuthal_about(points, center, axis):
    """Unit azimuthal vectors about a line, and which nodes are off it."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    radial = points - center
    radial = radial - np.outer(radial @ axis, axis)
    rho = np.linalg.norm(radial, axis=1)
    off = rho > 1e-9 * rho.max()
    phi = np.zeros_like(points)
    phi[off] = np.cross(axis, radial[off]) / rho[off, None]
    return phi, off


@pytest.mark.parametrize("name", list(SURFACES))
def test_tangent_is_azimuthal(name):
    m = SURFACES[name]
    phi, off = azimuthal_about(m.points, np.zeros(3), (0.0, 0.0, 1.0))
    np.testing.assert_allclose(m.tangents[off], phi[off], atol=1e-12)
    np.testing.assert_array_equal(
        m.tangents[~off], np.tile([1.0, 0.0, 0.0], (np.sum(~off), 1))
    )


def test_tangent_follows_the_placement():
    center, axis = np.array([1.0, 2.0, 3.0]), np.array([0.2, -1.0, 0.4])
    m = mesh.sphere(5e-3, 1e-3, np.radians(70), center=center, axis=axis)
    phi, off = azimuthal_about(m.points, center, axis)
    assert off.all()
    np.testing.assert_allclose(m.tangents, phi, atol=1e-12)


def test_node_on_the_axis_gets_the_first_in_plane_axis():
    m = mesh.circle(5e-3, 1e-3, axis=(1.0, 0.0, 0.0))
    on_axis = np.linalg.norm(m.points, axis=1) == 0.0
    assert on_axis.sum() == 1
    np.testing.assert_array_equal(m.tangents[on_axis], [[0.0, 1.0, 0.0]])


# --------------------------------------------------------------------------
# circle
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pitch", PITCHES)
@pytest.mark.parametrize("lattice", ["ring", "vogel"])
def test_ring_and_vogel_lose_no_area(pitch, lattice):
    m = mesh.circle(0.02, pitch, lattice=lattice)
    assert m.area_ratio == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(m.cell_areas, m.cell_areas[0])
    assert m.cell_areas[0] == pytest.approx(hex_area(pitch), rel=0.03)


@pytest.mark.parametrize("pitch", PITCHES)
@pytest.mark.parametrize("lattice", ["hex", "rect"])
def test_cut_lattices_keep_their_cell(pitch, lattice):
    m = mesh.circle(0.02, pitch, lattice=lattice)
    cell = hex_area(pitch) if lattice == "hex" else pitch**2
    np.testing.assert_array_equal(m.cell_areas, cell)
    assert m.area_ratio == pytest.approx(1.0, abs=0.05)
    assert np.linalg.norm(m.points, axis=1).max() <= 0.02 * (1 + 1e-9)


def ring_radii(m):
    """Ring radii of a ring disc, and the node count of each ring."""
    radius = np.linalg.norm(m.points, axis=1)
    _, ring, counts = np.unique(
        np.round(radius, 12), return_inverse=True, return_counts=True
    )
    return np.bincount(ring, weights=radius) / counts, counts


@pytest.mark.parametrize("pitch", PITCHES)
def test_ring_nodes_halve_equal_area_bands(pitch):
    radius = 0.02
    m = mesh.circle(radius, pitch)
    rings, counts = ring_radii(m)
    n = len(m)
    assert rings[0] == 0.0 and counts[0] == 1
    before = np.concatenate([[0], np.cumsum(counts)[:-1]])
    expected = radius * np.sqrt((before[1:] + 0.5 * counts[1:]) / n)
    np.testing.assert_allclose(rings[1:], expected, rtol=1e-12)


@pytest.mark.parametrize("pitch", PITCHES)
def test_ring_disc_is_mirror_symmetric(pitch):
    m = mesh.circle(0.02, pitch)
    key = np.round(m.points / pitch, 9)
    mirrored = key * [1.0, -1.0, 1.0]
    assert {tuple(row) for row in key} == {tuple(row) for row in mirrored}


@pytest.mark.parametrize("pitch", PITCHES)
def test_ring_and_vogel_counts_agree(pitch):
    ring = mesh.circle(0.02, pitch)
    vogel = mesh.circle(0.02, pitch, lattice="vogel")
    assert abs(len(ring) - len(vogel)) <= 3


def test_vogel_has_no_center_node():
    m = mesh.circle(0.02, 1e-3, lattice="vogel")
    assert np.linalg.norm(m.points, axis=1).min() > 0.0


@pytest.mark.parametrize(
    "kwargs", [{"lattice": "spiral"}, {"pitch": 0.0}, {"radius": -1}]
)
def test_circle_refuses_bad_input(kwargs):
    arguments = {"radius": 0.02, "pitch": 1e-3} | kwargs
    with pytest.raises(ValueError):
        mesh.circle(**arguments)


# --------------------------------------------------------------------------
# rectangles and points
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height", "du", "dv"), [(1.0, 1.0, 0.1, 0.1), (2.0, 0.5, 0.25, 0.05)]
)
def test_rectangle_is_a_grid(width, height, du, dv):
    m = mesh.rectangle(width, height, du, dv)
    n_u = 2 * int(np.floor(0.5 * width / du + 1e-9)) + 1
    n_v = 2 * int(np.floor(0.5 * height / dv + 1e-9)) + 1
    assert m.grid_shape == (n_u, n_v)
    grid = m.points.reshape(n_u, n_v, 3)
    np.testing.assert_allclose(np.diff(grid[:, 0, 0]), du)
    np.testing.assert_allclose(np.diff(grid[0, :, 1]), dv)
    assert np.abs(m.points[:, 0]).max() <= 0.5 * width * (1 + 1e-9)
    assert np.abs(m.points[:, 1]).max() <= 0.5 * height * (1 + 1e-9)
    np.testing.assert_array_equal(m.cell_areas, du * dv)
    assert m.exact_area == width * height


def test_hex_rectangle_is_hexagonal_and_inside():
    m = mesh.hex_rectangle(0.04, 0.02, 1e-3)
    assert m.grid_shape is None
    assert nearest_neighbour_distance(m.points) == pytest.approx(1e-3)
    assert np.abs(m.points[:, 0]).max() <= 0.02 * (1 + 1e-9)
    assert np.abs(m.points[:, 1]).max() <= 0.01 * (1 + 1e-9)
    assert np.any(np.all(m.points == 0.0, axis=1))


@pytest.mark.parametrize("builder", [mesh.rectangle, mesh.hex_rectangle])
def test_rectangles_refuse_non_positive_sizes(builder):
    arguments = (0.0, 1.0, 0.1, 0.1) if builder is mesh.rectangle else (0.0, 1.0, 0.1)
    with pytest.raises(ValueError):
        builder(*arguments)


def test_plane_from_points_builds_the_frame():
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [-1.0, -1.0]])
    m = mesh.plane_from_points(uv, [1.0, 2.0, 3.0, 4.0], axis=(0, -1, 0))
    np.testing.assert_array_equal(m.points[:, [0, 2]], uv)
    np.testing.assert_array_equal(m.normals, np.tile([0.0, -1.0, 0.0], (4, 1)))
    np.testing.assert_array_equal(m.cell_areas, [1.0, 2.0, 3.0, 4.0])
    assert m.exact_area is None and m.area_ratio is None


def test_plane_from_points_takes_a_scalar_area_and_a_grid():
    u, v = np.meshgrid(np.arange(3.0), np.arange(2.0), indexing="ij")
    uv = np.column_stack([u.ravel(), v.ravel()])
    m = mesh.plane_from_points(uv, 0.5, grid_shape=(3, 2))
    np.testing.assert_array_equal(m.cell_areas, 0.5)
    np.testing.assert_array_equal(m.points.reshape(3, 2, 3)[:, 0, 0], [0.0, 1.0, 2.0])


@pytest.mark.parametrize(
    ("uv", "areas"), [(np.zeros((3, 3)), 1.0), (np.zeros((3, 2)), [1.0, 1.0])]
)
def test_plane_from_points_refuses_bad_shapes(uv, areas):
    with pytest.raises(ValueError):
        mesh.plane_from_points(uv, areas)


# --------------------------------------------------------------------------
# sphere
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pitch", PITCHES)
@pytest.mark.parametrize(
    ("half", "inner"), [(np.pi, 0.0), (np.radians(60), 0.0), (np.radians(60), 0.3)]
)
def test_sphere_loses_no_area(pitch, half, inner):
    radius = 0.02
    m = mesh.sphere(radius, pitch, half, inner_angle=inner)
    area = 2 * np.pi * radius**2 * (np.cos(inner) - np.cos(half))
    assert m.exact_area == pytest.approx(area, rel=1e-14)
    assert m.area_ratio == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(np.linalg.norm(m.points, axis=1), radius, rtol=1e-14)
    polar = np.arccos(np.clip(m.points[:, 2] / radius, -1, 1))
    assert polar.min() > inner and polar.max() < half


def test_sphere_bands_hold_one_node_each():
    m = mesh.sphere(1.0, 0.1, np.radians(80), inner_angle=np.radians(10))
    z = np.sort(m.points[:, 2])[::-1]
    n = len(m)
    top, bottom = np.cos(np.radians(10)), np.cos(np.radians(80))
    expected = top - (top - bottom) * (np.arange(n) + 0.5) / n
    np.testing.assert_allclose(z, expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("half", "inner", "default_sign"),
    [
        (np.pi, 0.0, 1.0),  # closed: outwards
        (np.radians(180), 0.0, 1.0),  # closed, written in degrees
        (1.0, 0.0, -1.0),  # cap: towards the center
        (2.5, 1.0, -1.0),  # zone
        (np.pi, 1.0, -1.0),  # sphere with a hole: open
    ],
)
def test_sphere_orientation(half, inner, default_sign):
    center = np.array([0.0, 0.0, 0.1])
    for concave, sign in ((None, default_sign), (True, -1.0), (False, 1.0)):
        m = mesh.sphere(
            0.02, 2e-3, half, inner_angle=inner, center=center, concave=concave
        )
        radial = (m.points - center) / 0.02
        np.testing.assert_allclose(m.normals, sign * radial, atol=1e-14)
    omitted = mesh.sphere(0.02, 2e-3, half, inner_angle=inner, center=center)
    radial = (omitted.points - center) / 0.02
    np.testing.assert_allclose(omitted.normals, default_sign * radial, atol=1e-14)


@pytest.mark.parametrize(
    ("half", "inner"), [(0.0, 0.0), (1.0, 1.0), (4.0, 0.0), (1.0, -0.1)]
)
def test_sphere_refuses_bad_angles(half, inner):
    with pytest.raises(ValueError):
        mesh.sphere(0.02, 1e-3, half, inner_angle=inner)


# --------------------------------------------------------------------------
# cone and revolution
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pitch", PITCHES)
@pytest.mark.parametrize("top", [0.0, 4e-3])
def test_cone_nodes_lie_on_the_cone(pitch, top):
    radius, height = 0.01, 0.02
    m = mesh.cone(radius, height, pitch, top_radius=top)
    rho = np.hypot(m.points[:, 0], m.points[:, 1])
    expected_z = height * (radius - rho) / (radius - top)
    np.testing.assert_allclose(m.points[:, 2], expected_z, atol=1e-12)
    assert m.area_ratio == pytest.approx(1.0, abs=1e-14)
    slant = np.hypot(height, radius - top)
    assert m.exact_area == pytest.approx(np.pi * (radius + top) * slant, rel=1e-14)
    assert rho.min() > top


@pytest.mark.parametrize("pitch", PITCHES)
def test_full_cone_has_no_tip_node(pitch):
    m = mesh.cone(0.01, 0.02, pitch)
    rho = np.round(np.hypot(m.points[:, 0], m.points[:, 1]), 12)
    assert rho.min() > 0.0
    assert np.sum(rho == rho.min()) >= 3


def test_cone_is_concave_by_default():
    radius, height = 0.01, 0.02
    m = mesh.cone(radius, height, 1e-3)
    outer = mesh.cone(radius, height, 1e-3, concave=False)
    beta = np.arctan2(radius, height)
    radial = m.points[:, :2] / np.linalg.norm(m.points[:, :2], axis=1, keepdims=True)
    np.testing.assert_allclose(m.normals[:, :2], -np.cos(beta) * radial, atol=1e-12)
    np.testing.assert_allclose(m.normals[:, 2], -np.sin(beta), atol=1e-12)
    np.testing.assert_allclose(outer.normals, -m.normals)


@pytest.mark.parametrize("top", [0.01, 0.02, -1e-3])
def test_cone_refuses_bad_radii(top):
    with pytest.raises(ValueError):
        mesh.cone(0.01, 0.02, 1e-3, top_radius=top)


def straight_profile(radius, height, top):
    drop = radius - top
    return mesh.Profile(
        rho=lambda t: top + drop * t,
        z=lambda t: height * (1.0 - t),
        drho=lambda t: np.full_like(t, drop),
        dz=lambda t: np.full_like(t, -height),
        t_range=(0.0, 1.0),
    )


@pytest.mark.parametrize("top", [0.0, 4e-3])
def test_cone_is_a_surface_of_revolution(top):
    cone = mesh.cone(0.01, 0.02, 1e-3, top_radius=top, concave=False)
    revolved = mesh.surface_of_revolution(straight_profile(0.01, 0.02, top), 1e-3)
    np.testing.assert_allclose(revolved.points, cone.points, atol=1e-15)
    np.testing.assert_allclose(revolved.normals, cone.normals, atol=1e-15)
    assert revolved.exact_area == pytest.approx(cone.exact_area, rel=1e-12)


def test_cylinder_by_revolution():
    radius, height = 5e-3, 0.02
    profile = mesh.Profile(
        rho=lambda t: np.full_like(t, radius),
        z=lambda t: height * (1.0 - t),
        drho=np.zeros_like,
        dz=lambda t: np.full_like(t, -height),
        t_range=(0.0, 1.0),
    )
    m = mesh.surface_of_revolution(profile, 1e-3)
    np.testing.assert_allclose(np.hypot(m.points[:, 0], m.points[:, 1]), radius)
    np.testing.assert_allclose(m.normals[:, :2], m.points[:, :2] / radius, atol=1e-12)
    assert m.exact_area == pytest.approx(2 * np.pi * radius * height, rel=1e-12)


def test_smooth_pole_gets_one_node_with_the_axis_as_normal():
    radius = 0.01
    profile = mesh.Profile(
        rho=lambda t: radius * np.sin(t),
        z=lambda t: radius * np.cos(t),
        drho=lambda t: radius * np.cos(t),
        dz=lambda t: -radius * np.sin(t),
        t_range=(0.0, np.pi / 3),
    )
    m = mesh.surface_of_revolution(profile, 1e-3)
    on_axis = np.hypot(m.points[:, 0], m.points[:, 1]) == 0.0
    assert on_axis.sum() == 1
    np.testing.assert_allclose(m.normals[on_axis], [[0.0, 0.0, 1.0]], atol=1e-15)
    np.testing.assert_array_equal(m.tangents[on_axis], [[1.0, 0.0, 0.0]])
    cap = 2 * np.pi * radius**2 * (1 - np.cos(np.pi / 3))
    assert m.exact_area == pytest.approx(cap, rel=1e-8)
    np.testing.assert_allclose(np.linalg.norm(m.points, axis=1), radius, rtol=1e-12)
    np.testing.assert_allclose(m.normals, m.points / radius, atol=1e-12)


def test_revolution_outward_flag_reverses_normals():
    profile = straight_profile(0.01, 0.02, 0.0)
    out = mesh.surface_of_revolution(profile, 1e-3)
    inward = mesh.surface_of_revolution(profile, 1e-3, outward=False)
    np.testing.assert_allclose(inward.normals, -out.normals)


def test_profile_crossing_the_axis_is_refused():
    profile = mesh.Profile(
        rho=lambda t: t - 0.5,
        z=lambda t: -t,
        drho=np.ones_like,
        dz=lambda t: -np.ones_like(t),
        t_range=(0.0, 1.0),
    )
    with pytest.raises(ValueError, match="crosses"):
        mesh.surface_of_revolution(profile, 0.1)


def test_profile_without_a_range_is_refused():
    profile = straight_profile(0.01, 0.02, 0.0)
    bare = mesh.Profile(profile.rho, profile.z, profile.drho, profile.dz)
    with pytest.raises(ValueError, match="t_range"):
        mesh.surface_of_revolution(bare, 1e-3)


def test_profile_from_two_points_is_a_cone():
    profile = mesh.profile_from_points([0.0, 0.01], [0.02, 0.0])
    revolved = mesh.surface_of_revolution(profile, 1e-3, outward=False)
    cone = mesh.cone(0.01, 0.02, 1e-3)
    np.testing.assert_allclose(revolved.points, cone.points, atol=1e-12)
    np.testing.assert_allclose(revolved.normals, cone.normals, atol=1e-12)


# --------------------------------------------------------------------------
# curves
# --------------------------------------------------------------------------


@pytest.mark.parametrize("spacing", [0.1, 0.3, 0.07])
def test_line_includes_both_ends_and_bounds_the_step(spacing):
    m = mesh.line([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], spacing)
    np.testing.assert_array_equal(m.points[[0, -1], 2], [0.0, 1.0])
    assert np.diff(m.points[:, 2]).max() <= spacing * (1 + 1e-12)


def test_arc_lies_in_the_xz_plane():
    center = np.array([0.1, 0.2, 0.3])
    m = mesh.arc(center, 0.5, 0.0, np.pi / 2, 0.01)
    np.testing.assert_allclose(np.linalg.norm(m.points - center, axis=1), 0.5)
    np.testing.assert_allclose(m.points[:, 1], 0.2)
    np.testing.assert_allclose(m.points[-1], center + [0.0, 0.0, 0.5], atol=1e-15)


@pytest.mark.parametrize("spacing", [0.0, -0.1])
def test_curves_refuse_non_positive_spacing(spacing):
    with pytest.raises(ValueError):
        mesh.line([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], spacing)
    with pytest.raises(ValueError):
        mesh.arc([0.0, 0.0, 0.0], 1.0, 0.0, 1.0, spacing)


def test_curve_from_points_keeps_the_order():
    points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    np.testing.assert_array_equal(mesh.curve_from_points(points).points, points)
    with pytest.raises(ValueError):
        mesh.curve_from_points([[0.0, 0.0]])


# --------------------------------------------------------------------------
# the lattice tag
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (lambda: mesh.circle(5e-3, 1e-3), "ring"),
        (lambda: mesh.circle(5e-3, 1e-3, lattice="vogel"), "vogel"),
        (lambda: mesh.circle(5e-3, 1e-3, lattice="hex"), "hex"),
        (lambda: mesh.circle(5e-3, 1e-3, lattice="rect"), "rect"),
        (lambda: mesh.rectangle(1e-2, 1e-2, 1e-3, 1e-3), "rect"),
        (lambda: mesh.hex_rectangle(1e-2, 1e-2, 1e-3), "hex"),
        (lambda: mesh.sphere(5e-3, 1e-3), "fibonacci"),
        (lambda: mesh.cone(5e-3, 5e-3, 1e-3), "ring"),
        (lambda: mesh.line([0, 0, 0], [0, 0, 1e-2], 1e-3), None),
    ],
    ids=[
        "circle",
        "vogel",
        "hex",
        "rect",
        "rectangle",
        "hex_rectangle",
        "sphere",
        "cone",
        "line",
    ],
)
def test_each_constructor_tags_its_lattice(build, expected):
    """And rotated and translated keep it: they go through replace."""
    m = build()
    assert m.lattice == expected
    assert m.rotated(mesh.rotation((1, 0, 0), 0.3)).lattice == expected
    assert m.translated((1e-3, 0, 0)).lattice == expected


def test_a_mesh_built_by_hand_has_no_lattice():
    disc = mesh.circle(5e-3, 1e-3)
    m = mesh.Mesh(disc.points, disc.normals, disc.tangents, disc.cell_areas)
    assert m.lattice is None


def test_an_unknown_lattice_is_refused():
    disc = mesh.circle(5e-3, 1e-3)
    with pytest.raises(ValueError, match="lattice must be one of"):
        mesh.Mesh(
            disc.points, disc.normals, disc.tangents, disc.cell_areas, lattice="square"
        )


def test_a_lattice_on_a_curve_is_refused():
    with pytest.raises(ValueError, match="lattice means nothing on a curve"):
        mesh.Mesh(np.zeros((3, 3)) + np.arange(3)[:, None], lattice="hex")
