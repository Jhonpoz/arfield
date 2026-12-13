"""Unit tests for arfield.source.

Source holds derived state, so most of these tests are about that state
staying true to the surface that produced it.
"""

import numpy as np
import pytest

from arfield import mesh
from arfield.source import Source, lattice_factor, tangent_displacement

RADIUS = 4.95e-3
PITCH = 8.575e-3 / 20.0


def disc():
    return mesh.circle(RADIUS, PITCH, lattice="hex")


def make_layer(**kwargs):
    m = disc()
    return Source(m.points, m.normals, m.tangents, m.cell_areas[0], **kwargs)


def r_cell(cell_area):
    """Radius of the disc of equal area: r_c in notacion.md, section 2."""
    return np.sqrt(cell_area / np.pi)


def no_third_component(offset, layer, along_normal, along_tangent):
    """True when the offset lies in the plane the normal and tangent span.

    Both derived arrays are built from those two directions alone, so any
    residue is a component nobody put there on purpose.
    """
    residue = (
        offset
        - along_normal[:, None] * layer.normals
        - along_tangent[:, None] * layer.tangents
    )
    return np.max(np.abs(residue)) < 1e-18


# --------------------------------------------------------------------------
# the retreat geometry
# --------------------------------------------------------------------------


def test_source_takes_plain_arrays_from_a_mesh():
    """Source must not depend on mesh; it takes arrays, not a Mesh."""
    m = disc()
    made = Source(m.points, m.normals, m.tangents, m.cell_areas)
    assert made.points.shape[0] == len(m)
    assert made.points == pytest.approx(m.points)


@pytest.mark.parametrize("alpha", [0.15, 0.25, 0.35])
def test_normal_offset_is_exact(alpha):
    """The retreat is rs along the normal, and nothing else.

    Since ADR 0007 the retreat is all ``positions`` carries: the tangential
    part of the geometry moved to ``collocation``. The two are checked apart
    because they answer different questions. How far the source sits behind
    the surface is what alpha means; how far the collocation point slides
    across the cell is a quadrature result.
    """
    layer = make_layer(alpha=alpha)
    offset = layer.positions - layer.points
    along_normal = np.sum(offset * layer.normals, axis=1)
    along_tangent = np.sum(offset * layer.tangents, axis=1)

    assert along_normal == pytest.approx(-alpha * np.sqrt(layer.cell_area))
    assert along_tangent == pytest.approx(0.0, abs=1e-18)
    assert no_third_component(offset, layer, along_normal, along_tangent)


@pytest.mark.parametrize("alpha", [0.15, 0.25, 0.35])
def test_collocation_slides_by_xi_and_stays_in_the_surface(alpha):
    """The collocation offset is xi along the tangent, with no normal part.

    A normal component here would lift the boundary condition off the
    surface, which is the one place v_n = v_0 means anything. Nothing raises
    if it does: the solver would impose the velocity of the fluid a fraction
    of a cell away from the piston and return a plausible field.
    """
    layer = make_layer(alpha=alpha)
    offset = layer.collocation - layer.points

    along_normal = np.sum(offset * layer.normals, axis=1)
    along_tangent = np.sum(offset * layer.tangents, axis=1)

    assert along_tangent == pytest.approx(float(layer.xi))
    assert along_normal == pytest.approx(0.0, abs=1e-18)
    assert no_third_component(offset, layer, along_normal, along_tangent)


def test_self_separation_survived_the_split():
    """Source to its own collocation point is sqrt(rs**2 + xi**2), as before.

    ADR 0007 moved xi from the sources to the collocation points, which flips
    the sign of the tangential term in the separation vector. ADR 0004 says a
    reversed tangent is as valid as the original, so the distance must come
    out unchanged -- and with it the diagonal of the influence matrix, and
    with it every Milestone 1 result obtained before the change. If this
    fails, the split was not the re-election of tangent it was argued to be.
    """
    layer = make_layer()
    separation = np.linalg.norm(layer.collocation - layer.positions, axis=1)
    expected = np.hypot(float(layer.rs), float(layer.xi))
    assert separation == pytest.approx(expected)


def test_the_source_cloud_is_not_shifted_across_the_surface():
    """Why xi moves the collocation points and not the sources.

    With a uniform tangent -- every flat surface here -- adding xi to the
    positions translates the whole cloud rigidly in the plane. The aperture
    is where the sources are, so the disc being simulated would sit off to
    one side of the disc that was asked for, and an on-axis curve would not
    be on its axis. The centroid offset must be pure retreat.
    """
    layer = make_layer()
    shift = layer.positions.mean(axis=0) - layer.points.mean(axis=0)
    assert np.dot(shift, layer.normals[0]) == pytest.approx(-float(layer.rs))
    assert np.dot(shift, layer.tangents[0]) == pytest.approx(0.0, abs=1e-18)


def test_points_are_kept_exactly_as_supplied():
    """Nothing downstream reads points; this is what it is kept for.

    It is the only reference the two derived arrays can be measured against,
    and the quadrature offset is the part of this package that most needs an
    independent check. A points that drifted would make both invariants above
    self-consistent and wrong.
    """
    m = disc()
    layer = Source(m.points, m.normals, m.tangents, m.cell_areas)
    assert np.array_equal(layer.points, m.points)


def test_sources_sit_behind_the_surface():
    """Behind means opposite the outward normal, for every source."""
    layer = make_layer()
    behind = np.sum((layer.positions - layer.points) * layer.normals, axis=1)
    assert np.all(behind < 0.0)


def test_scalar_and_per_node_cell_area_agree():
    m = disc()
    scalar = Source(m.points, m.normals, m.tangents, m.cell_areas[0])
    per_node = Source(m.points, m.normals, m.tangents, np.full(len(m), m.cell_areas[0]))
    assert per_node.rs.shape == (len(m),)
    assert per_node.xi.shape == (len(m),)
    assert per_node.positions == pytest.approx(scalar.positions)
    assert per_node.collocation == pytest.approx(scalar.collocation)


def test_alpha_zero_puts_sources_on_the_surface():
    """Allowed on purpose: usable to evaluate a field, not to solve for one.

    Both offsets vanish -- rs because it is proportional to alpha, xi because
    a source sitting on the surface has nothing to correct for. The division
    by rs warns on the way, which is why the filter is local to this test and
    not global: everywhere else that warning means a bug.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        layer = make_layer(alpha=0.0)
    assert float(layer.rs) == 0.0
    assert float(layer.xi) == 0.0
    assert layer.positions == pytest.approx(layer.points)
    assert layer.collocation == pytest.approx(layer.points)


def test_alpha_is_stored():
    """A layer must be able to say which value produced it."""
    assert make_layer(alpha=0.3).alpha == 0.3


# --------------------------------------------------------------------------
# the one-point quadrature
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [(0.1, 0.4410), (0.25, 0.5668), (0.5, 0.6445), (0.8, 0.6768)],
)
def test_offset_matches_the_table_in_hallazgos(alpha, expected):
    """xi / r_c against the closed form, HALLAZGOS_hito1.md section 2.

    The 0.677 at alpha = 0.8 is the value quoted there; the other three pin
    the curve either side of it, so a sign slip or a swapped exponent cannot
    pass by matching one point.
    """
    cell_area = 1.0
    xi = tangent_displacement(alpha * np.sqrt(cell_area), cell_area)
    assert float(xi) / r_cell(cell_area) == pytest.approx(expected, abs=5e-4)


def test_offset_satisfies_the_equation_it_solves():
    """(xi**2 + rs**2)**1.5 == B, against the definition rather than a number.

    This catches an algebra slip in the rearrangement even if the tabulated
    values above were wrong in the same way.
    """
    cell_area, alpha = 3.7e-6, 0.25
    rs = alpha * np.sqrt(cell_area)
    xi = float(tangent_displacement(rs, cell_area))

    r_c = r_cell(cell_area)
    big_r = np.sqrt(r_c**2 + rs**2)
    b = r_c**2 / (2.0 * (1.0 / rs - 1.0 / big_r))
    assert (xi**2 + rs**2) ** 1.5 == pytest.approx(b)


def test_offset_scales_with_the_cell_and_with_nothing_else():
    """xi / r_c depends on alpha alone, over eight orders of magnitude in
    area. A wavelength or a radius leaking into the formula breaks this."""
    alpha = 0.25
    ratios = [
        float(tangent_displacement(alpha * np.sqrt(area), area)) / r_cell(area)
        for area in (1e-8, 1e-6, 1e-4, 1.0)
    ]
    assert ratios == pytest.approx([ratios[0]] * len(ratios))


def test_offset_grows_with_alpha_towards_a_ceiling():
    """Monotonic, and it saturates. A deeper source spreads its own term more
    evenly over the cell, so the representative point stops moving out."""
    alphas = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
    ratios = np.array(
        [float(tangent_displacement(a, 1.0)) / r_cell(1.0) for a in alphas]
    )
    assert np.all(np.diff(ratios) > 0.0)
    assert ratios[-1] < 0.71


def test_offset_broadcasts_like_its_inputs():
    """Scalar in, zero-dimensional out; per-node in, per-node out. Source
    relies on this to index it with [..., None] in either case."""
    assert np.ndim(tangent_displacement(0.25, 1.0)) == 0
    per_node = tangent_displacement(np.full(4, 0.25), np.full(4, 1.0))
    assert per_node.shape == (4,)
    assert per_node == pytest.approx(float(tangent_displacement(0.25, 1.0)))


# --------------------------------------------------------------------------
# the invariant
# --------------------------------------------------------------------------


def test_a_sweep_is_a_loop_over_constructions():
    """No sweep helper: the script builds one layer per alpha."""
    m = disc()
    layers = [
        Source(m.points, m.normals, m.tangents, m.cell_areas[0], alpha=a)
        for a in (0.15, 0.35)
    ]
    assert float(layers[1].rs) == pytest.approx(0.35 / 0.15 * float(layers[0].rs))
    assert layers[0].points == pytest.approx(layers[1].points)


def test_rebinding_a_field_is_refused():
    """The failure this catches: sources radiating from the old surface."""
    layer = make_layer()
    with pytest.raises(Exception):  # noqa: B017  FrozenInstanceError
        layer.points = np.zeros_like(layer.points)


def test_construction_does_not_touch_the_caller_arrays():
    """Source copies its inputs; it does not adopt them.

    This is the freeze of ADR 0003 seen from outside. Copying was implicit
    while the arrays went through np.array, and was briefly lost to
    np.ascontiguousarray, which returns its argument unchanged when the
    layout already conforms: constructing a Source then cleared the
    writeable flag on somebody else's array and shared its memory, so a
    caller who set the flag back could write into a frozen object. Passing
    arrays built by hand is the supported case, so it is the case to test.
    """
    m = disc()
    points = np.array(m.points)
    normals = np.array(m.normals)
    tangents = np.array(m.tangents)

    layer = Source(points, normals, tangents, m.cell_areas)

    assert points.flags.writeable
    assert normals.flags.writeable
    assert tangents.flags.writeable
    assert not np.shares_memory(layer.points, points)
    assert not np.shares_memory(layer.normals, normals)
    assert not np.shares_memory(layer.tangents, tangents)


@pytest.mark.parametrize(
    "name", ["points", "normals", "tangents", "positions", "collocation"]
)
def test_stored_arrays_are_c_contiguous(name):
    """Uniform layout, so no consumer has to ask which array came in bent.

    Mesh.normals is a stride-zero broadcast view, and np.array defaults to
    order='K', which preserves the layout of whatever it is given -- so
    normals and tangents used to land Fortran-contiguous while their
    neighbors were C. It costs no measurable time either way; what it costs
    is a surprise the day these arrays reach numba or a raw buffer.
    """
    assert getattr(make_layer(), name).flags.c_contiguous


@pytest.mark.parametrize(
    "name",
    [
        "points",
        "normals",
        "tangents",
        "cell_area",
        "rs",
        "xi",
        "positions",
        "collocation",
    ],
)
def test_arrays_are_read_only(name):
    """Derived arrays too: writing into positions desyncs it from points."""
    array = getattr(make_layer(), name)
    assert not array.flags.writeable


def test_a_curve_cannot_be_a_source_layer():
    """A curve has no normals, tangents or areas; NaN must not slip through."""
    curve = mesh.line([0.0, 0.0, 0.0], [0.0, 0.0, 1e-2], 1e-3)
    with pytest.raises(ValueError, match="cannot radiate"):
        Source(curve.points, curve.normals, curve.tangents, curve.cell_areas)


# --------------------------------------------------------------------------
# the lattice factor of xi
# --------------------------------------------------------------------------


def test_default_factor_leaves_every_array_as_the_one_source_rule():
    """Bit for bit: multiplying by 1.0 is exact, so main's layer is unchanged."""
    m = disc()
    area = m.cell_areas[0]
    layer = Source(m.points, m.normals, m.tangents, area)
    rs = np.asarray(0.25 * np.sqrt(area))
    xi = np.asarray(tangent_displacement(rs, area))
    assert np.array_equal(layer.xi, xi)
    assert np.array_equal(layer.collocation, m.points + xi[..., None] * m.tangents)
    assert np.array_equal(layer.positions, m.points - rs[..., None] * m.normals)
    explicit = Source(m.points, m.normals, m.tangents, area, xi_factor=1.0)
    for name in ("xi", "collocation", "positions"):
        assert np.array_equal(getattr(explicit, name), getattr(layer, name))


def test_a_scalar_factor_scales_xi_and_moves_only_the_collocation():
    plain = make_layer()
    scaled = make_layer(xi_factor=0.9728)
    assert float(scaled.xi) == pytest.approx(0.9728 * float(plain.xi), rel=1e-15)
    assert np.array_equal(scaled.positions, plain.positions)
    assert not np.allclose(scaled.collocation, plain.collocation)


def test_a_factor_per_node_scales_each_node():
    m = disc()
    factor = np.linspace(0.95, 1.0, len(m))
    plain = Source(m.points, m.normals, m.tangents, m.cell_areas)
    scaled = Source(m.points, m.normals, m.tangents, m.cell_areas, xi_factor=factor)
    assert scaled.xi.shape == (len(m),)
    assert scaled.xi == pytest.approx(factor * plain.xi, rel=1e-15)


@pytest.mark.parametrize(
    "factor",
    [np.ones(3), np.ones((1,)), np.ones((2, 2))],
    ids=["wrong length", "length one", "two axes"],
)
def test_a_factor_of_the_wrong_shape_raises(factor):
    with pytest.raises(ValueError, match="xi_factor must be a scalar or shape"):
        make_layer(xi_factor=factor)


@pytest.mark.parametrize("factor", [0.0, -0.97, np.nan, np.inf])
def test_a_factor_that_is_not_positive_and_finite_raises(factor):
    with pytest.raises(ValueError, match="positive and finite"):
        make_layer(xi_factor=factor)


def test_alpha_zero_still_gives_no_offset_with_a_factor():
    """The alpha = 0 contract holds: zero times the factor is zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        layer = make_layer(alpha=0.0, xi_factor=0.97)
    assert float(layer.xi) == 0.0
    assert layer.collocation == pytest.approx(layer.points)


@pytest.mark.parametrize(
    ("alpha", "expected"),
    [
        (0.05, 0.9945),
        (0.10, 0.9892),
        (0.15, 0.9838),
        (0.20, 0.9783),
        (0.25, 0.9728),
        (0.30, 0.9674),
        (0.35, 0.9622),
        (0.40, 0.9571),
        (0.50, 0.9477),
    ],
)
def test_the_hexagonal_factor_is_the_table_of_xi_deduccion(alpha, expected):
    """Section 6.3 of xi_deduccion.pdf, computed independently of this table."""
    assert lattice_factor(alpha, "hex") == pytest.approx(expected, abs=5e-5)


def test_the_factor_is_one_at_alpha_zero_and_falls_with_alpha():
    alphas = np.linspace(0.0, 1.0, 81)
    factors = np.array([lattice_factor(a, "hex") for a in alphas])
    assert factors[0] == 1.0
    assert np.all(np.diff(factors) < 0.0)
    assert factors[-1] == pytest.approx(0.9167, abs=1e-4)


@pytest.mark.parametrize("lattice", ["fibonacci", "vogel"])
def test_fibonacci_and_vogel_take_the_hexagonal_factor(lattice):
    for alpha in (0.1, 0.25, 0.6):
        assert lattice_factor(alpha, lattice) == lattice_factor(alpha, "hex")


@pytest.mark.parametrize("lattice", ["ring", "rect"])
def test_ring_and_rect_are_left_at_one(lattice):
    for alpha in (0.0, 0.25, 1.0, 1.5):
        assert lattice_factor(alpha, lattice) == 1.0


def test_an_unknown_lattice_raises():
    with pytest.raises(ValueError, match="lattice must be one of"):
        lattice_factor(0.25, "square")


@pytest.mark.parametrize("alpha", [-0.01, 1.01, 2.0])
def test_alpha_outside_the_table_raises(alpha):
    with pytest.raises(ValueError, match="pass xi_factor"):
        lattice_factor(alpha, "hex")
