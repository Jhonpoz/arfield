"""Unit tests for arfield.radiator.

`Radiator` adds no physics: it is the sequence every benchmark writes by
hand -- `Source`, assembly, strengths, `Field` -- run once at construction.
So the tests compare it against that sequence, bit for bit, and then pin
the contract a wrapper adds of its own: what it accepts, what it refuses,
and that nothing it holds can change after the strengths were computed.

`Radiator.from_surfaces` adds no physics either: it joins the meshes and
their velocities and calls the constructor. Its tests hold it to the
constructor on the joined mesh, bit for bit, check that the joined system
is the block system of two coupled surfaces, and pin what it refuses and
which surface the message names.
"""

import dataclasses

import numpy as np
import pytest

from arfield import mesh
from arfield.influence import compute_euler_gradn_green_TS
from arfield.medium import Medium
from arfield.radiator import Radiator
from arfield.solver import baffled_strength, solve_strength
from arfield.source import Source, lattice_factor

AIR = Medium(c=343.0, rho=1.2)
KF = 2.0 * np.pi * 40_000.0 / AIR.c
V0 = 0.5 + 0.0j  # m/s
DISC = mesh.circle(5e-3, 2e-3, lattice="vogel")  # 23 cells: fast, and N != 3
TARGETS = np.array([[0.0, 0.0, 0.01], [0.002, 0.0, 0.02]])


def manual_layer(alpha=0.25):
    return Source(
        DISC.points, DISC.normals, DISC.tangents, DISC.cell_areas, alpha=alpha
    )


def test_the_solved_branch_matches_the_manual_pipeline():
    """The sequence of the benchmarks in validation/, to the last bit."""
    layer = manual_layer()
    matrix = compute_euler_gradn_green_TS(
        layer.collocation, layer.normals, layer.positions, KF, AIR.c, AIR.rho
    )
    expected = solve_strength(matrix, np.full(len(DISC), V0, dtype=np.complex128))
    rad = Radiator(DISC, V0, KF, AIR)
    assert np.array_equal(rad.strengths, expected)


def test_the_baffled_branch_matches_baffled_strength():
    layer = manual_layer()
    expected = baffled_strength(V0, layer.cell_areas, KF, AIR.c, AIR.rho)
    rad = Radiator(DISC, V0, KF, AIR, solver="baffled")
    assert np.array_equal(rad.strengths, expected)


def test_the_solver_defaults_to_the_solved_branch():
    default = Radiator(DISC, V0, KF, AIR)
    solved = Radiator(DISC, V0, KF, AIR, solver="solved")
    assert default.solver == "solved"
    assert np.array_equal(default.strengths, solved.strengths)


def test_an_unknown_solver_raises():
    """The old name of the baffled branch included: it is not an alias."""
    for name in ("rayleigh", "Solved", ""):
        with pytest.raises(ValueError, match="solver"):
            Radiator(DISC, V0, KF, AIR, solver=name)


def test_a_scalar_v0_equals_a_uniform_array():
    for solver in ("solved", "baffled"):
        scalar = Radiator(DISC, V0, KF, AIR, solver=solver)
        uniform = Radiator(DISC, np.full(len(DISC), V0), KF, AIR, solver=solver)
        assert np.array_equal(scalar.strengths, uniform.strengths)
        assert np.array_equal(scalar.v0, uniform.v0)


@pytest.mark.parametrize(
    "v0",
    [np.ones(len(DISC) - 1), np.ones(len(DISC) + 1), np.ones((len(DISC) - 1, 2))],
    ids=["one short", "one long", "columns one short"],
)
def test_a_v0_of_the_wrong_length_raises(v0):
    """With the expected shape in the message, not NumPy's broadcast error."""
    with pytest.raises(ValueError, match=rf"\({len(DISC)},\)"):
        Radiator(DISC, v0, KF, AIR)


@pytest.mark.parametrize("solver", ["solved", "baffled"])
@pytest.mark.parametrize("v0", [V0, np.full(len(DISC), V0)], ids=["scalar", "array"])
def test_strengths_are_complex_and_one_per_source(solver, v0):
    """Baffled with a scalar v0 is the case that used to return one number."""
    rad = Radiator(DISC, v0, KF, AIR, solver=solver)
    assert rad.strengths.shape == (len(DISC),)
    assert rad.strengths.dtype == np.complex128
    assert rad.v0.shape == (len(DISC),)
    assert rad.v0.dtype == np.complex128


def test_the_field_radiates_from_the_retreated_layer():
    """From the sources behind the surface, not from the surface points."""
    rad = Radiator(DISC, V0, KF, AIR)
    assert rad.field(TARGETS).sources is rad.source.positions


def test_the_field_shares_kf_and_medium():
    rad = Radiator(DISC, V0, KF, AIR)
    field = rad.field(TARGETS)
    assert field.kf == KF
    assert field.medium is AIR
    assert field.targets is TARGETS


def test_alpha_reaches_the_source():
    rad = Radiator(DISC, V0, KF, AIR, alpha=0.3)
    layer = manual_layer(alpha=0.3)
    assert rad.source.alpha == 0.3
    assert np.array_equal(rad.source.positions, layer.positions)


def test_solver_and_alpha_are_keyword_only():
    """A positional fifth argument would be read as a solver name by accident."""
    with pytest.raises(TypeError):
        Radiator(DISC, V0, KF, AIR, "baffled")  # type: ignore[misc]


@pytest.mark.parametrize(
    "name", ["mesh", "v0", "kf", "medium", "solver", "alpha", "source", "strengths"]
)
def test_the_inputs_cannot_be_reassigned(name):
    """Every derived value was computed from the inputs at construction.

    The derived ones are on the list too: rebinding ``strengths`` would
    leave ``field`` evaluating a radiator that was never solved.
    """
    rad = Radiator(DISC, V0, KF, AIR)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(rad, name, None)


@pytest.mark.parametrize("name", ["v0", "strengths"])
def test_the_arrays_cannot_be_written_in_place(name):
    """Frozen stops rebinding; the writeable flag stops ``rad.v0[0] = 1``."""
    rad = Radiator(DISC, V0, KF, AIR)
    with pytest.raises(ValueError, match="read-only"):
        getattr(rad, name)[0] = 0.0


def test_the_caller_v0_is_not_frozen_or_kept():
    """The radiator freezes its own copy, not the array it was handed."""
    v0 = np.full(len(DISC), V0)
    rad = Radiator(DISC, v0, KF, AIR)
    assert v0.flags.writeable
    assert rad.v0 is not v0


def test_a_curve_is_refused():
    curve = mesh.line([0.0, 0.0, 0.0], [0.0, 0.0, 1e-2], 1e-3)
    with pytest.raises(ValueError, match="cannot radiate"):
        Radiator(curve, V0, KF, AIR)


# --- Radiator.from_surfaces -------------------------------------------------

GAP = 30e-3  # m, about 3.5 wavelengths at 40 kHz in air
TOP = mesh.circle(5e-3, 2e-3, lattice="vogel", center=(0.0, 0.0, GAP), axis=(0, 0, -1))
SMALL = mesh.circle(3e-3, 2e-3, lattice="vogel", center=(0.0, 0.0, GAP))


def joined(*meshes):
    """The joined mesh, built by hand from the public constructor."""
    lattices = {m.lattice for m in meshes}
    return mesh.Mesh(
        np.concatenate([m.points for m in meshes]),
        np.concatenate([m.normals for m in meshes]),
        np.concatenate([m.tangents for m in meshes]),
        np.concatenate([m.cell_areas for m in meshes]),
        lattice=lattices.pop() if len(lattices) == 1 else None,
    )


def phases(n, offset=0.0):
    """One velocity per node, all different, so that a swap would show."""
    return V0 * np.exp(1j * (offset + np.linspace(0.0, np.pi, n)))


@pytest.mark.parametrize("solver", ["solved", "baffled"])
def test_one_surface_is_the_plain_radiator(solver):
    """Called without alpha, so a drift between the two defaults shows here."""
    rad = Radiator.from_surfaces([(DISC, V0)], KF, AIR, solver=solver)
    plain = Radiator(DISC, V0, KF, AIR, solver=solver)
    assert np.array_equal(rad.strengths, plain.strengths)
    assert np.array_equal(rad.v0, plain.v0)
    assert np.array_equal(rad.mesh.points, DISC.points)


def test_alpha_reaches_every_surface():
    rad = Radiator.from_surfaces([(DISC, V0), (TOP, V0)], KF, AIR, alpha=0.1)
    both = joined(DISC, TOP)
    layer = Source(both.points, both.normals, both.tangents, both.cell_areas, alpha=0.1)
    assert rad.source.alpha == 0.1
    assert np.array_equal(rad.source.positions, layer.positions)


@pytest.mark.parametrize("solver", ["solved", "baffled"])
def test_several_surfaces_are_the_radiator_of_the_joined_mesh(solver):
    """Joining by hand and joining through the method give the same bits."""
    v0_disc, v0_top = phases(len(DISC)), phases(len(TOP), offset=1.0)
    rad = Radiator.from_surfaces(
        [(DISC, v0_disc), (TOP, v0_top)], KF, AIR, solver=solver
    )
    by_hand = Radiator(
        joined(DISC, TOP), np.concatenate([v0_disc, v0_top]), KF, AIR, solver=solver
    )
    assert np.array_equal(rad.strengths, by_hand.strengths)
    assert np.array_equal(rad.mesh.points, by_hand.mesh.points)


def test_the_order_follows_the_list():
    """Nodes, velocities and strengths of surface 0 first, then surface 1."""
    v0_disc, v0_top = phases(len(DISC)), phases(len(TOP), offset=1.0)
    rad = Radiator.from_surfaces([(DISC, v0_disc), (TOP, v0_top)], KF, AIR)
    n = len(DISC)
    assert len(rad.mesh) == len(rad.strengths) == n + len(TOP)
    assert np.array_equal(rad.mesh.points[:n], DISC.points)
    assert np.array_equal(rad.mesh.points[n:], TOP.points)
    assert np.array_equal(rad.v0[:n], v0_disc)
    assert np.array_equal(rad.v0[n:], v0_top)


def test_a_scalar_v0_extends_over_its_own_mesh_only():
    """Two meshes of different sizes, one scalar each."""
    assert len(DISC) != len(SMALL)
    rad = Radiator.from_surfaces([(DISC, V0), (SMALL, 2 * V0)], KF, AIR)
    n = len(DISC)
    assert np.all(rad.v0[:n] == V0)
    assert np.all(rad.v0[n:] == 2 * V0)


def test_the_joined_system_is_the_coupled_block_system():
    """[[M00, M01], [M10, M11]] built block by block, as in Placko and Kundu.

    Eq. 2.49 of chapter 2 without the inclusion: each block is the normal
    velocity at the collocation points of one surface due to the sources of
    the other. Not bit for bit: the joined matrix is computed in one call and
    the blocks in four, so the solve sees the same numbers in another layout.
    """
    layers = [
        Source(m.points, m.normals, m.tangents, m.cell_areas) for m in (DISC, TOP)
    ]
    blocks = [
        [
            compute_euler_gradn_green_TS(
                row.collocation, row.normals, col.positions, KF, AIR.c, AIR.rho
            )
            for col in layers
        ]
        for row in layers
    ]
    v0 = np.concatenate([phases(len(DISC)), phases(len(TOP), offset=1.0)])
    expected = solve_strength(np.block(blocks), v0)
    rad = Radiator.from_surfaces(
        [(DISC, v0[: len(DISC)]), (TOP, v0[len(DISC) :])], KF, AIR
    )
    error = np.max(np.abs(rad.strengths - expected)) / np.max(np.abs(expected))
    assert error < 1e-12


def test_the_coupling_fades_as_the_surfaces_move_apart():
    """Coupled against one radiator per surface, for two facing discs.

    Measured on 10 Dec 2026: 26 % apart at 30 mm, 9.0 % at 100 mm, 3.3 % at
    300 mm and 0.98 % at 1 m, about one over the gap. The bounds leave room
    for rounding, not for a different trend.
    """
    differences = []
    for gap in (30e-3, 100e-3, 300e-3, 1.0):
        top = mesh.circle(
            5e-3, 2e-3, lattice="vogel", center=(0, 0, gap), axis=(0, 0, -1)
        )
        coupled = Radiator.from_surfaces([(DISC, V0), (top, V0)], KF, AIR).strengths
        alone = np.concatenate(
            [
                Radiator(DISC, V0, KF, AIR).strengths,
                Radiator(top, V0, KF, AIR).strengths,
            ]
        )
        differences.append(np.linalg.norm(coupled - alone) / np.linalg.norm(alone))
    assert differences[0] > 0.1
    assert np.all(np.diff(differences) < 0.0)
    assert differences[-1] < 0.02


def test_exact_area_is_the_sum_or_none():
    rad = Radiator.from_surfaces([(DISC, V0), (TOP, V0)], KF, AIR)
    assert rad.mesh.exact_area == pytest.approx(DISC.exact_area + TOP.exact_area)
    cloud = mesh.plane_from_points(SMALL.points[:, :2], SMALL.cell_areas)
    assert cloud.exact_area is None
    rad = Radiator.from_surfaces([(DISC, V0), (cloud, V0)], KF, AIR)
    assert rad.mesh.exact_area is None


def test_the_joined_mesh_has_no_grid_shape():
    """Even when every piece has one: the joined points are not one grid."""
    a = mesh.rectangle(4e-3, 4e-3, 2e-3, 2e-3)
    b = mesh.rectangle(4e-3, 4e-3, 2e-3, 2e-3, center=(0, 0, GAP), axis=(0, 0, -1))
    assert a.grid_shape is not None
    rad = Radiator.from_surfaces([(a, V0), (b, V0)], KF, AIR)
    assert rad.mesh.grid_shape is None


def test_an_empty_list_raises():
    with pytest.raises(ValueError, match="empty"):
        Radiator.from_surfaces([], KF, AIR)


def test_a_mesh_that_is_not_a_mesh_names_its_surface():
    with pytest.raises(TypeError, match="surface 1"):
        Radiator.from_surfaces([(DISC, V0), (DISC.points, V0)], KF, AIR)


def test_a_curve_names_its_surface():
    curve = mesh.line([0.0, 0.0, 0.0], [0.0, 0.0, 1e-2], 1e-3)
    with pytest.raises(ValueError, match="surface 1.*cannot radiate"):
        Radiator.from_surfaces([(DISC, V0), (curve, V0)], KF, AIR)


@pytest.mark.parametrize(
    "v0",
    [np.ones(len(TOP) - 1), np.ones(len(TOP) + 1), np.ones((len(TOP) + 1, 2))],
    ids=["one short", "one long", "columns one long"],
)
def test_a_wrong_v0_names_its_surface_and_shape(v0):
    """Surface 1 is the second one: the index is from 0, as in surfaces[1]."""
    with pytest.raises(ValueError, match=rf"surface 1 .*\({len(TOP)},\)"):
        Radiator.from_surfaces([(DISC, V0), (TOP, v0)], KF, AIR)


def test_an_unknown_solver_raises_before_the_surfaces_are_read():
    """A curve in the list would raise too; the solver is checked first."""
    curve = mesh.line([0.0, 0.0, 0.0], [0.0, 0.0, 1e-2], 1e-3)
    with pytest.raises(ValueError, match="solver"):
        Radiator.from_surfaces([(curve, V0)], KF, AIR, solver="rayleigh")


def test_from_surfaces_takes_solver_and_alpha_by_keyword_only():
    with pytest.raises(TypeError):
        Radiator.from_surfaces([(DISC, V0)], KF, AIR, "baffled")  # type: ignore[misc]


# --------------------------------------------------------------------------
# the factor on xi
# --------------------------------------------------------------------------


def test_the_default_factor_is_one_on_every_lattice():
    """Optional: by default the one-source rule, even on a Vogel disc."""
    layer = Source(DISC.points, DISC.normals, DISC.tangents, DISC.cell_areas)
    matrix = compute_euler_gradn_green_TS(
        layer.collocation, layer.normals, layer.positions, KF, AIR.c, AIR.rho
    )
    expected = solve_strength(matrix, np.full(len(DISC), V0, dtype=np.complex128))
    rad = Radiator(DISC, V0, KF, AIR)
    assert rad.xi_factor == 1.0
    assert np.array_equal(rad.strengths, expected)


def test_none_takes_the_factor_of_the_mesh_lattice():
    """Vogel takes the hexagonal factor; the layer shows it in xi."""
    rad = Radiator(DISC, V0, KF, AIR, xi_factor=None)
    plain = Radiator(DISC, V0, KF, AIR)
    assert np.array_equal(
        rad.source.xi, lattice_factor(0.25, "vogel") * plain.source.xi
    )


def test_none_on_a_ring_mesh_or_a_mesh_without_lattice_is_one():
    ring = mesh.circle(5e-3, 2e-3)
    by_hand = mesh.Mesh(ring.points, ring.normals, ring.tangents, ring.cell_areas)
    assert ring.lattice == "ring"
    assert by_hand.lattice is None
    for m in (ring, by_hand):
        auto = Radiator(m, V0, KF, AIR, xi_factor=None)
        one = Radiator(m, V0, KF, AIR)
        assert np.array_equal(auto.strengths, one.strengths)


def test_none_gives_each_surface_the_factor_of_its_own_lattice():
    """Emitter on rings, reflector on a hexagonal lattice, joined."""
    emitter = mesh.circle(5e-3, 2e-3)
    plate = mesh.circle(8e-3, 2e-3, lattice="hex", center=(0, 0, GAP), axis=(0, 0, -1))
    surfaces = [(emitter, V0), (plate, 0.0)]
    rad = Radiator.from_surfaces(surfaces, KF, AIR, xi_factor=None)
    plain = Radiator.from_surfaces(surfaces, KF, AIR)
    n = len(emitter)
    assert rad.mesh.lattice is None
    assert np.array_equal(rad.source.xi[:n], plain.source.xi[:n])
    assert np.array_equal(
        rad.source.xi[n:], lattice_factor(0.25, "hex") * plain.source.xi[n:]
    )


def test_alpha_above_one_with_none_needs_the_factor_by_hand():
    with pytest.raises(ValueError, match="pass xi_factor"):
        Radiator(DISC, V0, KF, AIR, alpha=1.2, xi_factor=None)
    Radiator(DISC, V0, KF, AIR, alpha=1.2)
    ring = mesh.circle(5e-3, 2e-3)
    Radiator(ring, V0, KF, AIR, alpha=1.2, xi_factor=None)  # ring: 1, no table
