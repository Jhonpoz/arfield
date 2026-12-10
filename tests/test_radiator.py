"""Unit tests for arfield.radiator.

`Radiator` adds no physics: it is the sequence every benchmark writes by
hand -- `Source`, assembly, strengths, `Field` -- run once at construction.
So the tests compare it against that sequence, bit for bit, and then pin
the contract a wrapper adds of its own: what it accepts, what it refuses,
and that nothing it holds can change after the strengths were computed.
"""

import dataclasses

import numpy as np
import pytest

from arfield import mesh
from arfield.influence import compute_euler_gradn_green_TS
from arfield.medium import Medium
from arfield.radiator import Radiator
from arfield.solver import baffled_strength, solve_strength
from arfield.source import Source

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
    [np.ones(len(DISC) - 1), np.ones(len(DISC) + 1), np.ones((len(DISC), 1))],
    ids=["one short", "one long", "column"],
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
