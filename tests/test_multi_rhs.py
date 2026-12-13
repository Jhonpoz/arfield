"""Experiment: K right-hand sides solved with one LU, for phase optimization.

A v0 of shape (N, K) is K cases at once. Every column must equal the
radiator built with that column alone, the coupled case included, and a
phased sum of basis columns must equal the radiator solved with those
phases: the problem is linear, so superposition holds with coupling.
"""

import numpy as np
import pytest

from arfield import mesh
from arfield.medium import Medium
from arfield.mesh import Mesh
from arfield.radiator import Radiator

AIR = Medium(c=343.0, rho=1.2)
KF = 2.0 * np.pi * 40_000.0 / AIR.c
DISC = mesh.circle(5e-3, 2e-3, lattice="vogel")
TOP = mesh.circle(5e-3, 2e-3, lattice="vogel", center=(0, 0, 0.02), axis=(0, 0, -1))
PLATE = mesh.circle(8e-3, 2e-3, lattice="vogel", center=(0, 0, 0.03), axis=(0, 0, -1))
TARGETS = np.array([[0.0, 0.0, 0.01], [0.002, 0.001, 0.012], [0.001, 0.0, 0.005]])
RNG = np.random.default_rng(7)


def random_v0(n, k):
    return RNG.standard_normal((n, k)) + 1j * RNG.standard_normal((n, k))


@pytest.mark.parametrize("solver", ["solved", "baffled"])
def test_each_column_equals_its_own_radiator(solver):
    v0 = random_v0(len(DISC), 3)
    many = Radiator(DISC, v0, KF, AIR, solver=solver)
    assert many.strengths.shape == (len(DISC), 3)
    for k in range(3):
        one = Radiator(DISC, v0[:, k], KF, AIR, solver=solver)
        np.testing.assert_allclose(many.strengths[:, k], one.strengths, rtol=1e-12)


def test_phased_basis_equals_the_coupled_solve_with_those_phases():
    """Two emitters facing each other and a rigid plate, all coupled."""
    n0, n1 = len(DISC), len(TOP)
    basis0 = np.zeros((n0, 2), complex)
    basis0[:, 0] = 1.0
    basis1 = np.zeros((n1, 2), complex)
    basis1[:, 1] = 1.0
    basis = Radiator.from_surfaces(
        [(DISC, basis0), (TOP, basis1), (PLATE, 0.0)], KF, AIR
    )

    phases = np.array([0.3, -1.9])
    weights = 0.5 * np.exp(1j * phases)
    direct = Radiator.from_surfaces(
        [(DISC, weights[0]), (TOP, weights[1]), (PLATE, 0.0)], KF, AIR
    )
    np.testing.assert_allclose(basis.strengths @ weights, direct.strengths, rtol=1e-12)

    # The field is linear in the strengths too, so the phased sum carries
    # through to it; Field's (N, K) route is tested in test_field.py.
    field = basis.field(TARGETS)
    phased = np.einsum("mkj,k->mj", field.velocity(basis.strengths), weights)
    np.testing.assert_allclose(phased, field.velocity(direct.strengths), rtol=1e-12)


def test_surfaces_with_different_k_are_refused():
    with pytest.raises(ValueError, match="share K"):
        Radiator.from_surfaces(
            [(DISC, np.ones((len(DISC), 2))), (TOP, np.ones((len(TOP), 3)))], KF, AIR
        )


def test_baffled_surfaces_with_k_columns_equal_each_column_alone():
    """from_surfaces on the baffled route, one column at a time against all."""
    v0_disc = random_v0(len(DISC), 3)
    v0_top = random_v0(len(TOP), 3)
    many = Radiator.from_surfaces(
        [(DISC, v0_disc), (TOP, v0_top)], KF, AIR, solver="baffled"
    )
    for k in range(3):
        one = Radiator.from_surfaces(
            [(DISC, v0_disc[:, k]), (TOP, v0_top[:, k])], KF, AIR, solver="baffled"
        )
        np.testing.assert_allclose(many.strengths[:, k], one.strengths, rtol=1e-14)


def test_baffled_with_as_many_columns_as_nodes():
    """N == K is where (N, N) * (N,) broadcasts along the wrong axis silently.

    The areas must multiply rows, one per node; along columns the shapes
    still match and nothing raises, so only the values can catch it. The
    built-in meshes have equal cells, where rows and columns give the same
    numbers, so this one gets unequal areas.
    """
    n = len(DISC)
    areas = np.broadcast_to(DISC.cell_areas, n) * np.linspace(0.7, 1.3, n)
    uneven = Mesh(DISC.points, DISC.normals, DISC.tangents, areas)
    v0 = random_v0(n, n)
    many = Radiator(uneven, v0, KF, AIR, solver="baffled")
    for k in (0, n // 2, n - 1):
        one = Radiator(uneven, v0[:, k], KF, AIR, solver="baffled")
        np.testing.assert_allclose(many.strengths[:, k], one.strengths, rtol=1e-14)


@pytest.mark.parametrize("solver", ["solved", "baffled"])
def test_one_column_stays_a_column(solver):
    v0 = random_v0(len(DISC), 1)
    rad = Radiator(DISC, v0, KF, AIR, solver=solver)
    assert rad.strengths.shape == (len(DISC), 1)
    assert rad.v0.shape == (len(DISC), 1)


def test_zero_columns_are_refused():
    with pytest.raises(ValueError, match=rf"\({len(DISC)}, K\)"):
        Radiator(DISC, np.ones((len(DISC), 0)), KF, AIR)
