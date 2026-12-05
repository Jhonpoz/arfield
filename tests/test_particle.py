"""Unit tests for arfield.particle.

`Particle` holds four numbers and derives one. What can go wrong is the
derivation -- compressibility and bulk modulus are inverses, and swapping
them gives a plausible number with the wrong physics -- and the checks that
keep it finite and positive (ADR 0015).
"""

import dataclasses

import pytest

from arfield.particle import Particle

# Expanded polystyrene, the reference load of the project.
EPS = dict(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)


def test_kappa_of_expanded_polystyrene():
    """The reciprocal of the bulk modulus, not the modulus itself.

    Written out by hand, so that ``kappa = K`` instead of ``1 / K`` cannot
    pass: the two differ by eleven orders of magnitude here.
    """
    bulk = 13.8 * (900.0**2 - 4 / 3 * 700.0**2)
    assert Particle(**EPS).kappa == pytest.approx(1 / bulk)
    assert Particle(**EPS).kappa == pytest.approx(4.6253e-7, rel=1e-4)


def test_a_fluid_particle_reduces_to_the_fluid_compressibility():
    """``c_t = 0`` is a droplet or a bubble: ``kappa = 1 / (rho * c**2)``."""
    water = Particle(radius=1e-4, rho=1000.0, c_l=1480.0, c_t=0.0)
    assert water.kappa == pytest.approx(1 / (1000.0 * 1480.0**2))


def test_an_auxetic_solid_is_accepted():
    """EPS has a negative Poisson's ratio, about -0.27, and must pass.

    A positive-ratio check, the usual sanity test for elastic constants,
    would reject the reference load of the project.
    """
    ratio = (EPS["c_l"] / EPS["c_t"]) ** 2
    nu = (ratio - 2) / (2 * (ratio - 1))
    assert nu == pytest.approx(-0.27, abs=0.01)
    assert Particle(**EPS).kappa > 0


@pytest.mark.parametrize(
    "changes",
    [
        dict(rho=0.0),
        dict(rho=-13.8),
        dict(c_t=-1.0),
        dict(c_l=700.0, c_t=900.0),  # swapped
        dict(c_l=(4 / 3) ** 0.5 * 700.0),  # bulk modulus exactly zero
        # One ulp above the boundary of c_l**2 > 4/3 * c_t**2: the squares
        # compare greater, yet the modulus as kappa computes it is 0.0.
        dict(rho=5101.455007885861, c_l=2646.0656607727583, c_t=2291.5600823108653),
        dict(c_l=-900.0),
        dict(radius=0.0),
        dict(radius=-1e-3),
    ],
    ids=[
        "rho zero",
        "rho negative",
        "c_t negative",
        "speeds swapped",
        "K zero",
        "K rounds to zero",
        "c_l negative",
        "radius zero",
        "radius negative",
    ],
)
def test_construction_rejects_a_non_positive_bulk_modulus(changes):
    with pytest.raises(ValueError, match="Invalid particle properties"):
        Particle(**{**EPS, **changes})


def test_particle_is_frozen():
    """A particle edited between two calls would mix two materials."""
    particle = Particle(**EPS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        particle.c_l = 1000.0  # type: ignore[misc]
