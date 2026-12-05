from dataclasses import dataclass

__all__ = ["Particle"]


@dataclass(frozen=True)
class Particle:
    """A homogeneous sphere, elastic or fluid, placed in the field.

    Holds material properties and geometry and nothing else. No radiation
    force, no scattering coefficients, no Gor'kov coefficients: the code that
    computes those takes a ``Particle`` and a `Medium` as arguments, so the
    same particle can be evaluated against different fluids and by different
    force models. Whether the sphere is small enough for a given model is a
    property of that model, not of the particle.

    Parameters
    ----------
    radius : float
        Sphere radius, in meters.
    rho : float
        Density, in kg/m^3.
    c_l : float
        Longitudinal wave speed, in m/s.
    c_t : float
        Transverse (shear) wave speed, in m/s. ``0`` for a fluid particle,
        such as a droplet or a bubble, which supports no shear wave.

    Raises
    ------
    ValueError
        If ``radius <= 0``, ``rho <= 0``, ``c_t < 0``, ``c_l <= 0``, or the
        bulk modulus ``rho * (c_l**2 - 4/3 * c_t**2)`` is not strictly
        positive as ``kappa`` computes it, so ``kappa`` is finite and
        positive. The last check also catches ``c_l`` and ``c_t`` passed in
        swapped order. A non-positive bulk modulus would otherwise yield a
        negative or infinite ``kappa`` and plausible-looking forces; a
        negative radius flips the sign of the Gor'kov potential and moves the
        traps from the pressure nodes to the antinodes.

    Notes
    -----
    The speeds are stored rather than ``kappa`` because GLMT needs ``c_l``
    and ``c_t`` separately, and the compressibility cannot be split back into
    them (ADR 0015). ``kappa`` is derived from them on every read.

    The check is on the bulk modulus, not on Poisson's ratio being positive.
    Expanded polystyrene, the usual load in airborne levitation, can be
    auxetic: ``rho = 13.8``, ``c_l = 900``, ``c_t = 700`` gives a Poisson's
    ratio of about -0.27, and a positive-ratio check would reject it.

    Frozen, so that a particle cannot be edited between two calls and leave
    results that were computed with different material.
    """

    radius: float  # m
    rho: float  # kg/m^3
    c_l: float  # m/s, longitudinal wave speed
    c_t: float  # m/s, transverse wave speed

    def __post_init__(self):
        if not self.radius > 0:
            raise ValueError(
                "Invalid particle properties: radius must be > 0, "
                f"got radius={self.radius}"
            )
        if not self.rho > 0:
            raise ValueError(
                f"Invalid particle properties: rho must be > 0, got rho={self.rho}"
            )
        if not self.c_t >= 0:
            raise ValueError(
                "Invalid particle properties: c_t must be >= 0 (0 for a fluid), "
                f"got c_t={self.c_t}"
            )
        if not self.c_l > 0:
            raise ValueError(
                f"Invalid particle properties: c_l must be > 0, got c_l={self.c_l}"
            )
        # The same expression `kappa` divides by, so that a particle which
        # passes here cannot round to a zero modulus there.
        if not 0 < self._bulk_modulus() < float("inf"):
            raise ValueError(
                "Invalid particle properties: c_l^2 must be > 4/3 * c_t^2, "
                f"got c_l={self.c_l}, c_t={self.c_t}"
            )

    def _bulk_modulus(self) -> float:
        return self.rho * self.c_l**2 - 4 / 3 * self.rho * self.c_t**2

    @property
    def kappa(self) -> float:
        """Compressibility of the particle, in 1/Pa: the inverse of its bulk modulus.

        ``kappa = 1 / K``, with ``K = rho * c_l**2 - 4/3 * rho * c_t**2``. For a
        fluid particle, ``c_t = 0`` and this reduces to ``1 / (rho * c_l**2)``.
        """
        return 1 / self._bulk_modulus()
