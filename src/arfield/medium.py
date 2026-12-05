from dataclasses import dataclass

__all__ = ["Medium"]


@dataclass(frozen=True)
class Medium:
    """Homogeneous fluid the sound propagates through.

    Two numbers, because two is all the linear wave equation needs for a
    lossless fluid. Air at room temperature, which is what this package
    targets, is ``Medium(c=343.0, rho=1.2)``.

    Parameters
    ----------
    c : float
        Speed of sound, in m/s.
    rho : float
        Density at rest, in kg/m^3.

    Notes
    -----
    The wavenumber is deliberately not here. Frequency is a property of the
    experiment, not of the fluid, so ``kf`` is passed explicitly to every
    function that needs it rather than derived from a medium or held in a
    module constant. The same medium serves a 40 kHz array and a 1 MHz
    transducer.

    Frozen, so a medium cannot be edited halfway through a calculation and
    leave results computed with two different values of ``c``. To change
    one, build another.
    """

    c: float
    rho: float
