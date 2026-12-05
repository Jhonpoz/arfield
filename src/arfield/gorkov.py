"""Gor'kov potential of a small sphere in a known acoustic field.

This module works after step five of the DPSM. It receives the field already
evaluated at a cloud of targets, with pressure ``p`` and particle velocity
``v``, and returns what a particle would feel at each of those points. It
knows nothing about Green's functions, sources or strengths. That
separation is deliberate: ``p`` and ``v`` carry no ``N``, so the tables that
produced them never reach this module.

All field arguments are complex amplitudes under the package convention
``exp(-i * omega * t)``, so they are **peak** values, not RMS. The
coefficients 1/4 and 3/8 below assume that. With RMS amplitudes the same
potential takes 1/2 and 3/4, and mixing the two forms halves or doubles the
result with no other symptom.

Validity. Gor'kov's theory assumes a particle much smaller than the
wavelength, ``kf * radius << 1``. Nothing here checks it. For the
expanded-polystyrene sphere of 2 mm diameter in air at 40 kHz,
``kf * radius`` is about 0.73: the sign of the force and the position of the
traps come out right, but the magnitude is overestimated. Beyond that
regime the force needs the full scattering solution (GLMT).

References
----------
Gor'kov, L. P., "On the forces acting on a small particle in an acoustical
field in an ideal fluid", *Sov. Phys. Dokl.* 6, 773 (1962).

Bruus, H., "Acoustofluidics 7: The acoustic radiation force on small
particles", *Lab Chip* 12, 1014 (2012).
"""

import numpy as np

from .medium import Medium
from .particle import Particle

__all__ = ["force", "force_from_potential", "potential"]


def _f1_f2_coefficients(particle: Particle, medium: Medium) -> tuple[float, float]:
    """Monopole and dipole coefficients of a sphere in a fluid.

    ``f1 = 1 - kappa_p / kappa_0`` weights the pressure term and depends only
    on the compressibilities; ``f2 = 2 * (rho_p - rho_0) / (2 * rho_p +
    rho_0)`` weights the velocity term and depends only on the densities. The
    fluid compressibility is ``kappa_0 = 1 / (rho_0 * c**2)``.

    Parameters
    ----------
    particle : Particle
        The sphere. Its ``kappa`` is a compressibility, in 1/Pa.
    medium : Medium
        The surrounding fluid.

    Returns
    -------
    tuple of float
        ``(f1, f2)``, both dimensionless.

    Notes
    -----
    These are not the acoustic contrast factor. Bruus calls that
    ``Phi = f1 / 3 + f2 / 2`` (Eq. 30c), a single number, and calls ``f1`` and
    ``f2`` the monopole and dipole coefficients (Eqs. 27c, 27d).

    ``f1`` is not 1 for a light solid. Expanded polystyrene (``rho = 13.8``,
    ``c_l = 900``, ``c_t = 700``) in air at 343 m/s and 1.2 kg/m^3 gives
    ``f1 = 0.935`` and ``f2 = 0.875``. Taking the particle as rigid would
    raise ``f1 + 1.5 * f2``, the coefficient of the standing-wave force, by
    2.9 percent.
    """
    kappa_0 = 1 / (medium.rho * medium.c**2)
    f1 = 1 - particle.kappa / kappa_0
    f2 = 2 * (particle.rho - medium.rho) / (2 * particle.rho + medium.rho)
    return f1, f2


def _check_targets(p, v, dv=None) -> None:
    """Raise if the field arrays disagree on the targets they describe.

    NumPy would broadcast a single target against many and pair one pressure
    with every velocity, with no error.
    """
    if p.ndim != 1 or v.shape != (p.shape[0], 3):
        raise ValueError(
            f"p must be (M,) and v (M, 3) with the same M, got p {p.shape} "
            f"and v {v.shape}"
        )
    if dv is not None and dv.shape != (p.shape[0], 3, 3):
        raise ValueError(
            f"dv must be (M, 3, 3) with the M of p, got p {p.shape} and dv {dv.shape}"
        )


def potential(p, v, particle: Particle, medium: Medium) -> np.ndarray:
    """Time-averaged Gor'kov potential at every target.

    ``U = volume * [f1 / (4 * rho * c**2) * |p|**2 - 3 * rho / 8 * f2 * |v|**2]``

    with ``volume = 4/3 * pi * radius**3``, ``|p|**2 = p * conj(p)`` and
    ``|v|**2`` the sum over the three components of ``v_j * conj(v_j)``. The
    radiation force is ``F = -grad(U)``. A particle with ``f1 + 1.5 * f2 > 0``,
    such as expanded polystyrene in air, is drawn to the minima of ``U``, which
    in a standing wave are the pressure nodes.

    Parameters
    ----------
    p : ndarray, shape (M,)
        Complex pressure amplitude at each target, peak, in Pa.
    v : ndarray, shape (M, 3)
        Complex particle-velocity amplitude at each target, peak, in m/s, with
        the Cartesian components on the last axis.
    particle : Particle
        The sphere that would sit at each target.
    medium : Medium
        The fluid carrying the field.

    Returns
    -------
    ndarray, shape (M,)
        Float64, in joules. The energy the particle would have if placed at
        each target. Only differences of ``U`` carry meaning.

    Notes
    -----
    ``|v|**2`` is not ``v . v``. For a complex vector the plain dot product can
    vanish: ``v = (1, 1j, 0)``, the velocity of a circularly polarized wave,
    gives ``v . v = 0`` and ``|v|**2 = 2``. Fields with relative phases
    between elements produce such velocities throughout the volume.

    The two products are real in value but complex in type; the real part is
    taken so that the result is float64, as everything downstream expects.

    Bruus writes the same potential with time averages of physical fields,
    ``<p**2> = |p|**2 / 2``, which is where his 1/2 and 3/4 come from (Eqs.
    8 and 27b). He uses ``exp(+i * omega * t)``; ``U`` does not notice,
    because ``|p|`` and ``|v|`` are unchanged by complex conjugation.

    References
    ----------
    Bruus, H., *Lab Chip* 12, 1014 (2012), Eqs. 8 and 27.
    """
    p, v = np.asarray(p), np.asarray(v)
    _check_targets(p, v)
    f1, f2 = _f1_f2_coefficients(particle, medium)
    volume = 4 / 3 * np.pi * particle.radius**3
    term1 = f1 * (p * np.conjugate(p)).real / (4 * medium.rho * medium.c**2)
    term2 = f2 * 3 / 8 * medium.rho * np.einsum("mi,mi->m", v, np.conjugate(v)).real
    return volume * (term1 - term2)


def force(p, v, dv, kf, particle: Particle, medium: Medium) -> np.ndarray:
    """Gor'kov radiation force at every target, in closed form.

    ``F = -grad(U)``, with the gradient taken analytically:

    ``F_i = -volume * [f1 / (4 * rho * c**2) * d_i|p|**2
    - 3 * rho / 8 * f2 * d_i|v|**2]``

    ``d_i|p|**2 = 2 * Re(conj(p) * d_i p)``, where Euler gives
    ``d_i p = i * omega * rho * v_i`` with ``omega = kf * c``; and
    ``d_i|v|**2 = 2 * Re(sum_j conj(v_j) * d_i v_j)``.

    Parameters
    ----------
    p : ndarray, shape (M,)
        Complex pressure amplitude at each target, peak, in Pa.
    v : ndarray, shape (M, 3)
        Complex particle-velocity amplitude at each target, peak, in m/s.
    dv : ndarray, shape (M, 3, 3)
        Gradient of the particle velocity, in 1/s. Entry ``[m, i, j]`` is
        ``d v_j / d x_i`` at target ``m``, as `Field.velocity_gradient`
        returns it.
    kf : float
        Wavenumber of the fluid, in rad/m. Needed only to turn ``v`` back
        into the pressure gradient; `potential` does not take it.
    particle : Particle
        The sphere that would sit at each target.
    medium : Medium
        The fluid carrying the field.

    Returns
    -------
    ndarray, shape (M, 3)
        Float64, in newtons, Cartesian components on the last axis.

    See Also
    --------
    force_from_potential : the same force on a grid, by finite differences.

    Notes
    -----
    Exact for the field it is given: there is no step to choose and no grid.
    It is the route for scattered points -- a trap candidate, a single point
    inside an optimizer -- and the reference against which the numerical
    route is tested. For a map over a grid, `force_from_potential` is cheaper,
    since it needs neither ``dv`` nor the tables behind it.

    Both products carry a conjugate, and dropping either is silent. Without
    the one on ``v``, in a standing wave the velocity term changes sign and
    the force comes out at ``-(f1 - 1.5 * f2) / (f1 + 1.5 * f2)`` of its true
    value, 0.168 for expanded polystyrene in air: same shape, wrong size.

    ``p`` enters as ``p[:, None]`` so that each pressure multiplies the row of
    its own target. Without the new axis the product fails for ``M != 3`` and,
    for ``M == 3``, silently pairs targets with components.

    ``dv`` is symmetric for any field of this package, being the Hessian of
    the pressure over ``i * omega * rho``, so swapping ``i`` and ``j`` in the
    contraction would change nothing. The contraction is written over ``j``
    all the same, as the formula reads.

    Measured: against the closed-form standing wave, agreement to 4e-16; on a
    field of 40 point sources with random complex strengths, agreement with
    central differences of `potential` to 1e-7, the size of the difference
    error at the step used.

    References
    ----------
    Bruus, H., *Lab Chip* 12, 1014 (2012), Eq. 27.
    """
    p, v, dv = np.asarray(p), np.asarray(v), np.asarray(dv)
    _check_targets(p, v, dv)
    dp = 1j * kf * medium.c * medium.rho * v
    dp2 = 2 * (np.conjugate(p[:, None]) * dp).real
    dv2 = 2 * (np.einsum("mij,mj->mi", dv, np.conjugate(v))).real
    f1, f2 = _f1_f2_coefficients(particle, medium)
    volume = 4 / 3 * np.pi * particle.radius**3
    term1 = f1 * dp2 / (4 * medium.rho * medium.c**2)
    term2 = f2 * 3 / 8 * medium.rho * dv2
    return -volume * (term1 - term2)


def force_from_potential(U, *spacings) -> tuple[np.ndarray, ...]:
    """Gor'kov radiation force on a regular grid, by finite differences.

    ``F = -grad(U)``, one component per axis of ``U``, from `numpy.gradient`:
    central differences inside the grid, one-sided at its edges.

    Parameters
    ----------
    U : ndarray
        Potential from `potential`, already reshaped by the caller to its
        grid, with any number of axes.
    *spacings : float or ndarray
        Grid spacing along each axis of ``U``, in meters and in the same
        order as the axes. One scalar per axis; a single scalar for all of
        them; or one coordinate array per axis for a non-uniform grid. A
        count that matches neither raises `TypeError` from `numpy.gradient`.
        None at all raises `TypeError` here: `numpy.gradient` would assume
        unit spacing and return joules per grid index, not newtons.

    Returns
    -------
    tuple of ndarray
        One array per axis of ``U``, each of the same shape as ``U``, in
        newtons. Component ``k`` is the force along axis ``k`` of the grid,
        not along ``x``, ``y`` or ``z``: only the caller knows which
        direction each axis is. A 1-D ``U`` still returns a tuple of one.

    See Also
    --------
    force : the same force in closed form, at scattered points.

    Notes
    -----
    The grid belongs to the caller. Points travel through the package flat,
    ``(M, 3)``, and the reshape to a grid happens in the script that built
    the grid, which is the only place that knows its axis order. Build it
    with ``meshgrid(..., indexing='ij')``. With the default ``'xy'`` the
    first two axes are swapped against the spacings, each derivative is
    divided by the other axis's step, and nothing fails.

    Coming from MATLAB, the two traps there cancel and here they do not.
    MATLAB's ``gradient`` returns the derivative along columns (dimension 2)
    first, which is what makes it agree with its ``meshgrid``;
    `numpy.gradient` returns axis 0 first. The NumPy counterpart of
    ``indexing='ij'`` is MATLAB's ``ndgrid``, not its ``meshgrid``.

    `numpy.gradient` returns a bare array, not a tuple, for 1-D input. It is
    wrapped here so that the result has the same structure in any dimension.

    Resolution. In a standing wave ``U`` oscillates with period
    ``wavelength / 2``. Central differences then read the peak force low by
    6.5, 1.6 and 0.26 percent at spacings of ``wavelength / 20``, ``/ 40``
    and ``/ 100``, measured on ``cos(2 * kf * z)``.
    """
    if not spacings:
        raise TypeError("force_from_potential needs the grid spacing, in meters")
    grads = np.gradient(U, *spacings)
    if U.ndim == 1:
        grads = (grads,)
    F = tuple(-g for g in grads)
    return F
