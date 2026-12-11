"""Acoustic fields by the equivalent source method, in its DPSM formulation.

DPSM replaces a radiating surface by a layer of point sources sitting a
short distance behind it. Their strengths are unknown: imposing the
prescribed normal velocity at collocation points on the surface gives a
linear system, and once that is solved the field follows anywhere in the
fluid. The sources are set back precisely so that no evaluation point ever
lands on one, which is what keeps the formulation free of the singular
integrals a boundary-element method has to handle.

Not a new method. This is an open, tested implementation of Placko and
Kundu (2007), aimed at airborne acoustic levitation.

The method in five steps, and the module that owns each:

1. field of a single point source ....... green_kernel
2. cover the surface with sources ....... mesh, source
3. assemble the influence matrix ........ pairwise, influence
4. obtain the source strengths .......... solver
5. evaluate the field anywhere .......... field

Step four has two routes and `solver` holds both: solving the linear
system, or assigning each element the strength the Rayleigh integral gives
it. They return the same quantity and step five cannot tell them apart.

After the five steps, ``gorkov`` turns the evaluated field into the
potential and force on a small sphere. It is pure algebra over ``p``, ``v``
and ``grad(v)`` and is not re-exported: its names (``potential``,
``force``) are too generic for the package namespace, so it is asked for
as a module::

    from arfield import gorkov
    U = gorkov.potential(p, v, particle, medium)

Conventions, fixed package-wide and not negotiable per call:

- Time factor ``exp(-i * omega * t)``.
- Green's function ``G(R) = exp(i * kf * R) / (4 * pi * R)``, with the
  ``1 / (4 * pi)`` inside the kernel rather than absorbed into the
  strengths as the book does.
- Velocity from pressure through Euler, ``v = grad(p) / (i * omega * rho)``.
- SI units everywhere. No hidden millimeters.
- ``complex128``, explicit, in every acoustic quantity.
- Influence arrays shaped ``(target, source)``, in that order, with a third
  axis of length three when the entries are vectors.
- ``kf`` is passed explicitly wherever it is needed, never derived from a
  medium or kept in a module constant: frequency belongs to the experiment,
  not to the fluid or to the method.

What is bound here is the sequence a user script actually writes: describe
the surface, place the sources, assemble the system, solve, evaluate. The
kernel is public and documented but is not re-exported: someone with their
own geometry enters at ``arfield.green_kernel``, ``arfield.pairwise`` or
``arfield.influence`` and adopts nothing else. Meshes are asked for
explicitly, since importing them is a statement that you want this
package's idea of a surface::

    from arfield import mesh
    disc = mesh.circle(radius, pitch)

``Radiator`` binds steps two to four in one call, for the script that wants
a field and not the matrix behind it. It runs the same sequence, and every
piece stays exported for the script that does want the matrix::

    rad = Radiator(disc, v0, kf, medium)
    p = rad.field(targets).pressure(rad.strengths)

Scope. One homogeneous, lossless fluid; no layered or heterogeneous medium.
Surfaces that see each other, a transducer and a reflector for instance,
are solved as one coupled system by ``Radiator.from_surfaces``; a rigid
reflector is a surface with ``v0 = 0``. Separate radiators do not see each
other.

References
----------
Placko, D. and Kundu, T., *DPSM for Modeling Engineering Problems*,
Wiley (2007).
"""

from .field import Field, pressure, velocity, velocity_gradient
from .influence import compute_euler_gradn_green_TS
from .medium import Medium
from .particle import Particle
from .radiator import Radiator
from .solver import baffled_strength, solve_strength
from .source import Source

__all__ = [
    "Field",
    "Medium",
    "Particle",
    "Radiator",
    "Source",
    "baffled_strength",
    "compute_euler_gradn_green_TS",
    "pressure",
    "solve_strength",
    "velocity",
    "velocity_gradient",
]
