# arfield

Acoustic fields and radiation forces from vibrating surfaces, by the
equivalent source method.

`arfield` is a Python implementation of the equivalent source method, also
known as the method of fundamental solutions or wave superposition, for
radiating surfaces, with Gor'kov radiation-force analysis for the design of
acoustic traps. It is not a new method: it is an open, validated and
documented implementation of published methods. Its formulation follows the
version known in ultrasonics as the distributed point source method (DPSM;
Placko and Kundu, 2007).

Two things differ from that formulation. Each collocation point is offset
tangentially within its cell, so that the prescribed velocity is reproduced
without the amplitude-scaling step the original method needs. And curved
surfaces are meshed directly on the surface with equal area per node, never by
projection from a plane.

You describe a radiating surface and its normal velocity; `arfield` places
point sources behind it, solves for their strengths, and gives you pressure,
particle velocity and its gradient anywhere in the fluid, and from them the
Gor'kov potential and force on a small particle. The geometry of the field
(nodes, beam pattern, trap positions) comes out of the surface itself, with no
calibration per transducer.

Validated against closed-form and series solutions, with relative errors as
low as 0.8 %. See [`validation/`](validation/README.md) for every case, mesh
and error norm, and [Scope and limitations](#scope-and-limitations) for where
the method fails.

> **Status: alpha (0.x).** The API may still change. See
> [Scope and limitations](#scope-and-limitations) before relying on a result.

## Contents

- [Installation](#installation)
- [Two ways to describe a surface](#two-ways-to-describe-a-surface)
- [Examples](#examples)
  1. [A flat piston: axis and plane](#1-a-flat-piston-axis-and-plane)
  2. [Reflection: a piston facing a rigid plate](#2-reflection-a-piston-facing-a-rigid-plate)
  3. [Two facing transducers without coupling](#3-two-facing-transducers-without-coupling)
  4. [A phased array with preset focal laws](#4-a-phased-array-with-preset-focal-laws)
- [More of the API](#more-of-the-api)
  - [Optional features](#optional-features)
- [Conventions](#conventions)
- [Validation](#validation)
- [Scope and limitations](#scope-and-limitations)

## Installation

The environment is reproducible from `environment.yml` (conda-forge):

```bash
git clone https://github.com/Jhonpoz/arfield.git
cd arfield
mamba env create -f environment.yml
mamba activate arfield
pip install -e .
```

Check it with `pytest -m "not slow"`.

`arfield` itself needs only NumPy and SciPy. The examples below also use
matplotlib, which the environment above already includes.

Without conda, in any Python 3.12 or later environment:

```bash
pip install -e . matplotlib
```

## Two ways to describe a surface

`arfield` needs four things about a radiating surface, one row per node:
where the node is, its unit normal into the fluid, a unit tangent, and the
area the node stands for. Where they come from is up to you.

**With `arfield.mesh`**, for fast and tested prototyping. One call builds the
nodes on the surface with equal area per node, and places it in space:

```python
import numpy as np

from arfield import mesh

disc = mesh.circle(5e-3, 0.4e-3)                              # radius, node spacing
cap = mesh.sphere(30e-3, 0.6e-3, half_angle=np.deg2rad(30))   # focused cap
plate = mesh.circle(30e-3, 0.4e-3, center=(0, 0, 20e-3), axis=(0, 0, -1))
```

**With your own arrays**, when the geometry comes from elsewhere: a CAD
export, a measured profile, another mesher. The solver does not import
`arfield.mesh`; it takes the four arrays. A square piston built by hand:

<!-- example: examples/02_own_arrays.py -->
```python
import numpy as np

import arfield as arf

air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c
d = 2 * np.pi / kf / 10  # node spacing, lambda / 10

x = np.arange(-5e-3 + d / 2, 5e-3, d)  # cell centers
X, Y = np.meshgrid(x, x, indexing="ij")
points = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])  # (N, 3)
normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))  # into the fluid
tangents = np.tile([1.0, 0.0, 0.0], (len(points), 1))  # in the surface
areas = np.full(len(points), d * d)  # (N,)

# The five steps of the method, written out
source = arf.Source(points, normals, tangents, areas)  # sources behind the surface
matrix = arf.compute_euler_gradn_green_TS(
    source.collocation, source.normals, source.positions, kf, air.c, air.rho
)
strengths = arf.solve_strength(matrix, np.full(len(points), 1.0 + 0j))  # v0 = 1 m/s

z = np.linspace(5e-3, 40e-3, 200)
targets = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
p = arf.Field(targets, source.positions, kf, air).pressure(strengths)
```

On a mesh built by hand you assign the tangents yourself: any unit vector in
the surface, perpendicular to the normal. The choice is not neutral. Each
collocation point is shifted along its tangent, so the tangents can leave a
slight asymmetry in the field. The constructors of `arfield.mesh` set them
azimuthal about the axis of the surface; see the docstrings of `arfield.mesh`
and of `Source` before choosing yours.

To keep your arrays and still use the short form of the examples below, wrap
them in a `Mesh`, which checks them (unit normals, perpendicular tangents,
positive areas) and adds nothing:

<!-- example: examples/02_own_arrays.py -->
```python
from arfield import mesh

own = mesh.Mesh(points, normals, tangents, areas)
rad = arf.Radiator(own, 1.0, kf, air)  # same result as above
p = rad.field(targets).pressure(rad.strengths)
```

<p align="center">
  <img src="docs/figures/meshes.png" alt="Disc, spherical cap and cone meshes" width="880">
</p>

*Disc, cap and cone meshed on the surface by `arfield.mesh`, with some of
their normals.*

## Examples

Everything is in SI units. The wavenumber `kf` is always passed explicitly:
the frequency belongs to your experiment, not to the medium.

`Radiator` places the sources and solves for their strengths once.
`rad.field(points)` returns a `Field` holding the tables for those points;
pass it the strengths to get each quantity. Points always travel as a flat
`(M, 3)` array.

Do not evaluate the field closer to a surface than one node spacing: the
field of a layer of point sources means nothing closer than that.

### 1. A flat piston: axis and plane

The case of Placko and Kundu, Fig. 1.35: a flat circular transducer of 5 mm²
in water, with the 259 sources the book uses. The text of their Example 1.3.4
says 1 MHz, but the profile of the figure, with its zeros near the disc, is
that of 5 MHz, which is the frequency used here. On the axis there is a closed
form for a piston in a rigid baffle (their Eq. 1.16b), so the two solvers can
be compared with it. The script below runs as it is and draws both figures.

<!-- example: examples/01_piston_placko.py -->
```python
import matplotlib.pyplot as plt
import numpy as np

import arfield as arf
from arfield import mesh

water = arf.Medium(c=1500.0, rho=1000.0)
kf = 2 * np.pi * 5.0e6 / water.c  # 5 MHz
wavelength = 2 * np.pi / kf  # 0.3 mm
area = 5.0e-6  # 5 mm^2
a = np.sqrt(area / np.pi)  # radius, 1.26 mm
v0 = 1.0  # normal velocity, m/s
pitch = np.sqrt(2 * area / (np.sqrt(3) * 259))  # node spacing for 259 nodes

rings = mesh.circle(a, pitch)  # for the solved branch
spiral = mesh.circle(a, pitch, lattice="vogel")  # for the baffled branch

# --- on the axis: both solvers against the closed form ---------------------
z = np.linspace(pitch, 15e-3, 1500)
axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])  # (M, 3)

exact = (
    water.rho * water.c * v0 * (np.exp(1j * kf * z) - np.exp(1j * kf * np.hypot(z, a)))
)

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(z * 1e3, np.abs(exact) / 1e6, color="black", lw=2.5, label="closed form")
for disc, solver, style in ((rings, "solved", "-"), (spiral, "baffled", "--")):
    rad = arf.Radiator(disc, v0, kf, water, solver=solver)
    p = rad.field(axis).pressure(rad.strengths)  # (M,) complex, Pa
    ax.plot(z * 1e3, np.abs(p) / 1e6, style, lw=1.5, label=f'solver="{solver}"')
ax.set_xlabel("z (mm)")
ax.set_ylabel("|p| (MPa)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

# --- on the xz plane --------------------------------------------------------
rad = arf.Radiator(rings, v0, kf, water)  # solver="solved", the default

# An observation grid is a mesh too: a rectangle whose normal is -y lies on
# the xz plane, and its grid_shape turns per-point results back into a map.
step = wavelength / 10
plane = mesh.rectangle(
    6e-3,  # width, along x
    15e-3 - pitch,  # height, along z
    step,
    step,
    center=(0, 0, (15e-3 + pitch) / 2),
    axis=(0, -1, 0),
)
p = rad.field(plane.points).pressure(rad.strengths)

X = plane.points[:, 0].reshape(plane.grid_shape)  # (nx, nz)
Z = plane.points[:, 2].reshape(plane.grid_shape)
P = np.abs(p).reshape(plane.grid_shape)

# imshow draws axis 0 as rows and here axis 0 is x: hence the .T. The extent
# reaches half a step past the edge nodes, so each pixel sits on its node.
extent = 1e3 * np.array(
    [X.min() - step / 2, X.max() + step / 2, Z.min() - step / 2, Z.max() + step / 2]
)
fig, ax = plt.subplots(figsize=(4.4, 7.0))
m = ax.imshow(
    P.T / 1e6,
    origin="lower",
    extent=extent,
    interpolation="bilinear",
    interpolation_stage="data",  # interpolate the values, not the colors
    cmap="Greens",
)
fig.colorbar(m, ax=ax, label="|p| (MPa)")
ax.set_xlabel("x (mm)")
ax.set_ylabel("z (mm)")
ax.set_aspect("equal")
fig.tight_layout()

plt.show()
```

<p align="center">
  <img src="docs/figures/piston_axis.png" alt="On-axis pressure of the piston" width="540">
</p>

*On-axis `|p|` with 259 sources, against the closed form (Placko and Kundu,
Eq. 1.16b). The solved branch, on rings, is within 2.7 % of it; the baffled
branch, on a Vogel spiral, within 5.1 % (relative L2 of `|p|`). 259 sources are
few for the baffled branch, which assumes a mesh fine enough for the system to
be nearly diagonal. Each branch is on the lattice that suits it: a Vogel spiral
for the baffled quadrature, because its nodes sample the distances to the axis
evenly; rings for the solved branch, where the strengths compensate for that.*

<p align="center">
  <img src="docs/figures/piston_plane.png" alt="Pressure of the piston on the xz plane" width="370">
</p>

*`|p|` of the same piston on the xz plane, solved branch.*

The two solvers answer different questions. `"solved"` imposes the normal
velocity on the surface and solves a linear system; every part of the surface
feels every other, and it holds for any geometry. `"baffled"` assigns each
element the strength the discretized Rayleigh integral gives it, with no
interaction. The idea behind it: with a mesh fine enough and sources close
enough behind the surface, each source dominates the velocity at its own node,
the matrix of the system is nearly diagonal, and the strengths can be imposed
instead of solved for. It is valid **only for a surface in a rigid infinite
baffle**, which is the hypothesis of the closed form above. On a pulsating
sphere or a deep cone it returns plausible numbers that are wrong by tens of
percent.

### 2. Reflection: a piston facing a rigid plate

From here on, air at 40 kHz. A reflector is a surface with `v0 = 0`. It
radiates nothing by itself; solved together with the piston, it reflects.
`Radiator.from_surfaces` joins the surfaces and solves them as one coupled
system, so every reflection between them is in the solution:

<!-- example: examples/03_rigid_plate.py -->
```python
import numpy as np

import arfield as arf
from arfield import gorkov, mesh

air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c
wavelength = 2 * np.pi / kf  # 8.575 mm
pitch = wavelength / 8
gap = 20e-3

piston = mesh.circle(5e-3, pitch)  # at z = 0, facing +z
# The plate faces the piston: its normal points to -z.
plate = mesh.circle(30e-3, pitch, center=(0, 0, gap), axis=(0, 0, -1))

rad = arf.Radiator.from_surfaces([(piston, 1.0), (plate, 0.0)], kf, air)
```

Pressure, Gor'kov potential and force come from one `Field`, which shares its
tables among the three:

<!-- example: examples/03_rigid_plate.py -->
```python
# The xz plane between the two, one node spacing away from each
step = wavelength / 20
plane = mesh.rectangle(
    40e-3, gap - 2 * pitch, step, step, center=(0, 0, gap / 2), axis=(0, -1, 0)
)

f = rad.field(plane.points)
A = rad.strengths
p = f.pressure(A)  # (M,)
v = f.velocity(A)  # (M, 3)
dv = f.velocity_gradient(A)  # (M, 3, 3)

# A 2 mm bead of expanded polystyrene
bead = arf.Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)
U = gorkov.potential(p, v, bead, air)  # (M,) J
F = gorkov.force(p, v, dv, kf, bead, air)  # (M, 3) N

U_map = U.reshape(plane.grid_shape)  # (nx, nz)
Fz_map = F[:, 2].reshape(plane.grid_shape)
```

<p align="center">
  <img src="docs/figures/reflection_maps.png" alt="Pressure, Gor'kov potential and axial force between a piston and a rigid plate" width="880">
</p>

*`|p|`, Gor'kov potential `U` and force `F_z` on the xz plane between the
piston (bottom) and the rigid plate (top), for a 2 mm expanded-polystyrene
bead. The minima of `U` are the traps.*

A finite plate reflects like an infinite wall except near its rim. Against
the piston and its image, the on-axis error of this case is about 1.4 %
(`validation/test_rigid_plate.py`).

### 3. Two facing transducers without coupling

Coupling is a choice. To leave it out, build one `Radiator` per surface, each
solved as if the others were not there, and add their fields. Two focused caps
facing each other across a 60 mm gap, sharing their center of curvature, with
`air`, `kf`, `wavelength` and `bead` as in example 2:

<!-- example: examples/04_facing_caps_uncoupled.py -->
```python
half_angle = np.deg2rad(30)
pitch = wavelength / 10

# A cap around +z and its mirror image, sharing the center of curvature
top = mesh.sphere(30e-3, pitch, half_angle=half_angle)
bottom = mesh.sphere(30e-3, pitch, half_angle=half_angle, axis=(0, 0, -1))

rad_top = arf.Radiator(top, 1.0, kf, air)
rad_bottom = arf.Radiator(bottom, 1.0, kf, air)

# The xz plane around the common center
step = wavelength / 20
plane = mesh.rectangle(30e-3, 40e-3, step, step, center=(0, 0, 0), axis=(0, -1, 0))

# Add the fields of the two radiators, then take Gor'kov once, on the sums
f_top = rad_top.field(plane.points)
f_bottom = rad_bottom.field(plane.points)
p = f_top.pressure(rad_top.strengths) + f_bottom.pressure(rad_bottom.strengths)
v = f_top.velocity(rad_top.strengths) + f_bottom.velocity(rad_bottom.strengths)
dv = f_top.velocity_gradient(rad_top.strengths) + f_bottom.velocity_gradient(
    rad_bottom.strengths
)
F = gorkov.force(p, v, dv, kf, bead, air)  # (M, 3) N
```

A cap's normals point at its center of curvature by default, so the concave
faces radiate and the two caps face each other.

Add the fields, never the forces. Pressure, velocity and its gradient are
linear and add; the Gor'kov potential and force are quadratic in them. Add
`p`, `v` and `dv` of the radiators first, and call `gorkov.potential` and
`gorkov.force` once on the sums.

<p align="center">
  <img src="docs/figures/facing_caps_uncoupled.png" alt="Pressure and axial force between two facing caps, solved without coupling" width="430">
</p>

*The xz plane between the two caps, as the sum of two independent radiators:
`|p|` on the left half and the Gor'kov force `F_z` on the bead of example 2 on
the right half. The field is symmetric about the axis, so each half shows all
of its quantity.*

When to leave the coupling out:

- **The surfaces hardly see each other**: far apart or small against the
  distance between them, or side by side in the same plane, as in a flat
  array.
- **Memory.** The dense matrix takes `16 * N**2` bytes. Two surfaces of `N`
  nodes each cost twice that solved apart, and four times solved together.
- **A first look** at a geometry before paying for the coupled system.

The sum does not include the reflections between the surfaces. To include
them, solve the surfaces together with `Radiator.from_surfaces`, as in
example 2.

### 4. A phased array with preset focal laws

A square array of 4 x 4 pistons in the plane `z = 0`, each one its own mesh,
in air at 40 kHz. No optimization: the phase of each element comes from a
formula. With the convention of the package, `exp(-i*omega*t)` and
`G = exp(i*kf*R) / (4*pi*R)`, the weight `w_k = exp(-1j * kf * |F - c_k|)`
brings the contribution of element `k`, centered at `c_k`, to the point `F` in
phase. With `air`, `kf` and `wavelength` as in example 2:

<!-- example: examples/05_phased_array_focal_laws.py -->
```python
radius = 4.95e-3  # of each piston
spacing = 10.5e-3  # between centers
pitch = wavelength / 8  # node spacing on each piston

offsets = spacing * (np.arange(N_SIDE) - (N_SIDE - 1) / 2)
cx, cy = np.meshgrid(offsets, offsets, indexing="ij")
centers = np.column_stack([cx.ravel(), cy.ravel(), np.zeros(cx.size)])
discs = [mesh.circle(radius, pitch, center=c) for c in centers]
```

Four laws, all built from that one. The twin trap and the vortex add the
holographic signatures of Marzo et al. (2015): `pi` on one half of the array,
and the azimuth of each element. Each surface carries its weight as `v0`:

<!-- example: examples/05_phased_array_focal_laws.py -->
```python
focus = np.array([0.0, 0.0, 40e-3])
shifted = np.array([10e-3, 0.0, 40e-3])


def focal_law(point):
    """In phase at ``point``: one complex weight per element."""
    return np.exp(-1j * kf * np.linalg.norm(point - centers, axis=1))


laws = {
    "focus on the axis": focal_law(focus),
    "shifted focus": focal_law(shifted),
    # Marzo et al. (2015): pi on one half of the array, and the azimuth
    "twin trap": focal_law(focus) * np.where(centers[:, 0] > 0, -1.0, 1.0),
    "vortex": focal_law(focus) * np.exp(1j * np.arctan2(centers[:, 1], centers[:, 0])),
}
foci = {"shifted focus": shifted}

# Each surface carries its weight as v0; one from_surfaces per law.
arrays = {
    name: arf.Radiator.from_surfaces(list(zip(discs, w, strict=True)), kf, air)
    for name, w in laws.items()
}
```

<p align="center">
  <img src="docs/figures/phased_array_laws.png" alt="Pressure of the four focal laws of a 4 x 4 array of pistons" width="860">
</p>

*`|p|` of the four laws. The first three on the xz plane, the vortex on the
plane `z = 40 mm`; the cross, or the ring on the vortex, marks `F`.*

The script checks the laws and prints the checks. At `F` the contributions of
the 16 elements arrive within 4.5 degrees of each other (210 without a law),
and `|p(F)|` is 0.9996 of the sum of their magnitudes. The twin trap leaves a
pressure node at `F`, and the vortex one along the whole axis, both about
`1e-5` of the focus. The shifted focus peaks at `x = 9.7 mm` on the line
`z = 40 mm`. These check the phase law, not the field against an external
reference.

The maximum on the axis is at 31.8 mm, not at the geometric focus of 40 mm:
the focal shift of a small aperture, as for the single cap below.

With 4 x 4 pistons at `wavelength / 8`, `N = 1232` and the matrix takes
24 MB; 8 x 8 gives `N = 4928` and 390 MB. The script prints `N` and the memory
before it solves.

**The same laws from one solve.** One `from_surfaces` per law is the simplest
route, and here each takes about 0.1 s. For many laws on one
geometry, solve once with one velocity column per element and combine the
columns, as `v0` of shape `(N, K)` allows:

<!-- example: examples/05_phased_array_focal_laws.py -->
```python
# One column per element: ones on its own nodes in column k, zeros elsewhere.
# The base is built by hand. One factorization serves every law, and each law
# is then a product with its weights: worth it for many laws on one geometry.
K = len(discs)
base = arf.Radiator.from_surfaces(
    [(d, np.eye(K)[k] * np.ones((len(d), 1))) for k, d in enumerate(discs)],
    kf,
    air,
)
p_base = base.field(focus[None, :]).pressure(base.strengths)[0]  # (K,)
```

Each law is then `base.strengths @ w`, and its field the same product with
the field of the columns. The script checks that it matches the solve per law
to 1e-15.

## More of the API

### Surfaces in `arfield.mesh`

Every constructor returns the same `Mesh`, placed with `center` and `axis`.
Surfaces: `circle` (rings by default; `"vogel"`, `"hex"` or `"rect"` with
`lattice`), `rectangle` (a grid, with `grid_shape` to reshape per-node
results), `hex_rectangle`, `sphere` (closed, cap, or a zone with
`inner_angle`), `cone` (full or truncated, concave by default),
`surface_of_revolution` for any profile `(rho, z)` turned about an axis,
including one built from measured points with `profile_from_points`, and
`plane_from_points` for any flat outline whose nodes and areas you choose.
Curves, which carry points only and serve to observe: `line`, `arc` and
`curve_from_points`.

### A single focused cap

`mesh.sphere` with a `half_angle` gives a cap around `+z`, centered on its
center of curvature. Its normals point at that center by default (those of a
closed sphere point outwards), so the concave face radiates, which is the face
of a focused transducer:

```python
bowl = mesh.sphere(30e-3, wavelength / 15, half_angle=np.deg2rad(30))
rad = arf.Radiator(bowl, 1.0, kf, air)

z = np.linspace(-10e-3, 25e-3, 351)          # from beyond the center to near the cap
axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
p = rad.field(axis).pressure(rad.strengths)
```

With a small aperture in wavelengths, the pressure maximum does not sit at
the center of curvature: for this cap it is about 12.6 mm towards the
transducer. That is physics (focal shift), not an error.

<p align="center">
  <img src="docs/figures/cap_pressure_xz.png" alt="Pressure of the focused cap on the xz plane" width="390">
</p>

*`|p|` of this cap on the xz plane; `+` marks the center of curvature.*

### Phase and amplitude per node

`v0` can be a complex array with one value per node, so each part of the
surface can carry its own amplitude and phase. A piston split in two halves
driven in antiphase:

```python
v0 = np.where(piston.points[:, 0] > 0, np.exp(1j * np.pi), 1.0)
rad = arf.Radiator(piston, v0, kf, air)
```

### Before solving: estimate the memory

The system matrix is dense: `16 * N**2` bytes for `N = len(surface)` sources,
and assembly needs several times that while it runs. Check `len(surface)`
before you build a `Radiator`. Halving the node spacing multiplies `N` by
four and the memory by sixteen.

### Optional features

None of these changes what the examples above compute. Each is off unless
asked for.

**Several velocity cases at once.** `v0` of shape `(N, K)` holds `K` cases,
one per column. The matrix is factored once, and the strengths and every
field come back with a `K` axis:

```python
v0 = np.stack([v_first, v_second, v_third], axis=1)  # (N, 3): three cases
rad = arf.Radiator(surface, v0, kf, air)  # one factorization for the three
p = rad.field(points).pressure(rad.strengths)  # (M, 3), a column per case
```

The cases add like the fields they are: the strengths of a combination with
weights `w` are `rad.strengths @ w`, as in the closing block of example 4.
The Gor'kov potential and force are quadratic in the field, so combine the
columns first and take Gor'kov on the result, never on each column. On a
sphere of 2309 nodes, 32 cases cost 0.34 s solved together against 10.6 s as
32 radiators (ADR 0021).

**A correction to the collocation offset.** Each collocation point is offset
from its source by `xi*`, which makes the field of its own source equal its
mean over a disc of the cell's area. The neighbors are left out, and on a
hexagonal lattice
that imposes the velocity about 2.9 % low at `alpha = 0.25`, a bias that
does not fall with the mesh. A factor on `xi*`, tabulated by lattice, removes
it:

```python
from arfield.source import lattice_factor

lattice_factor(0.25, "hex")  # 0.9728; "fibonacci" and "vogel" take it too
rad = arf.Radiator(sphere, 1.0, kf, air, xi_factor=None)  # the mesh's lattice
```

`xi_factor=None` takes the factor of the lattice each mesh was built on, and
a number applies to every node. Rings and rectangular grids get 1. Measured
on the benchmarks of `validation/`, solved branch:

- It helps on closed Fibonacci spheres and on fine meshes. Pulsating sphere,
  1.54 % to 0.20 % at `λ/14`; rigid sphere, 2.12 % to 0.16 % at `λ/32`;
  piston axis at `λ/40`, 2.83 % to 0.83 % on a hexagonal disc and 2.69 % to
  1.02 % on a Vogel one.
- It does not help the near field of discs with a coarse mesh. At `λ/10` the
  worst error on the piston axis grows from 7.33 % to 8.15 % on a hexagonal
  disc and from 2.59 % to 4.46 % on a Vogel one.
- It does not remove fictitious resonances.

By default it is not applied. ADR 0022 gives the figures and the reasons;
`docs/xi_factor_runs/` holds the runs.

**Solving in place.** On the step-by-step route, `solve_strength` copies the
matrix before factoring it unless told it may destroy it:

```python
strengths = arf.solve_strength(matrix, v0, overwrite=True)  # matrix is lost
```

For a sphere of 7894 nodes, a 1.0 GB matrix, the peak memory of the solve
falls from 2.05 GB to 1.08 GB, in the same time. `Radiator` always does this,
since the matrix is its own.

## Conventions

- Time factor `exp(-i*omega*t)`; Green's function `exp(i*kf*R) / (4*pi*R)`;
  velocity from pressure `v = grad(p) / (i*omega*rho)`.
- SI units everywhere, `complex128` in every acoustic quantity.
- Points as flat `(M, 3)` arrays; tables shaped `(target, source)`.
- Meshes, sources and radiators are frozen: to change something, build a new
  one.

The design decisions behind these are recorded in `docs/adr/`.

## Validation

The slow benchmarks in `validation/` compare `arfield` with external
references, not with itself:

- Flat piston, on-axis pressure against the closed form (Placko and Kundu,
  Eq. 1.16b).
- Flat piston, far-field directivity against `2 J1(ka sin θ) / (ka sin θ)`.
- Pulsating sphere against the exact monopole solution.
- Gor'kov potential and force on the pulsating sphere and on the piston axis,
  against closed forms.
- Rigid sphere lit by a point source, against the exact series.
- Piston facing a rigid plate, against the piston and its image.

Run them with `pytest validation/ -m slow -s`; they print every table.
[`validation/README.md`](validation/README.md) lists each case with its mesh,
reference and error norm. The Gor'kov module is also unit-tested against the
closed form for a plane standing wave, to machine precision.

## Scope and limitations

- **One homogeneous, lossless fluid.** No layered or heterogeneous media.
- **Surfaces interact only inside one `Radiator`.** Every part of a surface
  interacts with every other: a concave cap or cone sees itself, and the solved
  branch accounts for it. Several surfaces, such as two facing transducers, are
  solved as one coupled system by
  `Radiator.from_surfaces([(mesh_1, v0_1), (mesh_2, v0_2)], kf, medium)`.
  Separate `Radiator` objects do not see each other.
- **Coupled surfaces are validated in one case.** A piston facing a rigid plate
  (`v0 = 0`) is compared with the piston and its image. Rigid housings and
  several active surfaces have no benchmark yet.
- **An open surface radiates from both faces.** Modeling a rigid housing
  behind it needs coupled surfaces (above).
- **Accuracy.** The solved branch has a floor near 2 % in pressure that mesh
  refinement lowers only slowly: expect errors of a few percent, and refine
  until the quantity you need stops changing. Pressure nulls are reproduced in
  position, not in depth.
- **Closed surfaces have fictitious resonances.** The layer of sources fails
  where `k a_s`, with `a_s` the radius of the layer, falls on a zero of
  `j_n`. On such a peak the error of the exterior field of a rigid sphere
  reaches 36 to 53 % at `λ/8` and `λ/16`, and since refining moves the
  sources closer to the surface, it also moves the peak
  (`validation/test_rigid_sphere.py`). The optional factor on `xi` does not
  remove them. No CHIEF or Burton–Miller treatment is implemented. Check `ka`
  of a closed body against the zeros printed by
  `validation/test_pulsating_sphere.py` before trusting it.
- **Gor'kov holds for particles small against the wavelength (`ka << 1`).** A
  2 mm bead at 40 kHz in air has `D/λ ≈ 0.23` against a limit of about 0.15:
  sign and position of the force are right, its magnitude is overestimated.

## Roadmap

- Radiation forces on finite-size particles.
- Phase control across several elements, validated against the expected node
  shift, and phase optimization.
- Lower memory use in assembly, for larger meshes.

## Coming from MATLAB

- `np.meshgrid(x, z, indexing="ij")` is MATLAB's `ndgrid`, not its `meshgrid`.
  The default, `indexing="xy"`, swaps the first two axes, and on a square,
  equally spaced grid the error is invisible.
- MATLAB's `gradient` returns the derivative along dimension 2 first;
  `np.gradient` returns axis 0 first.
- `A * B` is element-wise; the matrix product is `A @ B`.
- Indices start at 0, and `a[0:3]` excludes index 3.
- Never pass `order="F"` to `reshape`: mixed with the defaults, it transposes a
  field without raising anything.

## Origin and license

`arfield` is developed by Jhon F. Pazos Ospina at the Escuela de Ingeniería
Mecánica, Universidad del Valle (Cali, Colombia).

**License: pending.** No license is granted yet; `pyproject.toml` declares
`LicenseRef-Pending`.

## Use of AI tools

The author designs `arfield`, wrote its numerical core, decides every change,
and is responsible for its validation, its performance and every result. The
package grew out of a single-file implementation of the whole method written
by the author, which fixed the chain of steps, the array shapes and most of
the function signatures before any module existed.

Development is assisted by AI tools (Anthropic's Claude, including Claude
Code), and their part is uneven across the package. `mesh` and `radiator`
were written mostly by the tool under the author's direction, as were the
performance and multi-case changes made after v0.3.0. In the rest of the
package the author wrote the code, and the tool helped with diagnosis and
numerical experiments, docstrings, part of the tests, design records, review
and later refactoring. The tool also assists with version control and project
infrastructure: branches and pull requests, continuous integration and
packaging configuration. Nothing is merged without the author's review.

Some commits carry a `Co-authored-by: Claude ...` line added by the tool. It
is not a reliable record of who wrote what and is no longer added; this
statement applies to the whole repository. A detailed statement will
accompany the first release.

## Citing

A versioned release with a DOI will follow once the license is settled. Until
then, cite the repository URL and the commit you used.

## References

- D. Placko and T. Kundu, *DPSM for Modeling Engineering Problems*, Wiley
  (2007).
- G. H. Koopmann, L. Song and J. B. Fahnline, "A method for computing
  acoustic fields based on the principle of wave superposition," *J. Acoust.
  Soc. Am.* 86(6), 2433–2438 (1989), doi:10.1121/1.398450.
- G. Fairweather and A. Karageorghis, "The method of fundamental solutions for
  elliptic boundary value problems," *Adv. Comput. Math.* 9, 69–95 (1998).
- J. Cheng, W. Lin and Y.-X. Qin, "Extension of the distributed point source
  method for ultrasonic field modeling," *Ultrasonics* 51(5), 571–580 (2011).
- L. P. Gor'kov, *Sov. Phys. Dokl.* 6, 773 (1962).
- A. Marzo, S. A. Seah, B. W. Drinkwater, D. R. Sahoo, B. Long and S.
  Subramanian, "Holographic acoustic elements for manipulation of levitated
  objects," *Nat. Commun.* 6, 8661 (2015), doi:10.1038/ncomms9661. <!-- codespell:ignore -->
- H. Bruus, "Acoustofluidics 7: The acoustic radiation force on small
  particles," *Lab Chip* 12, 1014 (2012).
- J. F. Pazos Ospina et al., "Particle-size effect in airborne standing-wave
  acoustic levitation," *Phys. Rev. Applied* 18, 034026 (2022).
