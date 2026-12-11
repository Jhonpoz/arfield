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

> **Status: alpha (0.x).** The API may still change. See
> [Scope and limitations](#scope-and-limitations) before relying on a result.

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

## Quick start

Everything is in SI units. The wavenumber `kf` is always passed explicitly:
the frequency belongs to your experiment, not to the medium.

### 1. Pressure on the axis of a flat piston

```python
import numpy as np
import arfield as arf
from arfield import mesh

air = arf.Medium(c=343.0, rho=1.2)
kf = 2 * np.pi * 40e3 / air.c            # 40 kHz in air
wavelength = 2 * np.pi / kf

piston = mesh.circle(4.95e-3, wavelength / 20)         # radius, node spacing
rad = arf.Radiator(piston, 1.0, kf, air)               # v0 = 1 m/s, solved once

z = np.linspace(5e-3, 60e-3, 200)
axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])   # (M, 3)

p = rad.field(axis).pressure(rad.strengths)            # (M,) complex, in Pa
```

`Radiator` places the sources and solves for their strengths once.
`rad.field(points)` returns a `Field` holding the tables for those points;
pass it the strengths to get each quantity.

![On-axis pressure of the piston](docs/figures/piston_axis.png)

*On-axis `|p|` of this piston, both solvers against the closed form for a
baffled piston (Placko and Kundu, Eq. 1.16b).*

### 2. Pressure, Gor'kov potential and force on a plane

Points always travel as a flat `(M, 3)` list. Going from a grid to the list
and back takes two lines, and the grid must be built with `indexing="ij"`:

```python
from arfield import gorkov

x = np.linspace(-10e-3, 10e-3, 81)
z = np.linspace(5e-3, 40e-3, 141)
X, Z = np.meshgrid(x, z, indexing="ij")                             # axis 0 = x
plane = np.stack([X, np.zeros_like(X), Z], axis=-1).reshape(-1, 3)  # grid -> list

f = rad.field(plane)          # one Field: the three quantities share its tables
A = rad.strengths
p = f.pressure(A)             # (M,)
v = f.velocity(A)             # (M, 3)
dv = f.velocity_gradient(A)   # (M, 3, 3)

eps = arf.Particle(radius=1e-3, rho=13.8, c_l=900.0, c_t=700.0)  # expanded polystyrene
U = gorkov.potential(p, v, eps, air)            # (M,) J
F = gorkov.force(p, v, dv, kf, eps, air)        # (M, 3) N

U_map = U.reshape(X.shape)                      # list -> grid, shape (nx, nz)
Fz_map = F[:, 2].reshape(X.shape)
```

### 3. A focused spherical cap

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

![Pressure of the focused cap on the xz plane](docs/figures/cap_pressure_xz.png)

*`|p|` of this cap on the xz plane; `+` marks the center of curvature.*

![Gor'kov potential and axial force of the focused cap](docs/figures/cap_gorkov_xz.png)

*Gor'kov potential `U` and force `F_z` of this cap on the same plane, for the
bead of section 2, computed as in that section.*

Every constructor in `arfield.mesh` returns the same `Mesh`, placed with
`center` and `axis`. Surfaces: `circle` (rings by default; `"vogel"`, `"hex"`
or `"rect"` with `lattice`), `rectangle` (a grid, with `grid_shape` to reshape
per-node results), `hex_rectangle`, `sphere` (closed, cap, or a zone with
`inner_angle`), `cone` (full or truncated, concave by default),
`surface_of_revolution` for any profile `(rho, z)` turned about an axis,
including one built from measured points with `profile_from_points`, and
`plane_from_points` for any flat outline whose nodes and areas you choose.
Curves, which carry points only and serve to observe: `line`, `arc` and
`curve_from_points`.

![Disc, spherical cap and cone meshes](docs/figures/meshes.png)

*Disc, cap and cone meshed on the surface, with some of their normals.*

### Phase and amplitude per node

`v0` can be a complex array with one value per node, so each part of the
surface can carry its own amplitude and phase. A piston split in two halves
driven in antiphase:

```python
v0 = np.where(piston.points[:, 0] > 0, np.exp(1j * np.pi), 1.0)
rad = arf.Radiator(piston, v0, kf, air)
```

### Choosing the solver

```python
arf.Radiator(piston, 1.0, kf, air)                     # solver="solved", the default
arf.Radiator(piston, 1.0, kf, air, solver="baffled")   # Rayleigh integral
```

`"solved"` imposes the normal velocity on the surface and solves a linear
system; every part of the surface feels every other. It holds for any
geometry. `"baffled"` assigns each element the strength the discretized
Rayleigh integral gives it, with no interaction. It is valid **only for a
surface in a rigid infinite baffle**. On a pulsating sphere or a deep cone it
returns plausible numbers that are wrong by tens of percent.

### Before solving: estimate the memory

The system matrix is dense: `16 * N**2` bytes for `N = len(surface)` sources,
and assembly needs several times that while it runs. Check `len(surface)`
before you build a `Radiator`. Halving the node spacing multiplies `N` by
four and the memory by sixteen.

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
- Rigid sphere lit by a point source, against the exact series.
- Piston facing a rigid plate, against the piston and its image.

Run them with `pytest -m slow validation/ -s`. The Gor'kov module is tested
against the closed form for a plane standing wave, to machine precision.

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
- **Accuracy.** The method converges slowly with mesh refinement: expect errors of a
  few percent on validated cases, and refine until the quantity you need stops
  changing. Pressure nulls are reproduced in position, not in depth.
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

The author designs and programs `arfield`, and is responsible for its
validation and every result. Development is assisted by AI tools (Anthropic's
Claude, including Claude Code). Commits that end with a
`Co-authored-by: Claude ...` line were made through Claude Code; the line
records the tool's part in that commit. A detailed statement will accompany
the first release.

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
- H. Bruus, "Acoustofluidics 7: The acoustic radiation force on small
  particles," *Lab Chip* 12, 1014 (2012).
- J. F. Pazos Ospina et al., "Particle-size effect in airborne standing-wave
  acoustic levitation," *Phys. Rev. Applied* 18, 034026 (2022).
