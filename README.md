# arfield

Python simulator of acoustic fields and Gor'kov radiation forces for acoustic
levitation, based on the distributed point source method (DPSM).

`arfield` is a Python simulator of the acoustic field of radiating surfaces,
with Gor'kov radiation-force analysis for the design of acoustic traps. It
builds on a well-established method, the equivalent source method (also known
as the method of fundamental solutions, or wave superposition), in the
formulation known in ultrasonics as the distributed point source method (DPSM;
Placko and Kundu, 2007), and provides an open, validated and documented
implementation of it.

It adds two things to that formulation. A closed-form rule places each
collocation point at a tangential offset within its cell, so that one
evaluation of each source's own field reproduces its average over a disc of the
cell's area, and the amplitude-scaling step of the original method is no longer
needed. And curved surfaces are meshed directly on the surface with equal area
per node, never by projection from a plane.

Validated against closed-form and series solutions, with relative errors as
low as 0.8 %. See [`validation/`](validation/README.md) for every case, mesh
and error norm, and [Scope and limitations](#scope-and-limitations) for where
the method fails.

> **Status: alpha (0.x).** The API may still change. See
> [Scope and limitations](#scope-and-limitations) before relying on a result.

<p align="center">
  <img src="docs/figures/overview.png" alt="A twin trap of 36 emitters facing a rigid reflector" width="860">
</p>

*A single-axis levitator at 40 kHz in air: a cap of 36 emitters, like one half
of TinyLev (Marzo et al., 2017) but on a geometry of the figure script's own,
facing a flat rigid reflector. The emitters are 10 mm discs in rings of 6, 12
and 18 on a sphere of 60 mm radius; the reflector, of 30 mm radius, sits 15 mm
above the center of the sphere. The emitters with `x > 0`
are driven in antiphase with the rest, a stationary twin trap; emitters and
reflector are solved as one coupled system. Left: the point sources, the
emitters' by phase. Middle: `|p|` on the xz plane. Right, on the same plane,
for a 2 mm expanded polystyrene bead: the axial force `F_z` and the Gor'kov
potential `U`. The bead is trapped off the axis, at `x = ±7 mm`, from
`z = 3` to `13 mm`: the minima of `U` there are about six times deeper than
those on the axis. An example, not a validated case: see
[`validation/`](validation/README.md) for what is validated.*

## Contents

- [Installation](#installation)
- [Validation and a first example](#validation-and-a-first-example)
- [Documentation](#documentation)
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

`arfield` itself needs only NumPy and SciPy. The examples also use
matplotlib, which the environment above already includes.

Without conda, in any Python 3.12 or later environment:

```bash
pip install -e . matplotlib
```

## Validation and a first example

A flat circular transducer of 5 mm² in water at 5 MHz, the case of Placko
and Kundu, Fig. 1.35, with the 259 sources the book uses. Describe the
surface, give it a normal velocity, and ask for the pressure on the axis:

```python
import numpy as np

import arfield as arf
from arfield import mesh

water = arf.Medium(c=1500.0, rho=1000.0)
kf = 2 * np.pi * 5.0e6 / water.c  # 5 MHz
area = 5.0e-6  # 5 mm^2
a = np.sqrt(area / np.pi)  # radius, 1.26 mm
v0 = 1.0  # normal velocity, m/s
pitch = np.sqrt(2 * area / (np.sqrt(3) * 259))  # node spacing for 259 nodes

rings = mesh.circle(a, pitch)  # for the solved branch
rad = arf.Radiator(rings, v0, kf, water)  # solver="solved", the default

z = np.linspace(pitch, 15e-3, 1500)
axis = np.column_stack([np.zeros_like(z), np.zeros_like(z), z])  # (M, 3)
p = rad.field(axis).pressure(rad.strengths)  # (M,) complex, Pa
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

The full script, with the closed form, the baffled branch and the map on the
xz plane, is [`examples/01_piston_placko.py`](examples/01_piston_placko.py).

## Documentation

- **[User guide](docs/user_guide.md)**: the method in five steps, two ways to
  describe a surface, worked examples (a piston, a reflector, two facing
  transducers, a phased array), the rest of the API, optional features,
  conventions, validation and known limits.
- **[`examples/`](examples/)**: the scripts of the guide, each one runs as it
  is.
- **[`validation/`](validation/README.md)**: every benchmark, with its mesh,
  reference and error norm.
- **[`docs/adr/`](docs/adr/)**: the design decisions.

## Scope and limitations

- **One homogeneous, lossless fluid.** No layered or heterogeneous media.
- **Surfaces interact only inside one `Radiator`.** Several surfaces are
  solved as one coupled system by `Radiator.from_surfaces`; separate
  `Radiator` objects do not see each other.
- **Accuracy.** The solved branch has a floor near 2 % in pressure that mesh
  refinement lowers only slowly.
- **Closed surfaces have fictitious resonances.** No CHIEF or Burton–Miller
  treatment is implemented.
- **Gor'kov holds for particles small against the wavelength (`ka << 1`).**

The [known limits](docs/user_guide.md#known-limits) of the user guide give
each in full.

## Roadmap

- Radiation forces on finite-size particles.
- Phase control across several elements, validated against the expected node
  shift, and phase optimization.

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
- A. Marzo, A. Barnes and B. W. Drinkwater, "TinyLev: A multi-emitter
  single-axis acoustic levitator," *Rev. Sci. Instrum.* 88, 085105 (2017),
  doi:10.1063/1.4989995.
- H. Bruus, "Acoustofluidics 7: The acoustic radiation force on small
  particles," *Lab Chip* 12, 1014 (2012).
- J. F. Pazos Ospina et al., "Particle-size effect in airborne standing-wave
  acoustic levitation," *Phys. Rev. Applied* 18, 034026 (2022).
