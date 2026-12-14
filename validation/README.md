# Validation benchmarks

Physical benchmarks against closed-form solutions and published references.
They answer a different question from `tests/`: a unit test asks whether the
code changed, a benchmark asks whether the method reproduces the physics on
the case that matters. The two are kept apart because they fail for
different reasons and are read by different people.

| | `tests/` | `validation/` |
|---|---|---|
| question | did the code change? | does the method reproduce the physics? |
| case | small, seconds | the real case, the real mesh, minutes |
| reference | a formula or a stored array | a closed form from the book or a paper |
| runs | every push, `pytest` | before a tag, by hand |
| marker | none | `@pytest.mark.slow` |

There is no numerical relation between the small case of a unit test and the
real case of a benchmark. A tolerance measured here does not transfer there.

## Running

Not run on push. `pytest` alone collects `tests/` only (`testpaths` in
`pyproject.toml`); the benchmarks are reached by naming the directory:

    pytest validation/ -m slow -s

The `-s` matters. Every benchmark prints the tables the log book records,
and pytest swallows `print` unless told not to. Figures are written to
`validation/figures/`; that directory is git-ignored except for this note,
and the CI workflow uploads it as an artifact.

The whole set takes about five minutes on one core. Memory peaks at the
finest piston mesh, 4106 sources, well under a gigabyte.

## Reading a benchmark

Each one plots three curves, not two: the closed form, the solved DPSM
branch and the discretised Rayleigh branch. The disagreement pattern says
where a fault is. A solved curve that leaves the other two blames the
linear system; two numerical curves that leave the closed form together
blame the kernel or the mesh.

Tolerances are provisional and marked `[C]` in each file, with the value
measured when the file was written in a comment next to them. The rule is
that they get tightened to the figure the log book records, never loosened;
a benchmark that starts failing is a finding, not a tolerance to move.

Two floors are expected and asserted as plateaus, not as convergence:

- The solved branch of the flat piston sits 2 to 3 per cent from Eq.
  (1.16b) at every mesh density. The cause is the retreat `rs` of the
  sources: the layer radiates from `z = -rs`, an implicit baffle behind the
  surface. Lowering `alpha` from 0.25 to 0.02 takes the near floor from 4.08
  to 0.74 per cent at lambda/4 (log book, 8 Dec 2026). It is not the
  missing baffle, as `HALLAZGOS_hito1.md`, section 7, first read it: a rigid
  flange around the piston, a ring with `v0 = 0`, halves the far error and
  leaves the near floor at about 2 per cent (log book, 4 Dec 2026).
- The Rayleigh branch on the pulsating sphere is twice the closed form,
  because `baffled_strength` carries the baffle's factor of two by design.
  The benchmark asserts that it fails.

## Benchmarks

| File | Milestone | Case | Reference | Norm | Asserts |
|---|---|---|---|---|---|
| `test_piston_axis.py` | 1 | flat piston, 5 mm², 1 MHz, water | Eq. (1.16b), Fig. 1.35 | relative L2 of `\|p\|`; also L∞ and AE | Rayleigh identity on the source plane; solved plateau; error vs mesh table; cond vs alpha |
| `test_piston_directivity.py` | 1 | same piston, far-field arc at 100 πa²/λ | 2 J₁(ka sinθ) / (ka sinθ) | relative L2 of the pattern `\|p\| / max\|p\|` | both branches; null position; error falls with mesh; alpha comparison |
| `test_pulsating_sphere.py` | C | sphere, a = 382 µm, 5 MHz, water, ka = 8 | radial closed form | relative L2 of `\|p\|`; phase error in degrees | modulus, phase, angular spread; Rayleigh at 2×; cond and fictitious resonances printed; factor on ξ printed |
| `test_gorkov_chain.py` | 5 | pulsating sphere, a = 3 mm, and the 4.95 mm piston axis; 40 kHz, air, EPS bead | closed-form p, p′, p″ of each; Eq. (1.16b) | `rms(num − ref) / max\|ref\|` | U and F through mesh, `Radiator`, `Field` and `gorkov`; force direction; error does not grow (sphere, baffled piston, solved piston beyond 6 mm); ceiling on the near floor of the solved piston |
| `test_rigid_sphere.py` | reflection | rigid sphere, a = 5 mm, lit by a point source at 3a; 40 kHz, air, ka = 3.66 | exact spherical-harmonic series | relative L2 of complex `p` | complex p on two arcs; error falls with mesh; fictitious resonances reach the field on the peak of `k a_s`, with or without the factor on ξ |
| `test_facing_pistons.py` | reflection | two 4.95 mm pistons facing each other in phase, 60 mm apart; 40 kHz, air | Eq. (1.16b) of each, summed | relative L2 of `\|p\|`; shift of the minima | baffled branch falls with the mesh; minima positions; symmetry about the mid plane; solved, summed and coupled, printed only |
| `test_rigid_plate.py` | reflection | 5 mm piston facing a rigid disc at 20 mm; 40 kHz, air | piston and its image, from the package (exception explained in the file) | relative L2 of complex `p` | complex p on the axis; error falls as the plate grows; the reference has v_z = 0 on the wall |

The norms differ from file to file, so two figures from different rows are
not on one scale. A relative L2 of `|p|` ignores phase; one of complex `p`
does not.

## Adding one

- Mark it `slow` at module level: `pytestmark = pytest.mark.slow`.
- State the reference in the module docstring: equation, figure or paper.
- Compute the closed form in the file, by hand. A benchmark that imports its
  reference from the package is testing the package against itself.
- Put the case in named constants at the top, tolerances last, each with the
  measured value that justified it and the date.
- Print the table the log book will need, and save a figure.
- State the error norm, and add it to the table above.
- Add a row to the table above.
