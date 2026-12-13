# Runs behind the factor on xi

The measurements behind ADR 0022 and the docstring of
`source.lattice_factor`. Each file gives its date, machine and command in its
header; the commits named there are of the branch where they ran,
`experiment/xi-factor-per-mesh`, whose content reached `main` squashed.

- `ring_calib.py`, `ring_sweep.py`, `bench_meshes.py` and their `.txt`: the
  factor integrated over the real cells of the ring and hexagonal lattices
  (Stop 1).
- `b5_main.txt`, `b5_branch.txt`: the validation bench at Stop 2, `main`
  against the factor applied by lattice.
- `b5_default_one.txt`: the bench with the factor optional, default 1.
- `cap_oneil.py`: Fibonacci cap against O'Neil on the axis.
- `resonance_cond.py`, `peak_probe.py`: the rigid sphere near and on the
  peak of `k a_s`, with and without the factor.
- `linf_where.py`: where the L-inf of the piston axis falls.
- `b5_pr_b.txt`: the bench of the second PR, with the resonance test of `main`.
- `alpha_sensitivity.py`: the bias at `xi*` and its sensitivity to `xi`
  across `alpha`.
