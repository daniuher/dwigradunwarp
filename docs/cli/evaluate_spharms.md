# `evaluate_spharms`

:::{note}
This command is currently under development and not yet implemented in `dwigradunwarp.cli.evaluate_spharms`.
:::

## Planned Purpose

`evaluate_spharms` will evaluate coil-specific spherical harmonic coefficients (`.grad` / `.coef`) on a physical 3D grid once and save the result as a `.npz` archive. Centers can then distribute the `.npz` file and pass it via `-p` / `--preeval` to `dwigradunwarp` or `voxelwise_bmatrix` for faster repeated processing on data from the same scanner hardware.
