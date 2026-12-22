# `evaluate_spharms`

Standalone command-line utility for pre-evaluating coil-specific spherical harmonic coefficients (`.grad` / `.coef`) on a physical 3D grid once and saving the result as a reusable `.npz` archive. Centers can then distribute the `.npz` file and pass it via `-p` / `--preeval` to `dwigradunwarp` or `voxelwise_bmatrix` for faster repeated processing on data from the same scanner hardware.

```{argparse}
:module: dwigradunwarp.cli.evaluate_spharms
:func: build_parser
:prog: evaluate_spharms
```
