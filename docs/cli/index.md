# Command-Line Reference

`dwigradunwarp` exposes four console entry points (defined in `pyproject.toml`):

| Command | Description |
| :--- | :--- |
| {doc}`dwigradunwarp` | Full pipeline: spatial unwarping of 4D DWI data plus voxelwise B-matrix & QA estimation. |
| {doc}`voxelwise_bmatrix` | Standalone voxelwise B-matrix and QA estimation from warp fields, deviation tensors, or coil coefficients. |
| {doc}`gradient_unwarp` | Spatial unwarping tool compatible with the original HCP `gradient_unwarp.py` interface. |
| {doc}`evaluate_spharms` | Pre-evaluate coil spherical harmonics into a reusable `.npz` archive for `-p` / `--preeval`. |

:::{toctree}
:maxdepth: 1

dwigradunwarp
voxelwise_bmatrix
gradient_unwarp
evaluate_spharms
:::
