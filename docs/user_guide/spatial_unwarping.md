# Spatial Unwarping

Spatial gradient nonlinearity correction removes geometric distortions caused by deviations of the physical MRI gradient coils from ideal linearity.

## How It Works

1. **Spherical harmonic evaluation**: The coil-specific spherical harmonic expansion is evaluated on a 3D physical grid bounded by `--fovmin` and `--fovmax` (default: `-0.30` m to `0.30` m for Siemens) with `--numpoints` samples per axis (default: `60`). Alternatively, a pre-evaluated `.npz` grid (`-p` / `--preeval`) can be loaded directly to skip this step.
2. **Coordinate mapping**: The voxel grid of the input DWI image is transformed into physical coordinates, displaced according to the interpolated harmonic warp field, and mapped back to voxel indices.
3. **Jacobian intensity correction**: Unless `--nojac` is specified, resampled intensities are modulated by the determinant of the local warp Jacobian to account for voxel volume compression/expansion.
4. **4D resampling**: Each diffusion volume in a 4D DWI dataset is resampled using `scipy.ndimage.map_coordinates` with spline order `--interp_order` (`0`–`5`; `1` = linear default, `3` = cubic spline recommended for higher quality). Parallel execution across volumes is supported via `-t` / `--njobs` (use `-1` for all available CPUs).

## Optional Warp & Diagnostic Outputs

When running `dwigradunwarp`, you can save intermediate spatial warp fields:

- `--save-jac` — Jacobian determinant volume.
- `--save-fullwarp-abs` — Absolute full warp field in FSL scaled-mm coordinates (`*_fullwarp-abs.nii`). This can later be reused as input to `voxelwise_bmatrix --fullwarp`.
- `--save-fullwarp-rel` — Relative displacement warp field.
- `--warp` — Apply forward warping instead of unwarping.
- `--legacy-mode` — Run the original single-volume `gradunwarp` routine (intended for validation only).

## Python API Example

```python
from dwigradunwarp import Unwarper, coeffs, utils

vol, affine = utils.get_vol_affine("dwi.nii.gz")
coil_coeffs = coeffs.get_coefficients("siemens", "coeff.grad")

unwarper = Unwarper(
    vol,
    affine,
    vendor="siemens",
    coeffs=coil_coeffs,
    fileName="dwi.nii.gz",
    order=3,
    n_jobs=-1,
)
unwarper.run()
```
