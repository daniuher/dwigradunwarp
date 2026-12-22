# Spatial Unwarping

Spatial gradient nonlinearity correction removes geometric distortions caused by deviations of the physical MRI gradient coils from ideal linearity.

## How It Works

1. **Spherical harmonic evaluation**: The coil-specific spherical harmonic expansion is evaluated on a 3D physical grid bounded by `--fovmin` and `--fovmax` (default: `-0.30` m to `0.30` m for Siemens) with `--numpoints` samples per axis (default: `60`). Alternatively, a pre-evaluated `.npz` grid (`-p` / `--preeval`) can be loaded directly to skip this step.
2. **Coordinate mapping**: The voxel grid of the input DWI image is transformed into physical coordinates, displaced according to the interpolated harmonic warp field, and mapped back to voxel indices.
3. **Jacobian intensity correction**: Unless `--nojac` is specified, resampled intensities are modulated by the determinant of the local warp Jacobian to account for voxel volume compression/expansion.
4. **4D resampling**: Each diffusion volume in a 4D DWI dataset is resampled using `scipy.ndimage.map_coordinates` with spline order `--interp_order` (`0`–`5`; `1` = linear default, `3` = cubic spline recommended for higher quality). Parallel execution across volumes is supported via `-t` / `--njobs` (use `-1` for all available CPUs).

## Note on the Jacobian

- `--jacobian-mode` - \["fixed", "original"\] 

The flag `--jacobian-mode` has been added to the `dwigradunwarp` specifying the computation mode: **"fixed"** (default) acknowledges the upstream gradunwarp x/y derivative swap from meshgrid xy-indexing (see [Issue #28 on the gradunwarp GitHub](https://github.com/Washington-University/gradunwarp/issues/28)). **"original"** replicates legacy upstream gradunwarp behavior. This parameter only affects the Jacobian intensity modulation and does not affect the spatial warp field nor the voxelwise B-matrix. The original HCP diffusion processing pipeline calls "gradient_unwarp.py" with the "-n" flag (which signals "no Jacobian modulation") and then uses "convertwarp" to output the Jacobian based on fullwarp differentiation. You can investigate this yourself at [Washington-University/HCPpipelines/global/scripts/GradientDistortionUnwarp.sh, lines 81-88](https://github.com/Washington-University/HCPpipelines/blob/ec7295569797d08deae36df1821bb07e40c65cea/global/scripts/GradientDistortionUnwarp.sh#L81).  

As such, the "fixed" mode was validated against "convertwarp" and produced near-identical results, with only a ~1e-3 offset, most likely stemming from the fact that dwigradunwarp uses central differentiation (i.e. interpolated at voxel centers) via np.gradient, while "convertwarp" uses something else that seems to shift the evaluation slightly toward the voxel edge. Whether the HCP solution via convertwarp was intentional as a workaround for the axis swap in gradunwarp is unclear to me, but it would make sense I think. "dwigradunwarp" provides this option to facilitate both avenues.

## Optional Warp & Diagnostic Outputs

When running `dwigradunwarp`, you can save intermediate spatial warp fields:

- `--save-jac` - Jacobian determinant volume.
- `--save-fullwarp-abs` - Absolute full warp field in FSL scaled-mm coordinates (`*_fullwarp-abs.nii`). This can later be reused as input to `voxelwise_bmatrix --fullwarp`.
- `--save-fullwarp-rel` - Relative displacement warp field. Currently remains untested.
- `--save-grad-dev` - 
- `--warp` - Apply forward warping instead of unwarping.
- `--legacy-mode` - Run the original single-volume `gradunwarp` routine (intended for validation only).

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
