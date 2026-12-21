# Quickstart

This page demonstrates the most common `dwigradunwarp` workflows.

## Prerequisites

You need:

1. A 4D (or 3D) DWI volume in `.nii`, `.nii.gz`, `.mgh`, `.mgz`, or `.mif` format.
2. Coil-specific gradient nonlinearity spherical harmonic coefficients (`.grad` or `.coef` file from the scanner vendor) **or** a pre-evaluated `.npz` file.
3. For voxelwise B-matrix estimation on non-`.mif` inputs: the nominal FSL-format `.bval` and `.bvec` files. For `.mif` inputs, make sure the `.mif` file has embedded the `dw_scheme` in its header (via `-fslgrad` MRtrix flag). Then it will be read automatically.

## Full Pipeline (Spatial Unwarping + Voxelwise B-matrix)

::::{tab-set}

:::{tab-item} NIFTI + .bval/.bvec
```bash
dwigradunwarp \
    -i /path/to/dwi.nii(.gz) \
    -g /path/to/coeff.grad \
    -o /path/to/output_prefix \
    --bval /path/to/dwi.bval \
    --bvec /path/to/dwi.bvec \
    --save-qc
```
:::

:::{tab-item} MRtrix .mif
```bash
dwigradunwarp \
    -i /path/to/dwi.mif \
    -g /path/to/coeff.grad \
    -o /path/to/output_prefix \
    --save-qc
```
:::

::::

This writes the spatially unwarped DWI volume together with:

- `<output_prefix>_voxelwise-bval.nii` — voxelwise corrected b-values
- `<output_prefix>_voxelwise-bvec.nii` — voxelwise corrected unit gradient vectors
- `<output_prefix>_qc-perc-dev-bval.nii` — b-value percentage deviation map (when `--save-qc` is set)
- `<output_prefix>_qc-angle-dev-bvec.nii` — b-vector angular deviation map in degrees (when `--save-qc` is set)

## Spatial Unwarping Only

To skip voxelwise B-matrix estimation, pass `--no-voxelwise_bmatrix`:

```bash
dwigradunwarp \
    -i /path/to/dwi.nii.gz \
    -g /path/to/coeff.grad \
    -o /path/to/output_prefix \
    --no-voxelwise_bmatrix
```

## Standalone Voxelwise B-matrix Estimation

If you already have an absolute full warp (`*_fullwarp-abs.nii`), an HCP/FSL 9-volume gradient deviation tensor (`grad_dev.nii`), or separate `calc_grad_perc_dev` `_x`/`_y`/`_z` volumes, you can run `voxelwise_bmatrix` directly without resampling the DWI data:

```bash
voxelwise_bmatrix \
    --fullwarp /path/to/output_prefix_fullwarp-abs.nii \
    --bval /path/to/dwi.bval \
    --bvec /path/to/dwi.bvec \
    -o /path/to/output_prefix \
    --save-qc
```

## Using Multithreading and Higher-Order Interpolation

For faster 4D resampling and higher interpolation accuracy (cubic spline):

```bash
dwigradunwarp \
    -i /path/to/dwi.nii.gz \
    -g /path/to/coeff.grad \
    -o /path/to/output_prefix \
    --bval /path/to/dwi.bval \
    --bvec /path/to/dwi.bvec \
    --interp_order 3 \
    -t -1
```

See the {doc}`user_guide/index` and {doc}`cli/index` for all options and details.
