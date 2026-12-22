# Input & Output Formats

## Imaging Data

`dwigradunwarp` supports 3D and 4D MRI datasets in the following formats:

| Format | Extensions | Notes |
| :--- | :--- | :--- |
| **NIFTI** | `.nii`, `.nii.gz` | Requires external FSL `.bval` and `.bvec` files when estimating the voxelwise B-matrix. |
| **Freesurfer MGH** | `.mgh`, `.mgz` | Requires external FSL `.bval` and `.bvec` files when estimating the voxelwise B-matrix. |
| **MRtrix** | `.mif` (and `.mif.gz`) | Diffusion gradient table (`dw_scheme`) is automatically read from the header and rotated from scanner RAS into FSL image-axis coordinates. WARNING: If you used `-json_import` on your input `dwi.mif` file and set for `dwigradunwarp ... -f mif`, then the output GNL-corrected volume will not contain the `.json` fields. I think this should be possible to implement but may be a bit more time-consuming. For now, when using `.mif`, please be aware that the metadata is not propagated through the pipeline and therefore you may want to keep a sidecar `.json` available along. |

:::{note}
The output file format for the spatially unwarped volume can be set via `-f` / `--outformat` (default: `nii`). Voxelwise B-matrix, gradient deviation tensor, and QA outputs are written as NIFTI (`.nii`) files.
:::

## Gradient Coil Coefficients

You must provide **one** of the following mutually exclusive sources describing the gradient coil nonlinearity:

- **`-g` / `--gradfile`** — Siemens `.grad` spherical harmonic coefficient file.
- **`-c` / `--coeffile`** — Siemens/GE `.coef` spherical harmonic coefficient file.
- **`-p` / `--preeval`** — Pre-evaluated spherical harmonic displacement grid saved as a `.npz` archive. Pre-evaluating once per scanner/coil allows fast repeated processing across subjects.

## Diffusion Gradient Tables

- **FSL format** (`--bval`, `--bvec`): Standard 1D `.bval` text file and `3 x N` (or `N x 3`) `.bvec` text file. Non-zero gradient vectors are automatically normalized to unit length.
- **MRtrix `.mif`**: Automatically parsed via `dw_scheme` (`[gx, gy, gz, b]`). Scanner-space RAS directions are converted to FSL image-axis coordinates using the image affine (including the neurological x-axis sign flip when $\det(A_{3\times 3}) > 0$).
