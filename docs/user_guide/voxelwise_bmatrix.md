# Voxelwise B-matrix Estimation

In addition to spatial geometric distortion, gradient nonlinearities alter the effective diffusion-weighting amplitude ($b$-value) and direction ($\mathbf{g}$) at every voxel. `dwigradunwarp` estimates these spatially varying diffusion encoding parameters in pure Python following the **Bammer et al. (2003)** convention and the HCP/FSL `calc_grad_perc_dev` framework.

## Mathematical Formulation

Let $\mathbf{fw}(\mathbf{r}) = (fw_x, fw_y, fw_z)$ denote the absolute warp field in FSL scaled-mm coordinates. The voxelwise $3 \times 3$ gradient deviation tensor $L$ is defined as:

$$
L_{ij} = \frac{\partial \, fw_j}{\partial r_i}
$$

(i.e. column $j$ of $L$ is the spatial gradient $\nabla fw_j$).

Given nominal $b$-values $b$ and unit gradient directions $\mathbf{g}$, define the nominal $q$-vector $\mathbf{q} = \sqrt{b}\,\mathbf{g}$. At each voxel, the effective diffusion encoding is:

$$
\begin{aligned}
\mathbf{q}_{\text{eff}} &= L \mathbf{q}, \\
b_{\text{eff}} &= \|\mathbf{q}_{\text{eff}}\|^2, \\
\mathbf{g}_{\text{eff}} &= \frac{\mathbf{q}_{\text{eff}}}{\|\mathbf{q}_{\text{eff}}\|}, \\
B_{\text{eff}} &= \mathbf{q}_{\text{eff}} \mathbf{q}_{\text{eff}}^\top = L B L^\top.
\end{aligned}
$$

For $b_0$ volumes ($b \le b_{0,\text{thresh}}$), $\mathbf{g}_{\text{eff}}$ is set to $\mathbf{0}$.

## Boundary Handling Modes

When differentiating `fullWarp_abs` via {func}`~dwigradunwarp.bmatrix.calc_grad_dev`, two finite-difference boundary modes are available via `--boundary-mode`:

- **`gradient`** *(default)*: Uses `numpy.gradient` (central differences in the interior and first-order one-sided differences at volume boundaries). Exact for linear/identity warps everywhere.
- **`fsl`**: Replicates FSL's `calc_grad_perc_dev` `lr*grad` zero-padded boundary behavior for exact numerical regression against FSL.

Neurological orientations ($\det(A_{3\times 3}) > 0$) are handled automatically by negating the $x$-axis spacing so that an identity warp yields $L = +I$.

## Output Formats

Control output representation via `-bf` / `--bmat_format`:

| Option | Output files | Shapes |
| :--- | :--- | :--- |
| `bvec_bval` *(default)* | `*_voxelwise-bval.nii`, `*_voxelwise-bvec.nii` | `(nx, ny, nz, nv)` and `(nx, ny, nz, nv, 3)` |
| `bmat` | `*_voxelwise-bmat.nii` | `(nx, ny, nz, nv, 3, 3)` |
| `both` | All three files above | — |   

Good to know: the file size scales linearly. For example, for a standard high-resoltuion DWI dataset (1GB .nii float32 file), `*_voxelwise-bvec.nii` would be 3GB and the `*_voxelwise-bmat.nii` would be 9GB. 

To obtain the **B-matrix** from the separate voxelwise bvecs and bvals, you can simply calculate the outer product of the gradient vectors scaled by the *b-value* as:  

$$
\mathbf{B}_{\text{eff}} = b_{\text{eff}} \mathbf{g}_{\text{eff}} \mathbf{g}_{\text{eff}}^\top
$$

with $\mathbf{g}_{\text{eff}}$ being the voxelwise gradient vector and $b_{\text{eff}}$ the b-value.

Passing `--save-grad-dev` additionally saves `*_grad-dev.nii` with shape `(nx, ny, nz, 9)` in HCP/FSL channel order (`[dfw_x/dx, dfw_x/dy, dfw_x/dz, dfw_y/dx, ...]`).

Passing `--mask` restricts computation to voxels inside a 3D binary mask, substantially reducing runtime and memory usage.

## Python API Example

```python
import nibabel as nib
from dwigradunwarp import (
    calc_grad_dev,
    compute_voxelwise_btable,
    save_bmatrix_outputs,
)
from dwigradunwarp.io import load_fsl_bvals_bvecs

fw_img = nib.load("subj_fullwarp-abs.nii")
L = calc_grad_dev(
    fw_img.get_fdata(),
    pixdims=fw_img.header.get_zooms()[:3],
    affine=fw_img.affine,
)
bvals, bvecs = load_fsl_bvals_bvecs("dwi.bval", "dwi.bvec")

result = compute_voxelwise_btable(L, bvals=bvals, bvecs=bvecs, bmat_format="bvec_bval")
save_bmatrix_outputs(result, affine=fw_img.affine, outprefix="subj", save_grad_dev=True)
```
