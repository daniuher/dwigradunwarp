# Quality Assessment (QA)

Passing `--save-qc` to either `dwigradunwarp` (with voxelwise B-matrix enabled) or `voxelwise_bmatrix` generates voxelwise quality assessment maps quantifying how strongly gradient nonlinearity perturbs the diffusion acquisition.

## Generated QA Maps

1. **b-value Percentage Deviation** (`<outprefix>_qc-perc-dev-bval.nii`, shape `(nx, ny, nz, nv)`):

   $$
   \Delta b_{\%} = 100 \cdot \frac{b_{\text{eff}} - b_{\text{nom}}}{b_{\text{nom}}}
   $$

   Set to `0` for $b_0$ volumes and outside the optional `--mask`.

2. **b-vector Angular Deviation** (`<outprefix>_qc-angle-dev-bvec.nii`, shape `(nx, ny, nz, nv)`):

   $$
   \Delta\theta = \arccos\!\left(\operatorname{clip}\!\left(|\mathbf{g}_{\text{eff}} \cdot \mathbf{g}_{\text{nom}}|, 0, 1\right)\right)
   $$

   Reported in **degrees** with antipodal symmetry ($\mathbf{g} \equiv -\mathbf{g}$), and set to `0` for $b_0$ volumes and outside the optional `--mask`.

## Compatibility with `bmat` Format

{func}`~dwigradunwarp.qa.compute_bmatrix_qa` works seamlessly regardless of whether `--bmat_format` is `bvec_bval`, `bmat`, or `both`. When only the $3 \times 3$ B-matrix is computed, effective $b$-values and directions are recovered from the rank-1 positive semi-definite matrix $B_{\text{eff}}$ via $\operatorname{tr}(B_{\text{eff}})$ and its dominant column.

## Python API Example

```python
from dwigradunwarp import compute_bmatrix_qa

qa_maps = compute_bmatrix_qa(result, nom_bvals=bvals, nom_bvecs=bvecs, mask=mask)
bval_perc_dev = qa_maps["bval_perc_dev"]
bvec_angle_dev = qa_maps["bvec_angle_dev"]
```
