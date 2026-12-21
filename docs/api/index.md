# Python API Reference

The top-level `dwigradunwarp` package exports the primary unwarping, voxelwise B-matrix, and quality assessment interfaces:

- {class}`~dwigradunwarp.unwarp_resample.Unwarper`
- {class}`~dwigradunwarp.bmatrix.VoxelwiseBMatrixResult`
- {func}`~dwigradunwarp.bmatrix.calc_grad_dev`
- {func}`~dwigradunwarp.bmatrix.compute_voxelwise_btable`
- {func}`~dwigradunwarp.bmatrix.grad_dev_to_hcp_4d`, {func}`~dwigradunwarp.bmatrix.grad_dev_from_hcp_4d`, {func}`~dwigradunwarp.bmatrix.grad_dev_from_xyz`
- {func}`~dwigradunwarp.bmatrix.save_bmatrix_outputs`
- {func}`~dwigradunwarp.qa.compute_bmatrix_qa`, {func}`~dwigradunwarp.qa.compute_bval_perc_dev`, {func}`~dwigradunwarp.qa.compute_bvec_angle_dev`

:::{toctree}
:maxdepth: 2

unwarp
bmatrix
qa
io_coeffs
:::
