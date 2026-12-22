# dwigradunwarp

**Gradient nonlinearity correction for diffusion-weighted MRI (DWI) data.**

`dwigradunwarp` is a small Python utility toolbox based on the [Human Connectome Project `gradunwarp` package](https://github.com/Washington-University/gradunwarp). It extends the spatial gradient nonlinearity unwarping to 4D DWI datasets and adds a voxelwise B-matrix estimation along with a few quality assessment maps.

:::{warning}
`dwigradunwarp` is under active development. Currently, Siemens coil coefficient files are supported; contributions for additional vendors are welcome!
:::

## Key Features

::::{grid} 1
:gutter: 3

:::{grid-item-card} 4D Spatial Unwarping
:link: user_guide/spatial_unwarping
:link-type: doc
:img-bottom: ims/spatial_unwarp.gif
:img-alt: Visualization of the spatial unwarp step on a mean b=0 image.

Automatic spatial unwarping of 3D and 4D DWI volumes with optional Jacobian intensity modulation and configurable spline interpolation order (0–5) (all stemming from the original `gradunwarp`). 
:::

:::{grid-item-card} Voxelwise B-matrix Estimation
:link: user_guide/voxelwise_bmatrix
:link-type: doc
:img-bottom: ims/dwigradunwarp_vbmat_viz.jpg
:img-alt: Visualization of voxelwise B-matrix estimation

Calculates the voxelwise corrected b-values and b-vectors following Bammer et al. (2003). The output format can be either as a voxelwise 3x3 B-matrix (a single NIFTI file) or voxelwise b-values and 1x3 gradient vectors (two separate NIFTI files).
:::

:::{grid-item-card} Pre-evaluated Harmonics
:link: user_guide/spatial_unwarping
:link-type: doc

Support for reusing pre-evaluated spherical harmonic `.npz` fields so imaging centers can evaluate coil coefficients once and re-use the coefficients. This removes the requirement for distributing the proprietary coefficient files and it can exorbitantly speed up the subsequent processing (from hours to single minutes) when using higher-order interpolation and dense evaluation grid.
:::

:::{grid-item-card} Quality Assessment & additional support for `.mif` and multithreading
:link: user_guide/quality_assessment
:link-type: doc

Optional QA maps for b-value percentage deviation and b-vector angular deviation, compatible with `.nii`, `.nii.gz`, `.mgh`, `.mgz`, and MRtrix `.mif` inputs, and usage of multiple CPUs for computation.
:::
::::

## Documentation Contents

:::{toctree}
:maxdepth: 2
:caption: Getting Started

installation
quickstart
:::

:::{toctree}
:maxdepth: 2
:caption: User Guide

user_guide/index
:::

:::{toctree}
:maxdepth: 2
:caption: Reference

cli/index
api/index
:::

:::{toctree}
:maxdepth: 1
:caption: Project Info

references
license_and_credits
:::
