# dwigradunwarp
![ Status ](https://img.shields.io/badge/Status-In%20development-orange)
![ Code execution ](https://img.shields.io/badge/Code%20executability-Partial-orange)
[![Documentation](https://img.shields.io/badge/Documentation-readthedocs-blue)](https://dwigradunwarp.readthedocs.io/)

`dwigradunwarp` is a Python toolbox for correcting the gradient nonlinearity effects in diffusion-weighted MRI (DWI) data. Currently, it can
process Siemens data. Development input for other vendors is welcome! 

This toolbox is based on the `gradunwarp` package - [Human Connectome Project version of the gradunwarp package](https://github.com/Washington-University/gradunwarp). Upstream commit history prior (and incl.) to `da4ceba7c16c8db2b53846bd455b53b24f840447` was removed when splitting this into a standalone repository. See `Copying.md` for full upstream license and copyright notices.

> [!WARNING]  
> **ETA Dec 2026 / Jan 2027**.
> The `dwigradunwarp` command runs and finishes fine on `.nii` files, and validation is ongoing. Other exposed commands and formats remain untested/unimplemented.


## Additions in `dwigradunwarp`
### Major
- automatic spatial unwarping of the 4D DWI data.
- automatic calculation of the voxelwise gradient vectors and b-values (i.e. voxelwise B-matrix).
- allows for pre-evaluation of the spherical harmonic coefficients (centers can run once and distribute the pre-evaluated .npz files). This allows for significantly faster processing times.
- optional quality assessment output for both the spatial unwarping and the voxelwise B-matrix.
- compatible with *.nii, *.nii.gz, *.mgh, *.mgz, *.mif
### Minor
- removed all dependencies on Python 2.* and only Python 3.* is now compatible. 
- update pyproject.toml according to PEP 621
 

## Exposed commands
`dwigradunwarp` - full utility. Runs spatial unwarping and voxelwise B-matrix calculation on the 4D DWI input data.  
`gradient_unwarp` - spatial unwarping tool, functionally very similar to the original `gradient_unwarp.py`  
`voxelwise_bmatrix` - estimates only the voxelwise B-matrix given the 4D DWI data and .coeff file (or pre-evaluated .npz file)  
`evaluate_spharms` - evaluates the spherical harmonic coefficients from the .coeff file and stores them as .npz. Allows for immediate reuse on data from the same hardware.    


## Installation
Currently, only local installation is available. After cloning the repo and `cd` yourself into it, you can install it via
```bash
pip install -e .
```  
I recommened using `conda` or other virtual Python environment solution.


## Usage
Generally, the most common usage follows the full utility command
```bash
dwigradunwarp -i </path/to/dwi.nii> -c </path/to/grad.coeff> -o </path/to/output_prefix> -bval </path/to/dwi.bval> -bval </path/to/dwi.bvec> 
```  


In case you want to do only spatial unwarping and skip the voxelwise B-matrix estimation, then you can run:
```bash
dwigradunwarp -i </path/to/dwi.nii> -c </path/to/grad.coeff> -o </path/to/output_prefix> --no-voxelwise_bmatrix
```  


## Required inputs
You either need the `*.coeff` / `*.grad` file containing the coil-specific spherical harmonic coefficients;
or a set of pre-evaluated coefficients in the .npz format.


## OS compatibility



## Acknowledgement of dependencies
- [gradunwarp](https://github.com/Washington-University/gradunwarp) - forms the foundation for the gradient nonlinearity correction
- [mrtrix3-pyio](https://github.com/dchristiaens/mrtrix3-pyio) - allows for .mif compatibility
- [compute_spatial_btable.py](https://gist.github.com/tetsuyacht/6a4b59d9daccb4f62efa77f29be3c1f0/revisions) - the voxelwise B-matrix estimation follows the code by `tetsuyacht` and `mpaquette`


## Acknowledgement of AI usage
Most of the time, I find myself going to AI same way I would go to Stack Overflow billion years ago. To that end, Gemini was/is super helpful with this development. While most of the functions are written and prototyped by me, I often rely on Gemini to review my code, implementing extensions such as multiprocessing or small function translations between languages (in cases I don't know myself how to do it), and testing. I find it very helpful to run longer sandboxed sessions for validation on synthetic data and general syntactic implementation improvements. Perhaps if you take a closer look at the `bmatrix.py`, I wrote the main code underlying the `compute_voxelwise_btable` and the QC following the established scripts acknowledged below, and finally implemented it into the general pipeline following the HCP solutions. I then asked Gemini to vectorize it into einsum and add all the fluff around to integrate it into the codebase to make it a seamless experience. Admittedly, I think it is quite funny as you might also be able to clearly distinguish the machine-written syntax from the poorer me-written syntax. This also highlights the strong need for in-depth validation and review from my side, which I am actively doing as I am writing this. Once the project reaches v0.1.0 first release stage, I will update this section. I hope this suffices as a developmental AI usage disclaimer.  


## Original gradunwarp credit
### HCP
* Jon Polimeni - gradunwarp follows his original MATLAB code
* Karl Helmer - Project Incharge
* Krish Subramaniam
* Nibabel team






## References
TODO
