### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the gradunwarp package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##

import logging
import math
import sys
import os

import nibabel as nib
import numpy as np
import scipy.special
from scipy import ndimage
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

from . import globals, utils
from .globals import siemens_max_det
from .utils import CoordsVector as CV
from .io import (
    get_pixdims,
    load_image_header,
    save_mgh_file_noref,
    save_mif_file,
    save_nifti_file,
    save_nifti_file_noref,
)
from .mrtrix_io import Image as MifImage
from .coeffs import load_preevaluated_spharms

#np.seterr(all='raise')

log = logging.getLogger('dwigradunwarp')

class Unwarper(object):
    '''
    '''
    # def __init__(self, vol, m_rcs2ras, vendor, coeffs, fileName, preeval_path=None):
    def __init__(self, vol, m_rcs2ras, vendor, coeffs, fileName,
                 preeval_path=None, warp=False, nojac=False, fovmin=None, fovmax=None,
                 numpoints=None, order=1, n_jobs=1, legacy_mode=False,
                 jacobian_mode="fixed"):

        '''
        For compatibility reasons, the Unwarper is kept mostly as in the original gradunwarp,
        with extended and __init__ and a few additional methods defined.

        Changelog:
        DU - extended init to accommodate the apply_warp() extension
        DU - change progress to tqdm
        DU - updated write() function to output all important volumes, not just the unwarped
        DU - removed the Python 2 stuff
        '''

        # flag for 3D/4D 
        self.multivol = False

        if len(vol.shape) == 4:
            self.vol = vol[..., 0]
            self.multivol = True
            self.fullvol = vol
        elif len(vol.shape) == 3:
            self.vol = vol
            self.fullvol = vol
        else:
            raise OSError(f'Incompatible dimensions: Supplied infile has {len(vol.shape)} dims. Expected 3 or 4 dims.')

        self.m_rcs2ras = m_rcs2ras
        self.vendor = vendor
        self.coeffs = coeffs
        self.preeval_path = preeval_path
        self.name = fileName
        self.imhdr = load_image_header(fileName) if fileName is not None else None
        self.pixdims = get_pixdims(self.imhdr, affine=self.m_rcs2ras)

        self.warp = warp
        self.nojac = nojac
        self.m_rcs2lai = None
        self.legacy_mode = legacy_mode
        if jacobian_mode not in ("fixed", "original"):
            raise ValueError(f"Unsupported jacobian_mode {jacobian_mode!r}. Expected 'fixed' or 'original'.")
        self.jacobian_mode = jacobian_mode

        # grid is uninit by default
        self.fovmin = fovmin
        self.fovmax = fovmax
        self.numpoints = numpoints

        # interpolation order (0..5; 1 = linear, 3 = cubic spline)
        if not isinstance(order, (int, np.integer)) or not (0 <= int(order) <= 5):
            raise ValueError(f"Interpolation order must be an integer in [0, 5], got {order!r}.")
        self.order = int(order)

        # DU - dwigradunwarp additions and preallocations
        self.n_jobs = n_jobs
        self.vox_coords = None
        self.vjacout = None
        self.fullwarp = None
        self.m_vox2fsl = None
        self.out = None

    def eval_spharm_grid(self, vendor, coeffs):
        '''
        We evaluate the spherical harmonics on a less sampled grid.
        This is a spacetime vs accuracy tradeoff.
        '''
        return eval_spharm_grid(
            vendor,
            coeffs,
            fovmin=self.fovmin,
            fovmax=self.fovmax,
            numpoints=self.numpoints,
        )

    def estimate_warp(self):
        """Estimate warp coordinates, Jacobian, and FSL absolute warp without resampling."""
        self.run(apply=False)
        return self.fullwarp

    def run(self, mode='dwi', apply=True):
        '''
        The runner of the Unwarper. It collects the evaluated spherical harmonics, either fresh from the .coeff/.grad files,
        or from a pre-evaluated set. 
        '''

        #pdb.set_trace()
        # define polarity based on the warp requested
        self.polarity = 1.
        if self.warp:
            self.polarity = -1.

        # Evaluate spherical harmonics on a smaller grid
        if self.preeval_path is not None:
            dv, g_xyz2rcs, grid_spacing = load_preevaluated_spharms(self.preeval_path, expected_vendor=self.vendor)
        else:
            dv, g_xyz2rcs, grid_spacing = self.eval_spharm_grid(self.vendor, self.coeffs)

        # transform RAS-coordinates into LAI-coordinates
        m_ras2lai = np.array([[-1.0, 0.0, 0.0, 0.0],
                             [0.0, 1.0, 0.0, 0.0],
                             [0.0, 0.0, -1.0, 0.0],
                             [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        m_rcs2lai = np.dot(m_ras2lai, self.m_rcs2ras)
        m_rcs2lai_nohalf = m_rcs2lai[:, :]

        # account for half-voxel shift in R and C directions
        halfvox = np.zeros((4, 4))
        halfvox[0, 3] = m_rcs2lai[0, 0] / 2.0
        halfvox[1, 3] = m_rcs2lai[1, 1] / 2.0
        #m_rcs2lai = m_rcs2lai + halfvox

        # extract rotational and scaling parts of the transformation matrix
        # ignore the translation part
        r_rcs2lai = np.eye(4, 4)
        r_rcs2lai[:3, :3] = m_rcs2lai[:3, :3]

        # Jon Polimeni:
        # Since partial derivatives in Jacobian Matrix are differences
        # that depend on the ordering of the elements of the 3D array, the
        # coordinates may increase in the opposite direction from the array
        # indices, in which case the differential element should be negative.
        # The differentials can be determined by mapping a vector of 1s
        # through rotation and scaling, where any mirror
        # will impose a negation
        ones = CV(1., 1., 1.)
        dxyz = utils.transform_coordinates(ones, r_rcs2lai)

        # do the nonlinear unwarp
        if self.vendor == 'siemens':

            # keep legacy mode for validation
            if self.legacy_mode:
                self.out, self.vjacout, self.fullwarp = self.non_linear_unwarp_siemens(self.vol.shape, dv, dxyz,
                                                                        m_rcs2lai, m_rcs2lai_nohalf, g_xyz2rcs, grid_spacing)
            
            # new pipe for both 3D/4D input
            else:
                self.vox_coords, self.vjacout, self.fullwarp = self.estimate_warp_siemens(self.vol.shape, dv, dxyz, m_rcs2lai, 
                                                                        m_rcs2lai_nohalf, g_xyz2rcs, grid_spacing)
                if apply:
                    self.out = self.apply_warp(self.fullvol, self.vox_coords, order=self.order,
                                               n_jobs=self.n_jobs, jacobian=self.vjacout)
        else:
            raise NotImplementedError(f"Nonlinear unwarping for vendor '{self.vendor}' is not implemented yet.")

    def non_linear_unwarp_siemens(self, volshape, dv, dxyz, m_rcs2lai, m_rcs2lai_nohalf, g_xyz2rcs, grid_spacing):
        ''' Performs the crux of the unwarping.
        It's agnostic to Siemens or GE and uses more functions to
        do the processing separately.

        Needs self.vendor, self.coeffs, self.warp, self.nojac to be set

        Parameters
        ----------
        vxyz : CoordsVector (namedtuple) contains np.array
            has 3 elements x,y and z each representing the grid coordinates
        dxyz : CoordsVector (namedtuple)
           differential coords vector

        Returns
        -------
        TODO still vague what to return
        vwxyz : CoordsVector (namedtuple) contains np.array
            x,y and z coordinates of the unwarped coordinates
        vjacmult_lps : np.array
            the jacobian multiplier (determinant)
        '''
        log.info('Evaluating the jacobian multiplier')
        nr, nc, ns = self.vol.shape[:3]
        vjacout = None
        if not self.nojac:
            jim2 = np.empty((nr, nc), dtype=np.float32)
            vjacdet_lpsw = np.empty((nr, nc), dtype=np.float32)
            vjacout = np.empty((nr, nc, ns), dtype=np.float32)
            if dxyz == 0:
                vjacdet_lps = 1
            else:
                vjacdet_lps = eval_siemens_jacobian_mult(
                    dv, grid_spacing, mode=self.jacobian_mode
                )
                # if polarity is negative, the jacobian is also inversed
                if self.polarity == -1:
                    vjacdet_lps = 1. / vjacdet_lps

        # essentially pre-allocating everything
        out = np.empty((nr, nc, ns), dtype=np.float32)
        fullWarp = np.empty((nr, nc, ns, 3), dtype=np.float32)

        im2 = np.empty((nr, nc), dtype=np.float32)
        dvx = np.empty((nr, nc), dtype=np.float32)
        dvy = np.empty((nr, nc), dtype=np.float32)
        dvz = np.empty((nr, nc), dtype=np.float32)
        im_ = np.empty((nr, nc), dtype=np.float32)
        # init jacobian temp image
        vc, vr = np.meshgrid(np.arange(nc), np.arange(nr))

        # Compute transform to map the internal voxel coordinates to FSL scaled mm coordinates
        pixdim1, pixdim2, pixdim3 = self.pixdims
        dim1 = self.vol.shape[0]

        if np.linalg.det(self.m_rcs2ras[:3, :3]) > 0:
            log.info('Input volume is NEUROLOGICAL orientation. Flipping x-axis in output fullWarp_abs.nii.gz')
            # if neurological then flip x coordinate (both here in premat and later in postmat)
            m_vox2fsl = np.array([[-1.0*pixdim1, 0.0, 0.0, pixdim1*(dim1-1)],
                              [0.0, pixdim2, 0.0, 0.0],
                              [0.0, 0.0, pixdim3, 0.0],
                              [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            m_vox2fsl = np.array([[pixdim1, 0.0, 0.0, 0.0],
                              [0.0, pixdim2, 0.0, 0.0],
                              [0.0, 0.0, pixdim3, 0.0],
                              [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

        log.info('Unwarping slice by slice')
        # for every slice
        for s in tqdm(range(ns)):

            vs = np.ones(vr.shape) * s
            vrcs = CV(vr, vc, vs)
            vxyz = utils.transform_coordinates(vrcs, m_rcs2lai_nohalf)
            vrcsg = utils.transform_coordinates(vxyz, g_xyz2rcs)
            ndimage.map_coordinates(dv.x,
                                    vrcsg,
                                    output=dvx,
                                    order=self.order)
            ndimage.map_coordinates(dv.y,
                                    vrcsg,
                                    output=dvy,
                                    order=self.order)
            ndimage.map_coordinates(dv.z,
                                    vrcsg,
                                    output=dvz,
                                    order=self.order)
            # new locations of the image voxels in XYZ ( LAI ) coords

            vxyzw = CV(x=vxyz.x + self.polarity * dvx,
                       y=vxyz.y + self.polarity * dvy,
                       z=vxyz.z + self.polarity * dvz)

            # convert the locations got into RCS indices
            vrcsw = utils.transform_coordinates(vxyzw,
                                                np.linalg.inv(m_rcs2lai))

            # map the internal voxel coordinates to FSL scaled mm coordinates
            vfsl = utils.transform_coordinates(vrcsw, m_vox2fsl)


            #im_ = utils.interp3(self.vol, vrcsw.x, vrcsw.y, vrcsw.z)
            ndimage.map_coordinates(self.vol,
                                    vrcsw,
                                    output=im_,
                                    order=self.order)
            # find NaN voxels, and set them to 0
            np.nan_to_num(im_, copy=False)
            im_[np.isinf(im_)] = 0
            im2[vr, vc] = im_

            # Multiply the intensity with the Jacobian det, if needed
            if not self.nojac:
                jim2.fill(0.)

                ndimage.map_coordinates(vjacdet_lps,
                                        vrcsg,
                                        output=vjacdet_lpsw,
                                        order=self.order)

                np.nan_to_num(vjacdet_lpsw, copy=False)
                vjacdet_lpsw[np.isinf(vjacdet_lpsw)] = 0
                jim2[vr, vc] = vjacdet_lpsw
                im2 = im2 * jim2
                vjacout[..., s] = jim2

            fullWarp[...,s,0]=vfsl.x
            fullWarp[...,s,1]=vfsl.y
            fullWarp[...,s,2]=vfsl.z
            out[..., s] = im2

        # store the full warp for later saving
        # fullwarp = nib.Nifti1Image(fullWarp, self.m_rcs2ras)

        # return unwarped image, the jacobian, and the full warp field
        return out, vjacout, fullWarp

    def _compute_vox2fsl(self, dim1):
        """Compute voxel-to-FSL scaled mm matrix. Essentially just scaling and potentially axis flip in case of neuro orientation."""

        pixdim1, pixdim2, pixdim3 = self.pixdims
        if np.linalg.det(self.m_rcs2ras[:3, :3]) > 0:
            log.info("Input volume is NEUROLOGICAL orientation. Flipping x-axis in output fullWarp_abs.nii.gz")
            return np.array(
                [[-1.0 * pixdim1, 0.0, 0.0, pixdim1 * (dim1 - 1)],
                 [0.0, pixdim2, 0.0, 0.0],
                 [0.0, 0.0, pixdim3, 0.0],
                 [0.0, 0.0, 0.0,     1.0]],
                dtype=np.float64,
            )
        return np.array(
            [[pixdim1, 0.0, 0.0, 0.0],
             [0.0, pixdim2, 0.0, 0.0],
             [0.0, 0.0, pixdim3, 0.0],
             [0.0, 0.0, 0.0,     1.0]],
            dtype=np.float64,
        )

    def _resolve_n_jobs(self, n_jobs: int, n_tasks: int) -> int:
        """Resolve scikit-learn-style n_jobs into a concrete worker count.""" 
        if n_jobs is None or n_jobs == 0:
            raise ValueError("n_jobs must be a non-zero integer.")
        cpu_count = os.cpu_count() or 1
        if n_jobs < 0:
            workers = max(1, cpu_count + 1 + n_jobs)  # -1 -> all CPUs, -2 -> all-1
        else:
            workers = n_jobs
        return min(workers, max(1, n_tasks))

    def _normalize_vox_coords(self, vox_coords: np.ndarray, spatial_shape: tuple) -> np.ndarray:
        """Ensure vox_coords has shape (3, nr, nc, ns) as expected by map_coordinates."""
        if vox_coords.ndim != 4:
            raise ValueError(f"Expected 4D vox_coords, got shape {vox_coords.shape}.")
        if vox_coords.shape == (3, *spatial_shape):
            return vox_coords
        if vox_coords.shape == (*spatial_shape, 3):
            return np.ascontiguousarray(np.moveaxis(vox_coords, -1, 0))
        raise ValueError(
            f"vox_coords shape {vox_coords.shape} does not match spatial shape {spatial_shape}."
        )

    def _unwarp_single_3d(self,
        vol_3d: np.ndarray,
        vox_coords: np.ndarray,
        jacobian: np.ndarray | None,
        order: int,
        mode: str,
        cval: float,
        clip_negative: bool,
    ) -> np.ndarray:

        """Resample a single 3D volume and optionally apply Jacobian scaling."""
        # Contiguous float32 avoids integer truncation on int16/uint16 DWIs
        # and ensures spline_filter (order >= 2) runs in floating point.
        vol_f32 = np.ascontiguousarray(vol_3d, dtype=np.float32)

        res = ndimage.map_coordinates(
            vol_f32,
            vox_coords,
            order=order,
            mode=mode,
            cval=cval,
        )
        np.nan_to_num(res, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        if jacobian is not None:
            res *= jacobian

        if clip_negative:
            np.maximum(res, 0.0, out=res)

        return res

    def apply_warp(self,
        vol: np.ndarray,
        vox_coords: np.ndarray,
        order: int,
        n_jobs: int,
        jacobian: np.ndarray | None = None,
        mode: str = "constant",
        cval: float = 0.0,
        clip_negative: bool = False,
    ) -> np.ndarray:
        """Apply a voxel-space warp field and optional Jacobian scaling to a 3D or 4D volume.

        Parameters
        ----------
        vol : np.ndarray
            Input 3D (nr, nc, ns) or 4D (nr, nc, ns, nt) image array.
        vox_coords : np.ndarray
            Sampling coordinates in voxel/RCS space, shape (3, nr, nc, ns) or (nr, nc, ns, 3).
        jacobian : np.ndarray or None, optional
            3D Jacobian determinant map (nr, nc, ns). If None, no intensity scaling is applied.
        order : int, optional
            Spline interpolation order for scipy.ndimage.map_coordinates (default: 1).
        n_jobs : int, optional
            Number of worker threads for 4D volumes. 1 = sequential, -1 = all CPUs (default: 1).
        mode : str, optional
            Boundary mode passed to map_coordinates (default: 'constant').
        cval : float, optional
            Fill value for mode='constant' (default: 0.0).
        clip_negative : bool, optional
            If True, clamp negative values (e.g. spline ringing) to 0 (default: False).

        Returns
        -------
        np.ndarray
            Unwarped float32 array with the same shape as `vol`.
        """
        if vol.ndim not in (3, 4):
            raise ValueError(f"Expected 3D or 4D volume, got {vol.ndim}D.")

        spatial_shape = vol.shape[:3]
        coords = self._normalize_vox_coords(vox_coords, spatial_shape)

        if jacobian is not None and jacobian.shape != spatial_shape:
            raise ValueError(
                f"Jacobian shape {jacobian.shape} does not match spatial shape {spatial_shape}."
            )

        # 3D path
        if vol.ndim == 3:
            log.info(f"Applying warp to 3D volume (order={order})")
            return self._unwarp_single_3d(
                vol, coords, jacobian, order, mode, cval, clip_negative
            )

        # 4D path
        nr, nc, ns, nt = vol.shape
        out = np.empty((nr, nc, ns, nt), dtype=np.float32)
        workers = self._resolve_n_jobs(n_jobs, nt)

        log.info(f"Applying warp to 4D volume ({nt} volumes, order={order}, n_jobs={workers})")

        def _run_vol(t: int) -> None:
            out[..., t] = self._unwarp_single_3d(
                vol[..., t], coords, jacobian, order, mode, cval, clip_negative
            )

        if workers == 1:
            for t in tqdm(range(nt), desc="Resampling volumes"):
                _run_vol(t)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # Consume iterator so exceptions propagate immediately
                list(tqdm(pool.map(_run_vol, range(nt)), total=nt, desc="Resampling volumes"))

        return out

    def estimate_warp_siemens(self, volshape, dv, dxyz, m_rcs2lai, m_rcs2lai_nohalf, g_xyz2rcs, grid_spacing):
        '''
        Estimate voxel-space warp coordinates, FSL absolute warp, and Jacobian map.

        This function does what most of the original non_linear_unwarp_siemens() does,
        but allows reusing without re-evaluating the spharms
        '''

        nr, nc, ns = volshape[:3]

        # estimate Jacobian
        vjacout = None

        if not self.nojac:
            log.info("Evaluating the jacobian multiplier")
            vjacdet_lpsw = np.empty((nr, nc), dtype=np.float32)
            vjacout = np.empty((nr, nc, ns), dtype=np.float32)

            # if no change in xyz, then jacobian is identity
            if dxyz == 0:
                vjacdet_lps = 1
            else:
                vjacdet_lps = eval_siemens_jacobian_mult(
                    dv, grid_spacing, mode=self.jacobian_mode
                )

                # In the original non_linear_unwarp_siemens(), the polarity is checked on every slice,
                # which I think for standard usage is unnecessary. 
                if self.polarity == -1:
                    vjacdet_lps = 1.0 / vjacdet_lps

        vox_coords = np.empty((3, nr, nc, ns), dtype=np.float32)
        fullWarp = np.empty((nr, nc, ns, 3), dtype=np.float32)
        dvx = np.empty((nr, nc), dtype=np.float32)
        dvy = np.empty((nr, nc), dtype=np.float32)
        dvz = np.empty((nr, nc), dtype=np.float32)

        vc, vr = np.meshgrid(np.arange(nc), np.arange(nr))
        m_lai2rcs = np.linalg.inv(m_rcs2lai)
        self.m_vox2fsl = self._compute_vox2fsl(nr)

        # Pre-compute spline filter coefficients once rather than per slice
        if self.order > 1:
            dv_x_in = ndimage.spline_filter(dv.x, order=self.order, mode="mirror")
            dv_y_in = ndimage.spline_filter(dv.y, order=self.order, mode="mirror")
            dv_z_in = ndimage.spline_filter(dv.z, order=self.order, mode="mirror")
            jac_in = (
                ndimage.spline_filter(vjacdet_lps, order=self.order, mode="mirror")
                if not self.nojac
                else None
            )
        else:
            dv_x_in, dv_y_in, dv_z_in = dv.x, dv.y, dv.z
            jac_in = vjacdet_lps if not self.nojac else None

        log.info(f"Estimating warp field slice by slice (order={self.order})")
        for s in tqdm(range(ns), desc="Estimating warp"):
            vs = np.full(vr.shape, s, dtype=np.float64)
            vrcs = CV(vr, vc, vs)
            vxyz = utils.transform_coordinates(vrcs, m_rcs2lai_nohalf)
            vrcsg = utils.transform_coordinates(vxyz, g_xyz2rcs)

            ndimage.map_coordinates(dv_x_in, vrcsg, output=dvx, order=self.order, prefilter=False)
            ndimage.map_coordinates(dv_y_in, vrcsg, output=dvy, order=self.order, prefilter=False)
            ndimage.map_coordinates(dv_z_in, vrcsg, output=dvz, order=self.order, prefilter=False)

            vxyzw = CV(
                x=vxyz.x + self.polarity * dvx,
                y=vxyz.y + self.polarity * dvy,
                z=vxyz.z + self.polarity * dvz,
            )
            vrcsw = utils.transform_coordinates(vxyzw, m_lai2rcs)
            vfsl = utils.transform_coordinates(vrcsw, self.m_vox2fsl)

            vox_coords[0, :, :, s] = vrcsw.x
            vox_coords[1, :, :, s] = vrcsw.y
            vox_coords[2, :, :, s] = vrcsw.z

            fullWarp[..., s, 0] = vfsl.x
            fullWarp[..., s, 1] = vfsl.y
            fullWarp[..., s, 2] = vfsl.z

            if not self.nojac:
                ndimage.map_coordinates(
                    jac_in, vrcsg, output=vjacdet_lpsw, order=self.order, prefilter=False
                )
                np.nan_to_num(vjacdet_lpsw, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                vjacout[..., s] = vjacdet_lpsw

        return vox_coords, vjacout, fullWarp

    def write(self, args):
        # TODO use the input file for the saving as a reference

        print()
        log.info('Writing output to ' + args.outprefix)

        # if out datatype is float64 make it float32
        if self.out.dtype == np.float64:
            self.out = self.out.astype(np.float32)

        if args.outformat in ['nii', 'nii.gz']:
            save_nifti_file_noref(self.out, self.m_rcs2ras, args.outprefix + '.' + args.outformat)
        elif args.outformat in ['mgh', 'mgz']:
            save_mgh_file_noref(self.out, self.m_rcs2ras, args.outprefix + '.' + args.outformat)
        elif args.outformat in ['mif', 'mif.gz']:
            ref_mif = self.imhdr if isinstance(self.imhdr, MifImage) else None
            save_mif_file(
                self.out,
                self.m_rcs2ras,
                args.outprefix + '.' + args.outformat,
                ref_mif=ref_mif,
            )
        else:
            raise OSError(f'Specified output extension not recognized. This was however \
                supposed to be caught at the beginning and somehow you got the script to let \
                    it slide until now. If you encounter this error, please open an issue on GitHub. \
                        Available options are {globals.AVAILABLE_OUTPUT_FORMATS}')

        # jacobian
        if args.save_jac and self.vjacout is not None:
            save_nifti_file_noref(self.vjacout, self.m_rcs2ras, args.outprefix + '_jac.nii')
        
        # full warp
        if args.save_fullwarp_abs:
            save_nifti_file_noref(self.fullwarp, self.m_rcs2ras, args.outprefix + '_fullwarp-abs.nii')

        
def eval_spharm_grid(vendor, coeffs, fovmin=None, fovmax=None, numpoints=None):
    '''Evaluate spherical harmonic displacement fields on a regular 3D grid.

    Parameters
    ----------
    vendor : str
        Scanner vendor (``'siemens'`` or ``'ge'``).
    coeffs : Coeffs
        Parsed spherical harmonic coefficients.
    fovmin : float, optional
        Minimum grid extent in meters (defaults to ``globals.siemens_fovmin``).
    fovmax : float, optional
        Maximum grid extent in meters (defaults to ``globals.siemens_fovmax``).
    numpoints : int, optional
        Number of grid points along each axis (defaults to ``globals.siemens_numpoints``).

    Returns
    -------
    tuple[CoordsVector, np.ndarray, CoordsVector]
        ``(dv, g_xyz2rcs, grid_spacing)`` where ``dv`` holds the 3D displacement
        fields in mm, ``g_xyz2rcs`` is the 4x4 physical-to-grid affine, and
        ``grid_spacing`` is the per-axis grid spacing in mm.
    '''
    fovmin = globals.siemens_fovmin if fovmin is None else float(fovmin)
    fovmax = globals.siemens_fovmax if fovmax is None else float(fovmax)
    numpoints = globals.siemens_numpoints if numpoints is None else int(numpoints)

    if fovmax <= fovmin:
        raise ValueError(f"fovmax ({fovmax}) must be greater than fovmin ({fovmin}).")
    if numpoints < 2:
        raise ValueError(f"numpoints must be >= 2, got {numpoints}.")

    # convert to mm
    fovmin_mm = fovmin * 1000.
    fovmax_mm = fovmax * 1000.
    vec = np.linspace(fovmin_mm, fovmax_mm, numpoints)
    gvx, gvy, gvz = np.meshgrid(vec, vec, vec)
    # mm
    cf = (fovmax_mm - fovmin_mm) / (numpoints - 1)
    grid_spacing = CV(cf, cf, cf)

    # deduce the transformation from rcs to grid
    g_rcs2xyz = np.array( [[0, cf, 0, fovmin_mm],
                           [cf, 0, 0, fovmin_mm],
                           [0, 0, cf, fovmin_mm],
                           [0, 0, 0, 1]], dtype=np.float32 )

    # get the grid to rcs transformation also
    g_xyz2rcs = np.linalg.inv(g_rcs2xyz)

    log.info('Evaluating spherical harmonics')
    log.info('on a ' + str(numpoints) + '^3 grid')
    log.info('with extents ' + str(fovmin_mm) + 'mm to ' + str(fovmax_mm) + 'mm')
    gvxyz = CV(gvx, gvy, gvz)
    _dv, _dxyz = eval_spherical_harmonics(coeffs, vendor, gvxyz)

    return CV(_dv.x, _dv.y, _dv.z), g_xyz2rcs, grid_spacing


def eval_siemens_jacobian_mult(F, dxyz, mode="fixed"):
    '''Evaluate the Siemens Jacobian determinant multiplier on the harmonics grid.

    Parameters
    ----------
    F : CoordsVector
        Displacement field ``(F.x, F.y, F.z)`` evaluated on ``np.meshgrid`` with
        default ``indexing='xy'`` (axis 0 = y, axis 1 = x, axis 2 = z).
    dxyz : CoordsVector
        Grid spacings ``(dx, dy, dz)``.
    mode : {'fixed', 'original'}, optional
        ``'fixed'`` (default) unpacks ``np.gradient`` along ``(dy, dx, dz)`` to match
        ``meshgrid(indexing='xy')`` (fixes Washington-University/gradunwarp#28).
        ``'original'`` preserves the legacy upstream ``gradunwarp`` behavior (swapped
        x/y derivatives) for regression comparison.
        Affects only Jacobian intensity modulation, not the spatial warp or voxelwise
        B-matrix.
    '''
    d0, d1, d2 = dxyz.x, dxyz.y, dxyz.z
    #print F.x.shape, d0, d1, d2

    if d0 == 0 or d1 == 0 or d2 == 0:
        raise ValueError('weirdness found in Jacobian calculation')

    if mode == "fixed":
        # np.meshgrid defaults to indexing='xy': axis 0 is y, axis 1 is x, axis 2 is z
        dFxdy, dFxdx, dFxdz = np.gradient(F.x, d1, d0, d2)
        dFydy, dFydx, dFydz = np.gradient(F.y, d1, d0, d2)
        dFzdy, dFzdx, dFzdz = np.gradient(F.z, d1, d0, d2)
    elif mode == "original":
        # Legacy upstream gradunwarp behavior (swaps x/y derivatives; issue #28)
        dFxdx, dFxdy, dFxdz = np.gradient(F.x, d0, d1, d2)
        dFydx, dFydy, dFydz = np.gradient(F.y, d0, d1, d2)
        dFzdx, dFzdy, dFzdz = np.gradient(F.z, d0, d1, d2)
    else:
        raise ValueError(
            f"Unsupported jacobian_mode {mode!r}. Expected 'fixed' or 'original'."
        )

    jacdet = (1. + dFxdx) * (1. + dFydy) * (1. + dFzdz) \
           - (1. + dFxdx) * dFydz * dFzdy \
           - dFxdy * dFydx * (1. + dFzdz) \
           + dFxdy * dFydz * dFzdx \
           + dFxdz * dFydx * dFzdy \
           - dFxdz * (1. + dFydy) * dFzdx
    jacdet = np.abs(jacdet)
    jacdet[np.where(jacdet > siemens_max_det)] = siemens_max_det

    return jacdet


def eval_spherical_harmonics(coeffs, vendor, vxyz):
    ''' Evaluate spherical harmonics

    Parameters
    ----------
    coeffs : Coeffs (namedtuple)
        the sph. harmonics coefficients got by parsing
    vxyz : CoordsVector (namedtuple). Could be a scalar or a 6-element list
        the x, y, z coordinates
        in case of scalar or 3-element list, the coordinates are eval
        in the function
    resolution : float
        (optional) useful in case vxyz is scalar
    '''
    # convert radius into mm
    R0 = coeffs.R0_m  * 1000

    x, y, z = vxyz

    r, cos_theta, theta, phi = cart2sph(x, y, z)

    if vendor == 'siemens':
        log.info('along x...')
        bx = siemens_B(coeffs.alpha_x, coeffs.beta_x, r, cos_theta, theta, phi, R0)
        log.info('along y...')
        by = siemens_B(coeffs.alpha_y, coeffs.beta_y, r, cos_theta, theta, phi, R0)
        log.info('along z...')
        bz = siemens_B(coeffs.alpha_z, coeffs.beta_z, r, cos_theta, theta, phi, R0)
    else:
        # GE
        log.info('along x...')
        bx = ge_D(coeffs.alpha_x, coeffs.beta_x, r, cos_theta, theta, phi)
        log.info('along y...')
        by = ge_D(coeffs.alpha_y, coeffs.beta_y, r, cos_theta, theta, phi)
        log.info('along z...')
        bz = ge_D(coeffs.alpha_z, coeffs.beta_z, r, cos_theta, theta, phi)

    return CV(bx * R0, by * R0, bz * R0), CV(x, y, z)

# Convert to spherical coordinates
def cart2sph(x1, y1, z1):
    r = np.hypot(np.hypot(x1, y1), z1)
    cosine_theta = z1 / np.where(r != 0.0, r, 1.0)
    theta = np.arccos(cosine_theta)
    phi = np.arctan2(y1, x1)
    return r, cosine_theta, theta, phi

def siemens_B(alpha, beta, r, cosine_theta, theta, phi, R0):
    ''' Calculate displacement field from Siemens coefficients
    '''
    nmax = alpha.shape[0] - 1

    b = np.zeros(theta.shape)
    for n in range(0, nmax + 1):
        f = np.power(r / R0, n)
        for m in range(0, n + 1):
            f2 = alpha[n, m] * np.cos(m * phi) + beta[n, m] * np.sin(m * phi)
            _p = scipy.special.lpmv(m, n, cosine_theta)
            # this is Siemens normalization
            if m > 0:
                normfact = math.pow(-1, m) * \
                math.sqrt(float((2 * n + 1) * math.factorial(n - m)) \
                          / float(2 * math.factorial(n + m)))
                _p *= normfact
            b += f * _p * f2
    return b

# For consistency with GE papers, use theta & phi -> phi & theta
def ge_D(alpha, beta, r, cosine_phi, phi, theta, z1):
    ''' GE Gradwarp coeffs define the error rather than the total
    gradient field'''

    nmax = alpha.shape[0] - 1

    r = r * 100.0  # GE wants cm, so meters -> cm
    d = np.zeros(theta.shape)

    for n in range(0, nmax + 1):
        # So GE uses the usual unnormalized legendre polys.
        f = np.power(r, n)
        for m in range(0, n + 1):
            f2 = alpha[n, m] * np.cos(m * theta) + beta[n, m] \
            * np.sin(m * theta)
            _p = scipy.special.lpmv(m, n, cosine_phi)
            d += f * _p * f2
    d = d / 100.0  # cm back to meters
    return d
