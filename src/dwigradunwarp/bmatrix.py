"""
Gradient nonlinearity deviation tensor and voxelwise B-matrix estimation.

Translates FSL's ``calc_grad_perc_dev`` to pure Python and computes voxelwise
corrected b-values, b-vectors, and/or full 3x3 B-matrices following the
Bammer et al. (2003) convention:

    L_{ij} = d(fw_j) / d(r_i)        (columns of L are grad(fw_x), grad(fw_y), grad(fw_z))
    q_eff  = L @ q                   where q = sqrt(b) * g
    b_eff  = ||q_eff||^2
    g_eff  = q_eff / ||q_eff||
    B_eff  = q_eff @ q_eff^T = L @ B @ L^T
"""

from __future__ import annotations

from dataclasses import dataclass
import logging

import numpy as np
from tqdm import tqdm

from .io import save_nifti_file_noref

log = logging.getLogger("dwigradunwarp")


@dataclass
class VoxelwiseBMatrixResult:
    """Container for voxelwise B-matrix estimation outputs."""

    L: np.ndarray
    bvals: np.ndarray | None = None
    bvecs: np.ndarray | None = None
    bmat: np.ndarray | None = None


def _fsl_lr_grad(vol_3d: np.ndarray, axis: int) -> np.ndarray:
    """Replicate FSL's ``0.5 * (lr{x,y,z}grad[0] + lr{x,y,z}grad[1])`` with an all-ones mask.

    For interior voxels this equals the central finite difference
    ``0.5 * (f[i+1] - f[i-1])``. On boundary slices FSL's ``lr*grad`` falls back
    to ``f[0]`` on the low edge (left difference) and ``f[-1]`` on the high edge
    (right difference). Prefer ``boundary_mode='gradient'`` for clean boundary
    derivatives; use ``'fsl'`` only for exact regression matching against FSL.
    """
    n = vol_3d.shape[axis]
    if n < 2:
        return np.zeros_like(vol_3d, dtype=np.float64)

    left = np.empty_like(vol_3d, dtype=np.float64)
    right = np.empty_like(vol_3d, dtype=np.float64)

    sl_hi = [slice(None)] * 3
    sl_lo = [slice(None)] * 3
    sl_first = [slice(None)] * 3
    sl_last = [slice(None)] * 3
    sl_hi[axis] = slice(1, None)
    sl_lo[axis] = slice(None, -1)
    sl_first[axis] = 0
    sl_last[axis] = -1

    diff = vol_3d[tuple(sl_hi)] - vol_3d[tuple(sl_lo)]
    left[tuple(sl_hi)] = diff
    left[tuple(sl_first)] = vol_3d[tuple(sl_first)]
    right[tuple(sl_lo)] = diff
    right[tuple(sl_last)] = vol_3d[tuple(sl_last)]

    return 0.5 * (left + right)


def calc_grad_dev(
    fullwarp: np.ndarray,
    pixdims,
    affine: np.ndarray | None = None,
    as_percent: bool = False,
    boundary_mode: str = "gradient",
    dtype=np.float32,
) -> np.ndarray:
    """Compute the voxelwise 3x3 gradient deviation tensor ``L`` from ``fullWarp_abs``.

    Python translation of FSL's ``calc_grad_perc_dev.cc``.

    Parameters
    ----------
    fullwarp : np.ndarray
        4D absolute warp field in FSL scaled-mm coordinates, shape ``(nx, ny, nz, 3)``.
    pixdims : sequence of float
        Voxel spacings ``(dx, dy, dz)`` in mm (must be positive).
    affine : np.ndarray or None, optional
        4x4 voxel-to-world affine of the image. If ``det(affine[:3, :3]) > 0``
        (neurological orientation), ``fullwarp`` has a flipped FSL x-axis, so
        derivatives along axis 0 are divided by ``-dx`` to keep ``L = +I`` for
        an identity warp.
    as_percent : bool, optional
        If True, multiply ``L`` by 100.0 (matching ``calc_grad_perc_dev`` units).
        Default is False (dimensionless).
    boundary_mode : {'gradient', 'fsl'}, optional
        ``'gradient'`` (default) uses ``np.gradient`` (central differences in the
        interior, 1st-order one-sided differences on boundaries—exact for linear/
        identity warps). ``'fsl'`` replicates FSL ``lr*grad`` zero-padded boundary
        behavior for regression testing against FSL.
    dtype : numpy dtype, optional
        Output array dtype (default: ``np.float32``).

    Returns
    -------
    L : np.ndarray
        Gradient deviation tensor of shape ``(nx, ny, nz, 3, 3)`` in Bammer
        convention where ``L[..., i, j] = d(fw_j) / d(r_i)`` (column ``j`` is
        the spatial gradient ``grad(fw_j)``).
    """

    fw = np.asarray(fullwarp)
    if fw.ndim != 4 or fw.shape[-1] != 3:
        raise ValueError(
            f"Expected 4D fullwarp with shape (nx, ny, nz, 3), got {fw.shape}."
        )
    if len(pixdims) < 3:
        raise ValueError(f"Expected at least 3 pixdims, got {pixdims!r}.")

    dx, dy, dz = float(pixdims[0]), float(pixdims[1]), float(pixdims[2])
    if dx <= 0 or dy <= 0 or dz <= 0:
        raise ValueError(f"Voxel dimensions must be positive, got {(dx, dy, dz)}.")

    step_x = dx
    if affine is not None and np.linalg.det(np.asarray(affine)[:3, :3]) > 0:
        log.debug(
            "Neurological affine detected (det > 0): using signed x spacing (-dx) "
            "for gradient deviation tensor."
        )
        step_x = -dx
    steps = (step_x, dy, dz)

    if boundary_mode not in ("gradient", "fsl"):
        raise ValueError(
            f"Unsupported boundary_mode {boundary_mode!r}. Expected 'gradient' or 'fsl'."
        )

    nx, ny, nz, _ = fw.shape
    L = np.empty((nx, ny, nz, 3, 3), dtype=np.float64)

    for c in range(3):
        comp = np.asarray(fw[..., c], dtype=np.float64)
        if boundary_mode == "gradient":
            gx, gy, gz = np.gradient(comp, *steps)
        else:
            gx = _fsl_lr_grad(comp, axis=0) / steps[0]
            gy = _fsl_lr_grad(comp, axis=1) / steps[1]
            gz = _fsl_lr_grad(comp, axis=2) / steps[2]

        L[..., 0, c] = gx
        L[..., 1, c] = gy
        L[..., 2, c] = gz

    if as_percent:
        L *= 100.0

    return L.astype(dtype, copy=False)


def grad_dev_to_hcp_4d(L: np.ndarray) -> np.ndarray:
    """Convert Bammer ``L`` ``(nx, ny, nz, 3, 3)`` to HCP/FSL 9-volume ``(nx, ny, nz, 9)``.

    Channel order matches ``fslmerge -t grad_dev dev_x dev_y dev_z`` (divided by 100):
    ``[dfw_x/dx, dfw_x/dy, dfw_x/dz, dfw_y/dx, dfw_y/dy, dfw_y/dz, dfw_z/dx, dfw_z/dy, dfw_z/dz]``.
    """
    L = np.asarray(L)
    if L.ndim != 5 or L.shape[-2:] != (3, 3):
        raise ValueError(f"Expected L with shape (nx, ny, nz, 3, 3), got {L.shape}.")
    nx, ny, nz = L.shape[:3]
    return np.ascontiguousarray(L.swapaxes(-1, -2).reshape(nx, ny, nz, 9))


def grad_dev_from_hcp_4d(grad_dev_4d: np.ndarray, is_percent: bool = False) -> np.ndarray:
    """Convert HCP/FSL 9-volume ``(nx, ny, nz, 9)`` to Bammer ``L`` ``(nx, ny, nz, 3, 3)``."""
    arr = np.asarray(grad_dev_4d, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[-1] != 9:
        raise ValueError(
            f"Expected 4D grad_dev with shape (nx, ny, nz, 9), got {arr.shape}."
        )
    nx, ny, nz = arr.shape[:3]
    L = arr.reshape(nx, ny, nz, 3, 3).swapaxes(-1, -2)
    if is_percent:
        L = L * 0.01
    return np.ascontiguousarray(L, dtype=np.float32)


def grad_dev_from_xyz(
    dev_x: np.ndarray,
    dev_y: np.ndarray,
    dev_z: np.ndarray,
    is_percent: bool = True,
) -> np.ndarray:
    """Stack separate ``calc_grad_perc_dev`` ``_x/_y/_z`` volumes into Bammer ``L``."""
    dx = np.asarray(dev_x, dtype=np.float64)
    dy = np.asarray(dev_y, dtype=np.float64)
    dz = np.asarray(dev_z, dtype=np.float64)
    if dx.ndim != 4 or dx.shape[-1] != 3 or dy.shape != dx.shape or dz.shape != dx.shape:
        raise ValueError(
            f"Expected three 4D arrays of matching shape (nx, ny, nz, 3), "
            f"got {dx.shape}, {dy.shape}, {dz.shape}."
        )
    L = np.stack((dx, dy, dz), axis=-1)
    if is_percent:
        L *= 0.01
    return np.ascontiguousarray(L, dtype=np.float32)


def compute_voxelwise_btable(
    L: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    mask: np.ndarray | None = None,
    bmat_format: str = "bvec_bval",
    b0_threshold: float = 0.0,
    dtype=np.float32,
    show_progress: bool = True,
) -> VoxelwiseBMatrixResult:
    """Estimate voxelwise b-values, b-vectors, and/or full 3x3 B-matrices.

    Applies the Bammer (2003) transformation ``q_eff = L @ q`` per voxel,
    computed slice-by-slice with ``np.einsum`` for speed and bounded memory.

    Parameters
    ----------
    L : np.ndarray
        Gradient deviation tensor of shape ``(nx, ny, nz, 3, 3)`` where
        ``L[..., i, j] = d(fw_j) / d(r_i)``.
    bvals : np.ndarray
        Nominal b-values of shape ``(nv,)``.
    bvecs : np.ndarray
        Nominal unit gradient vectors of shape ``(nv, 3)``.
    mask : np.ndarray or None, optional
        Optional 3D boolean mask of shape ``(nx, ny, nz)``. Voxels outside the
        mask are skipped and left as zero.
    bmat_format : {'bvec_bval', 'bmat', 'both'}, optional
        Which outputs to compute (default: ``'bvec_bval'``).
    b0_threshold : float, optional
        Volumes with ``bvals <= b0_threshold`` are treated as b0 (zero b-vector).
    dtype : numpy dtype, optional
        Output array dtype (default: ``np.float32``).
    show_progress : bool, optional
        Whether to display a ``tqdm`` progress bar over slices.

    Returns
    -------
    VoxelwiseBMatrixResult
        Result containing ``L`` and the requested ``bvals`` ``(nx, ny, nz, nv)``,
        ``bvecs`` ``(nx, ny, nz, nv, 3)``, and/or ``bmat`` ``(nx, ny, nz, nv, 3, 3)``.
    """
    L = np.asarray(L)
    if L.ndim != 5 or L.shape[-2:] != (3, 3):
        raise ValueError(f"Expected L with shape (nx, ny, nz, 3, 3), got {L.shape}.")

    bvals = np.atleast_1d(np.asarray(bvals, dtype=np.float64)).ravel()
    bvecs = np.atleast_2d(np.asarray(bvecs, dtype=np.float64))
    nv = bvals.shape[0]
    if bvecs.shape != (nv, 3):
        raise ValueError(f"Expected bvecs shape ({nv}, 3), got {bvecs.shape}.")

    if bmat_format not in ("bvec_bval", "bmat", "both"):
        raise ValueError(
            f"Unsupported bmat_format {bmat_format!r}. Expected 'bvec_bval', 'bmat', or 'both'."
        )

    nx, ny, nz = L.shape[:3]
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (nx, ny, nz):
            raise ValueError(
                f"Mask shape {mask.shape} does not match volume shape {(nx, ny, nz)}."
            )

    want_bvec_bval = bmat_format in ("bvec_bval", "both")
    want_bmat = bmat_format in ("bmat", "both")

    voxelwise_b = np.zeros((nx, ny, nz, nv), dtype=dtype) if want_bvec_bval else None
    voxelwise_g = np.zeros((nx, ny, nz, nv, 3), dtype=dtype) if want_bvec_bval else None
    voxelwise_bmat = (
        np.zeros((nx, ny, nz, nv, 3, 3), dtype=dtype) if want_bmat else None
    )

    b0_mask = bvals <= b0_threshold
    # Nominal q-vectors: q = sqrt(b) * g, shape (nv, 3)
    q = bvecs * np.sqrt(np.maximum(bvals, 0.0))[:, None]
    q[b0_mask] = 0.0

    log.info(
        "Computing voxelwise B-matrix (shape=%s, nv=%d, format=%s, masked=%s)",
        (nx, ny, nz),
        nv,
        bmat_format,
        mask is not None,
    )

    slice_iter = range(nz)
    if show_progress:
        slice_iter = tqdm(slice_iter, desc="Estimating voxelwise B-matrix")

    for z in slice_iter:
        if mask is not None:
            m = mask[:, :, z]
            if not np.any(m):
                continue
            L_sub = np.asarray(L[:, :, z][m], dtype=np.float64)  # (k, 3, 3)
            # Bammer convention: q_eff = L @ q
            q_eff = np.einsum("nij,vj->nvi", L_sub, q)  # (k, nv, 3)

            if want_bvec_bval:
                q_mag_sq = np.einsum("nvi,nvi->nv", q_eff, q_eff)
                q_mag = np.sqrt(q_mag_sq)
                g_eff = np.zeros_like(q_eff)
                np.divide(q_eff, q_mag[..., None], out=g_eff, where=q_mag[..., None] > 0)
                g_eff[:, b0_mask, :] = 0.0
                voxelwise_b[:, :, z][m] = q_mag_sq.astype(dtype, copy=False)
                voxelwise_g[:, :, z][m] = g_eff.astype(dtype, copy=False)

            if want_bmat:
                bmat_sub = np.einsum("nvi,nvj->nvij", q_eff, q_eff)
                voxelwise_bmat[:, :, z][m] = bmat_sub.astype(dtype, copy=False)
        else:
            L_slice = np.asarray(L[:, :, z], dtype=np.float64)  # (nx, ny, 3, 3)
            q_eff = np.einsum("xyij,vj->xyvi", L_slice, q)  # (nx, ny, nv, 3)

            if want_bvec_bval:
                q_mag_sq = np.einsum("xyvi,xyvi->xyv", q_eff, q_eff)
                q_mag = np.sqrt(q_mag_sq)
                g_eff = np.zeros_like(q_eff)
                np.divide(q_eff, q_mag[..., None], out=g_eff, where=q_mag[..., None] > 0)
                g_eff[..., b0_mask, :] = 0.0
                voxelwise_b[:, :, z, :] = q_mag_sq.astype(dtype, copy=False)
                voxelwise_g[:, :, z, :, :] = g_eff.astype(dtype, copy=False)

            if want_bmat:
                bmat_slice = np.einsum("xyvi,xyvj->xyvij", q_eff, q_eff)
                voxelwise_bmat[:, :, z, :, :, :] = bmat_slice.astype(dtype, copy=False)

    return VoxelwiseBMatrixResult(
        L=L,
        bvals=voxelwise_b,
        bvecs=voxelwise_g,
        bmat=voxelwise_bmat,
    )


def save_bmatrix_outputs(
    result: VoxelwiseBMatrixResult,
    affine: np.ndarray,
    outprefix: str,
    save_grad_dev: bool = False,
    qa_maps: dict[str, np.ndarray] | None = None,
    dtype=np.float32,
) -> dict[str, str]:

    """Write voxelwise B-matrix, optional gradient deviation, and optional QA NIfTI files."""
    written: dict[str, str] = {}

    if result.bvals is not None:
        path = f"{outprefix}_voxelwise-bval.nii"
        save_nifti_file_noref(result.bvals, affine, path, dtype=dtype)
        log.info("Saved voxelwise b-values to %s", path)
        written["bval"] = path

    if result.bvecs is not None:
        path = f"{outprefix}_voxelwise-bvec.nii"
        save_nifti_file_noref(result.bvecs, affine, path, dtype=dtype)
        log.info("Saved voxelwise b-vectors to %s", path)
        written["bvec"] = path

    if result.bmat is not None:
        path = f"{outprefix}_voxelwise-bmat.nii"
        save_nifti_file_noref(result.bmat, affine, path, dtype=dtype)
        log.info("Saved voxelwise 3x3 B-matrix to %s", path)
        written["bmat"] = path

    if save_grad_dev:
        path = f"{outprefix}_grad-dev.nii"
        save_nifti_file_noref(grad_dev_to_hcp_4d(result.L), affine, path, dtype=dtype)
        log.info("Saved HCP/FSL-compatible gradient deviation tensor to %s", path)
        written["grad_dev"] = path

    if qa_maps:
        if "bval_perc_dev" in qa_maps:
            path = f"{outprefix}_qc-perc-dev-bval.nii"
            save_nifti_file_noref(qa_maps["bval_perc_dev"], affine, path, dtype=dtype)
            log.info("Saved QC b-value percent deviation map to %s", path)
            written["qc_bval"] = path
        if "bvec_angle_dev" in qa_maps:
            path = f"{outprefix}_qc-angle-dev-bvec.nii"
            save_nifti_file_noref(qa_maps["bvec_angle_dev"], affine, path, dtype=dtype)
            log.info("Saved QC b-vector angular deviation map to %s", path)
            written["qc_bvec"] = path

    return written
