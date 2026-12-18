"""Quality assessment (QA) maps for dwigradunwarp outputs."""

from __future__ import annotations

import logging
import numpy as np

log = logging.getLogger("dwigradunwarp")


def _extract_bval_bvec_from_bmat(
    bmat: np.ndarray,
    b0_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover voxelwise b-values and unit b-vectors (up to sign) from rank-1 3x3 B-matrices."""
    # b_eff = trace(B) = ||q_eff||^2
    b_eff = np.einsum("...ii->...", bmat).astype(np.float64, copy=False)

    # For rank-1 PSD B = q @ q.T, column k = argmax_i B_ii equals q_k * q,
    # whose unit direction is +-g_eff (antipodal sign cancels in angular QA).
    diag = np.diagonal(bmat, axis1=-2, axis2=-1)  # (..., 3)
    pivot = np.argmax(diag, axis=-1)  # (...)
    pivot_idx = np.broadcast_to(pivot[..., None, None], (*bmat.shape[:-2], 3, 1))
    cols = np.take_along_axis(bmat, pivot_idx, axis=-1)[..., 0].astype(np.float64)

    norms = np.linalg.norm(cols, axis=-1, keepdims=True)
    g_eff = np.zeros_like(cols)
    np.divide(cols, norms, out=g_eff, where=norms > 0)
    g_eff[..., b0_mask, :] = 0.0
    return b_eff, g_eff


def compute_bval_perc_dev(
    voxelwise_b: np.ndarray,
    nom_bvals: np.ndarray,
    mask: np.ndarray | None = None,
    b0_threshold: float = 0.0,
    dtype=np.float32,
) -> np.ndarray:
    """Compute voxelwise b-value percentage deviation relative to nominal b-values.

    Returns ``100 * (b_eff - b_nom) / b_nom`` with 0 for b0 volumes (and outside ``mask``).
    """
    vb = np.asarray(voxelwise_b, dtype=np.float64)
    b_nom = np.atleast_1d(np.asarray(nom_bvals, dtype=np.float64)).ravel()
    if vb.ndim != 4 or vb.shape[-1] != b_nom.shape[0]:
        raise ValueError(
            f"Incompatible shapes for voxelwise_b {vb.shape} and nom_bvals {b_nom.shape}."
        )

    b0_mask = b_nom <= b0_threshold
    b_nom_bc = b_nom[None, None, None, :]

    db_perc = np.zeros_like(vb, dtype=np.float64)
    np.divide(
        100.0 * (vb - b_nom_bc),
        b_nom_bc,
        out=db_perc,
        where=b_nom_bc > b0_threshold,
    )
    db_perc[..., b0_mask] = 0.0

    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.shape != vb.shape[:3]:
            raise ValueError(
                f"Mask shape {mask_bool.shape} does not match volume shape {vb.shape[:3]}."
            )
        db_perc[~mask_bool] = 0.0

    return db_perc.astype(dtype, copy=False)


def compute_bvec_angle_dev(
    voxelwise_g: np.ndarray,
    nom_bvecs: np.ndarray,
    nom_bvals: np.ndarray,
    mask: np.ndarray | None = None,
    b0_threshold: float = 0.0,
    dtype=np.float32,
) -> np.ndarray:
    """Compute voxelwise b-vector angular deviation in degrees (with antipodal symmetry).

    Returns ``degrees(arccos(clip(|g_eff . g_nom|, 0, 1)))`` with 0 for b0 volumes
    (and outside ``mask``).
    """
    vg = np.asarray(voxelwise_g, dtype=np.float64)
    g_nom = np.atleast_2d(np.asarray(nom_bvecs, dtype=np.float64))
    b_nom = np.atleast_1d(np.asarray(nom_bvals, dtype=np.float64)).ravel()
    nv = b_nom.shape[0]
    if vg.ndim != 5 or vg.shape[-2:] != (nv, 3) or g_nom.shape != (nv, 3):
        raise ValueError(
            f"Incompatible shapes for voxelwise_g {vg.shape}, nom_bvecs {g_nom.shape}, "
            f"and nom_bvals {b_nom.shape}."
        )

    b0_mask = b_nom <= b0_threshold
    dotprod = np.einsum("xyzvi,vi->xyzv", vg, g_nom)
    dotprod = np.clip(np.abs(dotprod), 0.0, 1.0)
    angle_dev = np.degrees(np.arccos(dotprod))
    angle_dev[..., b0_mask] = 0.0

    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.shape != vg.shape[:3]:
            raise ValueError(
                f"Mask shape {mask_bool.shape} does not match volume shape {vg.shape[:3]}."
            )
        angle_dev[~mask_bool] = 0.0

    return angle_dev.astype(dtype, copy=False)


def compute_bmatrix_qa(
    result,
    nom_bvals: np.ndarray,
    nom_bvecs: np.ndarray,
    mask: np.ndarray | None = None,
    b0_threshold: float = 0.0,
    dtype=np.float32,
) -> dict[str, np.ndarray]:
    """Compute b-value percent deviation and b-vector angular deviation QA maps.

    Works regardless of whether ``result`` was computed with ``bvec_bval``,
    ``bmat``, or ``both``.
    """
    b_nom = np.atleast_1d(np.asarray(nom_bvals, dtype=np.float64)).ravel()
    b0_mask = b_nom <= b0_threshold

    if result.bvals is not None and result.bvecs is not None:
        vb, vg = result.bvals, result.bvecs
    elif result.bmat is not None:
        vb, vg = _extract_bval_bvec_from_bmat(result.bmat, b0_mask)
    else:
        raise ValueError("VoxelwiseBMatrixResult contains neither bvals/bvecs nor bmat.")

    log.info("QC: computing b-value percent deviation and b-vector angular deviation maps")
    return {
        "bval_perc_dev": compute_bval_perc_dev(
            vb, nom_bvals, mask=mask, b0_threshold=b0_threshold, dtype=dtype
        ),
        "bvec_angle_dev": compute_bvec_angle_dev(
            vg, nom_bvecs, nom_bvals, mask=mask, b0_threshold=b0_threshold, dtype=dtype
        ),
    }
