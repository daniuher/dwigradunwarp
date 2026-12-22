import os
import nibabel as nib
import numpy as np

from .mrtrix_io import Image, load_mrtrix, save_mrtrix

MIF_EXTENSIONS = (".mif", ".mif.gz")


def is_mif_file(path) -> bool:
    """Return True if ``path`` has a ``.mif`` or ``.mif.gz`` extension."""
    return str(os.fspath(path)).lower().endswith(MIF_EXTENSIONS)


def mif_to_affine(transform, vox) -> np.ndarray:
    """Convert an MRtrix unit-column ``transform`` and ``vox`` sizes into a 4x4 voxel-to-RAS affine.

    In MRtrix ``.mif`` headers, ``transform[:3, :3]`` stores unit direction cosines
    (without voxel scaling) and ``vox[:3]`` stores spatial voxel spacings in mm.
    """
    vox3 = np.asarray(vox[:3], dtype=np.float64)
    if vox3.shape != (3,) or np.any(~np.isfinite(vox3)) or np.any(vox3 <= 0):
        raise ValueError(f"Expected 3 positive finite spatial voxel sizes, got {vox!r}.")
    tr = np.asarray(transform, dtype=np.float64)
    if tr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 MRtrix transform, got shape {tr.shape}.")
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = tr[:3, :3] * vox3[None, :]
    affine[:3, 3] = tr[:3, 3]
    return affine


def affine_to_mif_transform_vox(affine, ndim: int = 3, extra_vox=None):
    """Decompose a 4x4 voxel-to-RAS affine into MRtrix unit-column ``transform`` and ``vox`` tuple."""
    aff = np.asarray(affine, dtype=np.float64)
    if aff.shape != (4, 4):
        raise ValueError(f"Expected 4x4 affine matrix, got shape {aff.shape}.")
    lin = aff[:3, :3]
    vox3 = np.linalg.norm(lin, axis=0)
    if np.any(vox3 == 0):
        raise ValueError("Affine contains a zero-norm spatial axis.")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = lin / vox3[None, :]
    transform[:3, 3] = aff[:3, 3]

    vox = tuple(float(v) for v in vox3)
    if ndim > 3:
        if extra_vox is not None and len(extra_vox) >= ndim - 3:
            vox = vox + tuple(float(v) for v in extra_vox[: ndim - 3])
        else:
            vox = vox + (1.0,) * (ndim - 3)
    return transform, vox


# ===================================================
# Unified image loading (NIfTI / MGH / MRtrix .mif)
# ===================================================

def load_image_header(p):
    """Load an image header without reading voxel payloads (supports NIfTI, MGH, and MRtrix .mif/.mif.gz)."""
    if is_mif_file(p):
        return load_mrtrix(p, header_only=True)
    return nib.load(p)


def get_pixdims(hdr=None, affine=None) -> tuple[float, float, float]:
    """Extract spatial voxel dimensions ``(dx, dy, dz)`` in mm from a header or 4x4 affine."""
    if isinstance(hdr, Image):
        return tuple(float(z) for z in hdr.vox[:3])
    if hdr is not None and hasattr(hdr, "header") and hasattr(hdr.header, "get_zooms"):
        return tuple(float(z) for z in hdr.header.get_zooms()[:3])
    if affine is not None:
        return tuple(float(z) for z in np.linalg.norm(np.asarray(affine, dtype=np.float64)[:3, :3], axis=0))
    raise ValueError("Either hdr or affine must be provided to determine pixdims.")


def _mif_spatial_flip_axes(file_layout) -> tuple[int, ...]:
    """Return spatial axis indices (subset of 0, 1, 2) with negative stride sign in an MRtrix layout."""
    if not file_layout:
        return ()
    return tuple(k for k in range(min(3, len(file_layout))) if str(file_layout[k]).startswith("-"))


def _flip_spatial_axes_affine(affine, shape, flip_axes) -> np.ndarray:
    """Adjust a 4x4 voxel-to-RAS affine for flipping the specified spatial axes."""
    aff = np.array(affine, dtype=np.float64, copy=True)
    for k in flip_axes:
        n_k = int(shape[k])
        aff[:3, 3] = aff[:3, 3] + (n_k - 1) * aff[:3, k]
        aff[:3, k] = -aff[:3, k]
    return aff


def _project_mif_layout(file_layout, ndim: int) -> tuple[str, ...]:
    """Adapt an MRtrix layout tuple to ``ndim`` while preserving axis signs and relative stride order."""
    entries = tuple(str(x).strip() for x in file_layout)
    if len(entries) == ndim:
        return entries
    if len(entries) > ndim:
        kept = entries[:ndim]
        signs = [e[0] for e in kept]
        prios = [int(e[1:]) for e in kept]
        order = sorted(range(ndim), key=lambda k: prios[k])
        ranks = [0] * ndim
        for rank, k in enumerate(order):
            ranks[k] = rank
        return tuple(f"{signs[k]}{ranks[k]}" for k in range(ndim))
    # len(entries) < ndim: preserve existing entries and append outer positive axes
    return entries + tuple(f"+{i}" for i in range(len(entries), ndim))


def _mif_header_to_storage_affine(img) -> np.ndarray:
    """Compute the storage-sign-aligned 4x4 affine from an MRtrix Image (data or header-only)."""
    affine = mif_to_affine(img.transform, img.vox)
    flip_axes = _mif_spatial_flip_axes(getattr(img, "file_layout", None))
    if flip_axes:
        shape = img.data.shape if img.data is not None else getattr(img, "file_shape", None)
        if shape is not None:
            affine = _flip_spatial_axes_affine(affine, shape, flip_axes)
        else:
            # No shape available (only signs matter for orientation/rotation)
            for k in flip_axes:
                affine[:3, k] = -affine[:3, k]
    return affine


def get_vol_affine(p):
    """Load image array and 4x4 voxel-to-RAS affine from NIfTI, MGH, or MRtrix ``.mif``/``.mif.gz``.

    For MRtrix ``.mif``/``.mif.gz`` files, negative spatial stride signs in ``layout``
    (such as ``-0,+1,+2,+3`` for radiological images) are preserved in the returned
    voxel array and affine so the voxel grid matches the input storage orientation
    and equivalent NIfTI volumes without introducing an x-axis flip.
    """
    if is_mif_file(p):
        img = load_mif_file(p)
        data = np.asanyarray(img.data)
        affine = mif_to_affine(img.transform, img.vox)
        flip_axes = _mif_spatial_flip_axes(getattr(img, "file_layout", None))
        if flip_axes:
            affine = _flip_spatial_axes_affine(affine, data.shape, flip_axes)
            data = np.flip(data, axis=flip_axes)
        return data, affine
    hdr = nib.load(p)
    return np.asanyarray(hdr.dataobj), hdr.affine


# ===================================================
# NIFTI / NIFTI.GZ
# ===================================================

# Loading
def load_nifti_file(p):
    return nib.load(p)


# Saving
def save_nifti_file(img, ref_nii, out_path, dtype=np.float32):
    """
    Save nifti file according to a reference nifti
    """
    hdr = ref_nii.header.copy()
    hdr.set_data_dtype(dtype)
    nii_im = nib.Nifti1Image(img.astype(dtype, copy=False), ref_nii.affine, header=hdr)
    nib.save(nii_im, out_path)


def save_nifti_file_noref(img, affine, out_path, dtype=np.float32):
    """
    Save NII/NII.GZ file without a reference header
    """
    data = np.asarray(img, dtype=dtype)
    nii_im = nib.Nifti1Image(data, affine)
    nii_im.header.set_data_dtype(dtype)
    nib.save(nii_im, out_path)


# ===================================================
# Gradient table I/O (FSL .bval/.bvec and MRtrix .mif)
# ===================================================

def _normalize_bvecs(bvecs):
    """Normalize non-zero gradient vectors to unit length."""
    bvecs = np.asarray(bvecs, dtype=np.float64)
    norms = np.linalg.norm(bvecs, axis=-1, keepdims=True)
    out = np.zeros_like(bvecs, dtype=np.float64)
    np.divide(bvecs, norms, out=out, where=norms > 0)
    return out


def load_fsl_bvals_bvecs(bval_path, bvec_path):
    """Load FSL-format .bval and .bvec files using pure NumPy.

    Parameters
    ----------
    bval_path : str or os.PathLike
        Path to FSL ``.bval`` text file.
    bvec_path : str or os.PathLike
        Path to FSL ``.bvec`` text file (standard ``3 x N`` or ``N x 3``).

    Returns
    -------
    bvals : np.ndarray
        1D float64 array of shape ``(nv,)``.
    bvecs : np.ndarray
        2D float64 array of unit vectors of shape ``(nv, 3)`` (zeros preserved).
    """
    bvals = np.atleast_1d(np.loadtxt(bval_path, dtype=np.float64)).ravel()
    nv = bvals.shape[0]

    bvecs_raw = np.loadtxt(bvec_path, dtype=np.float64)
    if bvecs_raw.ndim == 1:
        if bvecs_raw.size != 3:
            raise ValueError(
                f"Expected 3 elements for a single bvec vector, got shape {bvecs_raw.shape}."
            )
        bvecs = bvecs_raw.reshape(1, 3)
    elif bvecs_raw.ndim == 2:
        if bvecs_raw.shape == (3, nv):
            bvecs = bvecs_raw.T
        elif bvecs_raw.shape == (nv, 3):
            bvecs = bvecs_raw
        else:
            raise ValueError(
                f"Incompatible bvecs shape {bvecs_raw.shape} for {nv} bvals."
            )
    else:
        raise ValueError(f"Expected 1D or 2D bvecs array, got {bvecs_raw.ndim}D.")

    if bvecs.shape[0] != nv:
        raise ValueError(
            f"Number of bvecs ({bvecs.shape[0]}) does not match number of bvals ({nv})."
        )

    return bvals, _normalize_bvecs(bvecs)


def _ras_bvecs_to_fsl(bvecs_ras, affine):
    """Convert scanner/world RAS gradient directions to FSL image-axis bvecs."""
    lin = np.asarray(affine[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(lin, axis=0)
    if np.any(col_norms == 0):
        raise ValueError("Affine contains a zero-norm spatial axis.")
    rot_vox2ras = lin / col_norms[None, :]
    bvecs_vox = bvecs_ras @ rot_vox2ras  # (R^T @ g_ras)^T
    if np.linalg.det(lin) > 0:
        bvecs_vox = bvecs_vox.copy()
        bvecs_vox[:, 0] *= -1.0
    return _normalize_bvecs(bvecs_vox)


def load_mif_grad_table(mif_path, affine=None):
    """Load diffusion gradient table from an MRtrix ``.mif`` / ``.mif.gz`` header.

    MRtrix stores ``dw_scheme`` in scanner/world RAS coordinates. When ``affine``
    (or the ``.mif`` header transform) is available, vectors are rotated into
    FSL image-axis coordinates so they align with ``fullWarp_abs`` and FSL bvecs.
    """
    img = load_mrtrix(mif_path, header_only=True)
    if img.grad is None:
        raise ValueError(f"No dw_scheme gradient table found in {mif_path}.")
    grad = np.atleast_2d(np.asarray(img.grad, dtype=np.float64))
    if grad.shape[1] != 4:
        raise ValueError(
            f"Expected 4 columns [gx, gy, gz, b] in .mif dw_scheme, got shape {grad.shape}."
        )
    bvecs_ras = grad[:, :3]
    bvals = grad[:, 3]

    if affine is not None:
        ref_affine = affine
    elif img.transform is not None and len(img.vox) >= 3:
        ref_affine = _mif_header_to_storage_affine(img)
    else:
        ref_affine = img.transform
    if ref_affine is not None:
        bvecs = _ras_bvecs_to_fsl(bvecs_ras, ref_affine)
    else:
        bvecs = _normalize_bvecs(bvecs_ras)

    return bvals, bvecs


def load_grad_table(infile=None, bval_path=None, bvec_path=None, affine=None):
    """Load diffusion bvals and bvecs from FSL files or an MRtrix .mif header."""
    if bval_path is not None and bvec_path is not None:
        return load_fsl_bvals_bvecs(bval_path, bvec_path)
    if infile is not None and is_mif_file(infile):
        return load_mif_grad_table(infile, affine=affine)
    raise ValueError(
        "Both bval_path and bvec_path are required unless input is a .mif/.mif.gz file."
    )


def load_mask(mask_path, expected_shape=None):
    """Load a 3D binary mask from a NIfTI, MGH, or MRtrix ``.mif``/``.mif.gz`` image."""
    data, _ = get_vol_affine(mask_path)
    mask = np.asarray(data) > 0
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask image, got {mask.ndim}D ({mask.shape}).")
    if expected_shape is not None and mask.shape != tuple(expected_shape):
        raise ValueError(
            f"Mask shape {mask.shape} does not match expected spatial shape {tuple(expected_shape)}."
        )
    return mask


# ===================================================
# MGH / MGZ
# ===================================================

# Loading
def load_mgh_file(p):
    return nib.load(p)


# Saving
def save_mgh_file_noref(img, affine, out_path, dtype=np.float32):
    """
    Save MGH/MGZ file without a reference header
    """
    nii_im = nib.MGHImage(img.astype(dtype), affine)
    nib.save(nii_im, out_path)


# ===================================================
# MRtrix io - from https://github.com/dchristiaens/mrtrix3-pyio/blob/master/mrtrix3/io/image.py
# ===================================================

def load_mif_file(p):
    """Load an MRtrix ``.mif`` or ``.mif.gz`` image."""
    return load_mrtrix(p)


def save_mif_file(
    img,
    affine,
    out_path,
    dtype=np.float32,
    grad=None,
    vox=None,
    comments=None,
    layout=None,
    ref_mif=None,
):
    """Save a 3D or 4D array to an MRtrix ``.mif`` or ``.mif.gz`` file.

    Decomposes the 4x4 voxel-to-RAS ``affine`` into MRtrix unit direction cosines
    (``transform``) and spatial voxel sizes (``vox``). When ``ref_mif`` is given,
    its stride ``layout``, non-spatial voxel sizes (e.g., TR), comments, and
    compatible ``dw_scheme`` gradient table are preserved unless explicitly
    overridden. Without ``layout`` or ``ref_mif``, Fortran layout
    (``+0,+1,+2,...``) is used to match standard NIfTI disk strides.
    """
    data = np.asarray(img, dtype=dtype) if dtype is not None else np.asarray(img)

    if layout is not None:
        target_layout = tuple(str(x).strip() for x in layout)
    elif ref_mif is not None and getattr(ref_mif, "file_layout", None) is not None:
        target_layout = _project_mif_layout(ref_mif.file_layout, data.ndim)
    else:
        target_layout = tuple(f"+{i}" for i in range(data.ndim))

    # Convert storage-sign-aligned (data, affine) back into logical MRtrix coordinates
    # matching target_layout so header transform & disk strides match ref_mif exactly.
    flip_axes = _mif_spatial_flip_axes(target_layout)
    aff_logical = np.asarray(affine, dtype=np.float64)
    data_logical = data
    if flip_axes:
        aff_logical = _flip_spatial_axes_affine(aff_logical, data.shape, flip_axes)
        data_logical = np.flip(data, axis=flip_axes)

    extra_vox = None
    if vox is not None:
        transform, _ = affine_to_mif_transform_vox(aff_logical, ndim=data.ndim)
        out_vox = tuple(vox)
    else:
        if ref_mif is not None and len(ref_mif.vox) > 3:
            extra_vox = ref_mif.vox[3:]
        transform, out_vox = affine_to_mif_transform_vox(
            aff_logical, ndim=data.ndim, extra_vox=extra_vox
        )

    out_grad = grad
    if out_grad is None and ref_mif is not None and ref_mif.grad is not None:
        ref_grad = np.atleast_2d(np.asarray(ref_mif.grad, dtype=np.float64))
        if data.ndim == 4 and ref_grad.shape[0] == data.shape[3]:
            out_grad = ref_grad

    out_comments = comments
    if out_comments is None and ref_mif is not None and ref_mif.comments:
        out_comments = list(ref_mif.comments)

    out = Image(
        data=data_logical,
        vox=out_vox,
        transform=transform,
        grad=out_grad,
        comments=out_comments,
        layout=target_layout,
    )
    save_mrtrix(out_path, out)
    return out
