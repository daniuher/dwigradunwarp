import nibabel as nib
from .mrtrix_io import Image, load_mrtrix, save_mrtrix
import numpy as np

# ===================================================
# NIFTI / NIFTI.GZ
# ===================================================

# Loading
def load_nifti_file(p):
    return nib.load(p)

def get_vol_affine(p):
    hdr = load_nifti_file(p)
    return hdr.get_fdata(), hdr.affine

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

    ref_affine = affine if affine is not None else img.transform
    if ref_affine is not None:
        bvecs = _ras_bvecs_to_fsl(bvecs_ras, ref_affine)
    else:
        bvecs = _normalize_bvecs(bvecs_ras)

    return bvals, bvecs


def load_grad_table(infile=None, bval_path=None, bvec_path=None, affine=None):
    """Load diffusion bvals and bvecs from FSL files or an MRtrix .mif header."""
    if bval_path is not None and bvec_path is not None:
        return load_fsl_bvals_bvecs(bval_path, bvec_path)
    if infile is not None and str(infile).lower().endswith((".mif", ".mif.gz")):
        return load_mif_grad_table(infile, affine=affine)
    raise ValueError(
        "Both bval_path and bvec_path are required unless input is a .mif/.mif.gz file."
    )


def load_mask(mask_path, expected_shape=None):
    """Load a 3D binary mask from a NIfTI/MGH image."""
    hdr = nib.load(mask_path)
    mask = np.asanyarray(hdr.dataobj) > 0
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

# TODO: test the MRtrix io
def load_mif_file(p):
    return load_mrtrix(p)

def save_mif_file(img, affine, out_path):
    print('Save .mif is not working yet') #TODO
    out = Image(data=img, 
                transform=affine)
    return out


