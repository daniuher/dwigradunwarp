import nibabel as nib
from .mrtrix_io import Image, load_mrtrix, save_mrtrix

def save_nifti_file(img, affine, out_path):
    nii_im = nib.Nifti1Image(img, affine)
    nib.save(nii_im, out_path)

def load_nifti_file(p):
    return nib.load(p)

def get_vol_affine(p):
    hdr = load_nifti_file(p)
    return hdr.get_fdata(), hdr.affine

    
# ===================================================
# MRtrix io - from https://github.com/dchristiaens/mrtrix3-pyio/blob/master/mrtrix3/io/image.py
# ===================================================

# TODO: test the MRtrix io
def load_mif(p):
    return load_mrtrix(p)

def save_mrtrix(img, affine, out_path):
    out = Image(data=img, 
                transform=affine)
    return out


