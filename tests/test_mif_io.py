"""Unit and end-to-end tests for MRtrix .mif and .mif.gz support."""

import gzip
import math
import os

import nibabel as nib
import numpy as np
from numpy.testing import assert_allclose
import pytest

from dwigradunwarp import io, mrtrix_io, utils
from dwigradunwarp.cli import dwigradunwarp as dwigrad_cli
from dwigradunwarp.cli import voxelwise_bmatrix as vbmat_cli

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _make_euler_rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]]
    )
    Ry = np.array(
        [[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]]
    )
    Rz = np.array(
        [[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]]
    )
    return Rz @ Ry @ Rx


def _fsl_bvecs_to_ras(bvecs_fsl: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Inverse of io._ras_bvecs_to_fsl for constructing equivalent MRtrix dw_scheme."""
    lin = np.asarray(affine[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(lin, axis=0)
    rot_vox2ras = lin / col_norms[None, :]
    bvecs_vox = np.asarray(bvecs_fsl, dtype=np.float64).copy()
    if np.linalg.det(lin) > 0:
        bvecs_vox[:, 0] *= -1.0
    return bvecs_vox @ rot_vox2ras.T


def _write_raw_mif(path, header_lines, payload_bytes, compress=False):
    prefix = ("\n".join(header_lines) + "\n").encode("latin-1")
    base = len(prefix) + len(b"file: . \nEND\n")
    offset = base + len(str(base))
    while offset != base + len(str(offset)):
        offset = base + len(str(offset))
    header_bytes = prefix + f"file: . {offset}\nEND\n".encode("latin-1")
    opener = gzip.open if compress else open
    with opener(path, "wb") as f:
        f.write(header_bytes)
        f.write(payload_bytes)


def test_mrtrix_image_no_mutable_default_transform():
    """Image() instances must not share a mutable default transform matrix."""
    img1 = mrtrix_io.Image()
    img2 = mrtrix_io.Image()
    img1.transform[0, 3] = 42.0
    assert img2.transform[0, 3] == 0.0


@pytest.mark.parametrize("ext", [".mif", ".mif.gz"])
def test_mif_save_load_roundtrip_oblique_anisotropic_4d(tmp_path, ext):
    rng = np.random.default_rng(7)
    data = rng.normal(loc=50.0, scale=10.0, size=(5, 6, 4, 3)).astype(np.float32)
    rot = _make_euler_rotation(22.0, -14.0, 9.0)
    pixdims = (1.8, 2.2, 2.5)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag(pixdims)
    affine[:3, 3] = [12.5, -34.0, 18.25]

    grad = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1000.0],
            [0.0, 0.6, 0.8, 2500.0],
        ],
        dtype=np.float64,
    )

    out_path = tmp_path / f"dwi{ext}"
    io.save_mif_file(
        data,
        affine,
        out_path,
        grad=grad,
        vox=(1.8, 2.2, 2.5, 3.2),
        comments=["test comment 1", "test comment 2"],
    )

    loaded = io.load_mif_file(out_path)
    assert loaded.shape == data.shape
    assert loaded.data.flags.writeable
    assert_allclose(loaded.data, data, atol=0.0)
    assert_allclose(loaded.vox, (1.8, 2.2, 2.5, 3.2), atol=1e-6)
    assert_allclose(loaded.transform[:3, :3], rot, atol=1e-6)
    assert_allclose(loaded.transform[:3, 3], affine[:3, 3], atol=1e-6)
    assert_allclose(loaded.grad, grad, atol=1e-6)
    assert loaded.comments == ["test comment 1", "test comment 2"]

    # Unified get_vol_affine (both io and utils) must reconstruct full voxel-scaled affine
    vol_io, aff_io = io.get_vol_affine(out_path)
    vol_u, aff_u = utils.get_vol_affine(out_path)
    assert_allclose(vol_io, data, atol=0.0)
    assert_allclose(vol_u, data, atol=0.0)
    assert_allclose(aff_io, affine, atol=1e-6)
    assert_allclose(aff_u, affine, atol=1e-6)

    # Header-only pixdims check
    hdr = io.load_image_header(out_path)
    assert hdr.data is None
    assert_allclose(io.get_pixdims(hdr), pixdims, atol=1e-6)


def test_mif_negative_and_permuted_layout_loading_and_resaving(tmp_path):
    """Verify MRtrix files with negative strides (-0,+1,+2,+3) and permuted layouts load & re-save accurately."""
    shape = (4, 5, 3, 2)
    logical = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

    # Disk layout: -0,+1,+2,+3 -> axis 0 fastest (reversed), then 1, 2, 3 (Fortran order with flipped axis 0)
    disk_arr = np.flip(logical, axis=0)
    payload = np.asfortranarray(disk_arr).tobytes(order="F")

    mif_path = tmp_path / "neg_stride.mif"
    _write_raw_mif(
        mif_path,
        [
            "mrtrix image",
            "dim: 4,5,3,2",
            "vox: 2,2.5,3,?",
            "layout: -0,+1,+2,+3",
            "datatype: Float32LE",
            "transform: 1,0,0,-10",
            "transform: 0,1,0,-20",
            "transform: 0,0,1,-30",
            "dw_scheme: 0,0,0,0",
            "dw_scheme: 1,0,0,1000",
        ],
        payload,
    )

    loaded = io.load_mif_file(mif_path)
    assert loaded.file_layout == ("-0", "+1", "+2", "+3")
    assert_allclose(loaded.data, logical, atol=0.0)
    assert math.isnan(loaded.vox[3])
    assert_allclose(loaded.vox[:3], (2.0, 2.5, 3.0))

    # Re-saving a negative-stride MRtrix Image must preserve data values AND layout identically
    resaved_path = tmp_path / "resaved.mif"
    mrtrix_io.save_mrtrix(resaved_path, loaded)
    reloaded = io.load_mif_file(resaved_path)
    assert reloaded.file_layout == ("-0", "+1", "+2", "+3")
    assert_allclose(reloaded.data, logical, atol=0.0)

    # io.get_vol_affine preserves the radiological (-0) storage orientation & affine
    vol_rad, aff_rad = io.get_vol_affine(mif_path)
    assert_allclose(vol_rad, disk_arr, atol=0.0)
    assert np.linalg.det(aff_rad[:3, :3]) < 0
    assert_allclose(aff_rad[:3, 0], [-2.0, 0.0, 0.0])
    assert_allclose(aff_rad[:3, 3], [-10.0 + 3.0 * 2.0, -20.0, -30.0])

    # Saving back via io.save_mif_file with ref_mif preserves exact layout and logical transform
    roundtrip_path = tmp_path / "roundtrip_io.mif"
    io.save_mif_file(vol_rad, aff_rad, roundtrip_path, ref_mif=loaded)
    rt_img = io.load_mif_file(roundtrip_path)
    assert rt_img.file_layout == ("-0", "+1", "+2", "+3")
    assert_allclose(rt_img.transform, loaded.transform, atol=1e-6)
    assert_allclose(rt_img.data, logical, atol=0.0)
    vol_rt, aff_rt = io.get_vol_affine(roundtrip_path)
    assert_allclose(vol_rt, vol_rad, atol=0.0)
    assert_allclose(aff_rt, aff_rad, atol=1e-6)


@pytest.mark.parametrize(
    "layout",
    [
        ("-0", "+1", "+2", "+3"),
        ("-1", "+2", "+3", "+0"),
        ("+0", "+1", "+2", "+3"),
        ("+1", "+2", "+3", "+0"),
    ],
)
def test_mif_layout_and_radiological_orientation_preserved_end_to_end(tmp_path, layout, caplog):
    """dwigradunwarp preserves input .mif layout/strides and radiological orientation (even with asymmetric NIfTI mask)."""
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    shape = (6, 6, 4)
    nv = 3
    rng = np.random.default_rng(77)
    dwi = rng.uniform(20.0, 150.0, size=(*shape, nv)).astype(np.float32)

    is_neg_x = layout[0].startswith("-")
    rot = _make_euler_rotation(12.0, -8.0, 5.0)
    if is_neg_x:
        rot = rot @ np.diag([-1.0, 1.0, 1.0])
    pixdims = (1.5, 1.8, 2.2)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag(pixdims)
    affine[:3, 3] = [25.0, -30.0, 40.0]

    bvals = np.array([0.0, 1000.0, 2000.0], dtype=np.float64)
    bvecs_fsl = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    dw_scheme = np.column_stack([_fsl_bvecs_to_ras(bvecs_fsl, affine), bvals])

    # Asymmetric mask (only x in [0, 2)) to catch any silent left-right mirror bug!
    mask = np.zeros(shape, dtype=np.uint8)
    mask[0:2, 1:5, 1:3] = 1

    nii_path = tmp_path / "dwi.nii"
    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    mask_nii = tmp_path / "mask.nii"
    mif_path = tmp_path / "dwi.mif"
    nib.save(nib.Nifti1Image(dwi, affine), nii_path)
    np.savetxt(bval_path, bvals[None, :])
    np.savetxt(bvec_path, bvecs_fsl.T)
    nib.save(nib.Nifti1Image(mask, affine), mask_nii)
    io.save_mif_file(dwi, affine, mif_path, grad=dw_scheme, vox=(*pixdims, 4.0), layout=layout)

    # Confirm the saved .mif header actually has the requested layout and RAS+ transform
    in_hdr = io.load_image_header(mif_path)
    assert in_hdr.file_layout == layout

    out_nii = tmp_path / "out_nii"
    dwigrad_cli.main(
        [
            "-i", str(nii_path),
            "-o", str(out_nii),
            "-g", gradfile,
            "-n", "12",
            "--bval", str(bval_path),
            "--bvec", str(bvec_path),
            "--mask", str(mask_nii),
            "--no-verbose",
        ]
    )

    # Run dwigradunwarp on .mif with NIfTI mask and -f mif
    out_mif = tmp_path / "out_mif"
    caplog.clear()
    with caplog.at_level("INFO", logger="dwigradunwarp"):
        dwigrad_cli.main(
            [
                "-i", str(mif_path),
                "-o", str(out_mif),
                "-f", "mif",
                "-g", gradfile,
                "-n", "12",
                "--mask", str(mask_nii),
                "--no-verbose",
            ]
        )

    # Radiological .mif must NOT emit neurological flip log; neurological .mif MUST
    neuro_logged = any("NEUROLOGICAL" in rec.message for rec in caplog.records)
    assert neuro_logged == (not is_neg_x)

    # Output .mif must preserve exact input layout/strides and transform
    out_hdr = io.load_image_header(f"{out_mif}.mif")
    assert out_hdr.file_layout == layout
    assert_allclose(out_hdr.transform, in_hdr.transform, atol=1e-5)

    # Voxel arrays and affines must match NIfTI run directly WITHOUT any x-flip
    u_mif, aff_mif = io.get_vol_affine(f"{out_mif}.mif")
    u_nii, aff_nii = io.get_vol_affine(f"{out_nii}.nii")
    assert_allclose(aff_mif, aff_nii, atol=1e-5)
    assert_allclose(u_mif, u_nii, rtol=1e-5, atol=1e-4)

    # Asymmetric mask ensures voxelwise bvals are non-zero ONLY in x in [0, 2), never mirrored to x in [4, 6)
    vb_mif, vb_aff_mif = io.get_vol_affine(f"{out_mif}_voxelwise-bval.nii")
    vb_nii, vb_aff_nii = io.get_vol_affine(f"{out_nii}_voxelwise-bval.nii")
    assert_allclose(vb_aff_mif, vb_aff_nii, atol=1e-5)
    assert_allclose(vb_mif, vb_nii, rtol=1e-5, atol=1e-4)
    assert np.all(vb_mif[4:, :, :, :] == 0.0)
    assert np.any(vb_mif[0:2, 1:5, 1:3, 1:] > 0.0)


def test_nifti_to_mif_uses_fortran_strides_not_reversed(tmp_path):
    """Converting NIfTI input with -f mif should use Fortran layout (+0,+1,+2,+3), not (+3,+2,+1,+0)."""
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    shape = (5, 6, 4)
    nv = 2
    dwi = np.ones((*shape, nv), dtype=np.float32) * 50.0
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    nii_path = tmp_path / "in.nii"
    nib.save(nib.Nifti1Image(dwi, affine), nii_path)

    out_prefix = tmp_path / "out_from_nii"
    dwigrad_cli.main(
        [
            "-i", str(nii_path),
            "-o", str(out_prefix),
            "-f", "mif",
            "-g", gradfile,
            "-n", "12",
            "--no-voxelwise_bmatrix",
            "--no-verbose",
        ]
    )

    hdr = io.load_image_header(f"{out_prefix}.mif")
    assert hdr.file_layout == ("+0", "+1", "+2", "+3")
    vol, aff = io.get_vol_affine(f"{out_prefix}.mif")
    assert_allclose(aff, affine, atol=1e-6)
    assert vol.shape == (*shape, nv)


def test_4d_mif_legacy_mode_projects_layout_to_3d(tmp_path):
    """Running --legacy-mode on a 4D .mif with (-1,+2,+3,+0) projects output layout cleanly to 3D (-0,+1,+2)."""
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    shape = (5, 5, 4)
    dwi = np.ones((*shape, 3), dtype=np.float32) * 40.0
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    mif_path = tmp_path / "dwi4d.mif"
    io.save_mif_file(dwi, affine, mif_path, layout=("-1", "+2", "+3", "+0"))

    out_prefix = tmp_path / "out_legacy3d"
    dwigrad_cli.main(
        [
            "-i", str(mif_path),
            "-o", str(out_prefix),
            "-f", "mif",
            "-g", gradfile,
            "-n", "12",
            "--no-voxelwise_bmatrix",
            "--legacy-mode",
            "--no-verbose",
        ]
    )

    hdr = io.load_image_header(f"{out_prefix}.mif")
    assert hdr.file_layout == ("-0", "+1", "+2")
    vol, aff = io.get_vol_affine(f"{out_prefix}.mif")
    assert vol.shape == shape
    assert_allclose(aff, affine, atol=1e-6)


def test_mif_intensity_scaling_applied_on_load(tmp_path):
    """MRtrix `scaling: offset,multiplier` header must be applied on load."""
    raw = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    offset_s, mult_s = 10.5, 0.25
    mif_path = tmp_path / "scaled.mif"
    _write_raw_mif(
        mif_path,
        [
            "mrtrix image",
            "dim: 2,3,4",
            "vox: 2,2,2",
            "layout: +2,+1,+0",
            "datatype: Int16LE",
            "scaling: 10.5,0.25",
            "transform: 1,0,0,0",
            "transform: 0,1,0,0",
            "transform: 0,0,1,0",
        ],
        np.ascontiguousarray(raw).tobytes(order="C"),
    )

    vol, aff = io.get_vol_affine(mif_path)
    assert_allclose(vol, raw.astype(np.float32) * mult_s + offset_s, atol=1e-6)
    assert_allclose(aff, np.diag([2.0, 2.0, 2.0, 1.0]))


def test_mif_offset_power_of_ten_boundary(tmp_path):
    """Ensure header byte-offset calculation is exact even across power-of-10 boundaries (99 -> 102)."""
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    for comment_len in range(0, 25):
        p = tmp_path / f"boundary_{comment_len}.mif"
        io.save_mif_file(
            data,
            np.diag([2.0, 2.0, 2.0, 1.0]),
            p,
            comments=["x" * comment_len] if comment_len else [],
        )
        vol, _ = io.get_vol_affine(p)
        assert_allclose(vol, data, atol=0.0)


def test_load_mask_supports_mif_and_mif_gz(tmp_path):
    mask_arr = np.zeros((4, 5, 3), dtype=np.uint8)
    mask_arr[1:3, 2:4, 1] = 1
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])

    for ext in (".mif", ".mif.gz"):
        mask_path = tmp_path / f"mask{ext}"
        io.save_mif_file(mask_arr, affine, mask_path, dtype=np.uint8)
        loaded_mask = io.load_mask(mask_path, expected_shape=(4, 5, 3))
        assert loaded_mask.dtype == np.bool_
        assert np.array_equal(loaded_mask, mask_arr > 0)


@pytest.mark.parametrize("neurological", [False, True])
@pytest.mark.parametrize("in_ext,out_fmt", [(".mif", "mif"), (".mif.gz", "mif.gz")])
def test_end_to_end_dwigradunwarp_mif_matches_nifti(tmp_path, neurological, in_ext, out_fmt):
    """End-to-end dwigradunwarp on .mif/.mif.gz must match equivalent .nii + .bval/.bvec identically."""
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    assert os.path.exists(gradfile)

    shape = (6, 6, 4)
    nv = 4
    rng = np.random.default_rng(123)
    dwi = rng.uniform(20.0, 200.0, size=(*shape, nv)).astype(np.float32)

    rot = _make_euler_rotation(15.0, -10.0, 8.0)
    if not neurological:
        rot = rot @ np.diag([-1.0, 1.0, 1.0])
    pixdims = (1.8, 2.0, 2.4)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag(pixdims)
    affine[:3, 3] = [30.0, -40.0, 50.0]

    bvals = np.array([0.0, 1000.0, 2000.0, 3000.0], dtype=np.float64)
    bvecs_fsl = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0 / math.sqrt(3), -1.0 / math.sqrt(3), 1.0 / math.sqrt(3)],
        ],
        dtype=np.float64,
    )
    bvecs_ras = _fsl_bvecs_to_ras(bvecs_fsl, affine)
    dw_scheme = np.column_stack([bvecs_ras, bvals])

    # Save NIfTI + FSL bval/bvec
    nii_path = tmp_path / "dwi.nii"
    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    nib.save(nib.Nifti1Image(dwi, affine), nii_path)
    np.savetxt(bval_path, bvals[None, :])
    np.savetxt(bvec_path, bvecs_fsl.T)

    # Save MRtrix .mif / .mif.gz with embedded dw_scheme + mask.mif
    mif_path = tmp_path / f"dwi{in_ext}"
    io.save_mif_file(
        dwi,
        affine,
        mif_path,
        grad=dw_scheme,
        vox=(*pixdims, 3.5),
        comments=["synthetic dwi"],
    )
    mask = np.zeros(shape, dtype=np.uint8)
    mask[1:-1, 1:-1, :] = 1
    mask_nii = tmp_path / "mask.nii"
    mask_mif = tmp_path / f"mask{in_ext}"
    nib.save(nib.Nifti1Image(mask, affine), mask_nii)
    io.save_mif_file(mask, affine, mask_mif, dtype=np.uint8)

    out_nii = tmp_path / "out_nii"
    dwigrad_cli.main(
        [
            "-i", str(nii_path),
            "-o", str(out_nii),
            "-g", gradfile,
            "-n", "12",
            "--bval", str(bval_path),
            "--bvec", str(bvec_path),
            "--mask", str(mask_nii),
            "-bf", "both",
            "--save-jac",
            "--save-fullwarp-abs",
            "--save-grad-dev",
            "--save-qc",
            "--no-verbose",
        ]
    )

    # Run dwigradunwarp on .mif/.mif.gz WITHOUT --bval/--bvec and save as .mif/.mif.gz
    out_mif = tmp_path / "out_mif"
    dwigrad_cli.main(
        [
            "-i", str(mif_path),
            "-o", str(out_mif),
            "-f", out_fmt,
            "-g", gradfile,
            "-n", "12",
            "--mask", str(mask_mif),
            "-bf", "both",
            "--save-jac",
            "--save-fullwarp-abs",
            "--save-grad-dev",
            "--save-qc",
            "--no-verbose",
        ]
    )

    out_mif_file = f"{out_mif}.{out_fmt}"
    assert os.path.exists(out_mif_file)

    # Verify saved .mif/.mif.gz data, affine, vox, dw_scheme, and comments
    unwarped_mif_vol, unwarped_mif_aff = io.get_vol_affine(out_mif_file)
    unwarped_nii_vol, unwarped_nii_aff = io.get_vol_affine(f"{out_nii}.nii")
    assert_allclose(unwarped_mif_vol, unwarped_nii_vol, rtol=1e-5, atol=1e-4)
    assert_allclose(unwarped_mif_aff, unwarped_nii_aff, atol=1e-5)

    out_mif_hdr = io.load_image_header(out_mif_file)
    assert_allclose(out_mif_hdr.vox, (*pixdims, 3.5), atol=1e-5)
    assert_allclose(out_mif_hdr.grad, dw_scheme, atol=1e-5)
    assert out_mif_hdr.comments == ["synthetic dwi"]

    # Verify all auxiliary outputs match NIfTI run
    for suffix in (
        "_jac.nii",
        "_fullwarp-abs.nii",
        "_voxelwise-bval.nii",
        "_voxelwise-bvec.nii",
        "_voxelwise-bmat.nii",
        "_grad-dev.nii",
        "_qc-perc-dev-bval.nii",
        "_qc-angle-dev-bvec.nii",
    ):
        a, _ = io.get_vol_affine(f"{out_mif}{suffix}")
        b, _ = io.get_vol_affine(f"{out_nii}{suffix}")
        # NIfTI sform is float32 while .mif transform is float64 text:
        # for b=3000 B-matrix entries float32 ULP is ~5e-4, and arccos(1 - 1e-7) ~ 0.003 deg.
        if suffix == "_voxelwise-bmat.nii":
            atol = 2e-3
        elif suffix == "_qc-angle-dev-bvec.nii":
            atol = 5e-3
        else:
            atol = 1e-4
        assert_allclose(a, b, rtol=1e-5, atol=atol, err_msg=f"Mismatch in {suffix}")


def test_standalone_voxelwise_bmatrix_with_mif_input(tmp_path):
    """Standalone voxelwise_bmatrix -i dwi.mif -g gradfile should match .nii + .bval/.bvec."""
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    shape = (5, 5, 4)
    nv = 3
    rng = np.random.default_rng(99)
    dwi = rng.uniform(10.0, 100.0, size=(*shape, nv)).astype(np.float32)
    affine = np.array(
        [
            [-2.0, 0.0, 0.0, 10.0],
            [0.0, 2.0, 0.0, -10.0],
            [0.0, 0.0, 2.5, -5.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    bvals = np.array([0.0, 1000.0, 2000.0])
    bvecs_fsl = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    dw_scheme = np.column_stack([_fsl_bvecs_to_ras(bvecs_fsl, affine), bvals])

    nii_path = tmp_path / "dwi.nii"
    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    mif_path = tmp_path / "dwi.mif"
    nib.save(nib.Nifti1Image(dwi, affine), nii_path)
    np.savetxt(bval_path, bvals[None, :])
    np.savetxt(bvec_path, bvecs_fsl.T)
    io.save_mif_file(dwi, affine, mif_path, grad=dw_scheme)

    out_nii = tmp_path / "vb_nii"
    out_mif = tmp_path / "vb_mif"
    vbmat_cli.main(
        [
            "-i", str(nii_path),
            "-o", str(out_nii),
            "-g", gradfile,
            "-n", "12",
            "--bval", str(bval_path),
            "--bvec", str(bvec_path),
            "-bf", "both",
            "--no-verbose",
        ]
    )
    vbmat_cli.main(
        [
            "-i", str(mif_path),
            "-o", str(out_mif),
            "-g", gradfile,
            "-n", "12",
            "-bf", "both",
            "--no-verbose",
        ]
    )

    for suffix in ("_voxelwise-bval.nii", "_voxelwise-bvec.nii", "_voxelwise-bmat.nii"):
        a, _ = io.get_vol_affine(f"{out_mif}{suffix}")
        b, _ = io.get_vol_affine(f"{out_nii}{suffix}")
        assert_allclose(a, b, rtol=1e-5, atol=1e-4)


def test_dwigradunwarp_3d_mif_no_vbmat_and_legacy_mode(tmp_path):
    """3D .mif without dw_scheme works with --no-voxelwise_bmatrix, including --legacy-mode."""
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    shape = (6, 6, 4)
    rng = np.random.default_rng(5)
    vol3d = rng.uniform(10.0, 100.0, size=shape).astype(np.float32)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])

    mif_path = tmp_path / "t1.mif"
    io.save_mif_file(vol3d, affine, mif_path)

    out_std = tmp_path / "out_std"
    out_leg = tmp_path / "out_leg"
    dwigrad_cli.main(
        [
            "-i", str(mif_path),
            "-o", str(out_std),
            "-f", "mif",
            "-g", gradfile,
            "-n", "12",
            "--no-voxelwise_bmatrix",
            "--no-verbose",
        ]
    )
    dwigrad_cli.main(
        [
            "-i", str(mif_path),
            "-o", str(out_leg),
            "-f", "mif",
            "-g", gradfile,
            "-n", "12",
            "--no-voxelwise_bmatrix",
            "--legacy-mode",
            "--no-verbose",
        ]
    )

    v_std, aff_std = io.get_vol_affine(f"{out_std}.mif")
    v_leg, aff_leg = io.get_vol_affine(f"{out_leg}.mif")
    assert v_std.shape == shape
    assert v_leg.shape == shape
    assert_allclose(aff_std, affine, atol=1e-6)
    assert_allclose(aff_leg, affine, atol=1e-6)
    assert_allclose(v_std, v_leg, rtol=1e-5, atol=1e-4)
