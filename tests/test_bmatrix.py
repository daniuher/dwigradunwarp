# TODO For now, this file contains AI-generated tests. 
# I still need to go through them and see whether all is as expected
# Input is welcome!


import math
import os

import nibabel as nib
import numpy as np
from numpy.testing import assert_allclose

from dwigradunwarp import (
    bmatrix,
    coeffs,
    io,
    qa,
)
from dwigradunwarp.cli import dwigradunwarp as dwigrad_cli
from dwigradunwarp.cli import voxelwise_bmatrix as vbmat_cli
from dwigradunwarp.unwarp_resample import (
    Unwarper,
    eval_siemens_jacobian_mult,
    eval_spherical_harmonics,
)
from dwigradunwarp.utils import CoordsVector as CV

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _make_linear_fullwarp(shape, pixdims, matrix, neurological=False):
    """Build synthetic fullWarp_abs where fw = matrix @ fsl_coords.

    Under Bammer convention, L_{ij} = d(fw_j)/d(r_i), so L = matrix.T.
    """
    nx, ny, nz = shape
    dx, dy, dz = pixdims
    ii, jj, kk = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )
    if neurological:
        fx = -dx * ii + dx * (nx - 1)
        affine = np.diag([dx, dy, dz, 1.0])
    else:
        fx = dx * ii
        affine = np.diag([-dx, dy, dz, 1.0])
    fy = dy * jj
    fz = dz * kk

    coords = np.stack([fx, fy, fz], axis=-1)  # (nx, ny, nz, 3)
    fw = np.einsum("ab,xyzb->xyza", np.asarray(matrix, dtype=np.float64), coords)
    return fw.astype(np.float32), affine


def test_calc_grad_dev_identity_radiological_and_neurological():
    shape = (6, 7, 5)
    pixdims = (2.0, 2.5, 3.0)
    eye = np.eye(3)

    for neuro in (False, True):
        fw, affine = _make_linear_fullwarp(shape, pixdims, eye, neurological=neuro)
        L = bmatrix.calc_grad_dev(fw, pixdims, affine=affine, boundary_mode="gradient")
        assert L.shape == (*shape, 3, 3)
        expected = np.broadcast_to(eye, (*shape, 3, 3))
        assert_allclose(L, expected, atol=1e-5)


def test_calc_grad_dev_asymmetric_matrix_bammer_convention():
    shape = (6, 7, 5)
    pixdims = (2.0, 2.0, 2.0)
    # Non-symmetric linear map: fw_a = sum_b M_{ab} r_b
    # Then grad(fw_j)_i = d(fw_j)/d(r_i) = M_{ji} -> L = M.T
    M = np.array(
        [
            [1.05, 0.12, -0.04],
            [-0.08, 0.96, 0.07],
            [0.03, -0.05, 1.10],
        ],
        dtype=np.float64,
    )
    fw, affine = _make_linear_fullwarp(shape, pixdims, M, neurological=False)
    L = bmatrix.calc_grad_dev(fw, pixdims, affine=affine, boundary_mode="gradient")
    expected_L = np.broadcast_to(M.T, (*shape, 3, 3))
    assert_allclose(L, expected_L, atol=1e-5)

    # Verify percent scaling
    L_pct = bmatrix.calc_grad_dev(
        fw, pixdims, affine=affine, as_percent=True, boundary_mode="gradient"
    )
    assert_allclose(L_pct, expected_L * 100.0, atol=1e-3)


def test_calc_grad_dev_fsl_boundary_mode():
    shape = (5, 5, 5)
    pixdims = (2.0, 2.0, 2.0)
    fw, affine = _make_linear_fullwarp(shape, pixdims, np.eye(3), neurological=False)
    L_fsl = bmatrix.calc_grad_dev(fw, pixdims, affine=affine, boundary_mode="fsl")

    # Interior matches identity
    assert_allclose(L_fsl[1:-1, 1:-1, 1:-1], np.broadcast_to(np.eye(3), (3, 3, 3, 3, 3)), atol=1e-5)
    # FSL lr*grad boundary behavior: (0 + 2)*0.5/2 = 0.5 at x=0, (2 + 8)*0.5/2 = 2.5 at x=4
    assert_allclose(L_fsl[0, 2, 2, 0, 0], 0.5, atol=1e-5)
    assert_allclose(L_fsl[-1, 2, 2, 0, 0], 2.5, atol=1e-5)
    assert_allclose(L_fsl[0, 2, 2, 1, 1], 1.0, atol=1e-5)


def test_grad_dev_hcp_and_xyz_conversions():
    rng = np.random.default_rng(42)
    L = rng.normal(size=(4, 5, 3, 3, 3)).astype(np.float32)

    hcp = bmatrix.grad_dev_to_hcp_4d(L)
    assert hcp.shape == (4, 5, 3, 9)
    # Channel 0..2 should be devX = column 0 of L
    assert_allclose(hcp[..., 0:3], L[..., :, 0])
    assert_allclose(hcp[..., 3:6], L[..., :, 1])
    assert_allclose(hcp[..., 6:9], L[..., :, 2])

    L_rt = bmatrix.grad_dev_from_hcp_4d(hcp)
    assert_allclose(L_rt, L, atol=1e-6)

    L_xyz = bmatrix.grad_dev_from_xyz(
        L[..., :, 0] * 100.0, L[..., :, 1] * 100.0, L[..., :, 2] * 100.0, is_percent=True
    )
    assert_allclose(L_xyz, L, atol=1e-5)


def test_compute_voxelwise_btable_bammer_and_bmat():
    shape = (4, 4, 3)
    # Asymmetric L to distinguish L @ q from L.T @ q
    L_mat = np.array(
        [
            [1.10, 0.20, 0.00],
            [-0.15, 0.95, 0.05],
            [0.05, 0.00, 1.02],
        ],
        dtype=np.float64,
    )
    L = np.broadcast_to(L_mat, (*shape, 3, 3)).copy().astype(np.float32)

    bvals = np.array([0.0, 1000.0, 2000.0, 3000.0])
    bvecs = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0 / math.sqrt(3), 1.0 / math.sqrt(3), 1.0 / math.sqrt(3)],
        ]
    )

    res = bmatrix.compute_voxelwise_btable(
        L, bvals, bvecs, bmat_format="both", show_progress=False
    )
    assert res.bvals.shape == (*shape, 4)
    assert res.bvecs.shape == (*shape, 4, 3)
    assert res.bmat.shape == (*shape, 4, 3, 3)

    # b0 stays zero
    assert_allclose(res.bvals[..., 0], 0.0, atol=1e-6)
    assert_allclose(res.bvecs[..., 0, :], 0.0, atol=1e-6)
    assert_allclose(res.bmat[..., 0, :, :], 0.0, atol=1e-6)

    # For g = [1, 0, 0], Bammer q_eff = L @ q = sqrt(1000) * column 0 of L
    q_x_expected = math.sqrt(1000.0) * L_mat[:, 0]
    b_x_expected = float(np.dot(q_x_expected, q_x_expected))
    g_x_expected = q_x_expected / math.sqrt(b_x_expected)
    assert_allclose(res.bvals[1, 1, 1, 1], b_x_expected, rtol=1e-5)
    assert_allclose(res.bvecs[1, 1, 1, 1], g_x_expected, atol=1e-5)

    # Verify B_eff = L @ B_nom @ L.T and trace(B_eff) == b_eff for all volumes
    for v in range(len(bvals)):
        B_nom = bvals[v] * np.outer(bvecs[v], bvecs[v])
        B_eff_expected = L_mat @ B_nom @ L_mat.T
        assert_allclose(res.bmat[2, 2, 1, v], B_eff_expected, rtol=1e-4, atol=1e-3)
        assert_allclose(np.trace(res.bmat[2, 2, 1, v]), res.bvals[2, 2, 1, v], rtol=1e-5)


def test_compute_voxelwise_btable_masking():
    shape = (4, 5, 3)
    L = np.broadcast_to(np.diag([1.1, 0.9, 1.0]), (*shape, 3, 3)).copy().astype(np.float32)
    bvals = np.array([0.0, 1000.0])
    bvecs = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mask = np.zeros(shape, dtype=bool)
    mask[1:3, 1:4, 1] = True

    res_full = bmatrix.compute_voxelwise_btable(
        L, bvals, bvecs, bmat_format="both", show_progress=False
    )
    res_masked = bmatrix.compute_voxelwise_btable(
        L, bvals, bvecs, mask=mask, bmat_format="both", show_progress=False
    )

    assert_allclose(res_masked.bvals[mask], res_full.bvals[mask])
    assert_allclose(res_masked.bvecs[mask], res_full.bvecs[mask])
    assert_allclose(res_masked.bmat[mask], res_full.bmat[mask])
    assert_allclose(res_masked.bvals[~mask], 0.0)
    assert_allclose(res_masked.bvecs[~mask], 0.0)
    assert_allclose(res_masked.bmat[~mask], 0.0)


def test_qa_metrics_and_bmat_only_equivalence():
    shape = (3, 3, 2)
    theta = math.radians(15.0)
    # 15-degree rotation around z with 1.1x isotropic scale -> +21% bval, 15 deg angle
    rot_z = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    L = np.broadcast_to(1.1 * rot_z, (*shape, 3, 3)).copy().astype(np.float32)
    bvals = np.array([0.0, 1000.0, 1000.0])
    bvecs = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    res_bv = bmatrix.compute_voxelwise_btable(
        L, bvals, bvecs, bmat_format="bvec_bval", show_progress=False
    )
    res_bm = bmatrix.compute_voxelwise_btable(
        L, bvals, bvecs, bmat_format="bmat", show_progress=False
    )

    qa_bv = qa.compute_bmatrix_qa(res_bv, bvals, bvecs)
    qa_bm = qa.compute_bmatrix_qa(res_bm, bvals, bvecs)

    # b0 -> 0% and 0 deg
    assert_allclose(qa_bv["bval_perc_dev"][..., 0], 0.0, atol=1e-5)
    assert_allclose(qa_bv["bvec_angle_dev"][..., 0], 0.0, atol=1e-5)
    # non-b0 -> +21%
    assert_allclose(qa_bv["bval_perc_dev"][..., 1:], 21.0, atol=1e-3)
    # [1,0,0] rotates by 15 deg; [0,0,1] stays at 0 deg
    assert_allclose(qa_bv["bvec_angle_dev"][..., 1], 15.0, atol=1e-3)
    assert_allclose(qa_bv["bvec_angle_dev"][..., 2], 0.0, atol=1e-3)

    # bmat-only QA matches bvec_bval QA
    assert_allclose(qa_bm["bval_perc_dev"], qa_bv["bval_perc_dev"], atol=1e-3)
    assert_allclose(qa_bm["bvec_angle_dev"], qa_bv["bvec_angle_dev"], atol=1e-3)


def test_io_load_fsl_bvals_bvecs_orientations(tmp_path):
    bval_path = tmp_path / "dwi.bval"
    bvec_3xn = tmp_path / "dwi_3xn.bvec"
    bvec_nx3 = tmp_path / "dwi_nx3.bvec"

    bvals = np.array([0.0, 1000.0, 2000.0, 3000.0])
    bvecs = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],  # intentionally unnormalized
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    np.savetxt(bval_path, bvals[None, :])
    np.savetxt(bvec_3xn, bvecs.T)
    np.savetxt(bvec_nx3, bvecs)

    bv1, bg1 = io.load_fsl_bvals_bvecs(bval_path, bvec_3xn)
    bv2, bg2 = io.load_fsl_bvals_bvecs(bval_path, bvec_nx3)
    assert_allclose(bv1, bvals)
    assert_allclose(bv2, bvals)
    assert_allclose(bg1, bg2)
    assert_allclose(bg1[1], [1.0, 0.0, 0.0])
    assert_allclose(bg1[0], [0.0, 0.0, 0.0])


def test_standalone_cli_fullwarp_and_grad_dev(tmp_path):
    shape = (5, 5, 4)
    pixdims = (2.0, 2.0, 2.0)
    fw, affine = _make_linear_fullwarp(shape, pixdims, np.diag([1.05, 0.95, 1.0]), neurological=False)

    fw_path = tmp_path / "fullwarp_abs.nii"
    nib.save(nib.Nifti1Image(fw, affine), fw_path)

    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    np.savetxt(bval_path, np.array([[0.0, 1000.0, 2000.0]]))
    np.savetxt(bvec_path, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]))

    out_fw = tmp_path / "out_fw"
    vbmat_cli.main(
        [
            "--fullwarp", str(fw_path),
            "--bval", str(bval_path),
            "--bvec", str(bvec_path),
            "-o", str(out_fw),
            "-bf", "both",
            "--save-fullwarp-abs",
            "--save-grad-dev",
            "--save-qc",
            "--no-verbose",
        ]
    )

    # Check all saved files and shapes
    bval_img = nib.load(f"{out_fw}_voxelwise-bval.nii")
    bvec_img = nib.load(f"{out_fw}_voxelwise-bvec.nii")
    bmat_img = nib.load(f"{out_fw}_voxelwise-bmat.nii")
    gd_img = nib.load(f"{out_fw}_grad-dev.nii")
    qc_bval_img = nib.load(f"{out_fw}_qc-perc-dev-bval.nii")
    qc_bvec_img = nib.load(f"{out_fw}_qc-angle-dev-bvec.nii")

    assert bval_img.shape == (*shape, 3)
    assert bvec_img.shape == (*shape, 3, 3)
    assert bmat_img.shape == (*shape, 3, 3, 3)
    assert gd_img.shape == (*shape, 9)
    assert qc_bval_img.shape == (*shape, 3)
    assert qc_bvec_img.shape == (*shape, 3)

    # Re-run standalone CLI using the saved HCP grad_dev and verify identical outputs
    out_gd = tmp_path / "out_gd"
    vbmat_cli.main(
        [
            "--grad-dev", f"{out_fw}_grad-dev.nii",
            "--bval", str(bval_path),
            "--bvec", str(bvec_path),
            "-o", str(out_gd),
            "-bf", "both",
            "--no-verbose",
        ]
    )
    assert_allclose(
        nib.load(f"{out_gd}_voxelwise-bval.nii").get_fdata(),
        bval_img.get_fdata(),
        atol=1e-5,
    )
    assert_allclose(
        nib.load(f"{out_gd}_voxelwise-bmat.nii").get_fdata(),
        bmat_img.get_fdata(),
        atol=1e-4,
    )


def test_end_to_end_dwigradunwarp_and_vbmat_with_gradfile(tmp_path):
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    assert os.path.exists(gradfile), f"Missing test gradfile: {gradfile}"

    shape = (6, 6, 4)
    nv = 3
    rng = np.random.default_rng(0)
    dwi = rng.uniform(10.0, 100.0, size=(*shape, nv)).astype(np.float32)
    affine = np.array(
        [
            [-2.0, 0.0, 0.0, 6.0],
            [0.0, 2.0, 0.0, -6.0],
            [0.0, 0.0, 2.0, -4.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    dwi_path = tmp_path / "dwi.nii"
    nib.save(nib.Nifti1Image(dwi, affine), dwi_path)

    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    np.savetxt(bval_path, np.array([[0.0, 1000.0, 2000.0]]))
    np.savetxt(bvec_path, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]))

    out_pipe = tmp_path / "pipe"
    dwigrad_cli.main(
        [
            "-i", str(dwi_path),
            "-o", str(out_pipe),
            "-g", gradfile,
            "-n", "12",
            "--bval", str(bval_path),
            "--bvec", str(bvec_path),
            "-bf", "both",
            "--save-fullwarp-abs",
            "--save-grad-dev",
            "--save-qc",
            "--no-verbose",
        ]
    )

    assert os.path.exists(f"{out_pipe}.nii")
    assert os.path.exists(f"{out_pipe}_fullwarp-abs.nii")
    assert os.path.exists(f"{out_pipe}_voxelwise-bval.nii")
    assert os.path.exists(f"{out_pipe}_voxelwise-bvec.nii")
    assert os.path.exists(f"{out_pipe}_voxelwise-bmat.nii")
    assert os.path.exists(f"{out_pipe}_grad-dev.nii")
    assert os.path.exists(f"{out_pipe}_qc-perc-dev-bval.nii")
    assert os.path.exists(f"{out_pipe}_qc-angle-dev-bvec.nii")

    # Standalone voxelwise_bmatrix from -i + -g should match dwigradunwarp identically
    out_standalone = tmp_path / "standalone"
    vbmat_cli.main(
        [
            "-i", str(dwi_path),
            "-o", str(out_standalone),
            "-g", gradfile,
            "-n", "12",
            "--bval", str(bval_path),
            "--bvec", str(bvec_path),
            "-bf", "both",
            "--no-verbose",
        ]
    )

    assert_allclose(
        nib.load(f"{out_standalone}_voxelwise-bval.nii").get_fdata(),
        nib.load(f"{out_pipe}_voxelwise-bval.nii").get_fdata(),
        atol=1e-5,
    )
    assert_allclose(
        nib.load(f"{out_standalone}_voxelwise-bvec.nii").get_fdata(),
        nib.load(f"{out_pipe}_voxelwise-bvec.nii").get_fdata(),
        atol=1e-5,
    )
    assert_allclose(
        nib.load(f"{out_standalone}_voxelwise-bmat.nii").get_fdata(),
        nib.load(f"{out_pipe}_voxelwise-bmat.nii").get_fdata(),
        atol=1e-4,
    )


# ---------------------------------------------------------------------------
# Rigorous first-principles validation tests (Tiers 1-4)
# ---------------------------------------------------------------------------


def _fsl_to_lai_rotation(affine: np.ndarray) -> np.ndarray:
    """Return orthogonal matrix U mapping FSL image-axis vectors to scanner LAI."""
    m_ras2lai = np.diag([-1.0, 1.0, -1.0])
    lin = np.asarray(affine[:3, :3], dtype=np.float64)
    col_norms = np.linalg.norm(lin, axis=0)
    rot_vox2ras = lin / col_norms[None, :]
    sign_x = np.diag([-1.0, 1.0, 1.0]) if np.linalg.det(lin) > 0 else np.eye(3)
    return m_ras2lai @ rot_vox2ras @ sign_x


def _voxel_centers_lai(shape: tuple[int, int, int], affine: np.ndarray) -> np.ndarray:
    """Return scanner LAI coordinates (nx, ny, nz, 3) in mm for every voxel."""
    nx, ny, nz = shape
    ii, jj, kk = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )
    vox = np.stack([ii, jj, kk], axis=-1)  # (nx, ny, nz, 3)
    m_ras2lai = np.diag([-1.0, 1.0, -1.0, 1.0])
    m_rcs2lai = m_ras2lai @ np.asarray(affine, dtype=np.float64)
    return nib.affines.apply_affine(m_rcs2lai, vox)


def _eval_exact_L_lai(coil_coeffs, xyz_lai: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """Compute exact Bammer tensor L_LAI = I + (grad dv)^T directly from spherical harmonics.

    Bypasses the 60^3 interpolation grid and fullWarp finite differences completely.
    With h = 1e-3 mm and R0 = 250 mm in float64, central differences are accurate to ~1e-11.
    Returns shape (*xyz_lai.shape[:-1], 3, 3) where L[..., a, c] = d(r_c + dv_c) / d(r_a).
    """
    xyz = np.asarray(xyz_lai, dtype=np.float64)
    L_lai = np.zeros((*xyz.shape[:-1], 3, 3), dtype=np.float64)
    L_lai[..., 0, 0] = 1.0
    L_lai[..., 1, 1] = 1.0
    L_lai[..., 2, 2] = 1.0

    for axis in range(3):
        shift = np.zeros(3, dtype=np.float64)
        shift[axis] = h
        p_plus = xyz + shift
        p_minus = xyz - shift
        dv_plus, _ = eval_spherical_harmonics(
            coil_coeffs, "siemens", CV(p_plus[..., 0], p_plus[..., 1], p_plus[..., 2])
        )
        dv_minus, _ = eval_spherical_harmonics(
            coil_coeffs, "siemens", CV(p_minus[..., 0], p_minus[..., 1], p_minus[..., 2])
        )
        L_lai[..., axis, 0] += (dv_plus.x - dv_minus.x) / (2.0 * h)
        L_lai[..., axis, 1] += (dv_plus.y - dv_minus.y) / (2.0 * h)
        L_lai[..., axis, 2] += (dv_plus.z - dv_minus.z) / (2.0 * h)

    return L_lai


def _make_euler_rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build a proper 3x3 rotation matrix Rz @ Ry @ Rx from Euler angles in degrees."""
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


def _make_affine_centered_at_lai(
    shape: tuple[int, int, int],
    pixdims: tuple[float, float, float],
    rot_vox2ras: np.ndarray,
    center_lai: tuple[float, float, float],
) -> np.ndarray:
    """Construct a 4x4 voxel-to-RAS affine whose center voxel maps exactly to center_lai."""
    lin = np.asarray(rot_vox2ras, dtype=np.float64) @ np.diag(pixdims)
    center_vox = np.array([(n - 1) / 2.0 for n in shape], dtype=np.float64)
    # RAS = diag(-1, 1, -1) @ LAI
    center_ras = np.diag([-1.0, 1.0, -1.0]) @ np.asarray(center_lai, dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = lin
    affine[:3, 3] = center_ras - lin @ center_vox
    return affine


def _fit_dti_from_bmat(signals: np.ndarray, bmat: np.ndarray, b0_idx: int = 0) -> np.ndarray:
    """Fit 3x3 symmetric diffusion tensor D via log-linear least squares from 3x3 B-matrices.

    Parameters
    ----------
    signals : np.ndarray, shape (..., nv)
    bmat : np.ndarray, shape (..., nv, 3, 3)

    Returns
    -------
    D : np.ndarray, shape (..., 3, 3)
    """
    spatial = signals.shape[:-1]
    nv = signals.shape[-1]
    y = -np.log(signals / signals[..., b0_idx : b0_idx + 1])  # (..., nv)
    # Design matrix rows: [Bxx, Byy, Bzz, 2*Bxy, 2*Bxz, 2*Byz]
    X = np.stack(
        [
            bmat[..., 0, 0],
            bmat[..., 1, 1],
            bmat[..., 2, 2],
            2.0 * bmat[..., 0, 1],
            2.0 * bmat[..., 0, 2],
            2.0 * bmat[..., 1, 2],
        ],
        axis=-1,
    )  # (..., nv, 6)

    D = np.empty((*spatial, 3, 3), dtype=np.float64)
    for idx in np.ndindex(spatial):
        params, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        dxx, dyy, dzz, dxy, dxz, dyz = params
        D[idx] = np.array(
            [[dxx, dxy, dxz], [dxy, dyy, dyz], [dxz, dyz, dzz]],
            dtype=np.float64,
        )
    return D


def _dti_md_fa_v1(D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute MD, FA, and principal eigenvector V1 from symmetric 3x3 tensors."""
    evals, evecs = np.linalg.eigh(D)  # ascending eigenvalues
    md = np.mean(evals, axis=-1)
    num = np.sqrt(1.5 * np.sum((evals - md[..., None]) ** 2, axis=-1))
    den = np.sqrt(np.sum(evals ** 2, axis=-1))
    fa = np.divide(num, den, out=np.zeros_like(md), where=den > 0)
    v1 = evecs[..., :, -1]
    return md, fa, v1


def test_single_coil_asymmetric_physics_discriminates_L_vs_LT():
    """Physics test (Bammer 2003): only the x-coil has a cross-term fw_x = x + alpha*z.

    - Active x-coil g = [1, 0, 0] MUST experience tilted gradient [1, 0, alpha] and
      b_eff = (1 + alpha^2) * b.
    - Active ideal z-coil g = [0, 0, 1] (with x-coil OFF) MUST remain untouched:
      g_eff = [0, 0, 1] and b_eff = b.
    - The transposed contraction L.T @ q (i.e. q @ L) violates both physical laws.
    """
    shape = (5, 5, 5)
    pixdims = (2.0, 2.0, 2.0)
    alpha = 0.15
    # fw = M @ r_fsl with fw_x = x + alpha*z, fw_y = y, fw_z = z
    M = np.array(
        [
            [1.0, 0.0, alpha],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    bvals = np.array([1000.0, 1000.0])
    bvecs = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    for neuro in (False, True):
        fw, affine = _make_linear_fullwarp(shape, pixdims, M, neurological=neuro)
        L = bmatrix.calc_grad_dev(fw, pixdims, affine=affine, boundary_mode="gradient")
        res = bmatrix.compute_voxelwise_btable(
            L, bvals, bvecs, bmat_format="both", show_progress=False
        )

        # Active nonlinear x-coil -> scaled & tilted toward z
        expected_bx = 1000.0 * (1.0 + alpha ** 2)
        expected_gx = np.array([1.0, 0.0, alpha]) / math.sqrt(1.0 + alpha ** 2)
        assert_allclose(res.bvals[2, 2, 2, 0], expected_bx, rtol=1e-5)
        assert_allclose(res.bvecs[2, 2, 2, 0], expected_gx, atol=1e-5)

        # Active ideal z-coil -> completely unaffected by turned-off x-coil
        assert_allclose(res.bvals[2, 2, 2, 1], 1000.0, rtol=1e-5)
        assert_allclose(res.bvecs[2, 2, 2, 1], [0.0, 0.0, 1.0], atol=1e-5)

        # Contrast against transposed bug (L.T @ q == q @ L): fails both laws
        res_T = bmatrix.compute_voxelwise_btable(
            np.swapaxes(L, -1, -2), bvals, bvecs, bmat_format="bvec_bval", show_progress=False
        )
        assert not np.isclose(res_T.bvals[2, 2, 2, 0], expected_bx, rtol=1e-3)
        assert not np.isclose(res_T.bvals[2, 2, 2, 1], 1000.0, rtol=1e-3)


def test_analytic_spherical_harmonics_ground_truth(tmp_path):
    """Validate L, bvals, bvecs, and B-matrix against direct spherical-harmonic derivatives.

    Evaluates exact derivatives directly on eval_spherical_harmonics (bypassing the 60^3
    grid and fullWarp finite differences) at an off-isocenter volume where L is genuinely
    asymmetric. Also verifies that cubic spline (order=3) improves accuracy over linear
    (order=1) and that L @ q beats L.T @ q against the true physical field.
    """
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    coil_coeffs = coeffs.get_coefficients("siemens", gradfile)

    shape = (7, 7, 7)
    pixdims = (2.0, 2.0, 2.0)
    # Off-isocenter position where cubic/5th-order harmonics & (x,z)/(y,z) asymmetry are strong
    affine = _make_affine_centered_at_lai(
        shape, pixdims, rot_vox2ras=np.diag([-1.0, 1.0, 1.0]), center_lai=(90.0, -70.0, 100.0)
    )
    vol_path = tmp_path / "ref.nii"
    vol = np.ones(shape, dtype=np.float32)
    nib.save(nib.Nifti1Image(vol, affine), vol_path)

    # Multi-shell table with cardinal and x/y/z-mixed oblique directions
    bvals = np.array([0.0, 1000.0, 1000.0, 2000.0, 2000.0, 3000.0])
    bvecs_raw = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    norms = np.linalg.norm(bvecs_raw, axis=1, keepdims=True)
    bvecs = np.divide(bvecs_raw, norms, out=np.zeros_like(bvecs_raw), where=norms > 0)

    # Independent exact ground truth directly from spherical harmonics
    xyz_lai = _voxel_centers_lai(shape, affine)
    L_lai_exact = _eval_exact_L_lai(coil_coeffs, xyz_lai)
    U = _fsl_to_lai_rotation(affine)
    L_fsl_exact = np.einsum("ai,xyzab,bj->xyzij", U, L_lai_exact, U)
    res_exact = bmatrix.compute_voxelwise_btable(
        L_fsl_exact, bvals, bvecs, bmat_format="both", dtype=np.float64, show_progress=False
    )

    # Confirm the test region genuinely has asymmetric off-diagonals (L != L.T)
    sl = (slice(1, -1), slice(1, -1), slice(1, -1))
    asymmetry = np.max(np.abs(L_fsl_exact[sl] - np.swapaxes(L_fsl_exact[sl], -1, -2)))
    assert asymmetry > 1e-2, f"Expected strong off-diagonal asymmetry, got {asymmetry}"

    # Run dwigradunwarp pipeline with cubic spline (order=3) vs linear (order=1)
    unw3 = Unwarper(vol, affine, "siemens", coil_coeffs, str(vol_path), nojac=True, order=3)
    fw3 = unw3.estimate_warp()
    L3 = bmatrix.calc_grad_dev(fw3, unw3.pixdims, affine=affine, boundary_mode="gradient")
    res3 = bmatrix.compute_voxelwise_btable(
        L3, bvals, bvecs, bmat_format="both", show_progress=False
    )

    unw1 = Unwarper(vol, affine, "siemens", coil_coeffs, str(vol_path), nojac=True, order=1)
    fw1 = unw1.estimate_warp()
    L1 = bmatrix.calc_grad_dev(fw1, unw1.pixdims, affine=affine, boundary_mode="gradient")

    # 1. Cubic spline L, bvals, bvecs, and B-matrix match exact spherical-harmonic truth
    err_L3 = np.max(np.abs(L3[sl] - L_fsl_exact[sl]))
    err_L1 = np.max(np.abs(L1[sl] - L_fsl_exact[sl]))
    assert err_L3 < 2e-3
    assert err_L3 < err_L1, "Cubic spline interpolation should be more accurate than linear"

    assert_allclose(res3.bvals[sl], res_exact.bvals[sl], rtol=3e-3, atol=1e-3)
    assert_allclose(res3.bmat[sl], res_exact.bmat[sl], rtol=5e-3, atol=2.0)

    # Angular error of bvecs < 0.15 deg on all non-b0 shells
    dots = np.einsum("xyzvi,xyzvi->xyzv", res3.bvecs[sl][..., 1:, :], res_exact.bvecs[sl][..., 1:, :])
    ang_err = np.degrees(np.arccos(np.clip(np.abs(dots), 0.0, 1.0)))
    assert np.max(ang_err) < 0.15

    # 2. L @ q matches exact physics far better than transposed L.T @ q
    res3_T = bmatrix.compute_voxelwise_btable(
        np.swapaxes(L3, -1, -2), bvals, bvecs, bmat_format="bvec_bval", show_progress=False
    )
    b_err_correct = np.max(np.abs(res3.bvals[sl] - res_exact.bvals[sl]))
    b_err_transposed = np.max(np.abs(res3_T.bvals[sl] - res_exact.bvals[sl]))
    assert b_err_transposed > 5.0 * b_err_correct


def test_coordinate_frame_oblique_and_handedness_invariance(tmp_path):
    """Physical invariance across radiological, neurological, permuted, and oblique anisotropic grids.

    At the exact same physical scanner coordinate, b_eff, scanner-space g_eff, and
    scanner-space B_eff must be invariant to voxel orientation, handedness, and obliquity.
    """
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    coil_coeffs = coeffs.get_coefficients("siemens", gradfile)

    shape = (5, 5, 5)
    center = (2, 2, 2)
    center_lai = (80.0, -60.0, 95.0)

    # Fixed scanner-space (LAI) diffusion directions
    bvals = np.array([0.0, 1000.0, 2000.0, 3000.0])
    g_lai_raw = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    norms = np.linalg.norm(g_lai_raw, axis=1, keepdims=True)
    g_lai = np.divide(g_lai_raw, norms, out=np.zeros_like(g_lai_raw), where=norms > 0)

    # Four distinct geometric encodings of the exact same physical center point
    rot_oblique = _make_euler_rotation(25.0, -18.0, 12.0)
    configs = [
        ("radiological_las", (2.0, 2.0, 2.0), np.diag([-1.0, 1.0, 1.0])),
        ("neurological_ras", (2.0, 2.0, 2.0), np.eye(3)),
        ("permuted_sagittal", (2.0, 2.0, 2.0), np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])),
        ("oblique_anisotropic", (1.8, 2.2, 2.5), rot_oblique),
    ]

    ref_b = None
    ref_g_world = None
    ref_B_world = None

    for name, pixdims, rot in configs:
        affine = _make_affine_centered_at_lai(shape, pixdims, rot, center_lai)
        vol = np.ones(shape, dtype=np.float32)
        vol_path = tmp_path / f"{name}.nii"
        nib.save(nib.Nifti1Image(vol, affine), vol_path)

        U = _fsl_to_lai_rotation(affine)
        # Rotate scanner-LAI bvecs into this volume's FSL image-axis coordinates
        g_fsl = g_lai @ U  # (U^T @ g_lai)^T

        unw = Unwarper(vol, affine, "siemens", coil_coeffs, str(vol_path), nojac=True, order=3)
        fw = unw.estimate_warp()
        L = bmatrix.calc_grad_dev(fw, unw.pixdims, affine=affine, boundary_mode="gradient")
        res = bmatrix.compute_voxelwise_btable(
            L, bvals, g_fsl, bmat_format="both", show_progress=False
        )

        b_center = res.bvals[center]
        g_world = res.bvecs[center] @ U.T  # (U @ g_fsl)^T -> scanner LAI
        B_world = np.einsum("ai,vij,bj->vab", U, res.bmat[center], U)

        if ref_b is None:
            ref_b = b_center
            ref_g_world = g_world
            ref_B_world = B_world
        else:
            assert_allclose(b_center, ref_b, rtol=2e-3, atol=1e-3, err_msg=f"bval mismatch for {name}")
            dots = np.sum(g_world[1:] * ref_g_world[1:], axis=-1)
            ang = np.degrees(np.arccos(np.clip(np.abs(dots), 0.0, 1.0)))
            assert np.max(ang) < 0.1, f"World bvec mismatch ({np.max(ang):.3f} deg) for {name}"
            assert_allclose(B_world, ref_B_world, rtol=3e-3, atol=2.0, err_msg=f"Bmat mismatch for {name}")


def test_eval_siemens_jacobian_mult_fixed_vs_original():
    """Verify fixed vs original Jacobian modes on Issue #28's synthetic linear warp.

    For F(x, y, z) = (0.1*x, 0.2*y, 0.3*z) on meshgrid(indexing='xy'):
    - 'fixed' returns exact det(I + grad F) = 1.1 * 1.2 * 1.3 = 1.716 (isotropic & anisotropic).
    - 'original' reproduces upstream gradunwarp's swapped x/y value 1.274.
    """
    # Isotropic grid (exact Washington-University/gradunwarp#28 reproducer)
    x, y, z = np.meshgrid(np.arange(5.0), np.arange(5.0), np.arange(5.0))
    F = CV(0.1 * x, 0.2 * y, 0.3 * z)
    J_fixed = eval_siemens_jacobian_mult(F, CV(1.0, 1.0, 1.0), mode="fixed")
    J_orig = eval_siemens_jacobian_mult(F, CV(1.0, 1.0, 1.0), mode="original")
    assert_allclose(J_fixed, 1.1 * 1.2 * 1.3, atol=1e-12)
    assert_allclose(J_orig, 1.3 - 0.1 * 0.2 * 1.3, atol=1e-12)

    # Anisotropic grid spacings (dx=2, dy=3, dz=4)
    xa, ya, za = np.meshgrid(np.arange(5.0) * 2.0, np.arange(5.0) * 3.0, np.arange(5.0) * 4.0)
    Fa = CV(0.1 * xa, 0.2 * ya, 0.3 * za)
    J_fixed_aniso = eval_siemens_jacobian_mult(Fa, CV(2.0, 3.0, 4.0), mode="fixed")
    assert_allclose(J_fixed_aniso, 1.1 * 1.2 * 1.3, atol=1e-12)


def test_jacobian_determinant_matches_analytic_truth(tmp_path):
    """Validate det(L) and fixed Unwarper.vjacout against exact analytic det(L_LAI_exact).

    Also confirms jacobian_mode='original' leaves fullwarp and L bit-for-bit identical
    and affects only vjacout (Jacobian intensity modulation).
    """
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    coil_coeffs = coeffs.get_coefficients("siemens", gradfile)

    shape = (7, 7, 7)
    pixdims = (2.0, 2.0, 2.0)
    sl = (slice(1, -1), slice(1, -1), slice(1, -1))

    for label, rot in (("radiological", np.diag([-1.0, 1.0, 1.0])), ("neurological", np.eye(3))):
        affine = _make_affine_centered_at_lai(shape, pixdims, rot, center_lai=(85.0, -65.0, 95.0))
        vol = np.ones(shape, dtype=np.float32)
        vol_path = tmp_path / f"jac_{label}.nii"
        nib.save(nib.Nifti1Image(vol, affine), vol_path)

        unw_fixed = Unwarper(
            vol, affine, "siemens", coil_coeffs, str(vol_path),
            nojac=False, order=3, jacobian_mode="fixed",
        )
        fw_fixed = unw_fixed.estimate_warp()
        L = bmatrix.calc_grad_dev(fw_fixed, unw_fixed.pixdims, affine=affine, boundary_mode="gradient")

        xyz_lai = _voxel_centers_lai(shape, affine)
        L_lai_exact = _eval_exact_L_lai(coil_coeffs, xyz_lai)

        det_L = np.linalg.det(L[sl].astype(np.float64))
        det_exact = np.linalg.det(L_lai_exact[sl])
        assert np.all(det_L > 0.0), f"det(L) must be positive for {label} orientation"
        assert_allclose(det_L, det_exact, atol=2e-3, err_msg=f"det(L) != det_exact for {label}")
        assert_allclose(
            unw_fixed.vjacout[sl], det_exact, atol=2e-3,
            err_msg=f"fixed vjacout != det_exact for {label}",
        )
        assert_allclose(
            unw_fixed.vjacout[sl], det_L, atol=2e-3,
            err_msg=f"fixed vjacout != det(L) for {label}",
        )

        # Verify jacobian_mode='original' affects ONLY vjacout, not fullwarp or L
        if label == "radiological":
            unw_orig = Unwarper(
                vol, affine, "siemens", coil_coeffs, str(vol_path),
                nojac=False, order=3, jacobian_mode="original",
            )
            fw_orig = unw_orig.estimate_warp()
            assert_allclose(fw_orig, fw_fixed, atol=0.0)
            assert np.max(np.abs(unw_orig.vjacout[sl] - unw_fixed.vjacout[sl])) > 1e-2


def test_bmatrix_algebraic_invariants(tmp_path):
    """Verify symmetry, rank-1 PSD spectrum, trace=b_eff, and outer-product consistency."""
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    coil_coeffs = coeffs.get_coefficients("siemens", gradfile)

    shape = (5, 5, 5)
    affine = _make_affine_centered_at_lai(
        shape, (2.0, 2.0, 2.0), rot_vox2ras=np.diag([-1.0, 1.0, 1.0]), center_lai=(90.0, -70.0, 100.0)
    )
    vol = np.ones(shape, dtype=np.float32)
    vol_path = tmp_path / "alg.nii"
    nib.save(nib.Nifti1Image(vol, affine), vol_path)

    bvals = np.array([0.0, 1000.0, 2500.0])
    bvecs = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0 / math.sqrt(3)] * 3])

    unw = Unwarper(vol, affine, "siemens", coil_coeffs, str(vol_path), nojac=True, order=3)
    fw = unw.estimate_warp()
    L = bmatrix.calc_grad_dev(fw, unw.pixdims, affine=affine)
    res = bmatrix.compute_voxelwise_btable(L, bvals, bvecs, bmat_format="both", show_progress=False)

    # Symmetry: B == B^T
    assert_allclose(res.bmat, np.swapaxes(res.bmat, -1, -2), atol=1e-4)

    # Trace identity: trace(B) == b_eff
    assert_allclose(np.einsum("...ii->...", res.bmat), res.bvals, rtol=1e-5, atol=1e-4)

    # Outer product consistency: B == b_eff * g_eff g_eff^T
    reconstructed = res.bvals[..., None, None] * np.einsum("...i,...j->...ij", res.bvecs, res.bvecs)
    assert_allclose(res.bmat, reconstructed, rtol=1e-4, atol=1e-3)

    # Rank-1 PSD spectrum: ascending eigenvalues are (0, 0, b_eff)
    evals = np.linalg.eigvalsh(res.bmat.astype(np.float64))
    assert_allclose(evals[..., 0], 0.0, atol=1e-2)
    assert_allclose(evals[..., 1], 0.0, atol=1e-2)
    assert_allclose(evals[..., 2], res.bvals, rtol=1e-4, atol=1e-2)

    # Unit norm for non-b0, zero for b0
    assert_allclose(res.bvals[..., 0], 0.0, atol=1e-6)
    assert_allclose(res.bvecs[..., 0, :], 0.0, atol=1e-6)
    assert_allclose(np.linalg.norm(res.bvecs[..., 1:, :], axis=-1), 1.0, atol=1e-5)


def test_synthetic_forward_dwi_dti_recovery(tmp_path):
    """End-to-end physics test: simulate noise-free DWI from exact harmonic fields and fit DTI.

    Uses an oblique, neurological off-isocenter grid where GNL is strong and asymmetric.
    Fitting DTI with dwigradunwarp's voxelwise B-matrix must recover the true MD, FA, and
    principal eigenvector V1 across the FOV, whereas nominal b-tables and transposed L.T @ q
    both leave systematic bias.
    """
    gradfile = os.path.join(DATA_DIR, "gradunwarp_coeffs.grad")
    coil_coeffs = coeffs.get_coefficients("siemens", gradfile)

    shape = (5, 5, 5)
    pixdims = (2.0, 2.0, 2.0)
    # Oblique neurological affine at strong off-isocenter position
    rot_oblique = _make_euler_rotation(20.0, -15.0, 10.0)
    affine = _make_affine_centered_at_lai(shape, pixdims, rot_oblique, center_lai=(105.0, -75.0, 110.0))
    assert np.linalg.det(affine[:3, :3]) > 0, "Expected neurological affine for this test"

    vol = np.ones(shape, dtype=np.float32)
    vol_path = tmp_path / "dti_ref.nii"
    nib.save(nib.Nifti1Image(vol, affine), vol_path)

    # Ground-truth anisotropic tensor in scanner LAI with oblique principal eigenvector
    v1_true = np.array([0.6, -0.5, math.sqrt(1.0 - 0.36 - 0.25)], dtype=np.float64)
    v2_raw = np.array([0.5, 0.6, 0.0], dtype=np.float64)
    v2_true = v2_raw - np.dot(v2_raw, v1_true) * v1_true
    v2_true /= np.linalg.norm(v2_true)
    v3_true = np.cross(v1_true, v2_true)
    E_true = np.column_stack([v1_true, v2_true, v3_true])
    evals_true = np.array([1.6e-3, 0.5e-3, 0.3e-3], dtype=np.float64)
    D_true_lai = E_true @ np.diag(evals_true) @ E_true.T
    md_true, fa_true, _ = _dti_md_fa_v1(D_true_lai)

    # Well-conditioned 2-shell gradient scheme (b=0 + 6 dirs at b=1000 + 6 dirs at b=2000)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    ico6 = np.array(
        [
            [0.0, 1.0, phi],
            [0.0, -1.0, phi],
            [1.0, phi, 0.0],
            [-1.0, phi, 0.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ico6 /= np.linalg.norm(ico6, axis=1, keepdims=True)
    bvals = np.concatenate([[0.0], np.full(6, 1000.0), np.full(6, 2000.0)])
    g_lai = np.vstack([[[0.0, 0.0, 0.0]], ico6, ico6])

    # Forward-simulate DWI directly from exact spherical-harmonic magnetic fields (independent of bmatrix.py)
    xyz_lai = _voxel_centers_lai(shape, affine)
    L_lai_exact = _eval_exact_L_lai(coil_coeffs, xyz_lai)
    q_lai = g_lai * np.sqrt(bvals)[:, None]
    q_eff_lai_exact = np.einsum("xyzij,vj->xyzvi", L_lai_exact, q_lai)
    exponent = np.einsum("xyzvi,ij,xyzvj->xyzv", q_eff_lai_exact, D_true_lai, q_eff_lai_exact)
    signals = 1000.0 * np.exp(-exponent)

    # Rotate nominal gradients to FSL image-axis frame
    U = _fsl_to_lai_rotation(affine)
    g_fsl = g_lai @ U

    # Compute dwigradunwarp voxelwise B-matrix (order=3)
    unw = Unwarper(vol, affine, "siemens", coil_coeffs, str(vol_path), nojac=True, order=3)
    fw = unw.estimate_warp()
    L_fsl = bmatrix.calc_grad_dev(fw, unw.pixdims, affine=affine, boundary_mode="gradient")
    res_corr = bmatrix.compute_voxelwise_btable(
        L_fsl, bvals, g_fsl, bmat_format="bmat", show_progress=False
    )
    # Transposed B-matrix (L^T @ q bug) for comparison
    res_trans = bmatrix.compute_voxelwise_btable(
        np.swapaxes(L_fsl, -1, -2), bvals, g_fsl, bmat_format="bmat", show_progress=False
    )
    # Nominal (uncorrected) B-matrix
    q_fsl = g_fsl * np.sqrt(bvals)[:, None]
    B_nom = np.broadcast_to(np.einsum("vi,vj->vij", q_fsl, q_fsl), res_corr.bmat.shape)

    sl = (slice(1, -1), slice(1, -1), slice(1, -1))
    D_corr_fsl = _fit_dti_from_bmat(signals[sl], res_corr.bmat[sl])
    D_trans_fsl = _fit_dti_from_bmat(signals[sl], res_trans.bmat[sl])
    D_nom_fsl = _fit_dti_from_bmat(signals[sl], B_nom[sl])

    # Map fitted tensors back to scanner LAI via U @ D_fsl @ U^T
    D_corr_lai = np.einsum("ai,xyzij,bj->xyzab", U, D_corr_fsl, U)
    D_trans_lai = np.einsum("ai,xyzij,bj->xyzab", U, D_trans_fsl, U)
    D_nom_lai = np.einsum("ai,xyzij,bj->xyzab", U, D_nom_fsl, U)

    md_c, fa_c, v1_c = _dti_md_fa_v1(D_corr_lai)
    md_t, fa_t, v1_t = _dti_md_fa_v1(D_trans_lai)
    md_n, fa_n, v1_n = _dti_md_fa_v1(D_nom_lai)

    def _v1_angle_deg(v1_est):
        dots = np.einsum("xyzi,i->xyz", v1_est, v1_true)
        return np.degrees(np.arccos(np.clip(np.abs(dots), 0.0, 1.0)))

    # 1. dwigradunwarp recovers exact ground-truth MD, FA, and V1 across the off-isocenter FOV
    md_rel_err_c = np.max(np.abs(md_c - md_true) / md_true)
    fa_err_c = np.max(np.abs(fa_c - fa_true))
    v1_err_c = np.max(_v1_angle_deg(v1_c))

    assert md_rel_err_c < 5e-3, f"Corrected MD rel error too large: {md_rel_err_c:.4%}"
    assert fa_err_c < 5e-3, f"Corrected FA error too large: {fa_err_c:.5f}"
    assert v1_err_c < 0.25, f"Corrected V1 angular error too large: {v1_err_c:.3f} deg"

    # 2. Uncorrected nominal b-table exhibits large spatial bias
    md_rel_err_n = np.max(np.abs(md_n - md_true) / md_true)
    assert md_rel_err_n > 10.0 * md_rel_err_c

    # 3. Transposed L.T @ q produces clearly worse tensor recovery than true L @ q
    d_err_c = np.max(np.abs(D_corr_lai - D_true_lai))
    d_err_t = np.max(np.abs(D_trans_lai - D_true_lai))
    assert d_err_t > 5.0 * d_err_c
    assert np.max(_v1_angle_deg(v1_t)) > 5.0 * v1_err_c
