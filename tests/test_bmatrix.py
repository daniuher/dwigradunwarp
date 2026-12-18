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
    io,
    qa,
)
from dwigradunwarp.cli import dwigradunwarp as dwigrad_cli
from dwigradunwarp.cli import voxelwise_bmatrix as vbmat_cli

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
