"""Tests for pre-evaluating, saving, and loading spherical harmonics grids."""

from __future__ import annotations

import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from dwigradunwarp import (
    Unwarper,
    coeffs,
    eval_spharm_grid,
    load_preevaluated_spharms,
    save_preevaluated_spharms,
)
from dwigradunwarp.cli import dwigradunwarp as dwi_cli
from dwigradunwarp.cli import evaluate_spharms as eval_cli
from dwigradunwarp.cli import voxelwise_bmatrix as vbmat_cli
from dwigradunwarp.utils import CoordsVector as CV

TEST_GRAD_FILE = Path(__file__).parent / "data" / "gradunwarp_coeffs.grad"


def _make_synthetic_dwi(tmp_path: Path, shape=(6, 6, 6, 4)):
    """Write a small synthetic 4D NIfTI volume with matching bval/bvec files."""
    rng = np.random.default_rng(42)
    data = (rng.random(shape) * 100.0 + 10.0).astype(np.float32)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [6.0, -6.0, -6.0]

    nii_path = tmp_path / "dwi.nii"
    nib.save(nib.Nifti1Image(data, affine), nii_path)

    bvals = np.array([0.0, 1000.0, 1000.0, 1000.0])
    bvecs = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    np.savetxt(bval_path, bvals[None, :], fmt="%.1f")
    np.savetxt(bvec_path, bvecs, fmt="%.6f")
    return nii_path, bval_path, bvec_path, data, affine


@pytest.mark.parametrize("compressed", [True, False])
def test_save_and_load_preevaluated_spharms_roundtrip(tmp_path, compressed):
    parsed = coeffs.get_coefficients("siemens", str(TEST_GRAD_FILE))
    dv, g_xyz2rcs, grid_spacing = eval_spharm_grid(
        "siemens", parsed, fovmin=-0.2, fovmax=0.2, numpoints=8
    )

    out_no_ext = tmp_path / "nested" / "coil_grid"
    saved_path = save_preevaluated_spharms(
        out_no_ext,
        dv,
        g_xyz2rcs,
        grid_spacing,
        vendor="siemens",
        fovmin=-0.2,
        fovmax=0.2,
        numpoints=8,
        R0_m=parsed.R0_m,
        compressed=compressed,
    )
    assert saved_path == str(out_no_ext) + ".npz"
    assert Path(saved_path).is_file()

    dv_l, g_l, spacing_l = load_preevaluated_spharms(saved_path, expected_vendor="siemens")
    assert isinstance(dv_l, CV)
    assert isinstance(spacing_l, CV)
    np.testing.assert_array_equal(dv_l.x, dv.x)
    np.testing.assert_array_equal(dv_l.y, dv.y)
    np.testing.assert_array_equal(dv_l.z, dv.z)
    np.testing.assert_array_equal(g_l, g_xyz2rcs)
    assert spacing_l == grid_spacing

    with np.load(saved_path, allow_pickle=False) as archive:
        assert str(archive["vendor"].item()) == "siemens"
        assert float(archive["fovmin"].item()) == pytest.approx(-0.2)
        assert float(archive["fovmax"].item()) == pytest.approx(0.2)
        assert int(archive["numpoints"].item()) == 8
        assert float(archive["R0_m"].item()) == pytest.approx(parsed.R0_m)
        assert int(archive["format_version"].item()) == 1


def test_load_preevaluated_spharms_validation_and_vendor_warning(tmp_path, caplog):
    bad_path = tmp_path / "bad.npz"
    np.savez(bad_path, dv_x=np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="missing required keys"):
        load_preevaluated_spharms(bad_path)

    bad_spacing = tmp_path / "bad_spacing.npz"
    np.savez(
        bad_spacing,
        dv_x=np.zeros((2, 2, 2)),
        dv_y=np.zeros((2, 2, 2)),
        dv_z=np.zeros((2, 2, 2)),
        g_xyz2rcs=np.eye(4),
        grid_spacing=np.array([1.0, 2.0]),
    )
    with pytest.raises(ValueError, match="Expected 3 elements"):
        load_preevaluated_spharms(bad_spacing)

    valid_path = save_preevaluated_spharms(
        tmp_path / "siemens.npz",
        CV(np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), np.zeros((2, 2, 2))),
        np.eye(4, dtype=np.float32),
        CV(10.0, 10.0, 10.0),
        vendor="siemens",
    )
    with caplog.at_level(logging.WARNING, logger="dwigradunwarp"):
        load_preevaluated_spharms(valid_path, expected_vendor="ge")
    assert "generated for vendor 'siemens'" in caplog.text


def test_eval_spharm_grid_validation():
    parsed = coeffs.get_coefficients("siemens", str(TEST_GRAD_FILE))
    with pytest.raises(ValueError, match="fovmax"):
        eval_spharm_grid("siemens", parsed, fovmin=0.3, fovmax=0.3, numpoints=8)
    with pytest.raises(ValueError, match="numpoints"):
        eval_spharm_grid("siemens", parsed, fovmin=-0.3, fovmax=0.3, numpoints=1)


def test_cli_evaluate_spharms_matches_direct_unwarp_and_clis(tmp_path):
    nii_path, bval_path, bvec_path, data, affine = _make_synthetic_dwi(tmp_path)
    preeval_path = tmp_path / "preeval.npz"

    # 1. Pre-evaluate via CLI
    eval_cli.main(
        [
            "-g", str(TEST_GRAD_FILE),
            "-o", str(preeval_path),
            "--fovmin", "-0.25",
            "--fovmax", "0.25",
            "-n", "10",
            "--no-verbose",
        ]
    )
    assert preeval_path.is_file()

    # 2. Direct Unwarper vs pre-evaluated Unwarper must be bit-for-bit identical
    parsed = coeffs.get_coefficients("siemens", str(TEST_GRAD_FILE))
    u_direct = Unwarper(
        data, affine, "siemens", parsed, str(nii_path),
        fovmin=-0.25, fovmax=0.25, numpoints=10,
    )
    u_direct.run()

    u_preeval = Unwarper(
        data, affine, "siemens", str(preeval_path), str(nii_path),
        preeval_path=str(preeval_path),
        fovmin=-0.25, fovmax=0.25, numpoints=10,
    )
    u_preeval.run()

    np.testing.assert_array_equal(u_preeval.out, u_direct.out)
    np.testing.assert_array_equal(u_preeval.fullwarp, u_direct.fullwarp)
    np.testing.assert_array_equal(u_preeval.vjacout, u_direct.vjacout)

    # 3. End-to-end dwigradunwarp CLI with -g vs -p
    out_g = tmp_path / "out_g"
    out_p = tmp_path / "out_p"
    dwi_cli.main(
        [
            "-i", str(nii_path),
            "-g", str(TEST_GRAD_FILE),
            "-o", str(out_g),
            "-bval", str(bval_path),
            "-bvec", str(bvec_path),
            "--fovmin", "-0.25",
            "--fovmax", "0.25",
            "-n", "10",
            "--no-verbose",
        ]
    )
    dwi_cli.main(
        [
            "-i", str(nii_path),
            "-p", str(preeval_path),
            "-o", str(out_p),
            "-bval", str(bval_path),
            "-bvec", str(bvec_path),
            "--no-verbose",
        ]
    )

    np.testing.assert_array_equal(
        nib.load(f"{out_p}.nii").get_fdata(),
        nib.load(f"{out_g}.nii").get_fdata(),
    )
    np.testing.assert_array_equal(
        nib.load(f"{out_p}_voxelwise-bval.nii").get_fdata(),
        nib.load(f"{out_g}_voxelwise-bval.nii").get_fdata(),
    )
    np.testing.assert_array_equal(
        nib.load(f"{out_p}_voxelwise-bvec.nii").get_fdata(),
        nib.load(f"{out_g}_voxelwise-bvec.nii").get_fdata(),
    )

    # 4. Standalone voxelwise_bmatrix CLI with -p
    out_vb = tmp_path / "out_vb"
    vbmat_cli.main(
        [
            "-i", str(nii_path),
            "-p", str(preeval_path),
            "-o", str(out_vb),
            "-bval", str(bval_path),
            "-bvec", str(bvec_path),
            "--no-verbose",
        ]
    )
    np.testing.assert_array_equal(
        nib.load(f"{out_vb}_voxelwise-bval.nii").get_fdata(),
        nib.load(f"{out_g}_voxelwise-bval.nii").get_fdata(),
    )
    np.testing.assert_array_equal(
        nib.load(f"{out_vb}_voxelwise-bvec.nii").get_fdata(),
        nib.load(f"{out_g}_voxelwise-bvec.nii").get_fdata(),
    )


def test_cli_argument_validation(tmp_path):
    with pytest.raises(SystemExit):
        eval_cli.argument_parse_evaluate_spharms(["-o", str(tmp_path / "x.npz")])
    with pytest.raises(SystemExit):
        eval_cli.argument_parse_evaluate_spharms(
            ["-g", str(TEST_GRAD_FILE), "-o", str(tmp_path / "x.npz"), "--fovmin", "0.2", "--fovmax", "0.1"]
        )
    with pytest.raises(SystemExit):
        eval_cli.argument_parse_evaluate_spharms(
            ["-g", str(TEST_GRAD_FILE), "-o", str(tmp_path / "x.npz"), "-n", "1"]
        )
