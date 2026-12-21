"""Standalone CLI for voxelwise B-matrix estimation (`voxelwise_bmatrix`)."""

from __future__ import annotations

import argparse as arg
import logging

import nibabel as nib
import numpy as np

from dwigradunwarp import bmatrix, coeffs, globals, io, qa, utils
from dwigradunwarp.unwarp_resample import Unwarper
from dwigradunwarp.utils import existing_file

log = globals.get_logger()


def build_parser() -> arg.ArgumentParser:
    """Build the command-line argument parser for ``voxelwise_bmatrix``."""
    usage = """
    voxelwise_bmatrix --fullwarp <fullwarp_abs.nii> --bval <file.bval> --bvec <file.bvec> -o <outprefix> [options]
    voxelwise_bmatrix -i <dwi.nii> (-g <file.grad> | -c <file.coef> | -p <file.npz>) --bval <file.bval> --bvec <file.bvec> -o <outprefix> [options]
    voxelwise_bmatrix --grad-dev <grad_dev.nii> --bval <file.bval> --bvec <file.bvec> -o <outprefix> [options]
    voxelwise_bmatrix --dev-x <dev_x.nii> --dev-y <dev_y.nii> --dev-z <dev_z.nii> --bval <file.bval> --bvec <file.bvec> -o <outprefix> [options]
    """

    p = arg.ArgumentParser(
        prog="voxelwise_bmatrix",
        description=(
            "Estimate voxelwise corrected b-values, b-vectors, and/or full 3x3 "
            "B-matrices from gradient nonlinearity warp or deviation fields "
            "(Bammer et al., 2003 convention)."
        ),
        usage=usage,
    )

    p_req = p.add_argument_group("Required")
    p_req.add_argument(
        "-o", "--outprefix", required=True,
        help="Output prefix without file extension.",
    )

    p_geom = p.add_argument_group(
        "Warp / Deviation Input (choose one source)",
        description=(
            "Supply either --fullwarp, (-i/--infile with -g/-c/-p), "
            "--grad-dev, or all three of --dev-x/--dev-y/--dev-z."
        ),
    )
    p_geom.add_argument(
        "--fullwarp", type=existing_file, default=None,
        help="Absolute full warp image in FSL scaled-mm coordinates (e.g. <prefix>_fullwarp-abs.nii).",
    )
    p_geom.add_argument(
        "-i", "--infile", type=existing_file, default=None,
        help="Reference 3D/4D DWI volume (used with -g/-c/-p to estimate fullwarp without resampling).",
    )
    coef_grp = p_geom.add_mutually_exclusive_group(required=False)
    coef_grp.add_argument("-p", "--preeval", type=existing_file, default=None, help="Pre-evaluated spherical harmonics .npz file.")
    coef_grp.add_argument("-g", "--gradfile", type=existing_file, default=None, help="Siemens/GE .grad coefficient file.")
    coef_grp.add_argument("-c", "--coeffile", type=existing_file, default=None, help="Siemens/GE .coef coefficient file.")
    p_geom.add_argument(
        "--grad-dev", type=existing_file, default=None,
        help="Pre-computed HCP/FSL 9-volume gradient deviation tensor image (dimensionless).",
    )
    p_geom.add_argument("--dev-x", type=existing_file, default=None, help="Pre-computed X percent deviation image (from calc_grad_perc_dev).")
    p_geom.add_argument("--dev-y", type=existing_file, default=None, help="Pre-computed Y percent deviation image (from calc_grad_perc_dev).")
    p_geom.add_argument("--dev-z", type=existing_file, default=None, help="Pre-computed Z percent deviation image (from calc_grad_perc_dev).")

    p_grad = p.add_argument_group("Diffusion Gradients & Output Format")
    p_grad.add_argument(
        "-bval", "--bval", "--bvals", dest="bval", type=existing_file, default=None,
        help="Nominal b-values .bval file (FSL format). Not required if -i is a .mif file.",
    )
    p_grad.add_argument(
        "-bvec", "--bvec", "--bvecs", dest="bvec", type=existing_file, default=None,
        help="Nominal gradient vectors .bvec file (FSL format). Not required if -i is a .mif file.",
    )
    p_grad.add_argument(
        "-bf", "--bmat_format", choices=["bmat", "bvec_bval", "both"], default="bvec_bval",
        help='Output format: "bvec_bval" (default), full 3x3 "bmat", or "both".',
    )
    p_grad.add_argument(
        "--mask", type=existing_file, default=None,
        help="Optional 3D binary mask image to restrict voxelwise B-matrix and QA estimation.",
    )

    p_io = p.add_argument_group("Additional Outputs")
    p_io.add_argument(
        "--save-grad-dev", action=arg.BooleanOptionalAction, default=False,
        help="Save the HCP/FSL-compatible 9-volume gradient deviation tensor (_grad-dev.nii). Default: False",
    )
    p_io.add_argument(
        "--save-fullwarp-abs", action=arg.BooleanOptionalAction, default=False,
        help="When estimating warp from -i and coil coefficients, also save _fullwarp-abs.nii. Default: False",
    )
    p_io.add_argument(
        "--save-qc", action=arg.BooleanOptionalAction, default=False,
        help="Save QA maps (b-value %% deviation and b-vector angular deviation in degrees). Default: False",
    )

    p_opt = p.add_argument_group("Optional")
    p_opt.add_argument("--version", "-V", action="version", version=globals.VERSION)
    p_opt.add_argument("-v", "--vendor", choices=["siemens", "ge"], default="siemens", help='Vendor ("siemens" or "ge").')
    p_opt.add_argument("-w", "--warp", action="store_true", default=False, help="Estimate forward warp instead of unwarp.")
    p_opt.add_argument("--fovmin", type=float, default=globals.siemens_fovmin, help="Minimum harmonics evaluation grid extent (m).")
    p_opt.add_argument("--fovmax", type=float, default=globals.siemens_fovmax, help="Maximum harmonics evaluation grid extent (m).")
    p_opt.add_argument("-n", "--numpoints", type=int, default=globals.siemens_numpoints, help="Number of grid points per axis.")
    p_opt.add_argument(
        "-order", "--interp_order", dest="order", type=int, choices=range(0, 6), default=1,
        help="Spline interpolation order (0..5; default: 1).",
    )
    p_opt.add_argument(
        "--boundary-mode", choices=["gradient", "fsl"], default="gradient",
        help='Finite-difference boundary handling: "gradient" (default) or "fsl".',
    )
    p_opt.add_argument("--verbose", action=arg.BooleanOptionalAction, default=True)

    return p


def argument_parse_vbmat(argv=None):
    """Parse command-line arguments for ``voxelwise_bmatrix``."""
    p = build_parser()
    args = p.parse_args(argv)

    # Validate geometry source selection (exactly one mode)
    has_fullwarp = args.fullwarp is not None
    has_infile = args.infile is not None
    has_grad_dev = args.grad_dev is not None
    dev_xyz = (args.dev_x, args.dev_y, args.dev_z)
    has_any_dev_xyz = any(x is not None for x in dev_xyz)
    has_all_dev_xyz = all(x is not None for x in dev_xyz)

    if has_any_dev_xyz and not has_all_dev_xyz:
        p.error("--dev-x, --dev-y, and --dev-z must all be supplied together.")

    modes = sum([has_fullwarp, has_infile, has_grad_dev, has_all_dev_xyz])
    if modes == 0:
        p.error("Provide one warp/deviation source: --fullwarp, -i/--infile (with -g/-c/-p), --grad-dev, or --dev-x/--dev-y/--dev-z.")
    if modes > 1:
        p.error("Specify only one warp/deviation source among --fullwarp, -i/--infile, --grad-dev, and --dev-x/--dev-y/--dev-z.")

    if has_infile and not any((args.gradfile, args.coeffile, args.preeval)):
        p.error("When using -i/--infile, one of -g/--gradfile, -c/--coeffile, or -p/--preeval is required.")

    is_mif = bool(args.infile and args.infile.lower().endswith((".mif", ".mif.gz")))
    if not is_mif:
        missing = [flag for flag, val in (("--bval", args.bval), ("--bvec", args.bvec)) if val is None]
        if missing:
            p.error(f"{' and '.join(missing)} required (unless -i/--infile is a .mif file).")

    return args


class VoxelwiseBMatrixRunner:
    """Orchestrates standalone voxelwise B-matrix estimation."""

    def __init__(self, args):
        self.args = args
        self.affine = None
        self.fullwarp = None
        self.grad_dev = None
        self.result = None
        self.qa_maps = None

        level = logging.DEBUG if getattr(self.args, "verbose", False) else logging.INFO
        log.setLevel(level)
        for handler in log.handlers:
            handler.setLevel(level)

    def _obtain_grad_dev(self) -> np.ndarray:
        if self.args.fullwarp is not None:
            fw_img = nib.load(self.args.fullwarp)
            self.fullwarp = np.asanyarray(fw_img.dataobj)
            self.affine = fw_img.affine
            pixdims = fw_img.header.get_zooms()[:3]
            return bmatrix.calc_grad_dev(
                self.fullwarp,
                pixdims=pixdims,
                affine=self.affine,
                boundary_mode=self.args.boundary_mode,
            )

        if self.args.grad_dev is not None:
            gd_img = nib.load(self.args.grad_dev)
            self.affine = gd_img.affine
            return bmatrix.grad_dev_from_hcp_4d(np.asanyarray(gd_img.dataobj), is_percent=False)

        if self.args.dev_x is not None:
            dx_img = nib.load(self.args.dev_x)
            dy_img = nib.load(self.args.dev_y)
            dz_img = nib.load(self.args.dev_z)
            self.affine = dx_img.affine
            return bmatrix.grad_dev_from_xyz(
                np.asanyarray(dx_img.dataobj),
                np.asanyarray(dy_img.dataobj),
                np.asanyarray(dz_img.dataobj),
                is_percent=True,
            )

        # Estimate fullwarp directly from infile + coil coefficients (no DWI resampling)
        if self.args.gradfile is not None:
            coil_coeffs = coeffs.get_coefficients(self.args.vendor, self.args.gradfile)
        elif self.args.coeffile is not None:
            coil_coeffs = coeffs.get_coefficients(self.args.vendor, self.args.coeffile)
        else:
            coil_coeffs = self.args.preeval

        vol, self.affine = utils.get_vol_affine(self.args.infile)
        unwarper = Unwarper(
            vol,
            self.affine,
            self.args.vendor,
            coil_coeffs,
            self.args.infile,
            preeval_path=self.args.preeval,
            warp=self.args.warp,
            nojac=True,
            fovmin=self.args.fovmin,
            fovmax=self.args.fovmax,
            numpoints=self.args.numpoints,
            order=self.args.order,
        )
        self.fullwarp = unwarper.estimate_warp()
        return bmatrix.calc_grad_dev(
            self.fullwarp,
            pixdims=unwarper.pixdims,
            affine=self.affine,
            boundary_mode=self.args.boundary_mode,
        )

    def run(self):
        self.grad_dev = self._obtain_grad_dev()
        spatial_shape = self.grad_dev.shape[:3]

        bvals, bvecs = io.load_grad_table(
            infile=self.args.infile,
            bval_path=self.args.bval,
            bvec_path=self.args.bvec,
            affine=self.affine,
        )

        mask = None
        if self.args.mask is not None:
            mask = io.load_mask(self.args.mask, expected_shape=spatial_shape)

        self.result = bmatrix.compute_voxelwise_btable(
            self.grad_dev,
            bvals=bvals,
            bvecs=bvecs,
            mask=mask,
            bmat_format=self.args.bmat_format,
        )

        if self.args.save_qc:
            self.qa_maps = qa.compute_bmatrix_qa(
                self.result,
                nom_bvals=bvals,
                nom_bvecs=bvecs,
                mask=mask,
            )

    def write(self):
        if self.args.save_fullwarp_abs and self.fullwarp is not None:
            fw_path = f"{self.args.outprefix}_fullwarp-abs.nii"
            io.save_nifti_file_noref(self.fullwarp, self.affine, fw_path)
            log.info("Saved absolute full warp to %s", fw_path)

        bmatrix.save_bmatrix_outputs(
            self.result,
            affine=self.affine,
            outprefix=self.args.outprefix,
            save_grad_dev=self.args.save_grad_dev,
            qa_maps=self.qa_maps,
        )


def main(argv=None):
    args = argument_parse_vbmat(argv)
    runner = VoxelwiseBMatrixRunner(args)
    log.debug("Parsed args: %s", runner.args)
    runner.run()
    runner.write()


if __name__ == "__main__":
    main()
