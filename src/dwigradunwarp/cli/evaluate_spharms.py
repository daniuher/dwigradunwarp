"""Standalone CLI for pre-evaluating spherical harmonics grids (`evaluate_spharms`)."""

from __future__ import annotations

import argparse as arg
import logging

from dwigradunwarp import coeffs, globals
from dwigradunwarp.unwarp_resample import eval_spharm_grid
from dwigradunwarp.utils import existing_file

log = globals.get_logger()


def build_parser() -> arg.ArgumentParser:
    """Build the command-line argument parser for ``evaluate_spharms``."""
    usage = """
    evaluate_spharms (-g <file.grad> | -c <file.coef>) -o <output.npz> [options]
    """

    p = arg.ArgumentParser(
        prog="evaluate_spharms",
        description=(
            "Pre-evaluate coil-specific spherical harmonic displacement fields "
            "on a regular 3D grid and save them to a reusable .npz archive for "
            "use with -p/--preeval in dwigradunwarp and voxelwise_bmatrix."
        ),
        usage=usage,
    )

    p_req = p.add_argument_group("Required")
    p_req.add_argument(
        "-o", "--outfile", required=True,
        help="Output path for the pre-evaluated .npz archive (.npz is appended if omitted).",
    )

    p_coef = p.add_argument_group(
        "Coefficients",
        description="Mutually exclusive flags (one is required)",
    )
    coef_grp = p_coef.add_mutually_exclusive_group(required=True)
    coef_grp.add_argument(
        "-g", "--gradfile", type=existing_file,
        help="The .grad spherical harmonic coefficient file.",
    )
    coef_grp.add_argument(
        "-c", "--coeffile", type=existing_file,
        help="The .coef spherical harmonic coefficient file.",
    )

    p_opt = p.add_argument_group("Optional")
    p_opt.add_argument("--version", "-V", action="version", version=globals.VERSION)
    p_opt.add_argument(
        "-v", "--vendor", choices=["siemens", "ge"], default="siemens",
        help='Scanner vendor (either "siemens" or "ge"). Default: siemens',
    )
    p_opt.add_argument(
        "--fovmin", type=float, default=globals.siemens_fovmin,
        help="Minimum extent of the harmonics evaluation grid in meters.",
    )
    p_opt.add_argument(
        "--fovmax", type=float, default=globals.siemens_fovmax,
        help="Maximum extent of the harmonics evaluation grid in meters.",
    )
    p_opt.add_argument(
        "-n", "--numpoints", type=int, default=globals.siemens_numpoints,
        help="Number of grid points along each axis.",
    )
    p_opt.add_argument(
        "--compress", action=arg.BooleanOptionalAction, default=True,
        help="Write a lossless compressed .npz archive (default: True).",
    )
    p_opt.add_argument(
        "--verbose", action=arg.BooleanOptionalAction, default=True,
        help="Enable debug logging (default: True).",
    )

    return p


def argument_parse_evaluate_spharms(argv=None):
    """Parse command-line arguments for ``evaluate_spharms``."""
    p = build_parser()
    args = p.parse_args(argv)

    if args.fovmax <= args.fovmin:
        p.error(f"--fovmax ({args.fovmax}) must be greater than --fovmin ({args.fovmin}).")
    if args.numpoints < 2:
        p.error(f"-n/--numpoints must be >= 2, got {args.numpoints}.")

    return args


class EvaluateSpharmsRunner:
    """Orchestrates pre-evaluation and saving of spherical harmonic grids."""

    def __init__(self, args):
        self.args = args
        self.coeffs = None
        self.dv = None
        self.g_xyz2rcs = None
        self.grid_spacing = None
        self.outpath = None

        level = logging.DEBUG if getattr(self.args, "verbose", False) else logging.INFO
        log.setLevel(level)
        for handler in log.handlers:
            handler.setLevel(level)

    def run(self):
        cfile = self.args.gradfile or self.args.coeffile
        self.coeffs = coeffs.get_coefficients(self.args.vendor, cfile)
        self.dv, self.g_xyz2rcs, self.grid_spacing = eval_spharm_grid(
            vendor=self.args.vendor,
            coeffs=self.coeffs,
            fovmin=self.args.fovmin,
            fovmax=self.args.fovmax,
            numpoints=self.args.numpoints,
        )

    def write(self):
        self.outpath = coeffs.save_preevaluated_spharms(
            self.args.outfile,
            self.dv,
            self.g_xyz2rcs,
            self.grid_spacing,
            vendor=self.args.vendor,
            fovmin=self.args.fovmin,
            fovmax=self.args.fovmax,
            numpoints=self.args.numpoints,
            R0_m=self.coeffs.R0_m,
            compressed=self.args.compress,
        )
        return self.outpath


def main(argv=None):
    args = argument_parse_evaluate_spharms(argv)
    runner = EvaluateSpharmsRunner(args)
    log.debug("Parsed args: %s", runner.args)
    runner.run()
    runner.write()


if __name__ == "__main__":
    main()
