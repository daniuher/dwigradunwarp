import argparse as arg
import logging
from dwigradunwarp import (bmatrix, coeffs, globals, io, qa, utils)
from dwigradunwarp.unwarp_resample import Unwarper
from dwigradunwarp.utils import existing_file

log = globals.get_logger()

def build_parser() -> arg.ArgumentParser:
    """Build the command-line argument parser for ``dwigradunwarp``."""

    usage = '''
    dwigradunwarp --infile </path/to/input_file.ext> --outprefix </path/to/output_prefix> --vendor <siemens,ge> --gradfile/--coeffile/--preeval </path/to/file> [optional arguments]
    '''

    # Initiate argument parser
    p = arg.ArgumentParser(
        prog="dwigradunwarp",
        description=(
            "Correct gradient nonlinearity effects in 4D diffusion-weighted MRI (DWI) "
            "data via spatial unwarping and voxelwise B-matrix estimation."
        ),
        usage=usage,
    )

    # create argument groups
    p_required = p.add_argument_group("Required")
    p_coef = p.add_argument_group("Coefficients", description="Mutually exclusive flags (one is required)")
    p_vbmat = p.add_argument_group("Voxelwise B-matrix")
    p_optional = p.add_argument_group("Optional")
    p_io = p.add_argument_group("Input/Output specifications")

    # Required flags
    p_required.add_argument('-i', '--infile', required=True, type=existing_file,
                            help='The input warped 4D DWI data (ext: .nii/.nii.gz/.mgh/.mgz/.mif/.mif.gz)')
    p_required.add_argument('-o', '--outprefix', required=True,
                            help='The output prefix for the unwarped file and associated outputs (default extension: .nii). File format specified independently.')

    # add mutually exclusive items for the coeff files
    
    coef_grp = p_coef.add_mutually_exclusive_group(required=True)
    coef_grp.add_argument('-p', '--preeval', type=existing_file, help='The .npz pre-evaluated coefficients')
    coef_grp.add_argument('-g', '--gradfile', type=existing_file, help='The .grad coefficient file')
    coef_grp.add_argument('-c', '--coeffile', type=existing_file, help='The .coef coefficient file')

    # voxelwise b-matrix
    p_vbmat.add_argument('-vbmat', '--voxelwise_bmatrix', action=arg.BooleanOptionalAction, default=True,
                   help='whether to output the voxelwise bmatrix as well. Default: True')
    p_vbmat.add_argument('-bf', '--bmat_format', action='store', choices=['bmat', 'bvec_bval', 'both'], default='bvec_bval',
                   help='Output format for voxelwise b-matrix. Options: voxelwise 3x3 ("bmat"), two separate .nii files with 1x3 and 1x1 voxelwise entries ("bvec_bval"), or "both". Default: bvec_bval') 
    p_vbmat.add_argument('-bval', '--bval', action='store', type=existing_file,
                   help='The acquired nominal b-values .bval file (FSL format). Only required if -vbmat (--voxelwise_bmatrix) output is True (default behavior). In case of .mif infile, the .bval and .bvec are not required.') 
    p_vbmat.add_argument('-bvec', '--bvec', action='store', type=existing_file,
                   help='The acquired nominal gradient vector .bvec file (FSL format). Only required if -vbmat (--voxelwise_bmatrix) output is True (default behavior). In case of .mif infile, the .bval and .bvec are not required.')
    p_vbmat.add_argument('--mask', action='store', type=existing_file, default=None,
                   help='Optional 3D binary mask image to restrict voxelwise B-matrix and QA estimation.')
    p_vbmat.add_argument('--boundary-mode', action='store', choices=['gradient', 'fsl'], default='gradient',
                   help='Finite-difference boundary handling for gradient deviation estimation: "gradient" (np.gradient one-sided edges, default) or "fsl" (matches FSL calc_grad_perc_dev lr*grad boundary zero-padding).')

    # optional additional arguments
    p_optional.add_argument('--version', '-V', action='version', version=globals.VERSION)
    p_optional.add_argument('-f', '--outformat', action='store', choices=globals.AVAILABLE_OUTPUT_FORMATS, default='nii',
                  help='Which file format should be used for the output files (voxelwise b-matrix output specified independently).')
    p_optional.add_argument('-v', '--vendor', action='store', choices=['siemens', 'ge'], default='siemens',
                  help='vendor (either "ge" or "siemens" for now)')
    p_optional.add_argument('-w', '--warp', action='store_true', default=False,
                  help='warp a volume (as opposed to unwarping)')
    p_optional.add_argument('-nj', '--nojac', action='store_true',
                  default=False, help='Do not perform Jacobian intensity correction')
    p_optional.add_argument('--jacobian-mode', dest='jacobian_mode', action='store', choices=['fixed', 'original'], default='fixed',
                  help=(
                        'Siemens Jacobian determinant computation mode: "fixed" (default) corrects the '
                        'upstream gradunwarp x/y derivative swap from meshgrid xy-indexing (see Issue #28 '
                        'on the gradunwarp GitHub); "original" replicates legacy upstream gradunwarp behavior. '
                        'This affects only the Jacobian intensity modulation and does not affect the spatial '
                        'warp field nor the voxelwise B-matrix. The original HCP diffusion processing pipelines '
                        'call "gradient_unwarp.py" with the "-n" flag (which signals "no Jacobian modulation") '
                        'and then use "convertwarp" to output the Jacobian based on fullwarp differentiation. '
                        'You can investigate this yourself at '
                        'Washington-University/HCPpipelines/global/scripts/GradientDistortionUnwarp.sh, '
                        'lines 81-88). As such, the "fixed" mode was validated against "convertwarp" and '
                        'produced near-identical results, with only a ~1e-3 offset, most likely stemming from '
                        'the fact that dwigradunwarp uses central differentiation (i.e. interpolated at voxel '
                        'centers) via np.gradient, while "convertwarp" uses something else '
                        'that seems to shift the evaluation slightly toward the voxel edge. Whether the HCP '
                        'solution via convertwarp was intentional as a workaround for the axis swap in '
                        'gradunwarp is unclear to me, but it would make sense I think. "dwigradunwarp" '
                        'provides this option to facilitate both avenues.'
                    ))

    p_optional.add_argument('--fovmin', type=float, default=globals.siemens_fovmin, 
                  help='the minimum extent of harmonics evaluation grid in meters')
    p_optional.add_argument('--fovmax', type=float, default=globals.siemens_fovmax, 
                  help='the maximum extent of harmonics evaluation grid in meters')
    p_optional.add_argument('-n', '--numpoints', type=int, default=globals.siemens_numpoints, 
                   help='number of grid points in each direction')
    p_optional.add_argument('-order', '--interp_order', dest='order', type=int, choices=range(0, 6), default=1,
                   help='the order of spline interpolation (0..5; 1 = linear [default], 3 = cubic spline [recommended for higher quality, however longer processing time])')
    p_optional.add_argument('-t', '--njobs', dest='n_jobs', type=int, default=1,
                   help='Multiprocessing flag - how many CPU threads should be utilized. Use -1 for utlizing all available CPUs. Default: 1')
    p_optional.add_argument('--legacy-mode', action='store_true', default=False,
                  help='Whether to utilize the original gradunwarp routine (i.e. legacy). This flag is meant for validation only. \
                       The legacy mode will take the input volume (or the first volume if 4D data is supplied) and run \
                        the classic gradient_unwarp routine on it. This means only single volume spatial unwarping.')

    # input/output additional options
    p_io.add_argument('--save-jac', action=arg.BooleanOptionalAction, default=False,
                  help='Save the Jacobian as a .nii file. Default: True')
    p_io.add_argument('--save-fullwarp-abs', action=arg.BooleanOptionalAction, default=False,
                  help='Save the absolute full warp as a .nii file. Default: True')
    p_io.add_argument('--save-fullwarp-rel', action=arg.BooleanOptionalAction, default=False,
                  help='Save the relative full warp as a .nii file. Default: False')
    p_io.add_argument('--save-grad-dev', action=arg.BooleanOptionalAction, default=False,
                  help='Save the HCP/FSL-compatible 9-volume gradient deviation tensor, often referred to as the L tensor (_grad-dev.nii). Default: False')
    p_io.add_argument('--save-qc', action=arg.BooleanOptionalAction, default=False,
                  help='Save voxelwise B-matrix QA maps (b-value %% deviation and b-vector angular deviation in degrees). Default: False')
    
    # misc TODO currently it doesnt do anything
    p_optional.add_argument('--verbose', action=arg.BooleanOptionalAction, default=True)

    return p


def argument_parse_gradunwarp(argv=None):
    '''Arguments parser from the command line
    '''
    p = build_parser()

    # parse arguments and return
    args = p.parse_args(argv)

    # check for bval bvec if vbmat should be exported
    is_mif = io.is_mif_file(args.infile)
    if args.voxelwise_bmatrix and not is_mif:
        missing = [flag for flag, val in (('--bval', args.bval), ('--bvec', args.bvec)) if val is None]
        if missing:
            p.error(f"{' and '.join(missing)} required when voxelwise_bmatrix is enabled (not required for .mif inputs).")

    if args.save_qc and not args.voxelwise_bmatrix:
        p.error("--save-qc requires --voxelwise_bmatrix to be enabled.")

    return args

class DWIGradientUnwarpRunner(object):
    ''' 
    TODO write the help
    '''

    def __init__(self, args):

        self.args = args       # instantiate args
        self.unwarper = None   # keep empty for the unwarper
        self.refvol = None     # keep empty for the ref 3D vol
        self.grad_dev = None
        self.bmatrix_result = None
        self.qa_maps = None
        self.is_mif = io.is_mif_file(args.infile)
        self._UNWARPER_OPTS = ("warp", "nojac", "fovmin", "fovmax", "numpoints", "order", "n_jobs", "legacy_mode", "jacobian_mode")

        level = logging.DEBUG if getattr(self.args, 'verbose', False) else logging.INFO
        log.setLevel(level)
        for handler in log.handlers:
            handler.setLevel(level)

    def run(self):
        ''' run the unwarp resample
        '''
        # get the spherical harmonics coefficients from parsing
        # the given .coeff file xor .grad file

        if hasattr(self.args, 'gradfile') and self.args.gradfile is not None:
            self.coeffs = coeffs.get_coefficients(self.args.vendor,
                                                 self.args.gradfile)

        elif hasattr(self.args, 'coeffile') and self.args.coeffile is not None:
            self.coeffs = coeffs.get_coefficients(self.args.vendor,
                                                 self.args.coeffile)

        elif hasattr(self.args, 'preeval') and self.args.preeval is not None:
            self.coeffs = self.args.preeval
        
        else:
            raise OSError('Gradient coil information supplied incorrectly. Please use one of the -p/-g/-c flags.')

        # get volume and affine (should now support .nii/.nii.gz/.mgh/.mgz/.mif/.mif.gz) - random thought: is mif.gz even used in practice?
        self.vol, self.m_rcs2ras = io.get_vol_affine(self.args.infile)

        # collect all options
        opts = {k: getattr(self.args, k) for k in self._UNWARPER_OPTS if getattr(self.args, k, None) is not None}

        log.debug("Unwarper options: %s", opts)

        # call unwarper
        # self.unwarper = Unwarper( self.vol, self.m_rcs2ras, self.args.vendor, self.coeffs, self.args.infile )
        self.unwarper = Unwarper(
            self.vol,
            self.m_rcs2ras,
            self.args.vendor,
            self.coeffs,
            self.args.infile,
            preeval_path=getattr(self.args, "preeval", None),
            **opts,
        )

        # run unwarping
        self.unwarper.run()

        # compute gradient deviation tensor & voxelwise B-matrix if requested
        want_vbmat = getattr(self.args, "voxelwise_bmatrix", False)
        want_grad_dev = getattr(self.args, "save_grad_dev", False)
        if want_vbmat or want_grad_dev:
            boundary_mode = getattr(self.args, "boundary_mode", "gradient")
            self.grad_dev = bmatrix.calc_grad_dev(self.unwarper.fullwarp, pixdims=self.unwarper.pixdims,
                                                  affine=self.m_rcs2ras, boundary_mode=boundary_mode)

        if want_vbmat:
            bvals, bvecs = io.load_grad_table(infile=self.args.infile, bval_path=self.args.bval,
                                              bvec_path=self.args.bvec, affine=self.m_rcs2ras)

            # get mask if available
            mask = None
            if getattr(self.args, "mask", None) is not None:
                mask = io.load_mask(self.args.mask, expected_shape=self.unwarper.vol.shape[:3])

            # compute vbmat
            self.bmatrix_result = bmatrix.compute_voxelwise_btable(self.grad_dev, bvals=bvals, bvecs=bvecs,
                                                                   mask=mask, bmat_format=self.args.bmat_format)

            # save qc if desired
            if getattr(self.args, "save_qc", False):
                self.qa_maps = qa.compute_bmatrix_qa(self.bmatrix_result, nom_bvals=bvals,
                                                     nom_bvecs=bvecs, mask=mask)

    def write(self):

        # save spatially unwarped data
        self.unwarper.write(self.args)

        # save vbmat
        if self.bmatrix_result is not None:
            bmatrix.save_bmatrix_outputs(
                self.bmatrix_result,
                affine=self.m_rcs2ras,
                outprefix=self.args.outprefix,
                save_grad_dev=getattr(self.args, "save_grad_dev", False),
                qa_maps=self.qa_maps,
            )
        elif getattr(self.args, "save_grad_dev", False) and self.grad_dev is not None:
            path = f"{self.args.outprefix}_grad-dev.nii"
            io.save_nifti_file_noref(
                bmatrix.grad_dev_to_hcp_4d(self.grad_dev),
                self.m_rcs2ras,
                path,
            )
            log.info("Saved HCP/FSL-compatible gradient deviation tensor to %s", path)

def main(argv=None):
    args = argument_parse_gradunwarp(argv)
    dwi_grad_unwarp = DWIGradientUnwarpRunner(args)
    log.debug("Parsed args: %s", dwi_grad_unwarp.args)
    
    dwi_grad_unwarp.run()
    dwi_grad_unwarp.write()

if __name__ == "__main__": 
    main()
