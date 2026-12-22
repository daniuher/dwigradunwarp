### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the gradunwarp package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
import logging
from importlib.metadata import PackageNotFoundError, version

try:
    VERSION = version("dwigradunwarp")
except PackageNotFoundError:
    VERSION = "0.0.0+unknown"


AVAILABLE_OUTPUT_FORMATS = ["nii", "nii.gz", "mgh", "mgz", "mif", "mif.gz"]


# SIEMENS stuff
siemens_cas = 100  # coefficient array size
siemens_fovmin = -.30  # fov min in meters
siemens_fovmax = .30  # fov max in meters
siemens_numpoints = 60 # number of grid points in each direction
# max jacobian determinant for siemens
siemens_max_det = 10.


# GE stuff
ge_cas = 6  # coefficient array size
ge_fov_min = -0.5
ge_fov_max = 0.5
ge_resolution = 0.0075


def get_logger():
    log = logging.getLogger('dwigradunwarp')
    log.setLevel(logging.INFO)
    if not log.handlers:
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter("%(name)s-%(levelname)s: %(message)s")
        ch.setFormatter(formatter)
        log.addHandler(ch)
    return log
