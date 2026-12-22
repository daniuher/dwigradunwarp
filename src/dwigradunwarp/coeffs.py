### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##
#
#   See COPYING file distributed along with the gradunwarp package for the
#   copyright and license terms.
#
### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ### ##

from __future__ import absolute_import
from collections import namedtuple
from pathlib import Path
import numpy as np
import logging
import re
from . import globals
from .globals import siemens_cas, ge_cas
from .utils import CoordsVector as CV


log = logging.getLogger('dwigradunwarp')

_REQUIRED_PREEVAL_KEYS = ("dv_x", "dv_y", "dv_z", "g_xyz2rcs", "grid_spacing")
_PREEVAL_FORMAT_VERSION = 1


Coeffs = namedtuple('Coeffs', 'alpha_x, alpha_y, alpha_z, \
                        beta_x, beta_y, beta_z, R0_m')

try:
    advance_iterator = next
except NameError:
    def advance_iterator(it):
        return it.next()
next = advance_iterator

def save_preevaluated_spharms(
    outpath,
    dv,
    g_xyz2rcs,
    grid_spacing,
    *,
    vendor=None,
    fovmin=None,
    fovmax=None,
    numpoints=None,
    R0_m=None,
    compressed=True,
):
    """Save a pre-evaluated spherical harmonics grid to a ``.npz`` archive.

    Parameters
    ----------
    outpath : str or os.PathLike
        Destination path. ``.npz`` is appended automatically if not present.
    dv : CoordsVector
        Evaluated 3D displacement fields ``(dv.x, dv.y, dv.z)`` in mm.
    g_xyz2rcs : np.ndarray
        4x4 affine mapping physical LAI coordinates (mm) to grid indices.
    grid_spacing : CoordsVector
        Grid spacings ``(dx, dy, dz)`` in mm.
    vendor : str, optional
        Scanner vendor stored as provenance metadata (e.g. ``'siemens'``).
    fovmin, fovmax : float, optional
        Grid extents in meters stored as provenance metadata.
    numpoints : int, optional
        Grid points per axis stored as provenance metadata.
    R0_m : float, optional
        Coil reference radius in meters stored as provenance metadata.
    compressed : bool, optional
        If True (default), write a lossless compressed archive via
        ``np.savez_compressed``; otherwise use ``np.savez``.

    Returns
    -------
    str
        Resolved path of the saved ``.npz`` archive.
    """
    outpath = Path(outpath)
    if outpath.suffix != ".npz":
        outpath = outpath.with_name(outpath.name + ".npz")
    outpath.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "dv_x": np.asarray(dv.x),
        "dv_y": np.asarray(dv.y),
        "dv_z": np.asarray(dv.z),
        "g_xyz2rcs": np.asarray(g_xyz2rcs),
        "grid_spacing": np.array(
            [grid_spacing.x, grid_spacing.y, grid_spacing.z], dtype=np.float64
        ),
        "format_version": np.int32(_PREEVAL_FORMAT_VERSION),
        "dwigradunwarp_version": np.asarray(globals.VERSION),
    }
    if vendor is not None:
        payload["vendor"] = np.asarray(str(vendor))
    if fovmin is not None:
        payload["fovmin"] = np.float64(fovmin)
    if fovmax is not None:
        payload["fovmax"] = np.float64(fovmax)
    if numpoints is not None:
        payload["numpoints"] = np.int32(numpoints)
    if R0_m is not None:
        payload["R0_m"] = np.float64(R0_m)

    saver = np.savez_compressed if compressed else np.savez
    saver(outpath, **payload)
    log.info("Saved pre-evaluated spherical harmonics to %s", outpath)
    return str(outpath)


def load_preevaluated_spharms(SPH_HARM_PATH, *, expected_vendor=None):
    """Load pre-evaluated spherical harmonics from a ``.npz`` archive.

    Parameters
    ----------
    SPH_HARM_PATH : str or os.PathLike
        Path to a ``.npz`` archive written by :func:`save_preevaluated_spharms`.
    expected_vendor : str, optional
        If given and the archive contains ``vendor`` metadata, log a warning
        when the stored vendor does not match ``expected_vendor``.

    Returns
    -------
    tuple[CoordsVector, np.ndarray, CoordsVector]
        ``(dv, g_xyz2rcs, grid_spacing)`` matching :func:`eval_spharm_grid`.
    """
    log.info("Loading pre-evaluated spherical harmonics from %s", SPH_HARM_PATH)
    with np.load(SPH_HARM_PATH, allow_pickle=False) as data:
        missing = [k for k in _REQUIRED_PREEVAL_KEYS if k not in data.files]
        if missing:
            raise ValueError(
                f"Invalid pre-evaluated spherical harmonics archive {SPH_HARM_PATH!r}: "
                f"missing required keys {missing}."
            )

        if "vendor" in data.files and expected_vendor is not None:
            stored_vendor = str(data["vendor"].item())
            if stored_vendor != expected_vendor:
                log.warning(
                    "Pre-evaluated spherical harmonics archive %s was generated for "
                    "vendor %r, but vendor %r was requested.",
                    SPH_HARM_PATH,
                    stored_vendor,
                    expected_vendor,
                )

        dv = CV(
            x=np.array(data["dv_x"]),
            y=np.array(data["dv_y"]),
            z=np.array(data["dv_z"]),
        )
        g_xyz2rcs = np.array(data["g_xyz2rcs"])
        spacing = np.asarray(data["grid_spacing"], dtype=np.float64).ravel()
        if spacing.size != 3:
            raise ValueError(
                f"Expected 3 elements in 'grid_spacing', got shape {data['grid_spacing'].shape}."
            )
        grid_spacing = CV(float(spacing[0]), float(spacing[1]), float(spacing[2]))

    return dv, g_xyz2rcs, grid_spacing


def get_coefficients(vendor, cfile):
    ''' depending on the vendor and the coefficient file,
    return the spherical harmonics coefficients as a named tuple.
    '''
    log.info('Parsing ' + str(cfile) + ' for harmonics coeffs')
    cfile_str = str(cfile)
    if vendor == 'siemens' and cfile_str.endswith('.coef'):
        return get_siemens_coef(cfile_str)
    if vendor == 'siemens' and cfile_str.endswith('.grad'):
        return get_siemens_grad(cfile_str)
    if vendor == 'ge':
        raise NotImplementedError(
            "Coefficient parsing for vendor 'ge' is not currently implemented."
        )
    raise ValueError(
        f"Unsupported coefficient file {cfile!r} for vendor {vendor!r}. "
        "Expected a '.grad' or '.coef' file for vendor 'siemens'."
    )


def coef_file_parse(cfile, txt_var_map):
    ''' a separate function because GE and Siemens .coef files
    have similar structure

    modifies txt_var_map in place
    '''
    with open(cfile) as coef_file:
        for line in coef_file:
            if re.match(r'^[^#]', line):
                fields = line.lstrip(' \t').rstrip(';\n').split()
                if fields:
                    log.info('Parsed : %s' % fields)
                    x = int(fields[1])
                    y = int(fields[2])
                    txt_var_map[fields[0]][x, y] = float(fields[3])


def get_siemens_coef(cfile):
    ''' Parse the Siemens .coef file.
    Note that R0_m is not explicitly contained in the file
    '''
    R0m_map = {'sonata': 0.25,
               'avanto': 0.25,
               'quantum': 0.25,
               'allegra': 0.14,
               'as39s': 0.25,
               'as39st': 0.25,
               'as39t': 0.25}
    for rad in R0m_map.keys():
        if cfile.startswith(rad):
            R0_m = R0m_map[rad]

    coef_array_sz = siemens_cas
    # allegra is slightly different
    if cfile.startswith('allegra'):
        coef_array_sz = 15

    txt_var_map = create_txt_var_map(coef_array_sz)

    coef_file_parse(cfile, txt_var_map)

    return Coeffs(
        txt_var_map['alpha_y'],
        txt_var_map['alpha_z'],
        txt_var_map['alpha_x'],
        txt_var_map['beta_y'],
        txt_var_map['beta_x'],
        txt_var_map['beta_z'],
        R0_m)


def get_ge_coef(cfile):
    ''' Parse the GE .coef file.
    '''
    # R0_m has never been defined in gradunwarp for this function
    # This function would raise a NameError if it were ever called, so
    # let's provide a meaningful runtime error.
    raise RuntimeError(
        "R0_m has never been defined in gradunwarp for this function. "
        "If you know how to determine it, please contact the developers."
    )

    txt_var_map = create_txt_var_map(ge_cas)

    coef_file_parse(cfile, txt_var_map)

    return Coeffs(
        txt_var_map['alpha_y'],
        txt_var_map['alpha_z'],
        txt_var_map['alpha_x'],
        txt_var_map['beta_y'],
        txt_var_map['beta_x'],
        txt_var_map['beta_z'],
        R0_m)  # noqa: F821


def grad_file_parse(gfile, txt_var_map):
    xmax = 0
    ymax = 0
    with open(gfile, 'r') as gf:
        for line in gf:
            re_search = re.search(r"(?P<no>\d+)[\s]+(?P<aorb>[AB])[\s]*\(\s*(?P<x>\d+),\s*(?P<y>\d+)\)\s+(?P<spectrum>[\-]?\d+\.\d+)\s+(?P<axis>[xyz])", line)
            if re_search:
                re_res = re_search.groupdict()
                alphabeta = 'alpha' if re_res['aorb'] == 'A' else 'beta'
                x, y = int(re_res['x']),int(re_res['y'])
                field = "%s_%s"%(alphabeta, re_res['axis'])
                txt_var_map[field][x, y] = float(re_res['spectrum'])
                xmax, ymax = max(x, xmax), max(y, ymax)
            else:
                re_search = re.search(r"(?P<R0>\d+\.\d+) m = R0", line)
                if re_search:
                    R0_m = float(re_search.group('R0'))
    return R0_m, (xmax, ymax)

def create_txt_var_map(coef_array_sz):
    txt_var_map = {}
    for ab in ['alpha', 'beta']:
        for axis in 'xyz':
            txt_var_map['%s_%s'%(ab,axis)] = np.zeros((coef_array_sz,)*2)
    return txt_var_map

def get_siemens_grad(gfile):
    ''' Parse the siemens .grad file
    '''
    # allegra is slightly different
    coef_array_sz = 15 if gfile.startswith('coef_AC44') else siemens_cas

    txt_var_map = create_txt_var_map(coef_array_sz)

    R0_m, max_ind = grad_file_parse(gfile, txt_var_map)
    ind = max(max_ind) + 1

    return Coeffs(
        txt_var_map['alpha_x'][:ind, :ind],
        txt_var_map['alpha_y'][:ind, :ind],
        txt_var_map['alpha_z'][:ind, :ind],
        txt_var_map['beta_x'][:ind, :ind],
        txt_var_map['beta_y'][:ind, :ind],
        txt_var_map['beta_z'],
        R0_m)
