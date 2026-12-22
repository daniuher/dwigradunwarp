'''
This piece of code was taken from Daan Christiaens implementation of mrtrix3-pyio.
https://github.com/dchristiaens/mrtrix3-pyio

All credit belongs there.

Load and save images in MRtrix format.

Copyright (c) 2017 - Daan Christiaens (daan.christiaens@gmail.com)
'''

import copy
import gzip
import os
import numpy as np


_dtdict = {
    'Int8': '|i1', 'UInt8': '|u1',
    'Int16': '=i2', 'UInt16': '=u2', 'Int16LE': '<i2', 'UInt16LE': '<u2', 'Int16BE': '>i2', 'UInt16BE': '>u2',
    'Int32': '=i4', 'UInt32': '=u4', 'Int32LE': '<i4', 'UInt32LE': '<u4', 'Int32BE': '>i4', 'UInt32BE': '>u4',
    'Int64': '=i8', 'UInt64': '=u8', 'Int64LE': '<i8', 'UInt64LE': '<u8', 'Int64BE': '>i8', 'UInt64BE': '>u8',
    'Float32': '=f4', 'Float32LE': '<f4', 'Float32BE': '>f4',
    'Float64': '=f8', 'Float64LE': '<f8', 'Float64BE': '>f8',
    'CFloat32': '=c8', 'CFloat32LE': '<c8', 'CFloat32BE': '<c8',
    'CFloat64': '=c16', 'CFloat64LE': '<c16', 'CFloat64BE': '>c16',
}
_dtdict_inv = {v: k for k, v in _dtdict.items()}


def _parse_vox_value(val):
    s = str(val).strip()
    if s == '?':
        return float('nan')
    return float(s)


def _dtype_to_mrtrix_str(dtype):
    dt = np.dtype(dtype)
    key = dt.str
    if key in _dtdict_inv:
        return _dtdict_inv[key]
    desc = dt.descr[0][1]
    if desc in _dtdict_inv:
        return _dtdict_inv[desc]
    raise TypeError(f'Unsupported MRtrix datatype: {dt}')


def _normalize_layout(layout, ndim):
    entries = tuple(str(x).strip() for x in layout)
    if len(entries) != ndim:
        raise ValueError(f'Layout {entries!r} does not match image ndim={ndim}.')
    prios = []
    for entry in entries:
        if len(entry) < 2 or entry[0] not in ('+', '-'):
            raise ValueError(f'Invalid MRtrix layout entry: {entry!r}')
        prios.append(int(entry[1:]))
    if sorted(prios) != list(range(ndim)):
        raise ValueError(f'Layout priorities must be a permutation of 0..{ndim - 1}, got {entries!r}')
    return entries


class Image(object):
    '''
    Lightweight wrapper class that stores MRtrix images in numpy ndarray objects.

    Class attributes:
      data:        np.ndarray that stores the image data with its datatype and shape
      vox:         image voxel size
      transform:   image transformation matrix (unit direction cosines + translation)
      grad:        image gradient table (dw_scheme)
      comments:    header comments
      file_layout: header layout tuple (e.g. ('-0', '+1', '+2', '+3'))
      file_shape:  header dim tuple (available even when loaded with header_only=True)

    The class also exposes these data attributes:
      shape, ndim, dtype, size, strides, nbytes
    '''

    def __init__(self, data=None, vox=(),
                 transform=None,
                 grad=None, comments=None,
                 labels=None, units=None,
                 layout=None):
        self.data = data
        self.vox = vox
        self.transform = np.eye(4, dtype=np.float64) if transform is None else np.array(transform, dtype=np.float64, copy=True)
        self.grad = None if grad is None else np.asarray(grad, dtype=np.float64)
        self.comments = list(comments) if comments is not None else []
        self.labels = labels
        self.units = units
        self.scaling = None
        self.file_layout = tuple(layout) if layout is not None else None
        self.file_shape = None if data is None else tuple(np.asarray(data).shape)

    _array_attr = ('shape', 'ndim', 'dtype', 'size', 'strides', 'nbytes')

    def __getattr__(self, attribute):
        if attribute in self._array_attr:
            if self.data is None:
                raise AttributeError('Image data not set.')
            return getattr(self.data, attribute)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{attribute}'")

    def __copy__(self):
        return Image(
            None if self.data is None else self.data.copy(),
            self.vox,
            self.transform.copy(),
            None if self.grad is None else self.grad.copy(),
            copy.copy(self.comments),
            copy.copy(self.labels),
            copy.copy(self.units),
            layout=self.file_layout,
        )

    def copy(self):
        ''' Copy image in memory. '''
        return self.__copy__()

    @classmethod
    def empty_as(cls, hdr):
        ''' Create empty image based off the header of another image. '''
        img = cls(None, hdr.vox, hdr.transform, hdr.grad, hdr.comments, hdr.labels, hdr.units, layout=hdr.file_layout)
        img.file_shape = hdr.file_shape
        return img

    @property
    def vox(self):
        ''' Image voxel size. '''
        if self.data is None:
            return self._vox
        else:
            n = min(len(self._vox), self.ndim)
            return self._vox[:n] + (self.ndim - n) * (1.,)

    @vox.setter
    def vox(self, v):
        ''' Set voxel size. '''
        self._vox = tuple(_parse_vox_value(x) for x in v)

    @property
    def nvox(self):
        ''' Get number of voxels in the image. '''
        if self.data is None:
            return 0
        else:
            return int(np.prod(self.shape[:3]))

    def load(self, filename, header_only=False, memmap=False):
        ''' Load MRtrix .mif or .mif.gz file. '''
        filename = os.fspath(filename)
        lower = filename.lower()
        is_gz = False
        if lower.endswith('.mif'):
            ofun = open
        elif lower.endswith('.mif.gz'):
            ofun = gzip.open
            is_gz = True
        else:
            raise IOError('file extension not supported: ' + str(filename))

        if memmap:
            if is_gz:
                raise IOError('memory mapping of .mif.gz files is not supported')
            if header_only:
                raise IOError('memory mapping and header_only are mutually exclusive')

        # Reset header fields before parsing
        self.transform = np.eye(4, dtype=np.float64)
        self.grad = None
        self.comments = []
        self.labels = None
        self.units = None
        self.scaling = None
        self.file_layout = None
        self.file_shape = None

        imsize = None
        layout = None
        dtstr = None
        dt = None
        offset = 0
        grad_rows = []

        # read image header
        with ofun(filename, 'rt', encoding='latin-1') as f:
            tr_count = 0
            while True:
                raw_line = f.readline()
                if not raw_line:
                    raise IOError(f'Unexpected EOF before END marker in MRtrix header: {filename}')
                fl = raw_line.strip()
                if fl == 'END':
                    break
                if fl.startswith('dim:'):
                    imsize = tuple(map(int, fl.split(':', 1)[1].strip().split(',')))
                    self.file_shape = imsize
                elif fl.startswith('vox:'):
                    self.vox = fl.split(':', 1)[1].strip().split(',')
                elif fl.startswith('layout:'):
                    layout = [x.strip() for x in fl.split(':', 1)[1].strip().split(',')]
                    self.file_layout = tuple(layout)
                elif fl.startswith('datatype:'):
                    dtstr = fl.split(':', 1)[1].strip()
                    dt = np.dtype(_dtdict.get(dtstr, 'u1'))
                elif fl.startswith('file:'):
                    file_parts = fl.split(':', 1)[1].strip().split()
                    if not file_parts or file_parts[0] != '.':
                        raise IOError(f'External MRtrix data files are not supported: {fl}')
                    offset = int(file_parts[1]) if len(file_parts) > 1 else 0
                elif fl.startswith('transform:'):
                    if tr_count < 3:
                        self.transform[tr_count, :] = np.array(
                            fl.split(':', 1)[1].strip().split(','), dtype=np.float64
                        )
                        tr_count += 1
                elif fl.startswith('scaling:'):
                    scale_parts = [float(x) for x in fl.split(':', 1)[1].strip().split(',')]
                    if len(scale_parts) == 2:
                        self.scaling = (scale_parts[0], scale_parts[1])
                elif fl.startswith('labels:'):
                    self.labels = fl.split(':', 1)[1].strip()
                elif fl.startswith('units:'):
                    self.units = fl.split(':', 1)[1].strip()
                elif fl.startswith('comments:'):
                    self.comments.append(fl.split(':', 1)[1].strip())
                elif fl.startswith('dw_scheme:'):
                    gbrow = np.array(fl.split(':', 1)[1].strip().split(','), dtype=np.float64)
                    grad_rows.append(gbrow)

        if grad_rows:
            self.grad = np.vstack(grad_rows) if len(grad_rows) > 1 else grad_rows[0]

        if not header_only:
            if imsize is None or layout is None or dt is None:
                raise IOError(f'Incomplete MRtrix header in {filename}')
            # read image data
            with ofun(filename, 'rb') as f:
                if is_gz:
                    f.seek(offset, 0)
                    buf = bytearray(f.read())
                    image = np.frombuffer(buffer=buf, dtype=dt)
                elif memmap:
                    image = np.memmap(f, mode='r', dtype=dt, offset=offset)
                else:
                    f.seek(offset, 0)
                    image = np.fromfile(file=f, dtype=dt)
                if dtstr == 'Bit':
                    image = np.unpackbits(image)
                s, o = self._layout_to_strides(layout, imsize, dt)
                self.data = np.ndarray(shape=imsize, dtype=dt, buffer=image, strides=s, offset=o)
                if self.scaling is not None and not memmap:
                    scale_offset, scale_mult = self.scaling
                    if scale_offset != 0.0 or scale_mult != 1.0:
                        self.data = self.data.astype(np.float32) * scale_mult + scale_offset
        return self

    def save(self, filename, layout=None):
        ''' Save image to MRtrix .mif or .mif.gz file, preserving layout/strides when available. '''
        if self.data is None:
            raise RuntimeError('Image data not set.')
        filename = os.fspath(filename)
        lower = filename.lower()
        if lower.endswith('.mif'):
            ofun = open
        elif lower.endswith('.mif.gz'):
            ofun = gzip.open
        else:
            raise IOError('only .mif and .mif.gz file types supported for writing')

        raw_data = np.asarray(self.data)
        if raw_data.dtype == np.bool_:
            raw_data = raw_data.astype(np.uint8)
        data_shape = raw_data.shape
        ndim = raw_data.ndim

        # Resolve target layout: explicit > self.file_layout > Fortran (+0,+1,...)
        if layout is not None:
            target_layout = _normalize_layout(layout, ndim)
        elif self.file_layout is not None and len(self.file_layout) == ndim:
            target_layout = _normalize_layout(self.file_layout, ndim)
        else:
            target_layout = tuple('+' + str(i) for i in range(ndim))

        # Reorder and flip array bytes to match target_layout exactly:
        # In C-order, the last axis varies fastest (priority 0) and axis 0 slowest (priority ndim-1).
        arr = raw_data
        neg_axes = tuple(k for k, entry in enumerate(target_layout) if entry.startswith('-'))
        if neg_axes:
            arr = np.flip(arr, axis=neg_axes)
        perm = sorted(range(ndim), key=lambda k: int(target_layout[k][1:]), reverse=True)
        arr_ordered = np.ascontiguousarray(np.transpose(arr, perm))

        dt_name = _dtype_to_mrtrix_str(arr_ordered.dtype)

        lines = [
            'mrtrix image',
            'dim: ' + self._to_csv(data_shape),
            'vox: ' + self._to_csv(self.vox),
            'layout: ' + self._to_csv(target_layout, precision='%s'),
            'datatype: ' + dt_name,
        ]
        # Append 3x4 transform rows
        tr_block = self._to_csv2D(self.transform[:3], line_prefix='transform: ', postfix='\n').rstrip('\n')
        lines.append(tr_block)

        if self.labels is not None:
            if isinstance(self.labels, str):
                lines.append('labels: ' + self.labels)
            else:
                lines.append('labels: ' + self._to_csv(self.labels, precision='%s'))
        if self.units is not None:
            if isinstance(self.units, str):
                lines.append('units: ' + self.units)
            else:
                lines.append('units: ' + self._to_csv(self.units, precision='%s'))
        for comment in self.comments:
            lines.append('comments: ' + str(comment))
        if self.grad is not None:
            grad_2d = np.atleast_2d(np.asarray(self.grad, dtype=np.float64))
            grad_block = self._to_csv2D(grad_2d, line_prefix='dw_scheme: ', postfix='\n').rstrip('\n')
            lines.append(grad_block)

        prefix = ('\n'.join(lines) + '\n').encode('latin-1')
        base = len(prefix) + len(b'file: . \nEND\n')
        offset = base + len(str(base))
        while offset != base + len(str(offset)):
            offset = base + len(str(offset))
        header_bytes = prefix + f'file: . {offset}\nEND\n'.encode('latin-1')

        with ofun(filename, 'wb') as f:
            f.write(header_bytes)
            f.write(arr_ordered.tobytes(order='C'))
        return self

    def _layout_to_strides(self, layout, size, dtype):
        strides = [0 for _ in layout]
        stride, offset = int(dtype.itemsize), 0
        for dim in sorted(range(len(layout)), key=lambda k: int(layout[k][1:])):
            if layout[dim][0] == '-':
                strides[dim] = -stride
                offset += (size[dim] - 1) * stride
            else:
                strides[dim] = stride
            stride *= size[dim]
        return strides, offset

    @property
    def layout(self):
        ''' Data layout in output file.
        Currently, only positive strides are supported due to numpy limitations.
        '''
        return tuple('+' + str(s) for s in np.argsort(np.argsort(np.abs(self.strides))))

    def _to_csv(self, a, precision=None):
        if isinstance(precision, str):
            fmt = ','.join([precision] * len(a))
            return fmt % tuple(a)
        if precision is None:
            if isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating):
                precision = np.finfo(a.dtype).precision
            else:
                precision = 16
        elif not isinstance(precision, int) or precision < 0:
            raise ValueError('precision needs to be non-negative integer, got ' + str(precision))
        return ','.join(['%.' + str(precision) + 'g'] * len(a)) % tuple(a)

    def _to_csv2D(self, a, line_prefix='', postfix='\n', precision=None):
        if not isinstance(a, np.ndarray):
            a = np.asanyarray(a)
        if a.ndim != 2:
            raise ValueError('require 2D array, got array of shape ' + str(a.shape))
        if precision is None:
            if isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating):
                precision = np.finfo(a.dtype).precision
            else:
                precision = 16
        elif not isinstance(precision, int) or precision < 0:
            raise ValueError('precision needs to be non-negative integer, got ' + str(precision))
        fmt = [','.join(['%.' + str(precision) + 'g'] * a.shape[1])] * a.shape[0]
        fmt = line_prefix + (postfix + line_prefix).join(fmt)
        return fmt % tuple(a.ravel()) + postfix

    def __str__(self):
        out = 'mrtrix image:'
        if self.data is not None:
            out += '\n  dimensions: ' + self._to_csv(self.shape) + '\n'
            out += '  voxel size: ' + self._to_csv(self.vox) + '\n'
            out += '  datatype: ' + _dtype_to_mrtrix_str(self.dtype) + '\n'
            tx, ty, tz = str(self.transform[:3, :]).split('\n')
            out += '  transform: ' + tx + '\n'
            out += '             ' + ty + '\n'
            out += '             ' + tz
            if self.grad is not None:
                grad_2d = np.atleast_2d(self.grad)
                out += '\n  gradient table: {:d} x {:d}'.format(*grad_2d.shape)
        else:
            out += ' empty'
        return out

    def __iter__(self):
        self._pos = 0
        return self

    def __next__(self):
        if self._pos >= self.nvox:
            raise StopIteration
        out = self.data[self._pos % self.shape[0],
                        self._pos // self.shape[0] % self.shape[1],
                        self._pos // np.prod(self.shape[:2]) % self.shape[2]]
        self._pos += 1
        return out


def load_mrtrix(filename, **kwargs):
    ''' Load image in mrtrix format. '''
    img = Image()
    img.load(filename, **kwargs)
    return img


def save_mrtrix(filename, image):
    ''' Save image in mrtrix format. '''
    image.save(filename)
