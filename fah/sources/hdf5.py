"""Where the bytes of an HDF5 read sit in its file, so a remote file can fetch exactly those bytes up front."""

from __future__ import annotations

import itertools

import numpy as np


class Hdf5Ranges:
    """(offset, length) byte ranges of a dataset read, from the dataset's chunk index or its contiguous block.

    Reading an HDF5 file by HTTP range one block at a time is slow when the bytes a read needs are scattered: VIIRS
    L1B stores one chunk per scan, and a fire's window is a run of them per band, interleaved with other bands in the
    geolocation files. Knowing the exact ranges lets the reader fetch them all at once (RangeFile.prefetch)."""

    @staticmethod
    def of(ds, sel: tuple[slice, ...] | None = None) -> list[tuple[int, int]]:
        """Every stored piece of `ds` that `sel` (slices; the whole dataset when None) touches: the chunks it
        overlaps, or the span of a contiguous dataset. [] for compact or unwritten storage, or when this h5py / HDF5
        cannot say (the read then goes through plain block reads)."""
        shape = ds.shape
        sel = sel or tuple(slice(None) for _ in shape)
        bounds = [s.indices(n)[:2] for s, n in zip(sel, shape, strict=True)]
        if not shape or any(a >= b for a, b in bounds):
            return []
        try:
            if ds.chunks is None:
                offset = ds.id.get_offset()
                if offset is None:
                    return []
                first = int(np.ravel_multi_index([a for a, _ in bounds], shape))
                last = int(np.ravel_multi_index([b - 1 for _, b in bounds], shape))
                item = ds.dtype.itemsize
                return [(offset + first * item, (last - first + 1) * item)]
            out = []
            corners = itertools.product(*(range(a // c * c, b, c) for (a, b), c in zip(bounds, ds.chunks, strict=True)))
            for corner in corners:
                info = ds.id.get_chunk_info_by_coord(corner)
                if info.byte_offset is not None and info.size:
                    out.append((int(info.byte_offset), int(info.size)))
            return out
        except (AttributeError, RuntimeError, ValueError, TypeError):  # an h5py / HDF5 without chunk queries
            return []
