"""viirs: VIIRS L1B swath granules (TS-SatFire's VIIRS_Day / VIIRS_Night source), packed in one viirs.nc per fire."""

from __future__ import annotations

import logging
import multiprocessing
import re
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fah.channels.base import SharedDownloadChannel
from fah.core.context import RunContext
from fah.core.fire import Fire
from fah.core.geometry import BoundingBox, PixelWindow
from fah.core.result import FetchResult
from fah.core.secrets import Secrets
from fah.sources.earthdata import EarthdataClient, RangeFile
from fah.sources.hdf5 import Hdf5Ranges
from fah.sources.http import ParallelMap
from fah.storage.attrs import NetcdfAttrs
from fah.storage.viirs_file import ViirsFile

log = logging.getLogger(__name__)


class ViirsChannel(SharedDownloadChannel):
    """Every S-NPP, NOAA-20 and NOAA-21 granule over the region during the window, day and night, cropped on the swath
    itself (no regridding): I1-I5 at 375 m and M11 at 750 m as stored (scaled integers, quality flags, the I4 / I5
    brightness-temperature tables), with each pixel's latitude, longitude and sensor / solar zenith. Remote files are
    read by byte range (a fire's part of a 250 MB granule is a few MB); each granule is read once for every fire on
    it. Pixels beyond the region + MASK_PAD_KM are blanked. Granules that fail are counted in the manifest note and
    fetched again by a later pass or run, added to the fire's file; a fire is an error only when all of them fail."""

    name = "viirs"
    time_dependent = True
    required_files = frozenset({ViirsFile.NAME})
    GROUP_SIZE = 25
    # (satellite, LAADS product prefix, first day of data). Products <prefix>02IMG (I1-I5, 375 m), 03IMG (its
    # geolocation), 02MOD (M-bands, 750 m), 03MOD (its geolocation); the newest collection version of each.
    SATELLITES = (("SNPP", "VNP", "2012-01-19"), ("NOAA20", "VJ1", "2018-01-05"), ("NOAA21", "VJ2", "2023-02-10"))
    PRODUCTS = ("02IMG", "03IMG", "02MOD", "03MOD")
    I_BANDS = ("I01", "I02", "I03", "I04", "I05")  # with their _quality_flags, _uncert_index, LUTs
    M_BANDS = ("M11",)
    GEOLOCATION = ("latitude", "longitude", "sensor_zenith", "solar_zenith")
    MASK_PAD_KM = 2.0  # pixels up to this far outside the region are kept (edge resampling); beyond: fill
    POOL = "process"  # h5py serialises reads within a process: granules go to worker processes
    WORKERS = 12  # granules in flight: mostly waiting on the network (~2 s CPU per granule)
    PREFETCH_THREADS = 8  # range requests in flight per worker (requests pools 10 connections per host)
    SCOUT_STRIDE = 4  # scans: the geolocation is first read for every 4th scan (~48 km apart along track)...
    SCOUT_PAD_KM = 50.0  # ...and in full around those passing within this of a fire's region (2 scans: ~36 km)
    FAILED = re.compile(r"\d+ granule\(s\) failed")  # how the note of a fire with granules missing begins
    BLOCK = 256 << 10  # block reads left after the prefetch (chunk-index nodes, headers): small, they are scattered

    def check_ready(self) -> None:
        EarthdataClient.token()
        self.require_module("h5py", "viirs reads HDF5 granules: pip install h5py")

    def incomplete(self, note: str) -> bool:
        return bool(self.FAILED.match(note))

    @classmethod
    def granules(cls, session: requests.Session, fire: Fire) -> dict[tuple[str, str, str], dict]:
        """Swath granules over the region during the window: {(sat, 'A2018314', '2048'): {'sat', 'daynight', 'start',
        '02IMG': url, '03IMG': url, '02MOD': url, '03MOD': url}}, only those with I-bands and their geolocation."""
        earthdata = EarthdataClient(session)
        t0, t1 = fire.span()
        out: dict[tuple, dict] = {}
        for sat, prefix, first in cls.SATELLITES:
            if t1 < pd.Timestamp(first, tz="UTC"):
                continue
            for prod in cls.PRODUCTS:
                for g in earthdata.granules(prefix + prod, t0, t1, fire.region()):
                    _, a, hhmm, _ = EarthdataClient.granule_parts(g["url"])
                    e = out.setdefault((sat, a, hhmm), {"sat": sat})
                    e[prod] = g["url"]
                    if prod == "02IMG":
                        e["daynight"], e["start"] = g["daynight"], g["start"]
        return {k: e for k, e in out.items() if "02IMG" in e and "03IMG" in e}

    def fetch(self, fires: list[Fire], ctx: RunContext) -> Iterator[FetchResult]:
        workers = max(1, min(ctx.threads, self.WORKERS))
        t_start, saving = time.time(), 0.0

        def pool(n: int):
            if self.POOL == "process":  # spawn: forking a process that runs threads can deadlock
                return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"))
            return ThreadPoolExecutor(n)

        def look(f: Fire) -> tuple:
            try:
                grans = self.granules(ctx.session, f)
                return f, grans, ctx.prior(f.fire_id) if grans else None, None
            except Exception as ex:  # noqa: BLE001  (this fire is an error; the others go on)
                return f, None, None, Secrets.redact(f"CMR: {type(ex).__name__}: {ex}")

        def result(f: Fire) -> FetchResult:
            fid, bad = f.fire_id, failed[f.fire_id]
            if files[fid].groups:
                files[fid].finish(f.region(), self.MASK_PAD_KM)
            status = "ok" if files[fid].groups else ("error" if bad else "empty")
            return FetchResult(f, status, tuple(srcs[fid]), f"{len(bad)} granule(s) failed: {bad[0]}" if bad else "")

        for group in self.groups(fires, self.GROUP_SIZE):
            if ctx.expired():
                return
            need: dict[tuple, tuple[dict, list[Fire]]] = {}
            left, files, srcs, failed = {}, {}, {}, {}
            with ThreadPoolExecutor(8) as ex:
                for f, grans, prior, err in ex.map(look, group):
                    if err or not grans:
                        yield FetchResult(f, "error" if err else "empty", (), err or "")
                        continue
                    fid = f.fire_id
                    files[fid], failed[fid] = ViirsFile(ctx.stage_path(fid), fid), []
                    grans, srcs[fid] = self._resume(ctx, files[fid], prior, grans)
                    left[fid] = len(grans)
                    if not grans:
                        yield result(f)
                    for k, e in grans.items():
                        need.setdefault(k, (e, []))[1].append(f)
            jobs = [
                (k, e, [(f.fire_id, f.region()) for f in fs])
                for k, (e, fs) in sorted(need.items(), key=lambda kv: (str(kv[1][0].get("start")), kv[0]))
            ]
            if jobs:
                log.info(f"  viirs: {len(jobs)} granules for {len(left)} fires")
            stopped, got = False, 0
            with pool(workers) as ex:
                for key, crops, nbytes, err in ParallelMap.windowed(ex, self.read_granule, jobs, 2 * workers):
                    got += nbytes
                    e, fs = need[key]
                    by_id = {f.fire_id: f for f in fs}
                    t_save = time.time()
                    for fid, crop in crops.items():
                        ctx.stage(fid)
                        files[fid].add_granule(
                            key,
                            e,
                            crop,
                            by_id[fid].region().buffered(self.MASK_PAD_KM),
                            " | ".join(e[p] for p in self.PRODUCTS if p in e),
                        )
                        srcs[fid].append(e["02IMG"])
                    saving += time.time() - t_save
                    for f in fs:
                        fid = f.fire_id
                        if err:
                            failed[fid].append(err)
                        left[fid] -= 1
                        if left[fid] == 0:
                            yield result(f)
                    if ctx.expired():
                        stopped = True
                        break
            if jobs:
                log.info(
                    f"  viirs: {got / 1e9:.2f} GB read in {(time.time() - t_start) / 60:.0f} min so far "
                    f"({saving / 60:.0f} min of it writing)"
                )
            if stopped:
                for fid, n in left.items():
                    if n > 0:
                        ctx.drop_stage(fid)
                return

    @staticmethod
    def _resume(ctx: RunContext, file: ViirsFile, prior: Path | None, grans: dict) -> tuple[dict, list[str]]:
        """(granules still to fetch, source URLs already in the file) of a fire whose viirs.nc in the repo, `prior`,
        lacks some: what it holds is taken over. Everything is fetched when there is none or it cannot be read."""
        if prior is None:
            return grans, []
        ctx.stage(file.fire_id)
        try:
            have = file.absorb(prior)
        except Exception as ex:  # noqa: BLE001  (a damaged or older file: fetched whole)
            log.warning(f"warning: {file.fire_id}: its viirs.nc cannot be taken over ({ex}): fetching all of it")
            file.part.unlink(missing_ok=True)
            return grans, []
        return {k: e for k, e in grans.items() if file.group_name(k, e) not in have}, list(have.values())

    @classmethod
    def read_granule(cls, job: tuple) -> tuple:
        """One granule for every fire on it (runs in a worker process). job = (key, entry, [(fire_id, region)]).
        -> (key, {fire_id: crop}, bytes downloaded, error or None). The fire windows come from the 750 m geolocation
        (a quarter of the 375 m one); I-band windows follow from them (PixelWindow.m_to_i).

        Each product is opened once. Every chunk the windows touch is looked up in the files' chunk indexes and
        fetched up front, in parallel, before h5py reads it from memory (L1B stores a chunk per scan, so a window is a
        run of chunks per band, often interleaved with other bands): far fewer bytes and round trips than reading
        block by block."""
        import h5py

        key, e, fires = job
        session = requests.Session()
        session.headers["User-Agent"] = RunContext.USER_AGENT
        earthdata = EarthdataClient(session)
        opened: list = []
        handles: dict[str, tuple] = {}

        def remote(prod: str):
            return earthdata.open_remote(e[prod], EarthdataClient.token(), block=cls.BLOCK)

        try:
            prods = [p for p in cls.PRODUCTS if p in e]
            with ThreadPoolExecutor(len(prods)) as ex:  # signed URLs and first blocks of all four files at once
                fos = dict(zip(prods, ex.map(remote, prods), strict=True))
            opened += fos.values()
            with ExitStack() as stack:

                def h5(prod: str) -> tuple:  # (h5py.File, remote file), opened once per granule
                    if prod not in handles:
                        handles[prod] = (stack.enter_context(h5py.File(fos[prod], "r")), fos[prod])
                    return handles[prod]

                has_m = "02MOD" in e and "03MOD" in e
                g, g_fo = h5("03MOD" if has_m else "03IMG")
                gl = g["geolocation_data"]
                lat, lon = cls._geolocation(gl, g_fo, [BoundingBox(*box) for _, box in fires])
                wins = {
                    fid: w
                    for fid, box in fires
                    if (w := PixelWindow.of_points(lat, lon, BoundingBox(*box))) is not None
                }
                crops: dict[str, dict] = {}
                if wins:
                    (fi, fi_fo), (gi, gi_fo) = h5("02IMG"), h5("03IMG")
                    obs_i, geo_i = fi["observation_data"], gi["geolocation_data"]
                    i_shape = geo_i["latitude"].shape
                    plan = {}
                    for fid, w in wins.items():
                        m_win = w.grown(1, lat.shape) if has_m else None
                        plan[fid] = (m_win, m_win.m_to_i(i_shape) if has_m else w.grown(2, i_shape))
                    i_wins = [iw for _, iw in plan.values()]
                    wants = [
                        (fi_fo, cls._ranges(obs_i, cls.I_BANDS, i_shape, i_wins)),
                        (gi_fo, cls._ranges(geo_i, cls.GEOLOCATION, i_shape, i_wins)),
                    ]
                    if has_m:
                        fm, fm_fo = h5("02MOD")
                        obs_m, m_wins = fm["observation_data"], [mw for mw, _ in plan.values()]
                        wants += [
                            (fm_fo, cls._ranges(obs_m, cls.M_BANDS, lat.shape, m_wins)),
                            (g_fo, cls._ranges(gl, cls.GEOLOCATION, lat.shape, m_wins)),
                        ]
                    RangeFile.prefetch_all(wants, cls.PREFETCH_THREADS)
                    glob = NetcdfAttrs.clean(fi.attrs)
                    luts_i: dict = {}
                    luts_m: dict = {}
                    for fid, (m_win, i_win) in plan.items():
                        crops[fid] = {
                            "i_win": i_win,
                            "m_win": m_win,
                            "glob": glob,
                            "m": {},
                            "i": {
                                **cls._window_of(geo_i, cls.GEOLOCATION, i_shape, i_win, {}),
                                **cls._window_of(obs_i, cls.I_BANDS, i_shape, i_win, luts_i),
                            },
                        }
                        if has_m:
                            geo = cls._window_of(gl, cls.GEOLOCATION, lat.shape, m_win, {})
                            crops[fid]["m"] = {
                                **{f"m_{k}": v for k, v in geo.items()},
                                **cls._window_of(obs_m, cls.M_BANDS, lat.shape, m_win, luts_m),
                            }
            return key, crops, sum(getattr(f, "fetched", 0) for f in opened), None
        except Exception as ex:  # noqa: BLE001  (reported per granule; the pool must not stop)
            return (
                key,
                {},
                sum(getattr(f, "fetched", 0) for f in opened),
                Secrets.redact(f"{e.get('02IMG')}: {type(ex).__name__}: {ex}")[:400],
            )
        finally:
            for f in opened:
                f.close()

    @classmethod
    def _geolocation(cls, gl, fo, boxes: list[BoundingBox]) -> tuple[np.ndarray, np.ndarray]:
        """(lat, lon) of the swath, read where the fires can be and NaN (in no box) elsewhere: every SCOUT_STRIDE-th
        scan (and the last) first, then every scan within SCOUT_STRIDE / 2 of a scouted one passing within
        SCOUT_PAD_KM of a region. Scans are ~12 km apart along track, so a scan holding a region pixel is at most
        SCOUT_STRIDE / 2 scans from a scouted one, whose nearest pixels are then well within SCOUT_PAD_KM of the
        region: every region pixel is read, and the windows are those of the whole swath, from about a third of
        its bytes. Without a chunk per scan (or with few scans) the whole swath is read."""
        lat_ds, lon_ds = gl["latitude"], gl["longitude"]
        rows = lat_ds.shape[0]
        per = lat_ds.chunks[0] if lat_ds.chunks else rows  # rows per scan: one chunk per scan in L1B
        n = -(-rows // per)
        lat, lon = np.full(lat_ds.shape, np.nan, lat_ds.dtype), np.full(lon_ds.shape, np.nan, lon_ds.dtype)

        def read(scans: list[int]) -> None:
            runs = []  # consecutive scans as row runs, each read in one call
            for s in scans:
                if runs and runs[-1][1] == s * per:
                    runs[-1][1] = min((s + 1) * per, rows)
                else:
                    runs.append([s * per, min((s + 1) * per, rows)])
            sels = [(slice(a, b), slice(None)) for a, b in runs]
            RangeFile.prefetch_all([(fo, [r for sel in sels for d in (lat_ds, lon_ds) for r in Hdf5Ranges.of(d, sel)])],
                                   cls.PREFETCH_THREADS)  # fmt: skip
            for sel in sels:
                lat[sel], lon[sel] = lat_ds[sel], lon_ds[sel]

        if n <= 2 * cls.SCOUT_STRIDE:
            read(list(range(n)))
            return lat, lon
        scout = sorted({*range(0, n, cls.SCOUT_STRIDE), n - 1})
        read(scout)
        near = [b.buffered(cls.SCOUT_PAD_KM) for b in boxes]
        hits = [s for s in scout if any(b.contains(lat[s * per : (s + 1) * per], lon[s * per : (s + 1) * per]).any()
                                        for b in near)]  # fmt: skip
        k = cls.SCOUT_STRIDE // 2
        read(sorted({t for s in hits for t in range(max(s - k, 0), min(s + k + 1, n))} - set(scout)))
        return lat, lon

    @staticmethod
    def _datasets(group, prefixes: tuple[str, ...], shape: tuple[int, int]) -> list[tuple[str, object, bool]]:
        """[(name, dataset, windowed)]: every numeric dataset whose name starts with one of prefixes, windowed when
        it is 2-D of `shape`, whole when 1-D (look-up tables); others are left out."""
        import h5py

        out = []
        for name in group:  # names first: datasets that do not match are never opened (each costs a header read)
            if not name.startswith(prefixes):
                continue
            ds = group[name]
            if not isinstance(ds, h5py.Dataset) or ds.dtype.kind not in "iuf":
                continue
            if ds.shape == tuple(shape):
                out.append((name, ds, True))
            elif ds.ndim == 1:
                out.append((name, ds, False))
        return out

    @classmethod
    def _ranges(cls, group, prefixes: tuple[str, ...], shape: tuple[int, int], wins: list[PixelWindow]) -> list:
        """The byte ranges _window_of reads from group for these windows."""
        out: list[tuple[int, int]] = []
        for _, ds, windowed in cls._datasets(group, prefixes, shape):
            for w in wins if windowed else [None]:
                out += Hdf5Ranges.of(ds, w.slices() if w else None)
        return out

    @classmethod
    def _window_of(cls, group, prefixes: tuple[str, ...], shape: tuple[int, int], win: PixelWindow, luts: dict) -> dict:
        """{name: (array, attrs)}: the window of every 2-D dataset of `shape` whose name starts with one of prefixes,
        and every 1-D numeric dataset with such a name (look-up tables) whole, read once per granule."""
        rows, cols = win.slices()
        out = {}
        for name, ds, windowed in cls._datasets(group, prefixes, shape):
            if windowed:
                out[name] = (ds[rows, cols], NetcdfAttrs.portable(ds.attrs))
            else:
                if name not in luts:
                    luts[name] = (ds[:], NetcdfAttrs.portable(ds.attrs))
                out[name] = luts[name]
        return out
