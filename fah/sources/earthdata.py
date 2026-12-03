"""NASA Earthdata: granule search in the Common Metadata Repository, the Earthdata Login token, byte-range reads of
remote HDF5 / netCDF4 files and whole-file downloads.

Earthdata Cloud answers a file request with a redirect to a signed S3 URL (valid about an hour). The token goes
only to NASA hosts, never to the S3 URL, and never into a manifest (Secrets.redact). Free token:
https://urs.earthdata.nasa.gov > Generate Token (valid 60 days)."""

from __future__ import annotations

import bisect
import io
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests

from fah.core.clock import Utc
from fah.core.errors import ChannelUnavailable
from fah.core.geometry import BoundingBox
from fah.core.secrets import Secrets


class EarthdataClient:
    """CMR search (no login needed) and authenticated reads (LAADS DAAC, LP DAAC)."""

    CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
    TOKEN_ENV = "EARTHDATA_TOKEN"
    TOKEN_HELP = (
        "Set EARTHDATA_TOKEN: a free Earthdata Login token from https://urs.earthdata.nasa.gov "
        "(Generate Token). On Kaggle add it under Add-ons > Secrets."
    )
    NASA_HOSTS = (".earthdata.nasa.gov", ".earthdatacloud.nasa.gov", ".eosdis.nasa.gov")
    OLD_HOST = "ladsweb.modaps.eosdis.nasa.gov"  # LAADS's former archive: answers a token with the login page
    OLD_HOST_CLOUD = ("s3://prod-lads/", "https://data.laadsdaac.earthdatacloud.nasa.gov/prod-lads/")

    def __init__(self, session: requests.Session) -> None:
        self.session = session

    # ------------------------------------------------------------------------------------- login

    @classmethod
    def token(cls, required: bool = True) -> str | None:
        """The Earthdata Login bearer token from the environment, .env or ~/.config/wildfire/env."""
        v = Secrets.lookup(cls.TOKEN_ENV)
        if not v and required:
            raise ChannelUnavailable(cls.TOKEN_HELP)
        return v

    @classmethod
    def is_nasa(cls, url: str) -> bool:
        return urlparse(url).netloc.endswith(cls.NASA_HOSTS)

    # ------------------------------------------------------------------------------------- granule names

    @staticmethod
    def granule_parts(url: str) -> tuple[str, str, str, str]:
        """('VNP02IMG', 'A2018314', '2048', '002') from a granule file name; tiles give ('VNP13A1', 'A2018305',
        'h08v05', '002'). The first three identify the observation, the fourth is the collection version."""
        p = Path(urlparse(url).path).name.split(".")
        return p[0], p[1], p[2], p[3]

    @classmethod
    def granule_day(cls, url: str) -> pd.Timestamp:
        """The A<YYYY><DDD> date of a granule (UTC midnight)."""
        a = cls.granule_parts(url)[1]
        return pd.Timestamp(f"{a[1:5]}-01-01", tz="UTC") + pd.Timedelta(days=int(a[5:8]) - 1)

    @classmethod
    def newest_versions(cls, granules: list[dict]) -> list[dict]:
        """One granule per observation (product, date, time or tile): the newest collection version."""
        best: dict[tuple, dict] = {}
        for g in granules:
            p = cls.granule_parts(g["url"])
            if p[:3] not in best or cls._version_key(p[3]) > cls._version_key(cls.granule_parts(best[p[:3]]["url"])[3]):
                best[p[:3]] = g
        return sorted(best.values(), key=lambda g: (str(g["start"]), g["name"]))

    @staticmethod
    def _version_key(v: str) -> tuple:
        return tuple(int(x) if x.isdigit() else x for x in re.findall(r"\d+|[A-Za-z]+", v))

    # ------------------------------------------------------------------------------------- search

    @classmethod
    def data_url(cls, related: Iterable[dict]) -> str | None:
        """The download link of a CMR record. Some VIIRS records (geolocation of 2024-07-29 to 08-01) still list only
        OLD_HOST; the file's s3:// link names its copy in Earthdata Cloud, which is used instead."""
        urls = [x["URL"] for x in related if x.get("Type") == "GET DATA" and x["URL"].startswith("https://")]
        current = [u for u in urls if urlparse(u).netloc != cls.OLD_HOST]
        bucket, cloud = cls.OLD_HOST_CLOUD
        s3 = [cloud + x["URL"].removeprefix(bucket) for x in related if x.get("URL", "").startswith(bucket)]
        return next(iter(current or (urls and s3) or urls), None)

    def granules(
        self, short_name: str, t0: object, t1: object, box: BoundingBox, page_size: int = 500, tries: int = 5
    ) -> list[dict]:
        """Granules of a collection overlapping [t0, t1] and the box, newest collection version only:
        [{'url', 'name', 'start', 'end', 'daynight'}] in time order."""
        params = {
            "short_name": short_name,
            "temporal": f"{Utc.iso_seconds(t0)},{Utc.iso_seconds(t1)}",
            "page_size": page_size,
            "bounding_box": ",".join(f"{v:.5f}" for v in box),
        }
        out, after = [], None
        while True:
            hdr = {"CMR-Search-After": after} if after else {}
            for attempt in range(tries):
                try:
                    r = self.session.get(self.CMR, params=params, headers=hdr, timeout=120)
                    if r.status_code == 200:
                        break
                    err = f"HTTP {r.status_code}: {r.text[:200]}"
                except Exception as ex:  # noqa: BLE001  (network)
                    err = f"{type(ex).__name__}: {str(ex)[:150]}"
                if attempt == tries - 1:
                    raise RuntimeError(f"CMR {short_name}: {err}")
                time.sleep(3 * 2**attempt)
            items = r.json().get("items", [])
            for it in items:
                u = it["umm"]
                url = self.data_url(u.get("RelatedUrls", []))
                if not url:
                    continue
                te = (u.get("TemporalExtent") or {}).get("RangeDateTime") or {}
                name, daynight = Path(urlparse(url).path).name, (u.get("DataGranule") or {}).get("DayNightFlag", "")
                start, end = te.get("BeginningDateTime"), te.get("EndingDateTime")
                out.append({"url": url, "name": name, "start": start, "end": end, "daynight": daynight})
            after = r.headers.get("CMR-Search-After")
            if not after or len(items) < page_size:
                break
        return self.newest_versions(out)

    # ------------------------------------------------------------------------------------- reads

    def open_remote(self, url: str, token: str | None = None, **options) -> RangeFile:
        """A file-like object h5py can read, fetched by byte range (options: RangeFile's block, cache_blocks...)."""
        return RangeFile(self.session, url, token, **options)

    def download(self, url: str, dst: Path, token: str | None = None, tries: int = 5, timeout: float = 600) -> Path:
        """A whole file (for formats h5py cannot read, such as HDF4). The token goes to NASA hosts only: requests
        drops the Authorization header when a redirect leaves the host."""
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        hdr = {"Authorization": f"Bearer {token}"} if token and self.is_nasa(url) else {}
        for attempt in range(tries):
            try:
                with self.session.get(url, headers=hdr, stream=True, timeout=timeout) as r:
                    if "urs.earthdata.nasa.gov" in urlparse(r.url).netloc:
                        raise PermissionError(f"Earthdata Login refused the request for {url}. {self.TOKEN_HELP}")
                    if r.status_code in (401, 403):
                        raise PermissionError(f"HTTP {r.status_code} for {url}. {self.TOKEN_HELP}")
                    r.raise_for_status()
                    tmp = dst.with_suffix(dst.suffix + ".part")
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_content(1 << 22):
                            fh.write(chunk)
                    tmp.replace(dst)
                    return dst
            except PermissionError:
                raise
            except (requests.RequestException, OSError) as ex:
                if attempt == tries - 1:
                    raise RuntimeError(f"{url}: {type(ex).__name__}: {str(ex)[:150]}") from ex
                time.sleep(5 * 2**attempt)
        raise AssertionError("unreachable")


class RangeFile(io.RawIOBase):
    """A remote file read by HTTP byte ranges, for h5py.File(RangeFile(...), "r").

    The first request follows the redirects by hand: the token goes to NASA hosts only, and the final URL (a signed
    S3 URL on Earthdata Cloud) is kept for every later range. Reads go through an LRU cache of `block`-byte blocks;
    a read longer than two blocks is fetched in one request. A signed URL that has expired (403) is resolved again
    once. `fetched` counts the bytes downloaded, `requests` the range requests.

    prefetch() fetches known byte ranges (Hdf5Ranges: the chunks a read will touch) in parallel, nearby ones merged,
    and later reads inside them are served from memory, so a read costs its own bytes instead of whole blocks."""

    MERGE_GAP = 64 << 10  # ranges this close are fetched as one: a request costs more than this many bytes
    MAX_SPAN = 8 << 20  # merged ranges are cut at about this size, so one long run is fetched in parallel

    def __init__(
        self,
        session: requests.Session,
        url: str,
        token: str | None = None,
        block: int = 4 << 20,
        cache_blocks: int = 48,
        timeout: float = 180,
        tries: int = 5,
    ) -> None:
        super().__init__()
        self.session, self.url, self.token = session, url, token
        self.block, self.cache_blocks, self.timeout, self.tries = block, cache_blocks, timeout, tries
        self.pos, self.fetched, self.requests = 0, 0, 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._starts: list[int] = []  # prefetched segments, sorted by start
        self._segments: list[bytes] = []
        self._lock = threading.Lock()  # prefetch threads share the counters...
        self._renewing = threading.Lock()  # ...and the signed URL (its own lock: _resolve counts under _lock)
        self._resolve()

    def _resolve(self) -> None:
        """_follow(), retried on network errors, 429 and 5xx (the service that signs the links answers some 502s)."""
        for attempt in range(self.tries):
            try:
                return self._follow()
            except PermissionError:
                raise
            except (OSError, ValueError) as ex:  # requests' errors are OSError / ValueError
                if attempt == self.tries - 1:
                    raise RuntimeError(f"{self.url}: {self._brief(ex)} after {self.tries} tries") from None
            time.sleep(3 * 2**attempt)

    @staticmethod
    def _brief(ex: Exception) -> str:
        """An error in few words, without any URL's query (a signed link's is a credential)."""
        return f"{type(ex).__name__}: {re.sub(r'[?][^ ]*', '', str(ex))[:120]}"

    def _follow(self) -> None:
        """Follow the redirects to the final (signed) URL; its answer brings the first block, which holds the HDF5
        superblock and root group, so opening the file costs no extra round trip."""
        url = self.url
        for _ in range(8):
            hdr = {"Range": f"bytes=0-{self.block - 1}"}
            if self.token and EarthdataClient.is_nasa(url):
                hdr["Authorization"] = f"Bearer {self.token}"
            r = self.session.get(url, headers=hdr, allow_redirects=False, stream=True, timeout=self.timeout)
            if r.status_code == 206:
                first = r.content
                with self._lock:
                    self.fetched += len(first)
                    self.requests += 1
                    self._cache[0] = first
            r.close()
            if r.status_code in (301, 302, 303, 307, 308):
                nxt = urljoin(url, r.headers["Location"])
                if "urs.earthdata.nasa.gov" in urlparse(nxt).netloc:
                    raise PermissionError(
                        f"Earthdata Login refused the request for {self.url}: "
                        f"EARTHDATA_TOKEN is missing, expired or not valid. {EarthdataClient.TOKEN_HELP}"
                    )
                url = nxt
                continue
            if r.status_code == 206:
                self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
            elif r.status_code == 200:
                self.size = int(r.headers["Content-Length"])
            elif r.status_code in (401, 403):
                raise PermissionError(f"HTTP {r.status_code} for {self.url}: {EarthdataClient.TOKEN_HELP}")
            elif r.status_code == 429 or r.status_code >= 500:
                raise ConnectionError(f"HTTP {r.status_code}")  # retried by _resolve
            else:
                raise RuntimeError(f"HTTP {r.status_code} for {self.url}")
            self.final = url
            return
        raise RuntimeError(f"too many redirects for {self.url}")

    def _get(self, a: int, b: int) -> bytes:
        """Bytes a..b (inclusive) of the file."""
        err, resolved = "", False
        for attempt in range(self.tries):
            hdr = {"Range": f"bytes={a}-{b}"}
            url = self.final
            if self.token and EarthdataClient.is_nasa(url):
                hdr["Authorization"] = f"Bearer {self.token}"
            try:
                r = self.session.get(url, headers=hdr, timeout=self.timeout)
                if r.status_code in (200, 206):
                    with self._lock:
                        self.fetched += len(r.content)
                        self.requests += 1
                if r.status_code == 206 or (r.status_code == 200 and a == 0 and len(r.content) == b + 1):
                    return r.content
                if r.status_code == 200:  # server ignored the range: cut it here
                    return r.content[a : b + 1]
                if r.status_code == 403 and not resolved:  # signed URL expired
                    with self._renewing:
                        if self.final == url:  # not already resolved again by another thread
                            self._resolve()
                    resolved = True
                    continue
                if r.status_code != 429 and r.status_code < 500:
                    raise RuntimeError(f"HTTP {r.status_code} for {self.url} bytes {a}-{b}: {r.text[:150]}")
                err = f"HTTP {r.status_code}"
            except (OSError, ValueError) as ex:  # requests' errors are OSError / ValueError
                err = self._brief(ex)
            if attempt == self.tries - 1:
                raise RuntimeError(f"{self.url} bytes {a}-{b}: {err} after {self.tries} tries")
            time.sleep(3 * 2**attempt)
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------------------------- prefetch

    @staticmethod
    def spans(ranges: Iterable[tuple[int, int]], gap: int, max_span: int) -> list[tuple[int, int]]:
        """(offset, length) ranges sorted, overlaps and gaps up to `gap` merged, a merged run closed once it reaches
        `max_span` (never inside a range, so every range lies whole in one span)."""
        out: list[list[int]] = []
        for a, n in sorted(set(ranges)):
            if out and a - out[-1][1] <= gap and out[-1][1] - out[-1][0] < max_span:
                out[-1][1] = max(out[-1][1], a + n)
            else:
                out.append([a, a + n])
        return [(a, b - a) for a, b in out]

    @classmethod
    def prefetch_all(cls, wants: Iterable[tuple[object, Iterable[tuple[int, int]]]], threads: int = 8) -> None:
        """prefetch() for several files at once, all their requests in one pool. Files that are not RangeFiles
        (local files in tests) are left alone."""
        jobs = []
        for fo, ranges in wants:
            if isinstance(fo, cls):
                jobs += [(fo, a, n) for a, n in cls.spans(ranges, fo.MERGE_GAP, fo.MAX_SPAN) if not fo._covers(a, n)]
        if not jobs:
            return
        with ThreadPoolExecutor(max(1, min(threads, len(jobs)))) as ex:
            for (fo, a, _), data in zip(jobs, ex.map(lambda j: j[0]._get(j[1], j[1] + j[2] - 1), jobs), strict=True):
                fo._add_segment(a, data)

    def prefetch(self, ranges: Iterable[tuple[int, int]], threads: int = 8) -> None:
        """Fetch these (offset, length) ranges now, in parallel; later reads inside them come from memory."""
        self.prefetch_all([(self, ranges)], threads)

    def _segment_at(self, a: int, n: int) -> tuple[bytes, int] | None:
        """(segment, offset in it) of the prefetched segment holding bytes a..a+n-1, or None."""
        i = bisect.bisect_right(self._starts, a) - 1
        if i >= 0 and a + n <= self._starts[i] + len(self._segments[i]):
            return self._segments[i], a - self._starts[i]
        return None

    def _covers(self, a: int, n: int) -> bool:
        return self._segment_at(a, n) is not None

    def _add_segment(self, a: int, data: bytes) -> None:
        i = bisect.bisect_right(self._starts, a)
        self._starts.insert(i, a)
        self._segments.insert(i, data)

    def close(self) -> None:
        self._cache.clear()
        self._starts, self._segments = [], []
        super().close()

    def _block(self, k: int) -> bytes:
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k]
        a = k * self.block
        data = self._get(a, min(a + self.block, self.size) - 1)
        self._cache[k] = data
        if len(self._cache) > self.cache_blocks:
            self._cache.popitem(last=False)
        return data

    # io interface used by h5py
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = (
            offset if whence == io.SEEK_SET else (self.pos + offset if whence == io.SEEK_CUR else self.size + offset)
        )
        return self.pos

    def readinto(self, b) -> int:
        out = memoryview(b).cast("B")
        n = min(len(out), self.size - self.pos)
        if n <= 0:
            return 0
        if (hit := self._segment_at(self.pos, n)) is not None:
            seg, off = hit
            out[:n] = memoryview(seg)[off : off + n]
        elif n >= 2 * self.block:
            out[:n] = self._get(self.pos, self.pos + n - 1)
        else:
            done = 0
            while done < n:
                k, off = divmod(self.pos + done, self.block)
                blk = self._block(k)
                take = min(len(blk) - off, n - done)
                out[done : done + take] = blk[off : off + take]
                done += take
        self.pos += n
        return n
