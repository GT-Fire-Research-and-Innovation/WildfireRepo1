"""Upstream clients, offline: retries and their limits, id paging that checks completeness, URLs exactly as each
service wants them, HRRR byte ranges, Earthdata names and signed redirects, GFS grid arithmetic, and ICS-209
name matching."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from fah.core.geometry import BoundingBox, PixelWindow, SinusoidalGrid
from fah.sources.arcgis import ArcGisClient
from fah.sources.earthdata import EarthdataClient, RangeFile
from fah.sources.gfs import EarthEngineGfs
from fah.sources.goes import GoesArchive
from fah.sources.gridmet import GridmetService
from fah.sources.hdf5 import Hdf5Ranges
from fah.sources.hrrr import HrrrArchive
from fah.sources.http import HttpClient, ParallelMap
from fah.sources.ics209 import Ics209Archive
from fah.sources.landfire import LandfireImageService
from fah.sources.nifc import NifcArchive
from fah.sources.planetary import PlanetaryComputer

# a fixed box (the Camp Fire's old build box): the expected URLs and windows below are worked out for it
BOX = BoundingBox(-121.88999101802999, 39.51118309776612, -121.23979602288742, 39.98463882716831)


class Reply:
    def __init__(self, code: int, body: bytes = b"") -> None:
        self.status_code, self.content, self.text = code, body, body.decode(errors="replace")

    def json(self):
        return json.loads(self.content)


class Sess:
    def __init__(self, replies: list) -> None:
        self.replies, self.calls = list(replies), 0

    def get(self, url, timeout):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_http_get_retries_server_errors_not_client_errors(monkeypatch):
    import requests

    monkeypatch.setattr("fah.sources.http.time.sleep", lambda s: None)
    s = Sess([Reply(503), requests.ConnectionError("reset"), Reply(200, b"CDF\x01")])
    assert HttpClient(s).get_bytes("u") == b"CDF\x01" and s.calls == 3
    s = Sess([Reply(400, b"Requested time range is outside the dataset")])
    with pytest.raises(RuntimeError, match="HTTP 400: Requested time range"):
        HttpClient(s).get_bytes("u")
    assert s.calls == 1


def test_windowed_map_keeps_order():
    with ThreadPoolExecutor(4) as ex:
        assert list(ParallelMap.windowed(ex, lambda k: k * k, range(50), 3)) == [k * k for k in range(50)]


class IdSession:
    """ArcGIS layer with 450 features: lists ids, then returns the ones asked for (optionally dropping one)."""

    def __init__(self, drop: int | None = None) -> None:
        self.drop, self.posts = drop, []

    def get(self, url, params, timeout):
        assert params["returnIdsOnly"] == "true" and "resultOffset" not in params
        return Reply(200, json.dumps({"objectIds": list(range(450, 0, -1))}).encode())

    def post(self, url, data, timeout):
        ids = [int(i) for i in data["objectIds"].split(",") if int(i) != self.drop]
        self.posts.append(len(ids))
        return Reply(200, json.dumps({"type": "FeatureCollection", "features": [{"id": i} for i in ids]}).encode())


def test_box_features_page_by_id_and_check_completeness(camp):
    s = IdSession()
    feats = ArcGisClient(s).box_features("https://x/FeatureServer/1", BOX)
    assert [f["id"] for f in feats] == list(range(1, 451)) and s.posts == [200, 200, 50]
    with pytest.raises(RuntimeError, match="listed 450 features, received 449"):
        ArcGisClient(IdSession(drop=7)).box_features("https://x/FeatureServer/1", BOX)


def test_query_links_are_complete_urls(camp):
    u = ArcGisClient.query_url("https://x/FeatureServer/0", BOX, where="FIRE_YEAR_INT < 2018")
    assert "f=geojson" in u and "where=FIRE_YEAR_INT+%3C+2018" in u and "geometry=-121.88999%2C39.51118" in u


def test_gridmet_url_is_plain_https_subset(camp):
    d = camp.days()
    u = GridmetService.subset_url("vpd", "daily_mean_vapor_pressure_deficit", BOX, d[0], d[-1], 0.05)
    assert u.startswith(
        "https://thredds.northwestknowledge.net/thredds/ncss/grid/agg_met_vpd_1979_CurrentYear_CONUS.nc?"
    )
    assert "time_start=2018-10-26T00:00:00Z" in u and "time_end=2018-11-27T00:00:00Z" in u and "accept=netcdf" in u
    assert "north=40.0346" in u and "west=-121.9400" in u and "/dodsC/" not in u


def test_gridmet_gains_tssatfire_variables(camp):
    v = GridmetService.VARIABLES
    assert len(v) == 13 and {"pr", "tmmn", "sph", "pdsi"} <= set(v)
    assert v["pdsi"] == "daily_mean_palmer_drought_severity_index" and v["sph"] == "daily_mean_specific_humidity"
    d = camp.days()
    start = d[0] - pd.Timedelta(days=GridmetService.LEAD_DAYS["pdsi"])
    u = GridmetService.subset_url("pdsi", v["pdsi"], BOX, start, d[-1], 0.05)
    assert "/ncss/grid/agg_met_pdsi_1979_CurrentYear_CONUS.nc?var=daily_mean_palmer_drought_severity_index" in u
    assert "time_start=2018-10-16T00:00:00Z" in u


def test_landfire_window_snaps_to_native_30m_grid(camp):
    pytest.importorskip("pyproj")
    x0, y0, x1, y1, w, h = LandfireImageService.native_window(BOX, (-2362425, 3177435), 30)
    assert (x0 + 2362425) % 30 == 0 and (3177435 - y1) % 30 == 0  # pixel edges of the stored grid
    assert (w, h) == ((x1 - x0) / 30, (y1 - y0) / 30) == (2246, 2195)  # Camp, as served
    info = {"extent": {"xmin": -2362425, "ymax": 3177435}, "pixelSizeX": 30, "spatialReference": {"wkid": 5070},
            "pixelType": "S16", "noDataValue": -9999}  # fmt: skip
    u = LandfireImageService.export_url("LF2016", "FBFM40", BOX, info)
    assert "/Landfire_LF2016/LF2016_FBFM40_CONUS/ImageServer/exportImage?" in u
    assert "size=2246%2C2195" in u and "interpolation=RSP_NearestNeighbor" in u and "compression=LZW" in u
    assert "Email" not in u


def test_hrrr_forecast_takes_precipitation_accumulated_from_the_run_start():
    idx = ("1:0:d=2020090712:REFC:entire atmosphere:9 hour fcst:\n"
           "2:100:d=2020090712:TMP:2 m above ground:9 hour fcst:\n"
           "3:200:d=2020090712:SPFH:2 m above ground:9 hour fcst:\n"
           "4:300:d=2020090712:APCP:surface:8-9 hour acc fcst:\n"
           "5:400:d=2020090712:APCP:surface:0-9 hour acc fcst:\n"
           "6:500:d=2020090712:WEASD:surface:0-9 hour acc fcst:\n")  # fmt: skip

    class S:
        def get(self, url, timeout):
            return type("R", (), {"status_code": 200, "text": idx})()

    rng = HrrrArchive(S()).byte_ranges("u", HrrrArchive.FORECAST_FIELDS)
    assert rng["t2"] == (100, 199) and rng["q2"] == (200, 299) and rng["apcp"] == (400, 499)
    assert HrrrArchive(S()).byte_ranges("u").keys() <= {"gust", "u10", "v10", "rh2"}  # the default fields


def test_hrrr_rain_is_the_three_hour_accumulation_of_the_f03_file():
    idx = ("1:0:d=2018110909:TMP:2 m above ground:3 hour fcst:\n"
           "2:100:d=2018110909:APCP:surface:0-3 hour acc fcst:\n"
           "3:200:d=2018110909:APCP:surface:2-3 hour acc fcst:\n"
           "4:300:d=2018110909:DSWRF:surface:3 hour fcst:\n")  # fmt: skip

    class S:
        def get(self, url, timeout):
            return type("R", (), {"status_code": 200, "text": idx})()

    rng = HrrrArchive(S()).byte_ranges("u", HrrrArchive.PREVIOUS_F03_FIELDS)
    assert rng == {"apcp": (100, 199), "dswrf": (300, None)}


def test_netcdf_bytes_fall_back_to_a_file(tmp_path):
    class NoMem:
        def Dataset(self, path, memory=None):
            if memory is not None:
                raise OSError("NetCDF: HDF error")
            return ("opened", Path(path).read_bytes())

    ds, tmp = GoesArchive(HttpClient(None), tmp_path).open_bytes(b"CDF\x01data", NoMem())
    assert ds == ("opened", b"CDF\x01data") and tmp.exists()


def test_tiles_and_versions_from_granule_names():
    a = "https://x/VNP13A1.A2018305.h08v05.002.2022307200550.h5"
    assert SinusoidalGrid.tile_hv(a.rsplit("/", 1)[1]) == (8, 5)
    assert EarthdataClient.granule_parts(a) == ("VNP13A1", "A2018305", "h08v05", "002")
    assert EarthdataClient.granule_day(a) == pd.Timestamp("2018-11-01", tz="UTC")
    g = [{"url": "https://x/VJ102IMG.A2018314.2000.021.1.nc", "start": "b", "name": "1"},
         {"url": "https://x/VJ102IMG.A2018314.2000.002.1.nc", "start": "b", "name": "2"},
         {"url": "https://x/VJ102IMG.A2018314.1018.021.1.nc", "start": "a", "name": "3"}]  # fmt: skip
    assert [x["name"] for x in EarthdataClient.newest_versions(g)] == ["3", "1"]


class RangeSess:
    """Earthdata Cloud in miniature: the NASA URL redirects (token required) to a signed S3 URL that serves byte
    ranges of `data` and refuses any Authorization header."""

    def __init__(self, data: bytes, token: str = "tok", login: bool = False) -> None:
        self.data, self.token, self.login, self.calls = data, token, login, []

    def get(self, url, headers=None, allow_redirects=True, stream=False, timeout=None):
        h = dict(headers or {})
        self.calls.append((url, h.get("Authorization")))
        r = type("R", (), {"close": lambda s: None})()
        r.headers, r.text = {}, ""
        if "nasa.gov" in url:
            if self.login or h.get("Authorization") != f"Bearer {self.token}":
                r.status_code, r.headers = 302, {"Location": "https://urs.earthdata.nasa.gov/oauth/authorize?x=1"}
            else:
                r.status_code = 307
                r.headers = {"Location": "https://bucket.s3.us-west-2.amazonaws.com/f.nc?X-Amz-Signature=s"}
            return r
        assert "Authorization" not in h, "token sent to S3"
        a, b = (int(x) for x in h["Range"].split("=")[1].split("-"))
        r.status_code, r.content = 206, self.data[a : b + 1]
        r.headers = {"Content-Range": f"bytes {a}-{b}/{len(self.data)}"}
        return r


def test_range_file_reads_hdf5_through_a_signed_redirect(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "x.nc"
    with h5py.File(p, "w") as f:
        f.create_dataset("observation_data/I04", data=np.arange(300 * 200, dtype="u2").reshape(300, 200),
                         chunks=(50, 200), compression="gzip")  # fmt: skip
    s = RangeSess(p.read_bytes())
    fo = RangeFile(s, "https://data.laadsdaac.earthdatacloud.nasa.gov/prod-lads/VNP02IMG/x.nc", "tok", block=4096)
    with h5py.File(fo, "r") as f:
        assert (f["observation_data/I04"][120:130, 7:9] == np.arange(300 * 200).reshape(300, 200)[120:130, 7:9]).all()
    assert fo.fetched < p.stat().st_size and all(a is None for u, a in s.calls if "amazonaws" in u)
    with pytest.raises(PermissionError, match="EARTHDATA_TOKEN"):
        RangeFile(RangeSess(b"", login=True), "https://data.lpdaac.earthdatacloud.nasa.gov/x.h5", "tok")


def test_granule_links_avoid_the_old_laads_archive():
    """CMR lists some VIIRS files only at LAADS's former archive, which refuses the token; their s3:// link names the
    copy in Earthdata Cloud."""
    old = "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/5200/VNP03IMG/2024/211/VNP03IMG.A.nc"
    cloud = "https://data.laadsdaac.earthdatacloud.nasa.gov/prod-lads/VNP03IMG/VNP03IMG.A.nc"
    get = {"Type": "GET DATA", "URL": old}
    s3 = {"Type": "GET DATA VIA DIRECT ACCESS", "URL": "s3://prod-lads/VNP03IMG/VNP03IMG.A.nc"}
    other = {"Type": "GET DATA", "URL": "https://data.lpdaac.earthdatacloud.nasa.gov/x.h5"}
    assert EarthdataClient.data_url([get, s3]) == cloud
    assert EarthdataClient.data_url([get, s3, other]) == other["URL"]  # a current link is taken as it is
    assert EarthdataClient.data_url([get]) == old and EarthdataClient.data_url([s3]) is None
    assert EarthdataClient.data_url([]) is None


class BusySess(RangeSess):
    """The service that signs the links fails `busy` times (HTTP status, or an exception) before it works."""

    def __init__(self, data: bytes, busy: list) -> None:
        super().__init__(data)
        self.busy = list(busy)

    def get(self, url, **kw):
        if "nasa.gov" in url and self.busy:
            b = self.busy.pop(0)
            if isinstance(b, Exception):
                raise b
            r = type("R", (), {"close": lambda s: None})()
            r.status_code, r.headers, r.text, r.content = b, {}, "", b""
            return r
        return super().get(url, **kw)


def test_range_file_opens_through_a_server_error(monkeypatch):
    waits = []
    monkeypatch.setattr("fah.sources.earthdata.time.sleep", waits.append)
    url, data = "https://data.laadsdaac.earthdatacloud.nasa.gov/prod-lads/VNP02IMG/x.nc", bytes(range(256))
    fo = RangeFile(BusySess(data, [502, requests.ConnectionError("reset"), 429]), url, "tok", block=64)
    assert fo.size == 256 and fo.read(10) == data[:10] and waits == [3, 6, 12]
    secret = requests.ConnectionError("Max retries exceeded with url: /f.nc?A-userid=me&Signature=abc (refused)")
    for busy, want in (([502] * 5, "HTTP 502 after 5 tries"), ([secret] * 5, "refused")):
        with pytest.raises(RuntimeError, match=want) as ex:
            RangeFile(BusySess(data, busy), url, "tok", block=64)
        assert "A-userid" not in str(ex.value) and "Signature" not in str(ex.value)
    waits.clear()
    for status in (401, 404):  # no use asking again
        with pytest.raises((PermissionError, RuntimeError), match=str(status)):
            RangeFile(BusySess(data, [status]), url, "tok", block=64)
    assert waits == []


def test_hdf5_ranges_are_the_chunks_a_window_touches(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "x.nc"
    data = np.arange(100 * 50, dtype="u2").reshape(100, 50)
    with h5py.File(p, "w") as f:
        f.create_dataset("scans", data=data, chunks=(10, 50), compression="gzip", shuffle=True)
        f.create_dataset("flat", data=data)
        f.create_dataset("unwritten", shape=(20, 50), dtype="u2", chunks=(10, 50))
    with h5py.File(p, "r") as f:
        ds = f["scans"]
        want = [(i.byte_offset, i.size) for i in (ds.id.get_chunk_info_by_coord((r, 0)) for r in (20, 30, 40))]
        assert Hdf5Ranges.of(ds, (slice(23, 47), slice(5, 9))) == want  # rows 23..46: chunks 20, 30, 40
        assert len(Hdf5Ranges.of(ds)) == 10 and Hdf5Ranges.of(ds, (slice(5, 5), slice(None))) == []
        off = f["flat"].id.get_offset()
        assert Hdf5Ranges.of(f["flat"], (slice(2, 4), slice(None))) == [(off + 2 * 50 * 2, 2 * 50 * 2)]
        assert Hdf5Ranges.of(f["unwritten"]) == []


def test_range_spans_merge_near_ranges_and_cut_long_runs():
    rs = [(0, 10), (10, 5), (100, 10), (5, 3)]
    assert RangeFile.spans(rs, gap=0, max_span=1 << 20) == [(0, 15), (100, 10)]
    assert RangeFile.spans(rs, gap=100, max_span=1 << 20) == [(0, 110)]
    assert RangeFile.spans(rs, gap=100, max_span=12) == [(0, 15), (100, 10)]  # closed at 12+, never inside a range


class ExpiringSess:
    """Earthdata Cloud whose first signed URL has expired by the time anything past the first block is read (403);
    every redirect signs a new one."""

    def __init__(self, data: bytes) -> None:
        self.data, self.signed, self.refused, self.lock = data, 0, 0, threading.Lock()

    def get(self, url, headers=None, allow_redirects=True, stream=False, timeout=None):
        r = type("R", (), {"close": lambda s: None})()
        r.status_code, r.headers, r.text, r.content = 403, {}, "Request has expired", b""
        with self.lock:
            if "nasa.gov" in url:
                self.signed += 1
                r.status_code = 307
                r.headers = {"Location": f"https://bucket.s3.us-west-2.amazonaws.com/f.nc?sig={self.signed}"}
                return r
            if url.endswith("sig=1") and not headers["Range"].startswith("bytes=0-"):
                self.refused += 1
                return r
        a, b = (int(x) for x in headers["Range"].split("=")[1].split("-"))
        r.status_code, r.content = 206, self.data[a : b + 1]
        r.headers = {"Content-Range": f"bytes {a}-{b}/{len(self.data)}"}
        return r


@pytest.mark.parametrize("threads", [0, 4], ids=["read", "prefetch"])
def test_range_file_renews_an_expired_signed_url(threads):
    """A link that expires after the file was opened is renewed and the read goes on, also when several prefetch
    threads are refused at once. Run in a thread with a time limit: a lock taken twice would wait for ever."""
    data = bytes(range(256)) * 400
    s = ExpiringSess(data)
    fo = RangeFile(s, "https://data.laadsdaac.earthdatacloud.nasa.gov/prod-lads/VNP02IMG/x.nc", "tok", block=4096)
    fo.MERGE_GAP = 0
    starts, out = [20000, 40000, 60000, 80000], {}

    def work() -> None:
        if threads:
            fo.prefetch([(a, 100) for a in starts], threads)
        for a in starts:
            fo.seek(a)
            out[a] = fo.read(100)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "reading after the signed URL expired never returned"
    assert out == {a: data[a : a + 100] for a in starts}
    assert s.refused >= 1 and s.signed == 2  # renewed once, however many threads were refused


def test_range_file_prefetch_serves_the_window_from_memory(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "x.nc"
    data = np.random.default_rng(0).integers(0, 4000, (300, 200)).astype("u2")
    with h5py.File(p, "w") as f:
        f.create_dataset("observation_data/I04", data=data, chunks=(10, 200), compression="gzip", shuffle=True)
    url = "https://data.laadsdaac.earthdatacloud.nasa.gov/prod-lads/VNP02IMG/x.nc"
    reads = {}
    for prefetch in (False, True):
        fo = RangeFile(RangeSess(p.read_bytes()), url, "tok", block=4096)
        with h5py.File(fo, "r") as f:
            ds = f["observation_data/I04"]
            sel = (slice(120, 200), slice(7, 9))
            if prefetch:
                fo.prefetch(Hdf5Ranges.of(ds, sel), threads=4)
            before = fo.requests
            assert (ds[sel] == data[sel]).all()
            reads[prefetch] = fo.requests - before
        fo.close()
    assert reads[True] < reads[False] and reads[False] >= 8  # 8 chunks, one request each without the prefetch


GRID = ("EPSG:4326", (0.25, 0.0, -180.125, 0.0, -0.25, 90.125), 1440, 721)  # cell centres on 0.25 deg
GRID360 = ("EPSG:4326", (0.25, 0.0, -0.125, 0.0, -0.25, 90.125), 1440, 721)


def test_gfs_window_is_cut_on_the_native_grid_either_longitude_convention(camp):
    pytest.importorskip("affine")
    box = BOX
    w = EarthEngineGfs.window(GRID[1], GRID[2], GRID[3], box)
    lat, lon = EarthEngineGfs.latlon(GRID[1], GRID[2], w)
    h = 0.125  # cells (not centres) cover the box
    assert lat[0, 0] + h >= box.north and lat[-1, 0] - h <= box.south
    assert lon[0, 0] - h <= box.west and lon[0, -1] + h >= box.east
    assert lon[0, 1] - h > box.west and lon[0, -2] + h < box.east  # and no more than that
    assert np.allclose((lat * 4) % 1, 0) and np.allclose((lon * 4) % 1, 0)  # whole 0.25 deg cells, no shift
    w360 = EarthEngineGfs.window(GRID360[1], GRID360[2], GRID360[3], box)
    lat3, lon3 = EarthEngineGfs.latlon(GRID360[1], GRID360[2], w360)
    assert np.allclose(lat3, lat) and np.allclose(lon3, lon) and w360[2] > 720


def test_gfs_fires_of_one_run_share_requests_within_a_size_limit():
    wins = {
        "a": PixelWindow(10, 13, 100, 103),
        "b": PixelWindow(11, 14, 102, 105),
        "c": PixelWindow(300, 303, 900, 903),
    }
    cl = EarthEngineGfs.clusters(wins, max_cells=100)
    assert sorted(sorted(ids) for _, ids in cl) == [["a", "b"], ["c"]]
    assert dict((tuple(ids), w) for w, ids in cl)[("a", "b")] == (10, 14, 100, 105)
    assert len(EarthEngineGfs.clusters(wins, max_cells=9)) == 3
    from fah.channels.gfs import GfsChannel

    assert [len(c) for c in EarthEngineGfs.lead_chunks(list(GfsChannel.LEADS))] == [45, 35]


def test_gfs_reads_a_full_request_past_numpys_npy_header_limit():
    """A request comes back as one structured .npy whose header lists every band (f<lead>__<band>). For a full request
    that header is far past numpy's 10000-byte default, which earthengine-api's NUMPY_NDARRAY decoder keeps (it
    refused 27158 bytes on 2017 runs), so the NPY bytes are read here with a limit sized to MAX_BANDS."""
    import io
    from unittest.mock import MagicMock

    from fah.channels.gfs import GfsChannel

    leads = EarthEngineGfs.lead_chunks(list(GfsChannel.LEADS))[0]
    names = [f"f{h:03d}__{b}" for h in leads for b in EarthEngineGfs.UNITS]  # as many bands as one request holds
    arr = np.zeros((2, 3), dtype=[(n, "<f4") for n in names])
    arr[names[-1]] = 7.0
    buf = io.BytesIO()
    np.save(buf, arr)
    raw = buf.getvalue()
    with pytest.raises(ValueError, match="Header info length"):
        np.load(io.BytesIO(raw))  # numpy's default limit: what failed on Kaggle

    ee = MagicMock()
    ee.data.computePixels.return_value = raw
    out = EarthEngineGfs(ee).fetch(pd.Timestamp("2025-07-01 12:00", tz="UTC"), leads, PixelWindow(0, 2, 0, 3), GRID)
    assert ee.data.computePixels.call_args.args[0]["fileFormat"] == "NPY"  # bytes back, not earthengine-api's np.load
    assert sorted(out) == list(leads) and all(len(bands) == len(EarthEngineGfs.UNITS) for bands in out.values())
    assert (out[leads[-1]][list(EarthEngineGfs.UNITS)[-1]] == 7.0).all() and out[leads[0]]["gust"].shape == (2, 3)


class Listing:
    """The NIFC service listing: empty for the first `empty` calls (as ArcGIS Online now and then answers), then
    one 2018 archive service whose layer list is `layers`."""

    def __init__(self, empty: int, layers: list | None = None) -> None:
        self.empty, self.calls = empty, 0
        self.layers = (
            [{"id": 1, "name": "EventLine2018"}, {"id": 2, "name": "EventPolygon2018"}] if layers is None else layers
        )

    def get_json(self, url, params=None):
        if url == NifcArchive.ROOT:
            self.calls += 1
            if self.calls <= self.empty:
                return {"currentVersion": 11, "services": []}
            return {"services": [{"name": "National_Incident_Feature_Service_2018", "type": "FeatureServer"}]}
        return {"layers": self.layers}


def test_an_empty_nifc_listing_is_retried_then_an_error_never_empty(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    flaky = Listing(empty=2)
    nifc = NifcArchive(flaky, HttpClient(None), tmp_path)
    assert [kind for _, kind in nifc.event_layers(2018)] == ["line", "polygon"] and flaky.calls == 3
    nifc.perimeter_layers(2018)
    assert flaky.calls == 3  # listed once per run
    with pytest.raises(RuntimeError, match="came back empty"):
        NifcArchive(Listing(empty=99), HttpClient(None), tmp_path).event_layers(2018)
    with pytest.raises(RuntimeError, match="listed no layers"):
        NifcArchive(Listing(empty=0, layers=[]), HttpClient(None), tmp_path).event_layers(2018)


def test_ics209_names_match_without_spaces_case_or_long_forms(camp):
    norm = Ics209Archive._norm_name
    same = [("Carpenter Road", "CARPENTER RD."), ("StateCreek", "State Creek"), ("Onion Mountain", "Onion Mtn"),
            ("MM 73 HWY 55", "MM73 HWY55"), ("Hurricane Creek", "HURRICANE CK"), ("SADDLE RIDGE", "Saddleridge Fire"),
            ("Mount Hood", "Mt Hood"), ("Jay Point", "Jay Pt")]  # fmt: skip
    assert all(norm(x) == norm(y) for x, y in same)
    assert norm("Hurricane Creek") != norm("Hurricane Creek II") and norm("Bald Knob") != norm("Bald Knob Road")
    lat, lon = (camp.box.south + camp.box.north) / 2, (camp.box.west + camp.box.east) / 2
    incidents = pd.DataFrame({"incident_id": ["1", "2", "3"], "name": ["CARPENTER RD.", "Carpenter Road", "Carpenter"],
                              "lat": [lat, lat + 5, lat], "lon": [lon] * 3, "year": [2018] * 3,
                              "irwin": [""] * 3})  # fmt: skip
    t0, t1 = pd.Timestamp("2018-11-09"), pd.Timestamp("2018-11-25")
    archive = Ics209Archive.__new__(Ics209Archive)
    assert archive.match(incidents, set(), {"carpenter road"}, camp.box, t0, t1) == ["1"]  # 2 is far away, 3 is not it


class TokenSess:
    """Hands out tokens t1, t2, ... each stating an expiry 15 minutes after the clock's current time."""

    def __init__(self, clock: list[float]) -> None:
        self.clock, self.calls = clock, 0

    def get(self, url, timeout):
        from datetime import datetime, timezone

        self.calls += 1
        expiry = datetime.fromtimestamp(self.clock[0] + 900, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        body = json.dumps({"token": f"t{self.calls}", "msft:expiry": expiry}).encode()
        reply = Reply(200, body)
        reply.raise_for_status = lambda: None
        return reply


def test_planetary_token_is_renewed_before_the_expiry_it_states(monkeypatch):
    clock = [1_800_000_000.0]
    monkeypatch.setattr("fah.sources.planetary.time.time", lambda: clock[0])
    sess = TokenSess(clock)
    pc = PlanetaryComputer(sess)
    assert pc.token("io-lulc-annual-v02") == "t1"
    clock[0] += 9 * 60  # 6 min left: still good
    assert pc.token("io-lulc-annual-v02") == "t1"
    clock[0] += 2 * 60  # 4 min left, inside the margin: a new one (the old 30 min rule kept it past its expiry)
    assert pc.token("io-lulc-annual-v02") == "t2" and sess.calls == 2
