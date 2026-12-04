"""Problem fires: each check finds the fire built to have its problem, and only that one; checks can be switched
off; a check without its data says why."""

from __future__ import annotations

import pandas as pd
import pytest

from fah.core.problems import ProblemFinder
from fah.hub.catalog import FireCatalog

ODA18 = "Public_EventDataArchive_2018/EventPolygon"


def fire(fid, west, south, size, acres, first="2018-08-01T18:00:00+00:00", last="2018-08-06T18:00:00+00:00", **kw):
    """A fires.csv row: a square box `size` degrees wide at (west, south)."""
    return {"fire_id": fid, "incident": kw.pop("incident", f"IRWIN-{fid}"), "name": kw.pop("name", fid), "year": 2018,
            "archive": "nifs", "first": first, "last": last, "west": west, "south": south, "east": west + size,
            "north": south + size, "max_gis_acres": acres, "layers": kw.pop("layers", ODA18), "all_records": 10,
            "incident_size": kw.pop("incident_size", None), **kw}  # fmt: skip


def extent(row, lat=None, lon=None, rule="perimeters+firms"):
    """Its fire_extents.csv row: ignition at the box centre unless given."""
    return {"fire_id": row["fire_id"], "start_day": "2018-07-31", "end_day": "2018-08-07",
            "first_perimeter_day": "2018-08-01", "last_perimeter_day": "2018-08-06", "window_rule": rule,
            "ignition_lat": (row["south"] + row["north"]) / 2 if lat is None else lat,
            "ignition_lon": (row["west"] + row["east"]) / 2 if lon is None else lon,
            "ignition_time_utc": "2018-08-01T10:00Z", "ignition_method": "reported_origin"}  # fmt: skip


@pytest.fixture
def catalog():
    rows = [
        fire("Fclean", -121.8, 39.6, 0.3, 140000),  # fills 0.3 deg x 0.3 deg well: no problem
        fire("Fnoname", -120.0, 39.6, 0.3, 50000, incident="name:|", name=None),
        fire("Fignition", -118.0, 39.6, 0.3, 50000),
        fire("Ftiny", -116.0, 39.6, 0.001, 5000, incident_size=5000 / 4046.8564224),  # m2 stored as acres
        fire("Fsame1", -114.0, 39.6, 0.3, 50000, name="Ryan"),
        fire("Fsame2", -114.0, 39.6, 0.3, 49000, name="RYAN", first="2018-08-03T00:00:00+00:00"),
        fire("Fcrossyear", -112.0, 39.6, 0.3, 50000, layers=f"{ODA18},Operational_Data_Archive_2024/FeatureServer/6"),
        fire("Fnofirms", -110.0, 39.6, 0.3, 50000),
        fire("Fhuge", -106.0, 39.6, 1.0, 900000),  # ~86 x 111 km
        fire("Fsparse", -103.0, 39.6, 0.5, 2000),  # 2,000 acres in a ~43 x 55 km box
    ]
    cat = pd.DataFrame(rows)
    ext = pd.DataFrame([extent(r) for r in rows])
    ext.loc[ext.fire_id == "Fignition", ["ignition_lat", "ignition_lon"]] = (15.0, -15.0)
    ext.loc[ext.fire_id == "Fnofirms", "window_rule"] = "perimeters"
    return cat, ext


def finder(cat, ext, records=None, runs=None):
    rows = {r["fire_id"]: {k: str(v) for k, v in r.items()} for r in ext.to_dict("records")}  # as read_extents gives
    fires = {r["fire_id"]: FireCatalog.fire_from_row(r).with_extent(rows.get(r["fire_id"])) for _, r in cat.iterrows()}
    return ProblemFinder(cat, fires, ext, records, runs, min_acres=1000)


def test_each_check_finds_its_fire_and_no_other(catalog):
    cat, ext = catalog
    records = pd.DataFrame({"acres": [5000.0, 2.0, 0.5]}, index=[10, 11, 12])
    out = finder(cat, ext, records, {"Ftiny": [10, 11, 12]}).find()
    assert list(out.columns) == ProblemFinder.COLUMNS
    found = set(zip(out["fire_id"], out["problem"], strict=True))
    assert found == {("Fnoname", "unidentified"), ("Fignition", "ignition_outside_box"),
                     ("Ftiny", "impossible_acres"), ("Ftiny", "under_min_acres"), ("Fsame1", "same_area"),
                     ("Fsame2", "same_area"), ("Fcrossyear", "missed_perimeter_layers"), ("Fnofirms", "no_firms"),
                     ("Fhuge", "larger_than_tile"), ("Fsparse", "sparse_box")}  # fmt: skip
    row = out.set_index("problem")
    assert row.at["ignition_outside_box", "value"] > 5000  # km
    assert row.at["under_min_acres", "value"] == 2.0 and "1 impossible record" in row.at["under_min_acres", "detail"]
    assert "square metres stored as acres" in row.at["impossible_acres", "detail"]
    assert "2024" in row.at["missed_perimeter_layers", "detail"] and "reads 2018-2018" in row.at[
        "missed_perimeter_layers", "detail"]  # fmt: skip
    same = out[out["problem"] == "same_area"].set_index("fire_id")["detail"]
    assert "Fsame2 (RYAN" in same["Fsame1"] and "Fsame1 (Ryan" in same["Fsame2"]


def test_checks_switched_off_do_not_run(catalog):
    cat, ext = catalog
    out = finder(cat, ext).find(["no_firms", "sparse_box"])
    assert sorted(set(out["problem"])) == ["no_firms", "sparse_box"]
    with pytest.raises(ValueError, match="unknown problem checks"):
        finder(cat, ext).find(["nope"])


def test_a_check_without_its_data_is_skipped_with_a_reason(catalog):
    cat, ext = catalog
    f = finder(cat, ext)
    assert f.find(["under_min_acres"]).empty and "catalog/raw" in f.skipped["under_min_acres"]


def test_fires_apart_in_time_are_not_the_same_area(catalog):
    cat, ext = catalog
    cat.loc[cat.fire_id == "Fsame2", ["first", "last"]] = ("2018-09-01T00:00:00+00:00", "2018-09-05T00:00:00+00:00")
    assert finder(cat, ext).find(["same_area"]).empty
