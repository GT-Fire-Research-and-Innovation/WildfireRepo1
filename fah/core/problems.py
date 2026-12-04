"""Problem fires: fires of catalog/fires.csv that are wrong or hard to use in a known way. They are found from the
catalog itself (fires.csv and fire_extents.csv) and, for one check, from the perimeter records in catalog/raw.
Nothing is changed or dropped: catalog/problems.csv lists each fire once per problem it has, with a number and a
sentence, and whoever builds a dataset from the fires decides what to do. Each check was found in the 2014-2025
catalog, and each can be switched off."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from fah.core.clock import Utc
from fah.core.fire import Fire
from fah.core.geometry import BoundingBox
from fah.core.incidents import IncidentKey


class ProblemFinder:
    """The checks over the catalog (fires.csv rows), the same fires as Fire objects with their extents rows attached,
    the extents table, and optionally the gates' perimeter records with each fire's main run (record index labels)."""

    CHECKS = {
        "unidentified": "no incident name and no IRWIN id: perimeters of many unnamed fires pooled under one key",
        "ignition_outside_box": "ignition point outside the perimeters' box: a tile centred there leaves the region",
        "impossible_acres": "largest GISAcres is bigger than the fire's whole box",
        "under_min_acres": "without its impossible GISAcres records, the largest perimeter is under the size gate",
        "same_area": "another fire of the catalog maps the same burned area at the same time (counted twice)",
        "missed_perimeter_layers": "perimeter records in a layer of a year the perimeters channel does not read",
        "no_firms": "no FIRMS detection in the fire's box over its FIRMS days",
        "larger_than_tile": "box wider or taller than one 64 km tile",
        "sparse_box": "box over 50 times the largest perimeter: a scattered complex or a record with a stray piece",
    }
    COLUMNS = ["fire_id", "name", "year", "problem", "value", "detail"]
    OPTIONAL_COLUMNS = ("incident_size", "layers", "all_records")
    ACRE_M2 = 4046.8564224
    EARTH_M = 6371007.0  # authalic radius: lon/lat box areas within about 0.3 %
    SAME_AREA_IOU = 0.9  # boxes overlapping this much (intersection over union) while both burn: the same fire
    SAME_AREA_IOU_CLOSE = 0.3  # ... or this much when their largest perimeters are within SAME_AREA_ACRES
    SAME_AREA_ACRES = 0.05
    SPARSE_FILL = 0.02  # largest perimeter / box area under this: a sparse box

    def __init__(
        self,
        catalog: pd.DataFrame,
        fires: Mapping[str, Fire],
        extents: pd.DataFrame | None = None,
        records: pd.DataFrame | None = None,
        runs: Mapping[str, list] | None = None,
        min_acres: float = 1000.0,
    ) -> None:
        self.catalog = catalog.drop_duplicates("fire_id").set_index("fire_id", drop=False)
        for col in self.OPTIONAL_COLUMNS:  # older or hand-made catalogs may lack them
            if col not in self.catalog:
                self.catalog[col] = None
        self.fires, self.records, self.runs, self.min_acres = fires, records, runs, min_acres
        self.extents = extents.set_index("fire_id") if extents is not None and len(extents) else None
        self.boxes = self._box_table()
        self.skipped: dict[str, str] = {}  # check -> why it could not run

    def find(self, checks: Iterable[str] | None = None) -> pd.DataFrame:
        """One row per fire and problem (COLUMNS), for the checks named (default: all), sorted by problem."""
        names = list(self.CHECKS) if checks is None else list(checks)
        unknown = sorted(set(names) - set(self.CHECKS))
        if unknown:
            raise ValueError(f"unknown problem checks {unknown}; known: {', '.join(self.CHECKS)}")
        rows = [{"problem": name, **r} for name in names for r in getattr(self, f"_{name}")()]
        out = pd.DataFrame(rows, columns=["fire_id", "problem", "value", "detail"])
        out = out.join(self.catalog[["name", "year"]], on="fire_id")
        return out[self.COLUMNS].sort_values(["problem", "fire_id"], kind="stable").reset_index(drop=True)

    # ------------------------------------------------------------------------------------- measures

    def _box_table(self) -> pd.DataFrame:
        c = self.catalog
        w, s, e, n = (pd.to_numeric(c[k], errors="coerce") for k in ("west", "south", "east", "north"))
        return pd.DataFrame({
            "w_km": (e - w) * 111.32 * np.cos(np.radians((s + n) / 2)), "h_km": (n - s) * 110.574,
            "box_acres": self.EARTH_M**2 * np.radians(e - w) * (np.sin(np.radians(n)) - np.sin(np.radians(s)))
            / self.ACRE_M2,
            "gis_acres": pd.to_numeric(c["max_gis_acres"], errors="coerce"),
        }, index=c.index)  # fmt: skip

    @staticmethod
    def km_outside(box: BoundingBox, lat: float, lon: float) -> float:
        """How far a point lies outside a lon/lat box, in km (0 inside)."""
        dy = max(box.south - lat, 0.0, lat - box.north) * 110.574
        dx = max(box.west - lon, 0.0, lon - box.east) * 111.32 * math.cos(math.radians(min(abs(lat), 89.0)))
        return math.hypot(dx, dy)

    @staticmethod
    def acres(value: float) -> str:
        """Acres as text: whole acres, with one decimal under 100."""
        return f"{value:,.1f}" if value < 100 else f"{value:,.0f}"

    def _impossible(self) -> pd.DataFrame:
        b = self.boxes
        return b[b["gis_acres"] > b["box_acres"]]

    # ------------------------------------------------------------------------------------- checks

    @staticmethod
    def row(fire_id: str, value: float, detail: str) -> dict:
        return {"fire_id": fire_id, "value": value, "detail": detail}

    def _unidentified(self) -> list[dict]:
        c = self.catalog[self.catalog["incident"].astype(str) == IncidentKey.UNIDENTIFIED]
        rows = []
        for fid, r in c.iterrows():
            n = int(pd.to_numeric(r["all_records"], errors="coerce") or 0)
            why = f"incident key '{IncidentKey.UNIDENTIFIED}' pools {n} records of unnamed fires"
            rows.append(self.row(fid, n, f"{why}; the current gates drop it, so the next build removes it"))
        return rows

    def _ignition_outside_box(self) -> list[dict]:
        rows = []
        for fid, fire in self.fires.items():
            if fire.ignition is None:
                continue
            lat, lon, _, method = float(fire.ignition[0]), float(fire.ignition[1]), *fire.ignition[2:]
            km = self.km_outside(fire.box.padded(Fire.DETECTION_PAD_DEG), lat, lon)
            if km > 0:
                where = f"{method} point ({lat:.4f}, {lon:.4f}) is {km:,.1f} km outside the perimeters' box"
                rows.append(self.row(fid, round(km, 1), f"{where}: a tile centred there is not inside the region"))
        return rows

    def _impossible_acres(self) -> list[dict]:
        rows = []
        for fid, b in self._impossible().iterrows():
            detail = f"largest GISAcres {self.acres(b['gis_acres'])}, but its whole box holds "
            detail += f"{self.acres(b['box_acres'])} acres"
            size = pd.to_numeric(self.catalog.at[fid, "incident_size"], errors="coerce")
            if pd.notna(size) and size > 0 and abs(b["gis_acres"] / size / self.ACRE_M2 - 1) < 0.01:
                detail += "; it is the WFIGS size times 4,047: square metres stored as acres"
            rows.append(self.row(fid, round(b["gis_acres"] / b["box_acres"], 1), detail))
        return rows

    def _under_min_acres(self) -> list[dict]:
        if self.records is None or self.runs is None:
            self.skipped["under_min_acres"] = "needs the perimeter records of catalog/raw"
            return []
        rows = []
        for fid, b in self._impossible().iterrows():
            if fid not in self.runs:
                continue
            acres = pd.to_numeric(self.records.loc[self.runs[fid], "acres"], errors="coerce")
            fits = acres[acres <= b["box_acres"]].max()
            fits = 0.0 if pd.isna(fits) else float(fits)
            if fits < self.min_acres:
                bad = int((acres > b["box_acres"]).sum())
                detail = f"largest perimeter that fits its box is {self.acres(fits)} acres, under the "
                detail += f"{self.min_acres:,.0f}-acre gate: {bad} impossible record(s) let it in"
                rows.append(self.row(fid, round(fits, 1), detail))
        return rows

    def _same_area(self) -> list[dict]:
        c, b = self.catalog, self.boxes
        w, s, e, n = (pd.to_numeric(c[k], errors="coerce").to_numpy(float) for k in ("west", "south", "east", "north"))
        t0, t1 = (pd.DatetimeIndex([Utc.stamp(v) for v in c[k]]).tz_convert(None).values for k in ("first", "last"))
        acres, area = b["gis_acres"].to_numpy(float), (e - w) * (n - s)
        rows = []
        for i, fid in enumerate(c.index):
            dx = np.clip(np.minimum(e, e[i]) - np.maximum(w, w[i]), 0, None)
            dy = np.clip(np.minimum(n, n[i]) - np.maximum(s, s[i]), 0, None)
            with np.errstate(invalid="ignore", divide="ignore"):
                iou = dx * dy / (area + area[i] - dx * dy)
                close = np.abs(acres - acres[i]) <= self.SAME_AREA_ACRES * np.maximum(acres, acres[i])
            overlap = (iou >= self.SAME_AREA_IOU) | ((iou >= self.SAME_AREA_IOU_CLOSE) & close)
            same = overlap & (np.minimum(t1, t1[i]) >= np.maximum(t0, t0[i]))
            same[i] = False
            if same.any():
                js = np.flatnonzero(same)[np.argsort(-iou[same])]
                others = "; ".join(f"{c.index[j]} ({c['name'].iloc[j]}, box overlap {iou[j]:.2f})" for j in js)
                rows.append(self.row(fid, round(float(iou[js[0]]), 2), f"same area as {others}"))
        return rows

    def _missed_perimeter_layers(self) -> list[dict]:
        rows = []
        for fid, fire in self.fires.items():
            layers = str(self.catalog.at[fid, "layers"]) if fid in self.catalog.index else ""  # 'None' when missing
            read = fire.years()
            missed = sorted({int(y) for y in re.findall(r"20\d\d", layers)} - set(read))
            if missed:
                where = f"main-run records in the {', '.join(map(str, missed))} layer(s)"
                why = f"the perimeters channel reads {read[0]}-{read[-1]}, so its folder misses them"
                rows.append(self.row(fid, len(missed), f"{where}; {why}"))
        return rows

    def _no_firms(self) -> list[dict]:
        if self.extents is None or "window_rule" not in self.extents:
            self.skipped["no_firms"] = "needs catalog/fire_extents.csv"
            return []
        x = self.extents[self.extents["window_rule"].astype(str) == "perimeters"]
        why = "no FIRMS file (no detection in its box over its FIRMS days, or firms has not run for it)"
        return [self.row(fid, 0, f"{why}: window from perimeters only, nothing seen from space") for fid in x.index]

    def _larger_than_tile(self) -> list[dict]:
        b, tile = self.boxes, 2 * Fire.REGION_BUFFER_KM
        big = b[(b["w_km"] > tile) | (b["h_km"] > tile)]
        return [
            self.row(fid, round(max(r["w_km"], r["h_km"]), 1),
                     f"box {r['w_km']:.0f} x {r['h_km']:.0f} km: no single {tile:.0f} km tile holds the whole fire")
            for fid, r in big.iterrows()
        ]  # fmt: skip

    def _sparse_box(self) -> list[dict]:
        b = self.boxes
        fill = b["gis_acres"] / b["box_acres"]
        rows = []
        for fid, r in b[(fill < self.SPARSE_FILL) & (b["gis_acres"] <= b["box_acres"])].iterrows():
            share = r["gis_acres"] / r["box_acres"]
            detail = f"largest perimeter {self.acres(r['gis_acres'])} acres fills {share:.1%} of its "
            detail += (
                f"{r['w_km']:.0f} x {r['h_km']:.0f} km box: the region and every channel's files are that much bigger"
            )
            rows.append(self.row(fid, round(share, 4), detail))
        return rows
