"""catalog/problems.csv: the problem fires of the catalog (fah.core.problems), from the target repo's catalog (or
the local copy under WORK/catalog_repo without --hf-repo)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from fah.commands.catalog import CatalogBuilder
from fah.commands.settings import RunSettings
from fah.core.errors import ExitCode
from fah.core.problems import ProblemFinder
from fah.hub.catalog import FireCatalog
from fah.hub.repo import HubRepo

log = logging.getLogger(__name__)


class ProblemsReport:
    """Reads catalog/fires.csv and catalog/fire_extents.csv (and, for under_min_acres, the raw perimeter tables), runs
    the checks of --problems (default: all) and writes catalog/problems.csv (fire_id, name, year, problem, value,
    detail) to WORK/catalog_repo, then to the repo unless --dry-run. The catalog itself is not touched."""

    FILE = "catalog/problems.csv"

    def __init__(self, settings: RunSettings) -> None:
        self.s = settings
        self.hub = HubRepo.connect(settings.hf_repo)
        self.root = Path(settings.work) / "catalog_repo"  # the same local copy --catalog build writes

    def execute(self) -> int:
        uploads = bool(self.s.hf_repo) and not self.s.dry_run
        if uploads:
            self.hub.check_write()
        checks = list(self.s.problems) if self.s.problems is not None else list(ProblemFinder.CHECKS)
        fires_csv = self._fetch(FireCatalog.FIRES_FILE)
        extents_csv = self._fetch(FireCatalog.EXTENTS_FILE, required=False)
        catalog = pd.read_csv(fires_csv, dtype={"fire_id": str, "incident": str}, low_memory=False)
        extents = pd.read_csv(extents_csv, dtype={"fire_id": str}) if extents_csv else None
        rows = FireCatalog.read_extents(extents_csv) if extents_csv else None
        fires = FireCatalog.with_extents(FireCatalog(self.hub, self.root, fires_csv).fires(), rows)
        records = runs = None
        if "under_min_acres" in checks:
            records, runs = CatalogBuilder(self.s).main_runs()
        finder = ProblemFinder(catalog, {f.fire_id: f for f in fires}, extents, records, runs, self.s.min_acres)
        table = finder.find(checks)
        out = self.root / self.FILE
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        self._summary(table, checks, finder.skipped, len(catalog))
        if uploads:
            n = table["fire_id"].nunique()
            self.hub.upload_file(out, self.FILE, f"Problem fires: {n} of {len(catalog)} fires, {len(table)} problems")
            log.info(f"uploaded {self.FILE}")
        else:
            log.info(f"[dry-run] kept {out}")
        return ExitCode.OK

    def _fetch(self, path: str, required: bool = True) -> Path | None:
        """A catalog file: the repo's with --hf-repo (downloaded to WORK/catalog_read, so a local build under
        WORK/catalog_repo is never overwritten), else the local copy's."""
        local = self.root / path
        if self.s.hf_repo:
            try:
                return Path(self.hub.download(path, Path(self.s.work) / "catalog_read"))
            except Exception as ex:  # noqa: BLE001  (a file not written yet)
                if required or not ("404" in str(ex) or "NotFound" in type(ex).__name__):
                    raise
                return None
        if local.exists():
            return local
        if required:
            raise FileNotFoundError(f"no {local}: run --catalog build first, or give --hf-repo")
        return None

    @staticmethod
    def _summary(table: pd.DataFrame, checks: list[str], skipped: dict[str, str], n_fires: int) -> None:
        log.info(f"{table['fire_id'].nunique()} of {n_fires} fires have a problem ({len(table)} rows):")
        counts = table["problem"].value_counts()
        for name in checks:
            note = f"  (skipped: {skipped[name]})" if name in skipped else ""
            log.info(f"  {int(counts.get(name, 0)):5d}  {name}: {ProblemFinder.CHECKS[name]}{note}")
