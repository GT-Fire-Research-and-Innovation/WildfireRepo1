"""Which fires a channel has finished, by its rules (expected files, window, region)."""

from __future__ import annotations

import pandas as pd

from fah.channels.base import Channel
from fah.core.fire import Fire
from fah.core.result import Status
from fah.hub.manifest import ManifestBook


class ChannelProgress:
    """Joins a channel's rules to the manifest: the hub knows rows, the channel knows labels and files."""

    COMPLETE_TRIES = 3  # an 'ok' fire with parts missing (Channel.incomplete) is fetched at most this often in all
    COMPLETE_MAX_BYTES = 5e9  # and only when its files are small enough to download and write again

    @classmethod
    def done_ids(
        cls, manifest: pd.DataFrame | None, channel: Channel | None = None, fires: list[Fire] | None = None
    ) -> set[str]:
        """Fires finished in the channel: current_ids() without the incomplete ones."""
        done = cls.current_ids(manifest, channel, fires)
        return done - cls.incomplete_ids(manifest, channel) if channel else done

    @staticmethod
    def current_ids(
        manifest: pd.DataFrame | None, channel: Channel | None = None, fires: list[Fire] | None = None
    ) -> set[str]:
        """Fires whose latest row is final. Given the fires, it must also match each fire's current window (channels
        that depend on time) and region (channels cut to the region)."""
        expected = channel.expected_files if channel else None
        window = region = None
        if channel is not None and fires is not None:
            if channel.time_dependent:
                window = {f.fire_id: channel.window_label(f) for f in fires}
            if channel.region_cut:
                region = {f.fire_id: channel.region_label(f) for f in fires}
        return ManifestBook.done_ids(manifest, expected, window, region)

    @classmethod
    def incomplete_ids(cls, manifest: pd.DataFrame | None, channel: Channel) -> set[str]:
        """Fires whose latest row is 'ok' with parts missing that are worth another try (COMPLETE_TRIES rows for the
        same window and region, COMPLETE_MAX_BYTES)."""
        if manifest is None or not len(manifest) or "error" not in manifest:
            return set()
        parts = manifest[(manifest["status"] == Status.OK) & manifest["error"].astype(str).map(channel.incomplete)]
        if not len(parts):
            return set()
        labels = ["fire_id", *(c for c in ("window", "region") if c in parts)]
        tries = parts.groupby(labels, dropna=False)["status"].transform("size")
        size = pd.to_numeric(parts["bytes"], errors="coerce").fillna(0) if "bytes" in parts else 0.0
        again = parts[(tries < cls.COMPLETE_TRIES) & (size <= cls.COMPLETE_MAX_BYTES)]
        return set(again.loc[again.index.isin(ManifestBook.latest(manifest).index), "fire_id"])

    @classmethod
    def gaps(cls, manifest: pd.DataFrame | None, channel: Channel, fires: list[Fire]) -> list[tuple[Fire, str, str]]:
        """The fires the channel missed, as (fire, status, note): first those not done (status of their latest row:
        'error'; 'incomplete' when parts are missing; 'outdated' when it was fetched for another window, region or
        file set; 'not fetched' without a row), then those done with nothing found ('empty'). Fires the source does
        not cover (n/a) are not listed."""
        done, parts = cls.done_ids(manifest, channel, fires), cls.incomplete_ids(manifest, channel)
        last = ManifestBook.latest(manifest).set_index("fire_id") if manifest is not None and len(manifest) else None
        missing, empty = [], []
        for f in fires:
            if last is None or f.fire_id not in last.index:
                missing.append((f, "not fetched", ""))
                continue
            row = last.loc[f.fire_id]
            status, note = str(row["status"]), str(row.get("error", "") or "")
            if f.fire_id not in done:
                why = "incomplete" if f.fire_id in parts else "outdated"
                missing.append((f, why if status in Status.FINAL else status, note))
            elif status == Status.EMPTY:
                empty.append((f, status, note))
        return missing + empty
