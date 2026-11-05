from __future__ import annotations

import unittest
from typing import Any

from app.db import (
    SKIP_HIDDEN_REASON,
    SKIP_LIVE_PHOTO_REASON,
    SKIP_OFFLINE_REASON,
    SKIP_TRASHED_REASON,
)
from app.service import Outcome
from app.worker import Worker


class FakeStore:
    def __init__(self) -> None:
        self.upserted: list[dict[str, Any]] = []
        self.restored: set[str] | None = None
        self.trashed: tuple[set[str], str] | None = None
        self.hidden: tuple[set[str], str] | None = None
        self.offline: tuple[set[str], str] | None = None
        self.motions: tuple[set[str], str] | None = None
        self.runs: list[dict[str, Any]] = []

    def start_run(self, kind: str, detail: dict[str, Any] | None = None) -> int:
        self.runs.append({"kind": kind, "detail": detail or {}, "finished": None})
        return len(self.runs)

    def finish_run(self, run_id: int, **kwargs: Any) -> None:
        self.runs[run_id - 1]["finished"] = kwargs

    def upsert_discovered(self, assets: list[dict[str, Any]]) -> int:
        self.upserted.extend(assets)
        return len(assets)

    def restore_seen_assets(self, seen_ids: set[str]) -> int:
        self.restored = set(seen_ids)
        return 0

    def trash_missing_assets(self, present_ids: set[str], *, reason: str) -> int:
        self.trashed = (set(present_ids), reason)
        return 3

    def skip_inactive_assets(self, asset_ids: set[str], *, reason: str) -> int:
        if not asset_ids:
            return 0
        if reason == SKIP_HIDDEN_REASON:
            self.hidden = (set(asset_ids), reason)
        elif reason == SKIP_OFFLINE_REASON:
            self.offline = (set(asset_ids), reason)
        return len(asset_ids)

    def skip_live_photo_motions(self, video_ids: set[str], *, reason: str) -> int:
        self.motions = (set(video_ids), reason)
        return 1


class DrainStore(FakeStore):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        super().__init__()
        self.rows = list(rows)
        self.trashed_marks: list[tuple[str, str]] = []
        self.done_marks: list[str] = []

    def claim(self, *, max_attempts: int):
        return self.rows.pop(0) if self.rows else None

    def mark_trashed(self, asset_id: str, reason: str) -> None:
        self.trashed_marks.append((asset_id, reason))

    def mark_skipped(self, asset_id: str, reason: str, metadata=None) -> None:
        raise AssertionError("a trashed outcome must not be recorded as skipped")

    def mark_done(self, asset_id: str, **kwargs) -> None:
        self.done_marks.append(asset_id)

    def mark_failed(self, *args, **kwargs) -> str:
        raise AssertionError("a trashed outcome must not be recorded as failed")


class FakeService:
    def __init__(self, outcome) -> None:
        self.outcome = outcome

    def process(self, row: dict[str, Any]):
        return self.outcome


class FakeImmich:
    configured = True

    def __init__(self, assets: list[dict[str, Any]]) -> None:
        self.assets = assets

    def iter_inventory(self, *, page_size: int = 500):
        yield from self.assets


class FailingImmich:
    configured = True

    def iter_inventory(self, *, page_size: int = 500):
        yield {"id": "asset-1", "type": "IMAGE", "originalFileName": "a.jpg"}
        raise RuntimeError("search failed mid-walk")


def _asset(
    asset_id: str,
    *,
    asset_type: str = "IMAGE",
    live_photo_video_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "id": asset_id,
        "type": asset_type,
        "originalFileName": f"{asset_id}.{'MOV' if asset_type == 'VIDEO' else 'HEIC'}",
        "livePhotoVideoId": live_photo_video_id,
        "updatedAt": "2026-01-01T00:00:00Z",
        **extra,
    }


class WorkerSyncTests(unittest.TestCase):
    def _worker(self, immich) -> tuple[Worker, FakeStore]:
        store = FakeStore()
        return Worker(store, immich, None), store

    def test_sync_records_live_photo_links_and_skips_the_motion_clip(self) -> None:
        immich = FakeImmich(
            [
                _asset("photo-1", live_photo_video_id="motion-1"),
                _asset("motion-1", asset_type="VIDEO"),
                _asset("video-1", asset_type="VIDEO"),
            ]
        )
        worker, store = self._worker(immich)

        result = worker.sync()

        self.assertEqual(result["seen"], 3)
        self.assertEqual(result["new"], 3)
        # The still image carries the link; the clip itself has none.
        by_id = {item["id"]: item for item in store.upserted}
        self.assertEqual(by_id["photo-1"]["livePhotoVideoId"], "motion-1")
        self.assertIsNone(by_id["motion-1"].get("livePhotoVideoId"))

        # Everything is present in Immich, so nothing is trashed. The linked
        # clip stays skipped even though it appeared in the walk.
        self.assertEqual(store.trashed, ({"photo-1", "motion-1", "video-1"}, SKIP_TRASHED_REASON))
        self.assertEqual(store.motions, ({"motion-1"}, SKIP_LIVE_PHOTO_REASON))
        self.assertEqual(store.restored, {"photo-1", "video-1"})
        self.assertIsNone(store.hidden)
        self.assertIsNone(store.offline)
        self.assertEqual(result["trashed"], 3)
        self.assertEqual(result["skipped_live_photo"], 1)
        self.assertEqual(store.runs[-1]["finished"]["discovered"], 3)

    def test_hidden_and_offline_assets_are_neither_queued_nor_trashed(self) -> None:
        immich = FakeImmich(
            [
                _asset("visible"),
                _asset("hidden", visibility="hidden"),
                _asset("offline", isOffline=True),
            ]
        )
        worker, store = self._worker(immich)

        result = worker.sync()

        self.assertEqual([item["id"] for item in store.upserted], ["visible"])
        self.assertEqual(store.restored, {"visible"})
        # They are still present in Immich, so their local rows are not trashed.
        self.assertEqual(store.trashed[0], {"visible", "hidden", "offline"})
        self.assertEqual(store.hidden, ({"hidden"}, SKIP_HIDDEN_REASON))
        self.assertEqual(store.offline, ({"offline"}, SKIP_OFFLINE_REASON))
        self.assertEqual(result["seen"], 1)

    def test_unlinked_motion_clip_goes_back_in_the_queue(self) -> None:
        immich = FakeImmich(
            [
                _asset("photo-1"),
                _asset("motion-1", asset_type="VIDEO"),
            ]
        )
        worker, store = self._worker(immich)

        worker.sync()

        self.assertEqual(store.restored, {"photo-1", "motion-1"})
        self.assertEqual(store.motions[0], set())

    def test_empty_walk_does_not_wipe_the_queue(self) -> None:
        worker, store = self._worker(FakeImmich([]))

        result = worker.sync()

        self.assertIsNone(store.trashed)
        self.assertIsNone(store.restored)
        self.assertEqual(result["trashed"], 0)

    def test_drain_records_a_trashed_asset_as_trashed(self) -> None:
        store = DrainStore([{"asset_id": "asset-1"}])
        service = FakeService(
            Outcome(status="trashed", skip_reason=SKIP_TRASHED_REASON)
        )
        worker = Worker(store, FakeImmich([]), service)

        claimed = worker.drain(1)

        self.assertEqual(claimed, 1)
        self.assertEqual(store.trashed_marks, [("asset-1", SKIP_TRASHED_REASON)])
        self.assertEqual(store.done_marks, [])

    def test_failed_walk_does_not_change_any_rows(self) -> None:
        worker, store = self._worker(FailingImmich())

        with self.assertRaises(RuntimeError):
            worker.sync()

        self.assertIsNone(store.trashed)
        self.assertIsNone(store.motions)
        self.assertIn("error", store.runs[-1]["finished"]["detail"])

    def test_empty_drain_records_no_run(self) -> None:
        store = DrainStore([])
        worker = Worker(store, FakeImmich([]), FakeService(Outcome(status="skipped")))

        claimed = worker.drain(5)

        self.assertEqual(claimed, 0)
        # An idle pass must not leave a zero-work row behind for every poll.
        self.assertEqual(store.runs, [])
        self.assertIsNone(worker.state.last_drain_at)
        self.assertIsNone(worker.state.batch_total)

    def test_drain_opens_one_run_row_on_the_first_claimed_asset(self) -> None:
        store = DrainStore([{"asset_id": "asset-1"}, {"asset_id": "asset-2"}])
        worker = Worker(store, FakeImmich([]), FakeService(Outcome(status="done")))

        claimed = worker.drain(5)

        self.assertEqual(claimed, 2)
        self.assertEqual([run["kind"] for run in store.runs], ["drain"])
        self.assertEqual(store.runs[0]["detail"], {"limit": 5})
        self.assertEqual(store.runs[0]["finished"]["processed"], 2)
        self.assertIsNotNone(worker.state.last_drain_at)


if __name__ == "__main__":
    unittest.main()
