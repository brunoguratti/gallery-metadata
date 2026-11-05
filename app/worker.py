"""Single-threaded background worker.

One asset at a time is deliberate: Immich ML, Whisper and the vision model all
compete for the same 16 GB machine. The worker discovers new assets, processes
the queue, and backs off after failures.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from . import config, runtime
from .db import (
    SKIP_HIDDEN_REASON,
    SKIP_LIVE_PHOTO_REASON,
    SKIP_OFFLINE_REASON,
    SKIP_TRASHED_REASON,
    Store,
)
from .immich import ImmichClient
from .service import MetadataService

log = logging.getLogger("gallery-metadata.worker")


@dataclass
class WorkerState:
    running: bool = False
    paused: bool = False
    current_asset: str | None = None
    batch_done: int = 0
    batch_total: int | None = None
    last_sync_at: float | None = None
    last_sync_new: int = 0
    last_sync_seen: int = 0
    last_sync_error: str | None = None
    last_drain_at: float | None = None
    last_error: str | None = None
    started_at: float = field(default_factory=time.time)


class Worker:
    def __init__(self, store: Store, immich: ImmichClient, service: MetadataService) -> None:
        self.store = store
        self.immich = immich
        self.service = service
        self.state = WorkerState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._sync_requested = False
        self._run_requested = False
        self._run_limit: int | None = None

    # -- public controls ---------------------------------------------------
    def start(self) -> None:
        reset = self.store.reset_processing()
        if reset:
            log.info("reset %s interrupted processing row(s)", reset)
        interrupted = self.store.close_open_runs()
        if interrupted:
            log.info("closed %s run row(s) left open by a previous process", interrupted)
        self.state.running = True
        self._thread = threading.Thread(target=self._loop, name="gallery-metadata", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.state.running = False
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=15)

    def request_sync(self) -> None:
        with self._lock:
            self._sync_requested = True
        self._wake.set()

    def request_run(self, limit: int | None = None) -> None:
        with self._lock:
            self._run_requested = True
            self._run_limit = limit
        self._wake.set()

    def pause(self) -> None:
        self.state.paused = True
        self._wake.set()

    def resume(self) -> None:
        self.state.paused = False
        self._wake.set()

    def status(self) -> dict[str, Any]:
        data = asdict(self.state)
        data["enabled"] = config.settings.worker_enabled
        data["configured"] = {
            "immich_api_key": bool(config.settings.immich_api_key),
            "ai_gateway_token": bool(config.settings.ai_gateway_token),
        }
        return data

    # -- loop --------------------------------------------------------------
    def _sleep(self, seconds: float) -> None:
        self._wake.wait(timeout=seconds)
        self._wake.clear()

    def _loop(self) -> None:
        if config.settings.startup_delay_seconds:
            self._sleep(config.settings.startup_delay_seconds)
        while not self._stop.is_set():
            if not config.settings.worker_enabled or self.state.paused:
                self._sleep(config.settings.poll_seconds)
                continue
            if not self.immich.configured:
                self._sleep(max(30, config.settings.poll_seconds))
                continue

            with self._lock:
                sync_requested = self._sync_requested
                self._sync_requested = False
                run_requested = self._run_requested
                self._run_requested = False
                run_limit = self._run_limit
                self._run_limit = None

            due = (
                self.state.last_sync_at is None
                or time.time() - self.state.last_sync_at >= config.settings.sync_interval_seconds
            )
            if sync_requested or due:
                try:
                    self.sync()
                except Exception as exc:  # noqa: BLE001 — keep the worker alive
                    self.state.last_sync_error = f"{type(exc).__name__}: {exc}"
                    log.exception("asset discovery failed")

            # Discovery is periodic, but processing is deliberately on-demand:
            # the nightly scheduler job and the manual /api/run endpoint ask for
            # a batch, so Immich ML and Whisper are not fighting all night.
            # GALLERY_AUTO_DRAIN=1 restores a continuously draining worker.
            if run_requested or runtime.get_bool("auto_drain", config.settings.auto_drain):
                claimed = self.drain(run_limit or config.settings.batch_size)
                # Move straight on while assets are flowing, but do not poll the
                # queue every ten seconds for hours on an idle library.
                self._sleep(
                    min(5, config.settings.poll_seconds)
                    if claimed
                    else config.settings.idle_drain_seconds
                )
            else:
                self._sleep(config.settings.poll_seconds)

    # -- work --------------------------------------------------------------
    def sync(self) -> dict[str, int]:
        if not self.immich.configured:
            raise RuntimeError("GALLERY_METADATA_IMMICH_API_KEY is not set")
        run_id = self.store.start_run("sync")
        batch: list[dict[str, Any]] = []
        seen = 0
        inserted = 0
        seen_ids: set[str] = set()
        hidden_ids: set[str] = set()
        offline_ids: set[str] = set()
        live_photo_video_ids: set[str] = set()
        try:
            for asset in self.immich.iter_inventory(page_size=500):
                asset_id = asset.get("id")
                if not asset_id:
                    continue
                asset_id = str(asset_id)
                motion_id = asset.get("livePhotoVideoId") or None
                if motion_id:
                    live_photo_video_ids.add(str(motion_id))

                # Immich excludes trashed assets from the walk. Keep the guard
                # so an unexpected one is never queued again.
                if asset.get("isTrashed"):
                    continue
                # Hidden and offline assets are still present in Immich, but
                # cannot be described (no thumbnail, no readable original).
                if asset.get("visibility") == "hidden":
                    hidden_ids.add(asset_id)
                    continue
                if asset.get("isOffline"):
                    offline_ids.add(asset_id)
                    continue

                seen += 1
                seen_ids.add(asset_id)
                batch.append(
                    {
                        "id": asset_id,
                        "type": asset.get("type"),
                        "originalFileName": asset.get("originalFileName"),
                        "livePhotoVideoId": motion_id,
                        "updatedAt": asset.get("updatedAt"),
                    }
                )
                if len(batch) >= 200:
                    inserted += self.store.upsert_discovered(batch)
                    batch.clear()
            if batch:
                inserted += self.store.upsert_discovered(batch)
        except Exception as exc:
            self.store.finish_run(run_id, discovered=seen, detail={"error": f"{type(exc).__name__}: {exc}"})
            raise

        # A row trashed or skipped only because the asset was hidden, offline or
        # a linked Live Photo clip goes back in the queue when it is eligible
        # again. A clip still linked to its still stays out.
        restored = 0
        if seen_ids:
            restored = self.store.restore_seen_assets(seen_ids - live_photo_video_ids)

        # The walk is complete for every non-trashed asset. A row that is absent
        # was moved to Immich's trash (or deleted): mirror that locally. Hidden
        # and offline assets are still present, and a linked motion clip is
        # present even when Immich hides it, so neither is trashed. An empty walk
        # is left alone: a malformed first page must not wipe the queue.
        present_ids = seen_ids | hidden_ids | offline_ids | live_photo_video_ids
        trashed = 0
        if present_ids:
            trashed = self.store.trash_missing_assets(
                present_ids,
                reason=SKIP_TRASHED_REASON,
            )
        skipped_hidden = self.store.skip_inactive_assets(
            hidden_ids,
            reason=SKIP_HIDDEN_REASON,
        )
        skipped_offline = self.store.skip_inactive_assets(
            offline_ids,
            reason=SKIP_OFFLINE_REASON,
        )
        skipped_motion = self.store.skip_live_photo_motions(
            live_photo_video_ids,
            reason=SKIP_LIVE_PHOTO_REASON,
        )
        detail = {
            "new_assets": inserted,
            "restored": restored,
            "trashed": trashed,
            "skipped_hidden": skipped_hidden,
            "skipped_offline": skipped_offline,
            "skipped_live_photo": skipped_motion,
        }
        self.store.finish_run(run_id, discovered=seen, detail=detail)
        self.state.last_sync_at = time.time()
        self.state.last_sync_new = inserted
        self.state.last_sync_seen = seen
        self.state.last_sync_error = None
        log.info(
            "sync complete: %s seen, %s new, %s restored, %s trashed, "
            "%s hidden skipped, %s offline skipped, %s live-photo clips skipped",
            seen,
            inserted,
            restored,
            trashed,
            skipped_hidden,
            skipped_offline,
            skipped_motion,
        )
        return {
            "seen": seen,
            "new": inserted,
            "restored": restored,
            "trashed": trashed,
            "skipped_hidden": skipped_hidden,
            "skipped_offline": skipped_offline,
            "skipped_live_photo": skipped_motion,
        }

    def drain(self, limit: int | None = None) -> int:
        limit = max(1, min(2000, limit or config.settings.batch_size))
        processed = 0
        failed = 0
        claimed = 0
        run_id: int | None = None
        try:
            for _ in range(limit):
                row = self.store.claim(max_attempts=config.settings.max_attempts)
                if row is None:
                    break
                if run_id is None:
                    # Open the run row on the first claimed asset, not before: an
                    # idle pass (continuous drain with an empty queue) must not
                    # leave a zero-work row behind every few seconds.
                    run_id = self.store.start_run("drain", {"limit": limit})
                    self.state.batch_total = limit
                    self.state.batch_done = 0
                claimed += 1
                self.state.current_asset = str(row["asset_id"])
                try:
                    outcome = self.service.process(row)
                    if outcome.status == "trashed":
                        self.store.mark_trashed(
                            str(row["asset_id"]),
                            outcome.skip_reason or "asset is in the Immich trash",
                        )
                    elif outcome.status == "skipped":
                        self.store.mark_skipped(
                            str(row["asset_id"]),
                            outcome.skip_reason or "skipped",
                            outcome.metadata,
                        )
                    else:
                        self.store.mark_done(
                            str(row["asset_id"]),
                            source_updated_at=outcome.source_updated_at,
                            visual_caption=outcome.visual_caption,
                            generated_description=outcome.generated_description,
                            description_written=outcome.description_written,
                            tags=outcome.tags,
                            transcript=outcome.transcript,
                            transcript_language=outcome.transcript_language,
                            duration_s=outcome.duration_s,
                            metadata=outcome.metadata,
                            place_tags=outcome.place_tags,
                        )
                    processed += 1
                    self.state.last_error = None
                except Exception as exc:  # noqa: BLE001 — one bad asset must not stop the queue
                    failed += 1
                    status = self.store.mark_failed(
                        str(row["asset_id"]),
                        f"{type(exc).__name__}: {exc}",
                        max_attempts=config.settings.max_attempts,
                        base_seconds=config.settings.retry_base_seconds,
                    )
                    self.state.last_error = f"{row['asset_id']}: {type(exc).__name__}: {exc}"
                    log.error("asset %s failed (%s): %s", row["asset_id"], status, exc)
                finally:
                    self.state.current_asset = None
                    self.state.batch_done = processed + failed
        finally:
            if run_id is not None:
                self.state.last_drain_at = time.time()
                self.state.batch_total = None
                self.state.batch_done = 0
                self.store.finish_run(
                    run_id,
                    processed=processed,
                    failed=failed,
                    detail={"limit": limit, "claimed": claimed},
                )
        return claimed
