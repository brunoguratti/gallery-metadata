"""Postgres state for the worker.

The worker owns ``gallery_metadata_prod``. It never writes to Immich's database;
the only cross-service writes are Immich API calls.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import config

log = logging.getLogger("gallery-metadata.db")

_SCHEMA = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")

# Reasons that only describe an asset's current state. If the asset becomes
# eligible again (restored from the trash, unhidden, motion clip unlinked) a
# later sync requeues it instead of leaving it skipped forever.
SKIP_LIVE_PHOTO_REASON = "live photo motion clip of a still image"
SKIP_HIDDEN_REASON = "asset is hidden"
SKIP_OFFLINE_REASON = "asset is offline"
SKIP_TRASHED_REASON = "asset is in the Immich trash"
_RECOVERABLE_SKIPS = (
    SKIP_LIVE_PHOTO_REASON,
    SKIP_HIDDEN_REASON,
    SKIP_OFFLINE_REASON,
    SKIP_TRASHED_REASON,
)


class Store:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self.pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=4,
            open=False,
            kwargs={"row_factory": dict_row},
        )

    # -- lifecycle ---------------------------------------------------------
    def open(self, *, attempts: int = 30, delay: float = 2.0) -> None:
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                self.pool.open()
                with self.pool.connection() as conn:
                    conn.execute("SELECT 1")
                self.ensure_schema()
                log.info("database ready")
                return
            except Exception as exc:  # noqa: BLE001 — retry during startup
                last = exc
                log.warning("database not ready (%s/%s): %s", attempt, attempts, exc)
                self.pool.close()
                time.sleep(delay)
        raise RuntimeError(f"database did not become ready: {last}") from last

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        with self.pool.connection() as conn:
            yield conn

    def ensure_schema(self) -> None:
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('gallery_metadata_schema'))")
            try:
                # One round-trip when the driver allows multi-statement strings.
                conn.execute(_SCHEMA)
                return
            except Exception:
                pass
            statements = [part.strip() for part in re.split(r";\s*(?:\n|$)", _SCHEMA) if part.strip()]
            for statement in statements:
                conn.execute(statement)

    # -- discovery ---------------------------------------------------------
    def upsert_discovered(self, assets: list[dict[str, Any]]) -> int:
        """Insert assets not seen before; update harmless identity fields.

        Existing rows are never requeued here. A human edit or a failed run is
        retried explicitly (``queue_asset(force=True)`` or the retry endpoint),
        which keeps Immich's own updatedAt churn from creating an infinite loop.
        """
        inserted = 0
        with self.pool.connection() as conn, conn.cursor() as cur:
            for asset in assets:
                cur.execute(
                    """
                    INSERT INTO assets (
                        asset_id, asset_type, original_file_name, live_photo_video_id, source_updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (asset_id) DO UPDATE SET
                        asset_type = EXCLUDED.asset_type,
                        original_file_name = EXCLUDED.original_file_name,
                        live_photo_video_id = EXCLUDED.live_photo_video_id,
                        updated_at = now()
                    WHERE assets.asset_type IS DISTINCT FROM EXCLUDED.asset_type
                       OR assets.original_file_name IS DISTINCT FROM EXCLUDED.original_file_name
                       OR assets.live_photo_video_id IS DISTINCT FROM EXCLUDED.live_photo_video_id
                    RETURNING (xmax = 0) AS inserted
                    """,
                    (
                        asset["id"],
                        asset.get("type") or "",
                        asset.get("originalFileName") or "",
                        asset.get("livePhotoVideoId") or None,
                        asset.get("updatedAt"),
                    ),
                )
                row = cur.fetchone()
                if row and row.get("inserted"):
                    inserted += 1
        return inserted

    def queue_asset(self, asset: dict[str, Any], *, force: bool = True) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO assets (
                    asset_id, asset_type, original_file_name, live_photo_video_id, source_updated_at, status
                )
                VALUES (%s, %s, %s, %s, %s, 'pending')
                ON CONFLICT (asset_id) DO UPDATE SET
                    asset_type = EXCLUDED.asset_type,
                    original_file_name = EXCLUDED.original_file_name,
                    live_photo_video_id = EXCLUDED.live_photo_video_id,
                    source_updated_at = EXCLUDED.source_updated_at,
                    status = CASE WHEN %s THEN 'pending' ELSE assets.status END,
                    attempts = CASE WHEN %s THEN 0 ELSE assets.attempts END,
                    next_attempt_at = now(),
                    last_error = CASE WHEN %s THEN NULL ELSE assets.last_error END,
                    updated_at = now()
                """,
                (
                    asset["id"],
                    asset.get("type") or "",
                    asset.get("originalFileName") or "",
                    asset.get("livePhotoVideoId") or None,
                    asset.get("updatedAt"),
                    force,
                    force,
                    force,
                ),
            )

    def trash_missing_assets(self, present_ids: set[str], *, reason: str) -> int:
        """Mirror Immich's trash: any local row absent from the inventory is trashed.

        Discovery is a complete walk of every non-trashed asset. A row that was
        queued (or already done) before its asset was moved to the trash is
        therefore absent from that walk. Marking it ``trashed`` keeps the local
        state and the console honest, and keeps the row out of the queue.
        """
        with self.pool.connection() as conn:
            result = conn.execute(
                """
                UPDATE assets SET
                    status = 'trashed',
                    last_error = %s,
                    next_attempt_at = now(),
                    updated_at = now()
                WHERE status <> 'processing'
                  AND NOT (asset_id = ANY(%s::text[]))
                  AND (status <> 'trashed' OR last_error IS DISTINCT FROM %s)
                """,
                (reason[:2000], list(present_ids), reason[:2000]),
            )
            return result.rowcount or 0

    def restore_seen_assets(self, seen_ids: set[str]) -> int:
        """Requeue rows that were only out of eligibility, not really processed.

        A restored trash item, an unhidden asset or an unlinked Live Photo clip
        is visible again. Its row may still be ``trashed`` or ``skipped`` from an
        earlier sync, and discovery deliberately never requeues rows on its own,
        so put it back in the queue here.
        """
        if not seen_ids:
            return 0
        with self.pool.connection() as conn:
            result = conn.execute(
                """
                UPDATE assets SET
                    status = 'pending',
                    attempts = 0,
                    last_error = NULL,
                    processed_at = NULL,
                    next_attempt_at = now(),
                    updated_at = now()
                WHERE status IN ('skipped', 'trashed')
                  AND asset_id = ANY(%s::text[])
                  AND last_error = ANY(%s::text[])
                """,
                (list(seen_ids), list(_RECOVERABLE_SKIPS)),
            )
            return result.rowcount or 0

    def skip_inactive_assets(self, asset_ids: set[str], *, reason: str) -> int:
        """Skip queued rows for hidden or offline assets Immich will not serve."""
        if not asset_ids:
            return 0
        with self.pool.connection() as conn:
            result = conn.execute(
                """
                UPDATE assets SET
                    status = 'skipped',
                    last_error = %s,
                    processed_at = now(),
                    next_attempt_at = now(),
                    updated_at = now()
                WHERE asset_id = ANY(%s::text[])
                  AND status IN ('pending', 'failed', 'dead')
                """,
                (reason[:2000], list(asset_ids)),
            )
            return result.rowcount or 0

    def mark_trashed(self, asset_id: str, reason: str) -> None:
        """Record that a queued asset moved to the Immich trash after discovery."""
        with self.pool.connection() as conn:
            conn.execute(
                """
                UPDATE assets SET
                    status = 'trashed',
                    last_error = %s,
                    next_attempt_at = now(),
                    updated_at = now()
                WHERE asset_id = %s
                """,
                (reason[:2000], asset_id),
            )

    def skip_live_photo_motions(self, video_ids: set[str], *, reason: str) -> int:
        """Skip motion clips that are linked to a still image (iPhone Live Photos).

        Immich normally marks these clips ``hidden``, but a clip can still be in
        the queue from before it was linked, and older imports can leave it
        visible. The still image is the asset Immich shows, so the clip never
        needs its own description or tags.
        """
        if not video_ids:
            return 0
        with self.pool.connection() as conn:
            result = conn.execute(
                """
                UPDATE assets SET
                    status = 'skipped',
                    last_error = %s,
                    processed_at = COALESCE(processed_at, now()),
                    next_attempt_at = now(),
                    updated_at = now()
                WHERE asset_id = ANY(%s::text[])
                  AND status <> 'processing'
                  AND (status <> 'skipped' OR last_error IS DISTINCT FROM %s)
                """,
                (reason[:2000], list(video_ids), reason[:2000]),
            )
            return result.rowcount or 0

    def is_live_photo_motion(self, asset_id: str) -> bool:
        """True when a still image in the library links to this video clip."""
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM assets WHERE live_photo_video_id = %s LIMIT 1",
                (asset_id,),
            ).fetchone()
        return row is not None

    def reset_processing(self) -> int:
        with self.pool.connection() as conn:
            result = conn.execute(
                "UPDATE assets SET status = 'pending', updated_at = now() WHERE status = 'processing'"
            )
            return result.rowcount or 0

    def close_open_runs(self) -> int:
        """Finish run rows a previous process left open.

        A drain killed mid-flight (a container recreate, a crash) never reaches its
        ``finish_run``, so the row keeps ``finished_at`` NULL and the console shows a
        job that is still running. A fresh process has nothing in flight, so any open
        row is stale by definition.
        """
        with self.pool.connection() as conn:
            result = conn.execute(
                "UPDATE runs SET finished_at = now(), "
                "detail = detail || '{\"interrupted\": true}'::jsonb "
                "WHERE finished_at IS NULL"
            )
            return result.rowcount or 0

    # -- queue -------------------------------------------------------------
    def claim(self, *, max_attempts: int) -> dict[str, Any] | None:
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute(
                """
                SELECT * FROM assets
                WHERE status IN ('pending', 'failed')
                  AND attempts < %s
                  AND next_attempt_at <= now()
                ORDER BY created_at, asset_id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
                """,
                (max_attempts,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE assets
                SET status = 'processing', attempts = attempts + 1, updated_at = now()
                WHERE asset_id = %s
                """,
                (row["asset_id"],),
            )
            row["status"] = "processing"
            row["attempts"] = int(row["attempts"]) + 1
            return row

    def mark_done(
        self,
        asset_id: str,
        *,
        source_updated_at: str | None,
        visual_caption: str | None,
        generated_description: str | None,
        description_written: str | None,
        tags: list[str],
        transcript: str | None,
        transcript_language: str | None,
        duration_s: float | None,
        metadata: dict[str, Any] | None = None,
        place_tags: list[Any] | None = None,
    ) -> None:
        place_tags_value = Jsonb(place_tags) if place_tags is not None else None
        with self.pool.connection() as conn:
            conn.execute(
                """
                UPDATE assets SET
                    status = 'done',
                    source_updated_at = COALESCE(%s, source_updated_at),
                    visual_caption = %s,
                    generated_description = %s,
                    description_written = COALESCE(%s, description_written),
                    tags = %s,
                    tags_pending = NULL,
                    place_tags = COALESCE(%s, place_tags),
                    place_tags_pending = CASE WHEN %s THEN NULL ELSE place_tags_pending END,
                    transcript = %s,
                    transcript_language = %s,
                    duration_s = %s,
                    metadata = %s,
                    last_error = NULL,
                    next_attempt_at = now(),
                    processed_at = now(),
                    updated_at = now()
                WHERE asset_id = %s
                """,
                (
                    source_updated_at,
                    visual_caption,
                    generated_description,
                    description_written,
                    Jsonb(tags),
                    place_tags_value,
                    place_tags is not None,
                    transcript,
                    transcript_language,
                    duration_s,
                    Jsonb(metadata or {}),
                    asset_id,
                ),
            )

    def mark_skipped(self, asset_id: str, reason: str, metadata: dict[str, Any] | None = None) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                UPDATE assets SET
                    status = 'skipped',
                    last_error = %s,
                    metadata = %s,
                    processed_at = now(),
                    next_attempt_at = now(),
                    updated_at = now()
                WHERE asset_id = %s
                """,
                (reason[:2000], Jsonb(metadata or {}), asset_id),
            )

    def mark_failed(self, asset_id: str, error: str, *, max_attempts: int, base_seconds: int) -> str:
        """Record a failure and return the resulting status (failed or dead)."""
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute("SELECT attempts FROM assets WHERE asset_id = %s FOR UPDATE", (asset_id,)).fetchone()
            attempts = int(row["attempts"]) if row else max_attempts
            status = "dead" if attempts >= max_attempts else "failed"
            delay = min(21600, base_seconds * (2 ** max(0, attempts - 1)))
            conn.execute(
                """
                UPDATE assets SET
                    status = %s,
                    last_error = %s,
                    next_attempt_at = %s,
                    updated_at = now()
                WHERE asset_id = %s
                """,
                (
                    status,
                    error[:4000],
                    datetime.now(UTC) + timedelta(seconds=delay),
                    asset_id,
                ),
            )
            return status

    # -- status / inspection ----------------------------------------------
    def stats(self, *, max_attempts: int = 3) -> dict[str, Any]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT status, count(*)::int AS count FROM assets GROUP BY status").fetchall()
            counts = {row["status"]: row["count"] for row in rows}
            total = sum(counts.values())
            last = conn.execute(
                "SELECT asset_id, original_file_name, processed_at FROM assets "
                "WHERE processed_at IS NOT NULL ORDER BY processed_at DESC LIMIT 1"
            ).fetchone()
            next_row = conn.execute(
                "SELECT min(next_attempt_at) AS next_attempt_at FROM assets "
                "WHERE status IN ('pending', 'failed') AND attempts < %s",
                (max_attempts,),
            ).fetchone()
            windows = conn.execute(
                """
                SELECT
                    count(*) FILTER (WHERE processed_at >= now() - interval '24 hours')::int AS processed_24h,
                    count(*) FILTER (WHERE processed_at >= now() - interval '7 days')::int AS processed_7d,
                    count(*) FILTER (WHERE processed_at >= now() - interval '30 days')::int AS processed_30d
                FROM assets
                """
            ).fetchone()
            recent = conn.execute(
                "SELECT id, kind, started_at, finished_at, discovered, processed, failed, detail "
                "FROM runs ORDER BY started_at DESC LIMIT 5"
            ).fetchall()
        return {
            "asset_counts": counts,
            "total": total,
            "pending": counts.get("pending", 0) + counts.get("failed", 0),
            "done": counts.get("done", 0),
            "failed": counts.get("failed", 0) + counts.get("dead", 0),
            "skipped": counts.get("skipped", 0),
            "trashed": counts.get("trashed", 0),
            "processing": counts.get("processing", 0),
            "processed_24h": windows["processed_24h"] if windows else 0,
            "processed_7d": windows["processed_7d"] if windows else 0,
            "processed_30d": windows["processed_30d"] if windows else 0,
            "last_processed": last,
            "next_attempt_at": next_row["next_attempt_at"] if next_row else None,
            "recent_runs": recent,
        }

    def failed_assets(self, limit: int = 50) -> list[dict[str, Any]]:
        """Failed and dead assets with their last error, newest first."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT asset_id, status, attempts, last_error, updated_at FROM assets "
                "WHERE status IN ('failed', 'dead') ORDER BY updated_at DESC LIMIT %s",
                (max(1, min(200, limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def requeue_window(self, window: str, *, asset_type: str | None = None) -> int:
        """Requeue processed assets in a time window so they are regenerated.

        ``failed``/``dead`` are always included, whatever the window: they have
        no successful ``processed_at`` to compare against, and retrying them is
        the main reason to press Re-run. ``skipped`` is never included — those
        assets are hidden, offline or Live Photo clips and would skip again.
        """
        clauses = ["status NOT IN ('processing', 'trashed', 'skipped')"]
        params: list[object] = []
        if asset_type:
            clauses.append("asset_type = %s")
            params.append(asset_type)
        if window == "failed":
            clauses.append("status IN ('failed', 'dead')")
        elif window != "all":
            hours = {"24h": 24, "7d": 24 * 7, "30d": 24 * 30}.get(window)
            if hours is None:
                raise ValueError(f"unknown window: {window}")
            clauses.append(
                "(status IN ('failed', 'dead') "
                "OR processed_at >= now() - (%s * interval '1 hour'))"
            )
            params.append(hours)
        statement = (
            "UPDATE assets SET status = 'pending', attempts = 0, next_attempt_at = now(), "
            "last_error = NULL, updated_at = now() WHERE " + " AND ".join(clauses)
        )
        with self.pool.connection() as conn:
            result = conn.execute(statement, tuple(params))
            return result.rowcount or 0

    # -- runtime settings --------------------------------------------------
    def settings_all(self) -> dict[str, str]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def setting_put(self, key: str, value: str) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (%s, %s)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()
                """,
                (key, value),
            )

    def setting_delete(self, key: str) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM settings WHERE key = %s", (key,))

    def list_assets(self, *, status: str | None, limit: int, offset: int) -> list[dict[str, Any]]:
        sql = """
            SELECT asset_id, asset_type, original_file_name, status, attempts,
                   last_error, tags, duration_s, transcript_language,
                   left(coalesce(transcript, ''), 240) AS transcript_preview,
                   processed_at, updated_at
            FROM assets
        """
        params: list[Any] = []
        if status:
            sql += " WHERE status = %s"
            params.append(status)
        sql += " ORDER BY updated_at DESC LIMIT %s OFFSET %s"
        params.extend([limit, offset])
        with self.pool.connection() as conn:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self.pool.connection() as conn:
            row = conn.execute("SELECT * FROM assets WHERE asset_id = %s", (asset_id,)).fetchone()
            return dict(row) if row is not None else None

    # -- tag vocabulary ----------------------------------------------------
    def alias_map(self) -> dict[str, str]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT alias, canonical FROM tag_aliases").fetchall()
        return {row["alias"]: row["canonical"] for row in rows}

    def alias_put(self, alias: str, canonical: str, *, origin: str = "ai") -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO tag_aliases (alias, canonical, origin) VALUES (%s, %s, %s)
                ON CONFLICT (alias) DO UPDATE SET canonical = EXCLUDED.canonical
                """,
                (alias, canonical, origin),
            )

    def vocabulary_embeddings(self) -> dict[str, list[float]]:
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT name, vector FROM tag_vocabulary WHERE vector IS NOT NULL"
            ).fetchall()
        out: dict[str, list[float]] = {}
        for row in rows:
            vector = row["vector"]
            if isinstance(vector, str):
                try:
                    vector = json.loads(vector)
                except (TypeError, ValueError):
                    vector = None
            if isinstance(vector, list) and vector:
                out[row["name"]] = vector
        return out

    def vocabulary_upsert(self, name: str, vector: list[float] | None, model: str | None) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO tag_vocabulary (name, vector, model) VALUES (%s, %s, %s)
                ON CONFLICT (name) DO UPDATE SET
                    vector = COALESCE(EXCLUDED.vector, tag_vocabulary.vector),
                    model = COALESCE(EXCLUDED.model, tag_vocabulary.model),
                    updated_at = now()
                """,
                (name, Jsonb(vector) if vector else None, model),
            )

    def vocabulary_bump(self, name: str) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO tag_vocabulary (name, uses) VALUES (%s, 1)
                ON CONFLICT (name) DO UPDATE SET uses = tag_vocabulary.uses + 1, updated_at = now()
                """,
                (name,),
            )

    def assets_with_tags(self) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            return conn.execute(
                "SELECT asset_id, tags FROM assets WHERE jsonb_array_length(tags) > 0"
            ).fetchall()

    def set_asset_tags(self, asset_id: str, tags: list[str]) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE assets SET tags = %s, updated_at = now() WHERE asset_id = %s",
                (Jsonb(tags), asset_id),
            )

    def set_pending_tags(self, asset_id: str, tags: list[str]) -> None:
        """Journal the desired Immich tags before changing asset associations."""
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE assets SET tags_pending = %s, updated_at = now() WHERE asset_id = %s",
                (Jsonb(tags), asset_id),
            )

    def clear_tag_vocabulary(self) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM tag_vocabulary")
            conn.execute("DELETE FROM tag_aliases")

    def reset_for_regeneration(self) -> int:
        with self.pool.connection() as conn:
            result = conn.execute(
                """
                UPDATE assets SET
                    tags = '[]'::jsonb,
                    status = 'pending',
                    attempts = 0,
                    next_attempt_at = now(),
                    last_error = NULL,
                    processed_at = NULL,
                    updated_at = now()
                WHERE status <> 'trashed'
                """
            )
            return result.rowcount or 0

    # -- place tags / geocoding -------------------------------------------
    def set_place_tags(self, asset_id: str, place_tags: list[Any]) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE assets SET place_tags = %s, updated_at = now() WHERE asset_id = %s",
                (Jsonb(place_tags), asset_id),
            )

    def set_pending_place_tags(self, asset_id: str, place_tags: list[Any]) -> None:
        """Journal the desired place tags before changing asset associations."""
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE assets SET place_tags_pending = %s, updated_at = now() WHERE asset_id = %s",
                (Jsonb(place_tags), asset_id),
            )

    def assets_for_geocode(self, *, limit: int = 0, only_missing: bool = True) -> list[dict[str, Any]]:
        """Assets to (re)geocode, newest first. Never touches ``processing`` rows."""
        sql = "SELECT asset_id, place_tags FROM assets WHERE status <> 'processing'"
        if only_missing:
            sql += " AND jsonb_array_length(place_tags) = 0"
        sql += " ORDER BY processed_at DESC NULLS LAST, asset_id"
        params: tuple[Any, ...] = ()
        if limit and limit > 0:
            sql += " LIMIT %s"
            params = (limit,)
        with self.pool.connection() as conn:
            return conn.execute(sql, params).fetchall()

    def geocode_cache_get(
        self, coord: str
    ) -> tuple[list[list[str]], dict[str, Any] | None] | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT pairs, payload FROM geocode_cache WHERE coord = %s", (coord,)
            ).fetchone()
        if not row:
            return None
        pairs = row["pairs"]
        if isinstance(pairs, str):
            try:
                pairs = json.loads(pairs)
            except (TypeError, ValueError):
                return None
        if not isinstance(pairs, list):
            return None
        normalized = [
            [str(pair[0]), str(pair[1])]
            for pair in pairs
            if isinstance(pair, list | tuple) and len(pair) == 2
        ]
        payload = row.get("payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                payload = None
        return normalized, payload if isinstance(payload, dict) else None

    def geocode_cache_put(
        self, coord: str, pairs: list[list[str]], payload: dict[str, Any] | None
    ) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO geocode_cache (coord, pairs, payload) VALUES (%s, %s, %s)
                ON CONFLICT (coord) DO UPDATE SET
                    pairs = EXCLUDED.pairs,
                    payload = EXCLUDED.payload,
                    fetched_at = now()
                """,
                (coord, Jsonb(pairs), Jsonb(payload) if payload else None),
            )

    # -- runs --------------------------------------------------------------
    def start_run(self, kind: str, detail: dict[str, Any] | None = None) -> int:
        with self.pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO runs (kind, detail) VALUES (%s, %s) RETURNING id",
                (kind, Jsonb(detail or {})),
            ).fetchone()
            return int(row["id"])

    def finish_run(
        self,
        run_id: int,
        *,
        discovered: int = 0,
        processed: int = 0,
        failed: int = 0,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                UPDATE runs SET finished_at = now(), discovered = %s, processed = %s,
                    failed = %s, detail = %s
                WHERE id = %s
                """,
                (discovered, processed, failed, Jsonb(detail or {}), run_id),
            )
            days = config.settings.runs_retention_days
            if days > 0:
                # The console only reads the last few runs, so unbounded growth
                # buys nothing. Open rows are never touched: a killed drain still
                # needs its `interrupted` marker.
                conn.execute(
                    """
                    DELETE FROM runs
                    WHERE finished_at IS NOT NULL
                      AND started_at < now() - make_interval(days => %s::int)
                    """,
                    (days,),
                )
