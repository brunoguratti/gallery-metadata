"""FastAPI control surface for the gallery metadata worker.

The service is intentionally not published by Caddy. It lives on the internal
``lab_app``/``lab_data``/``lab_gallery`` networks and exposes a small local API
for health checks, discovery, queue inspection and manual runs.
"""

from __future__ import annotations

import base64
import binascii
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import config, reference_analysis, runtime, visual
from .db import Store
from .gateway import GatewayClient
from .immich import ImmichClient, ImmichError
from .service import MetadataService
from .worker import Worker

log = logging.getLogger("gallery-metadata.main")

store: Store | None = None
immich: ImmichClient | None = None
gateway: GatewayClient | None = None
worker: Worker | None = None


def _store() -> Store:
    if store is None:
        raise HTTPException(status_code=503, detail="store is not ready")
    return store


def _worker() -> Worker:
    if worker is None:
        raise HTTPException(status_code=503, detail="worker is not ready")
    return worker


def _require_configured() -> None:
    if not config.settings.immich_api_key:
        raise HTTPException(
            status_code=409,
            detail="GALLERY_METADATA_IMMICH_API_KEY is not set; create a scoped Immich API key first",
        )
    if not config.settings.ai_gateway_token:
        raise HTTPException(
            status_code=409,
            detail="GALLERY_AI_GATEWAY_TOKEN is not set; run scripts/setup/setup-gallery-token.sh",
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    global store, immich, gateway, worker
    if not config.settings.db_dsn:
        raise RuntimeError("GALLERY_METADATA_DB_DSN is not set")

    store = Store(config.settings.db_dsn)
    store.open()
    _sweep_stale_tempdirs()
    runtime.load(store)
    immich = ImmichClient()
    gateway = GatewayClient()
    service = MetadataService(store, immich, gateway)
    worker = Worker(store, immich, service)
    worker.start()
    log.info("gallery metadata worker started")
    try:
        yield
    finally:
        worker.stop()
        service.close()
        immich.close()
        gateway.close()
        store.close()
        log.info("gallery metadata worker stopped")


app = FastAPI(
    title="gallery-metadata",
    version="0.1.0",
    description="Descriptions, tags and transcripts for the home Immich library",
    lifespan=lifespan,
)

reference_analysis.install(app)


class RunRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1, le=500)
    sync: bool = True


class SettingsRequest(BaseModel):
    auto_tags: bool | None = None
    auto_description: bool | None = None
    auto_drain: bool | None = None
    max_tags: int | None = Field(default=None, ge=1, le=20)
    ai_language: str | None = Field(default=None, max_length=16)
    tag_match_threshold: float | None = Field(default=None, ge=0.5, le=0.99)
    summary_ledger: bool | None = None
    summary_verify: bool | None = None


class RequeueRequest(BaseModel):
    window: Literal["failed", "24h", "7d", "30d", "all"] = "24h"
    asset_type: Literal["IMAGE", "VIDEO"] | None = None
    limit: int | None = Field(default=None, ge=1, le=2000)
    sync: bool = False


class VisualSearchRequest(BaseModel):
    query: str | None = Field(default=None, max_length=500)
    image_b64: str | None = Field(default=None, description="base64 JPEG/PNG reference image")
    language: str | None = Field(default=None, max_length=16)
    threshold: float | None = Field(default=None, ge=0.1, le=1.2)
    limit: int | None = Field(default=None, ge=1, le=100)


class AssetActionRequest(BaseModel):
    force: bool = True


def _sweep_stale_tempdirs() -> int:
    """Remove orphaned per-job temp dirs left by interrupted runs.

    Each video job downloads its original into ``tempfile.TemporaryDirectory``
    (``gallery-metadata-*``), removed on exit — but a SIGKILL or container
    restart mid-job orphans it. A fresh boot means no live jobs, so anything
    matching the prefix is safe to delete.
    """
    import shutil
    import tempfile

    count = 0
    tmp = Path(tempfile.gettempdir())
    try:
        entries = list(tmp.glob("gallery-metadata-*")) + list(tmp.glob("creative-reference-*"))
    except OSError as exc:
        log.warning("temp sweep skipped: %s", exc)
        return 0
    for entry in entries:
        try:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            count += 1
        except OSError as exc:
            log.warning("temp sweep could not remove %s: %s", entry, exc)
    if count:
        log.info("temp sweep removed %d stale job directorie(s)", count)
    return count


def _iso(epoch: float | None) -> str | None:
    if not epoch:
        return None
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "gallery-metadata",
        "version": "0.1.0",
        "endpoints": [
            "GET /healthz",
            "GET /api/status",
            "POST /api/sync",
            "POST /api/run",
            "GET /api/assets",
            "POST /api/assets/{id}/process",
            "POST /api/pause",
            "POST /api/resume",
        ],
    }


@app.get("/healthz")
def healthz() -> JSONResponse:
    db_ready = False
    db_error: str | None = None
    try:
        with _store().connection() as conn:
            conn.execute("SELECT 1").fetchone()
        db_ready = True
    except Exception as exc:  # noqa: BLE001 — health reports, never raises
        db_error = f"{type(exc).__name__}: {exc}"

    dependency = {
        "immich": {
            "configured": bool(config.settings.immich_api_key),
            "reachable": bool(immich and immich.configured and immich.ping()),
        },
        "ai_gateway": gateway.health() if gateway else {"reachable": False, "error": "not ready"},
    }
    payload: dict[str, Any] = {
        "ok": db_ready,
        "service": "gallery-metadata",
        "database": {"ready": db_ready, **({"error": db_error} if db_error else {})},
        **dependency,
        "worker": _worker().status() if worker else {"running": False},
    }
    return JSONResponse(status_code=200 if db_ready else 503, content=payload)


@app.get("/api/ready")
def ready() -> dict[str, Any]:
    with _store().connection() as conn:
        conn.execute("SELECT 1").fetchone()
    return {"ready": True}


@app.get("/api/status")
def status() -> dict[str, Any]:
    stats = _store().stats(max_attempts=config.settings.max_attempts)
    payload = _worker().status()
    return {
        "worker": {
            **payload,
            "last_sync_at": _iso(payload.get("last_sync_at")),
            "last_drain_at": _iso(payload.get("last_drain_at")),
            "started_at": _iso(payload.get("started_at")),
        },
        "stats": stats,
        "config": {
            "immich_url": config.settings.immich_url,
            "vision_model": config.settings.vision_model,
            "tag_model": config.settings.tag_model,
            "summary_model": config.settings.summary_model,
            "whisper_model": config.settings.whisper_model,
            "ai_language": runtime.get_str("ai_language", config.settings.ai_language),
            "auto_description": runtime.get_bool("auto_description", config.settings.auto_description),
            "auto_tags": runtime.get_bool("auto_tags", config.settings.auto_tags),
            "auto_drain": runtime.get_bool("auto_drain", config.settings.auto_drain),
            "sync_interval_seconds": config.settings.sync_interval_seconds,
            "idle_drain_seconds": config.settings.idle_drain_seconds,
            "runs_retention_days": config.settings.runs_retention_days,
            "max_video_seconds": config.settings.max_video_seconds,
            "video_frames": config.settings.video_frames,
            "max_attempts": config.settings.max_attempts,
            # Where each effective value above came from: a key here was set at
            # runtime by the console and is not the environment default.
            "overrides": runtime.overrides(),
            "geocode": {
                "enabled": config.settings.geocode_enabled,
                "url": config.settings.geocoder_url,
                "configured": bool(
                    config.settings.geocode_enabled and config.settings.geocoder_user_agent
                ),
                "fields": [
                    name
                    for name in ("place", "street", "area", "city", "region", "country")
                    if getattr(config.settings, f"geocode_{name}")
                ],
            },
        },
    }


@app.get("/api/failed")
def failed(limit: int = 50) -> dict[str, Any]:
    """Failed and dead assets with the error that stopped them. Powers the
    console's failure details and the notifier's daytime gallery watch."""
    _require_configured()
    return {"failed": _store().failed_assets(limit)}


@app.post("/api/sync")
def sync() -> dict[str, Any]:
    _require_configured()
    _worker().request_sync()
    return {"accepted": True, "action": "sync"}


@app.post("/api/run")
def run(
    request: RunRequest | None = None,
    limit: int | None = Query(default=None, ge=1, le=500),
) -> dict[str, Any]:
    _require_configured()
    request = request or RunRequest()
    effective_limit = request.limit or limit
    if request.sync:
        _worker().request_sync()
    _worker().request_run(effective_limit)
    return {"accepted": True, "action": "run", "limit": effective_limit, "sync": request.sync}


def _settings_payload() -> dict[str, Any]:
    return {
        "effective": {
            "auto_tags": runtime.get_bool("auto_tags", config.settings.auto_tags),
            "auto_description": runtime.get_bool("auto_description", config.settings.auto_description),
            "auto_drain": runtime.get_bool("auto_drain", config.settings.auto_drain),
            "max_tags": runtime.get_int("max_tags", config.settings.max_tags),
            "ai_language": runtime.get_str("ai_language", config.settings.ai_language),
            "tag_match_threshold": runtime.get_float(
                "tag_match_threshold", config.settings.tag_match_threshold
            ),
            "vision_model": config.settings.vision_model,
            "tag_model": config.settings.tag_model,
            "summary_model": config.settings.summary_model,
            "ledger_model": config.settings.ledger_model or config.settings.summary_model,
            "summary_ledger": runtime.get_bool("summary_ledger", config.settings.summary_ledger),
            "summary_verify": runtime.get_bool("summary_verify", config.settings.summary_verify),
            "embed_model": config.settings.embed_model,
            "whisper_model": config.settings.whisper_model,
            "description_max_chars": config.settings.description_max_chars,
            "max_video_seconds": config.settings.max_video_seconds,
            "video_summary": config.settings.video_summary,
            "video_frames": config.settings.video_frames,
            "sync_interval_seconds": config.settings.sync_interval_seconds,
        },
        "overrides": runtime.overrides(),
        "overridable": sorted(runtime.OVERRIDABLE),
    }


@app.get("/api/settings")
def settings_get() -> dict[str, Any]:
    return _settings_payload()


@app.put("/api/settings")
def settings_put(request: SettingsRequest) -> dict[str, Any]:
    try:
        runtime.set_many(_store(), request.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _settings_payload()


@app.post("/api/requeue")
def requeue(request: RequeueRequest | None = None) -> dict[str, Any]:
    _require_configured()
    request = request or RequeueRequest()
    count = _store().requeue_window(request.window, asset_type=request.asset_type)
    if request.sync:
        _worker().request_sync()
    # Drain the requeued batch in one pass (the drain loop caps at 500/call).
    _worker().request_run(request.limit or count or None)
    return {
        "accepted": True,
        "window": request.window,
        "asset_type": request.asset_type,
        "requeued": count,
        "limit": request.limit,
    }


_MAX_REFERENCE_BYTES = 10 * 1024 * 1024


def _decode_reference(value: str) -> bytes:
    if value.startswith("data:"):
        value = value.split(",", 1)[-1]
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=400, detail="image_b64 is not valid base64") from exc
    if not raw:
        raise HTTPException(status_code=400, detail="image_b64 is empty")
    if len(raw) > _MAX_REFERENCE_BYTES:
        raise HTTPException(status_code=413, detail="reference image is too large (max 10 MB)")
    return raw


@app.post("/api/visual-search")
def visual_search(request: VisualSearchRequest) -> dict[str, Any]:
    """Score a text query or a reference image against Immich's CLIP vectors."""
    try:
        if request.image_b64:
            return visual.search_image(
                _decode_reference(request.image_b64),
                threshold=request.threshold,
                limit=request.limit,
            )
        if request.query and request.query.strip():
            return visual.search(
                request.query,
                language=request.language,
                threshold=request.threshold,
                limit=request.limit,
            )
    except visual.VisualSearchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail="query or image_b64 is required")


@app.get("/api/visual-search/thumbnail/{asset_id}")
def visual_thumbnail(asset_id: str) -> Response:
    if immich is None:
        raise HTTPException(status_code=503, detail="immich client is not ready")
    try:
        image = immich.thumbnail(asset_id)
    except ImmichError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(content=image, media_type="image/jpeg")


@app.post("/api/pause")
def pause() -> dict[str, Any]:
    _worker().pause()
    return {"paused": True}


@app.post("/api/resume")
def resume() -> dict[str, Any]:
    _worker().resume()
    return {"paused": False}


@app.get("/api/assets")
def list_assets(
    status_filter: Literal[
        "pending", "processing", "done", "skipped", "failed", "dead", "trashed"
    ] | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    rows = _store().list_assets(status=status_filter, limit=limit, offset=offset)
    return {"items": rows, "limit": limit, "offset": offset}


@app.get("/api/assets/{asset_id}")
def get_asset(asset_id: str) -> dict[str, Any]:
    row = _store().get_asset(asset_id)
    if row is None:
        raise HTTPException(status_code=404, detail="asset is not in the worker database")
    return row


@app.post("/api/assets/{asset_id}/process")
def process_asset(asset_id: str, request: AssetActionRequest | None = None) -> dict[str, Any]:
    _require_configured()
    assert immich is not None
    try:
        asset = immich.get_asset(asset_id)
    except ImmichError as exc:
        if exc.status == 404:
            raise HTTPException(status_code=404, detail="asset not found in Immich") from exc
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    force = request.force if request else True
    _store().queue_asset(asset, force=force)
    _worker().request_run(1)
    return {"queued": True, "asset_id": asset_id, "force": force}
