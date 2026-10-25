"""Visual search with a relevance cutoff.

Immich's smart search returns the top-N assets ordered by CLIP distance but with
no cutoff and no score, so a small library looks like an untrimmed list. This
module asks Immich's machine-learning service for the query embedding, scores it
against the ``smart_search`` vectors, and returns only the matches inside a
distance threshold — with the score.

It reads Immich's database **read-only** (the ``gallery_search_ro`` role) purely
to fetch the CLIP vectors Immich already computed; it never writes to it. The
model name is read from Immich's own system config, so it follows model changes
automatically.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import psycopg

from . import config

log = logging.getLogger("gallery-metadata.visual")

_DEFAULT_MODEL = "ViT-B-32__openai"

_CLIP_MODEL_CACHE: dict[str, Any] = {"model": None, "at": 0.0}
_CLIP_MODEL_TTL_S = 300.0


class VisualSearchError(RuntimeError):
    pass


def _normalize_model(name: str | None) -> str:
    if not name:
        return config.settings.visual_model or _DEFAULT_MODEL
    return name.split("/")[-1].strip() or _DEFAULT_MODEL


def _clip_model(dsn: str) -> str:
    """Read the configured CLIP model from Immich's system config."""
    import time

    cached_at = float(_CLIP_MODEL_CACHE.get("at") or 0.0)
    if _CLIP_MODEL_CACHE.get("model") and time.monotonic() - cached_at < _CLIP_MODEL_TTL_S:
        return str(_CLIP_MODEL_CACHE["model"])
    try:
        with psycopg.connect(dsn) as conn:
            row = conn.execute(
                "SELECT value->'machineLearning'->'clip'->>'modelName' "
                "FROM system_metadata WHERE key = 'system-config'"
            ).fetchone()
    except Exception as exc:  # noqa: BLE001 — fall back to the configured default
        log.warning("could not read Immich CLIP model: %s", exc)
        model = _normalize_model(config.settings.visual_model)
        _CLIP_MODEL_CACHE.update(model=model, at=time.monotonic())
        return model
    model = _normalize_model(row[0] if row else config.settings.visual_model)
    _CLIP_MODEL_CACHE.update(model=model, at=time.monotonic())
    return model


def _encode_text(query: str, model: str, language: str | None) -> str:
    entries = {"clip": {"textual": {"modelName": model, "options": {"language": language}}}}
    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                f"{config.settings.visual_ml_url}/predict",
                data={"entries": json.dumps(entries), "text": query},
            )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise VisualSearchError(f"machine learning unavailable: {exc}") from exc
    try:
        return str(response.json()["clip"])
    except (KeyError, ValueError) as exc:
        raise VisualSearchError("machine learning returned no embedding") from exc


def _encode_image(image_bytes: bytes, model: str) -> str:
    entries = {"clip": {"visual": {"modelName": model}}}
    try:
        with httpx.Client(timeout=httpx.Timeout(120.0, read=600.0)) as client:
            response = client.post(
                f"{config.settings.visual_ml_url}/predict",
                data={"entries": json.dumps(entries)},
                files={"image": ("reference.jpg", image_bytes, "image/jpeg")},
            )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise VisualSearchError(f"machine learning unavailable: {exc}") from exc
    try:
        return str(response.json()["clip"])
    except (KeyError, ValueError) as exc:
        raise VisualSearchError("machine learning returned no embedding") from exc


def _score(dsn: str, vector: str, limit: int) -> list[dict[str, Any]]:
    sql = """
        SELECT s."assetId"::text AS asset_id,
               a."originalFileName" AS file_name,
               a.type AS asset_type,
               a.duration AS duration_ms,
               (s.embedding <=> %s::vector)::float8 AS distance
        FROM smart_search s
        JOIN asset a ON a.id = s."assetId"
        WHERE a."deletedAt" IS NULL
        ORDER BY distance
        LIMIT %s
    """
    try:
        with psycopg.connect(dsn) as conn:
            rows = conn.execute(sql, (vector, limit)).fetchall()
    except psycopg.Error as exc:
        raise VisualSearchError(f"could not score embeddings: {exc}") from exc
    return [
        {
            "asset_id": row[0],
            "file_name": row[1],
            "asset_type": row[2],
            "duration_ms": row[3],
            "distance": round(float(row[4]), 4),
        }
        for row in rows
    ]


def search(
    query: str,
    *,
    language: str | None = None,
    threshold: float | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    query = (query or "").strip()
    if not query:
        raise VisualSearchError("query is required")
    if not config.settings.immich_db_dsn:
        raise VisualSearchError("GALLERY_IMMICH_DB_DSN is not set")

    limit = max(1, min(200, limit or config.settings.visual_limit))
    threshold = config.settings.visual_threshold if threshold is None else threshold

    model = _clip_model(config.settings.immich_db_dsn)
    vector = _encode_text(query, model, language or None)
    # Fetch a wider set than the limit so the threshold has something to cut.
    scored = _score(config.settings.immich_db_dsn, vector, max(limit * 4, 100))
    matches = [row for row in scored if row["distance"] <= threshold][:limit]

    return {
        "source": "text",
        "query": query,
        "model": model,
        "threshold": threshold,
        "scanned": len(scored),
        "matches": matches,
    }


def search_image(
    image_bytes: bytes,
    *,
    threshold: float | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Score an uploaded reference image against the library's CLIP vectors."""
    if not image_bytes:
        raise VisualSearchError("image is required")
    if not config.settings.immich_db_dsn:
        raise VisualSearchError("GALLERY_IMMICH_DB_DSN is not set")

    limit = max(1, min(200, limit or config.settings.visual_limit))
    threshold = config.settings.visual_threshold if threshold is None else threshold

    model = _clip_model(config.settings.immich_db_dsn)
    vector = _encode_image(image_bytes, model)
    scored = _score(config.settings.immich_db_dsn, vector, max(limit * 4, 100))
    matches = [row for row in scored if row["distance"] <= threshold][:limit]

    return {
        "source": "image",
        "model": model,
        "threshold": threshold,
        "scanned": len(scored),
        "matches": matches,
    }
