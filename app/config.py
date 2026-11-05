"""Runtime configuration for the gallery metadata worker.

Every value comes from the environment provided by ``compose/gallery/metadata.env``.
The defaults are deliberately conservative: one job at a time, a small
Whisper model in the lab's local whisper service, and no writes to Immich until an API key and AI token exist.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    immich_url: str = _env("IMMICH_URL", "http://immich-server:2283").rstrip("/")
    immich_api_key: str = _env("GALLERY_METADATA_IMMICH_API_KEY")
    db_dsn: str = _env("GALLERY_METADATA_DB_DSN")

    ai_gateway_url: str = _env("AI_GATEWAY_URL", "http://ai-gateway:8080").rstrip("/")
    ai_gateway_token: str = _env("GALLERY_AI_GATEWAY_TOKEN")
    vision_model: str = _env("GALLERY_VISION_MODEL", "moondream")
    tag_model: str = _env("GALLERY_TAG_MODEL", "llama3.2:3b")
    summary_model: str = _env("GALLERY_SUMMARY_MODEL", "command-a-plus-05-2026")
    ai_language: str = _env("GALLERY_AI_LANGUAGE", "en")

    # Speech-to-text runs in the lab's shared `whisper` service (ai layer).
    whisper_url: str = _env("WHISPER_URL", "http://whisper:8098").rstrip("/")
    whisper_timeout_seconds: float = max(30.0, _float("WHISPER_TIMEOUT_SECONDS", 3600.0))
    whisper_model: str = _env("WHISPER_MODEL", "small")
    whisper_language: str = _env("WHISPER_LANGUAGE")
    whisper_beam: int = max(1, _int("WHISPER_BEAM", 1))
    whisper_vad: bool = _bool("WHISPER_VAD", True)

    tag_color: str = _env("GALLERY_TAG_COLOR", "#8b5cf6")
    max_tags: int = max(1, min(20, _int("GALLERY_MAX_TAGS", 8)))
    description_max_chars: int = max(80, min(4000, _int("GALLERY_DESCRIPTION_MAX_CHARS", 240)))
    auto_description: bool = _bool("GALLERY_AUTO_DESCRIPTION", True)
    auto_tags: bool = _bool("GALLERY_AUTO_TAGS", True)

    # Embedding-based tag vocabulary: a new suggestion at/above the threshold is
    # mapped onto an existing tag instead of creating a variant ("dogs" -> "dog").
    # The model tags freely; there is no hardcoded vocabulary cap.
    embed_model: str = _env("GALLERY_EMBED_MODEL", "nomic-embed-text")
    tag_match_threshold: float = min(0.99, max(0.5, _float("GALLERY_TAG_MATCH_THRESHOLD", 0.84)))

    worker_enabled: bool = _bool("GALLERY_WORKER_ENABLED", True)
    auto_drain: bool = _bool("GALLERY_AUTO_DRAIN", False)
    sync_interval_seconds: int = max(300, _int("GALLERY_SYNC_INTERVAL_SECONDS", 21600))
    startup_delay_seconds: int = max(0, _int("GALLERY_STARTUP_DELAY_SECONDS", 30))
    batch_size: int = max(1, min(500, _int("GALLERY_BATCH_SIZE", 25)))
    max_attempts: int = max(1, min(20, _int("GALLERY_MAX_ATTEMPTS", 3)))
    poll_seconds: int = max(2, _int("GALLERY_POLL_SECONDS", 10))
    # Continuous drain only. An empty pass sleeps this long instead of
    # poll_seconds so an idle library is not polled every ten seconds.
    idle_drain_seconds: int = max(10, _int("GALLERY_IDLE_DRAIN_SECONDS", 60))
    retry_base_seconds: int = max(30, _int("GALLERY_RETRY_BASE_SECONDS", 300))

    # Finished run rows are pruned after this many days. 0 keeps them forever.
    runs_retention_days: int = max(0, _int("GALLERY_RUNS_RETENTION_DAYS", 30))

    max_video_seconds: float = max(0.0, _float("GALLERY_MAX_VIDEO_SECONDS", 3600))
    video_frames: int = max(1, min(8, _int("GALLERY_VIDEO_FRAMES", 6)))
    video_frame_max_width: int = max(256, min(2048, _int("GALLERY_VIDEO_FRAME_MAX_WIDTH", 768)))
    video_summary: bool = _bool("GALLERY_VIDEO_SUMMARY", True)
    # Continuity ledger: reconcile noisy frame captions before writing the
    # summary, so a red shirt in one frame and a "pink shirt" in another does
    # not become a wardrobe change. The verifier is a local second check that
    # only runs when the ledger found a disagreement.
    summary_ledger: bool = _bool("GALLERY_SUMMARY_LEDGER", True)
    summary_verify: bool = _bool("GALLERY_SUMMARY_VERIFY", True)
    ledger_model: str = _env("GALLERY_LEDGER_MODEL")
    ledger_value_similarity: float = min(
        0.999, max(0.5, _float("GALLERY_LEDGER_VALUE_SIMILARITY", 0.95))
    )
    max_transcript_chars: int = max(1000, _int("GALLERY_MAX_TRANSCRIPT_CHARS", 8000))
    ffmpeg_timeout_seconds: int = max(60, _int("GALLERY_FFMPEG_TIMEOUT_SECONDS", 3600))
    immich_timeout_seconds: float = max(5.0, _float("GALLERY_IMMICH_TIMEOUT_SECONDS", 60))
    download_timeout_seconds: float = max(30.0, _float("GALLERY_DOWNLOAD_TIMEOUT_SECONDS", 900))
    gateway_timeout_seconds: float = max(10.0, _float("GALLERY_GATEWAY_TIMEOUT_SECONDS", 180))

    # Visual search: read Immich's CLIP vectors read-only and score them here so
    # the console can show a thresholded, ranked list with scores.
    immich_db_dsn: str = _env("GALLERY_IMMICH_DB_DSN")
    visual_ml_url: str = _env("GALLERY_VISUAL_ML_URL", "http://immich-machine-learning:3003").rstrip("/")
    visual_model: str = _env("GALLERY_VISUAL_MODEL", "ViT-B-32__openai")
    visual_threshold: float = min(1.2, max(0.1, _float("GALLERY_VISUAL_THRESHOLD", 0.90)))
    visual_limit: int = max(1, min(200, _int("GALLERY_VISUAL_LIMIT", 24)))

    # Reverse geocoding via an OSM Nominatim endpoint: turn an asset's EXIF GPS
    # into hierarchical place tags (place/High Park, street/Queen St W, area/…).
    # Off by default, and inert without a User-Agent (required by the usage
    # policy). Immich's own geocoder stays city-only; these are ordinary tags.
    geocode_enabled: bool = _bool("GALLERY_GEOCODE_ENABLED", False)
    geocoder_url: str = _env("GALLERY_GEOCODER_URL", "https://nominatim.openstreetmap.org").rstrip("/")
    geocoder_user_agent: str = _env("GALLERY_GEOCODER_USER_AGENT")
    geocoder_min_interval_seconds: float = max(0.0, _float("GALLERY_GEOCODER_MIN_INTERVAL_SECONDS", 1.1))
    geocoder_timeout_seconds: float = max(5.0, _float("GALLERY_GEOCODER_TIMEOUT_SECONDS", 20))
    geocode_language: str = _env("GALLERY_GEOCODE_LANGUAGE", "en")
    geocode_zoom: int = max(3, min(18, _int("GALLERY_GEOCODE_ZOOM", 18)))
    geocode_cache_decimals: int = max(2, min(7, _int("GALLERY_GEOCODE_CACHE_DECIMALS", 4)))
    geocode_place: bool = _bool("GALLERY_GEOCODE_PLACE", True)
    geocode_street: bool = _bool("GALLERY_GEOCODE_STREET", True)
    geocode_area: bool = _bool("GALLERY_GEOCODE_AREA", True)
    geocode_city: bool = _bool("GALLERY_GEOCODE_CITY", False)
    geocode_region: bool = _bool("GALLERY_GEOCODE_REGION", False)
    geocode_country: bool = _bool("GALLERY_GEOCODE_COUNTRY", False)
    geocode_parent_color: str = _env("GALLERY_GEOCODE_PARENT_COLOR", "#0ea5e9")


settings = Settings()
