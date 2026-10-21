"""Turn one Immich asset into a description, tags and a transcript."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import config, metadata, runtime, transcribe
from .db import Store
from .gateway import GatewayClient, GatewayError
from .immich import ImmichClient, ImmichError
from .media import extract_audio
from .tagvocab import TagVocabulary

log = logging.getLogger("gallery-metadata.service")


class ServiceError(RuntimeError):
    pass


@dataclass
class Outcome:
    status: str = "done"
    source_updated_at: str | None = None
    visual_caption: str | None = None
    generated_description: str | None = None
    description_written: str | None = None
    tags: list[str] = field(default_factory=list)
    transcript: str | None = None
    transcript_language: str | None = None
    duration_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    skip_reason: str | None = None


class MetadataService:
    def __init__(self, store: Store, immich: ImmichClient, gateway: GatewayClient) -> None:
        self.store = store
        self.immich = immich
        self.gateway = gateway
        self.tags = TagVocabulary(store, immich, gateway)

    def _visual_caption(self, asset: dict[str, Any]) -> tuple[str | None, str | None]:
        asset_id = str(asset["id"])
        note_parts = [str(asset.get("originalFileName") or "")]
        captured = str(asset.get("localDateTime") or "")[:10]
        if captured:
            note_parts.append(captured)
        note = ", ".join(part for part in note_parts if part)
        try:
            image = self.immich.thumbnail(asset_id)
            return self.gateway.describe_image(image, note=note), None
        except (ImmichError, GatewayError) as exc:
            log.warning("visual caption failed for %s: %s", asset_id, exc)
            return None, f"{type(exc).__name__}: {exc}"

    def _transcript(
        self,
        asset: dict[str, Any],
        out: Outcome,
        tmp: Path,
    ) -> str | None:
        asset_id = str(asset["id"])
        duration = out.duration_s
        if config.settings.max_video_seconds and duration and duration > config.settings.max_video_seconds:
            out.metadata["transcript_skipped"] = (
                f"video is {duration:.0f}s, limit is {config.settings.max_video_seconds:.0f}s"
            )
            return None

        source = tmp / "source"
        wav = tmp / "audio.wav"
        try:
            self.immich.download_original(asset_id, source)
        except ImmichError as exc:
            out.metadata["transcript_error"] = f"{type(exc).__name__}: {exc}"
            return None
        try:
            if not extract_audio(source, wav):
                out.metadata["transcript_error"] = "no audio track"
                return None
            result = transcribe.transcribe(wav)
        except Exception as exc:  # noqa: BLE001 — transcription is best-effort
            log.warning("transcription failed for %s: %s", asset_id, exc)
            out.metadata["transcript_error"] = f"{type(exc).__name__}: {exc}"
            return None
        finally:
            source.unlink(missing_ok=True)
            wav.unlink(missing_ok=True)

        out.transcript_language = result.get("language")
        if not out.duration_s and result.get("duration_s"):
            out.duration_s = float(result["duration_s"])
        text = str(result.get("text") or "").strip()
        return text or None

    def process(self, row: dict[str, Any]) -> Outcome:
        if not self.immich.configured:
            raise ServiceError("GALLERY_METADATA_IMMICH_API_KEY is not set")
        if not self.gateway.configured:
            raise ServiceError("GALLERY_AI_GATEWAY_TOKEN is not set")

        asset_id = str(row["asset_id"])
        asset = self.immich.get_asset(asset_id)
        out = Outcome(source_updated_at=asset.get("updatedAt"))

        if asset.get("isTrashed") or asset.get("isOffline"):
            out.status = "skipped"
            out.skip_reason = "asset is trashed or offline"
            return out
        asset_type = str(asset.get("type") or "")
        if asset_type not in {"IMAGE", "VIDEO"}:
            out.status = "skipped"
            out.skip_reason = f"unsupported asset type: {asset_type or 'unknown'}"
            return out

        duration_ms = asset.get("duration")
        if isinstance(duration_ms, (int, float)) and duration_ms > 0:
            out.duration_s = round(float(duration_ms) / 1000.0, 2)

        caption, caption_error = self._visual_caption(asset)
        out.visual_caption = caption
        if caption_error:
            out.metadata["caption_error"] = caption_error

        transcript: str | None = None
        if asset_type == "VIDEO":
            with tempfile.TemporaryDirectory(prefix="gallery-metadata-") as temp:
                transcript = self._transcript(asset, out, Path(temp))
            out.transcript = transcript

        if not caption and not transcript:
            raise ServiceError("no visual caption or transcript was produced")

        # Use the rich caption as the primary description, LLM only for tags
        # Clean up the caption for use as description
        description = metadata.clamp_text(caption, config.settings.description_max_chars)
        out.visual_caption = caption

        # LLM only for tags (and transcript integration for videos)
        raw_text = ""
        try:
            messages = metadata.build_analysis_messages(
                asset,
                caption=caption,
                transcript=transcript,
                language=runtime.get_str("ai_language", config.settings.ai_language),
                max_tags=runtime.get_int("max_tags", config.settings.max_tags),
                max_transcript_chars=config.settings.max_transcript_chars,
            )
            raw_text = self.gateway.chat_text(messages)
        except GatewayError as exc:
            log.warning("analysis model failed for %s: %s", asset_id, exc)
            out.metadata["tag_model_error"] = f"{type(exc).__name__}: {exc}"

        # Only extract tags from model output; keep the rich caption as description
        _, tags = metadata.normalise_analysis(
            metadata.parse_model_json(raw_text),
            caption=caption,
            max_chars=config.settings.description_max_chars,
            max_tags=runtime.get_int("max_tags", config.settings.max_tags),
        )
        out.generated_description = description
        out.tags = tags

        if runtime.get_bool("auto_tags", config.settings.auto_tags) and tags:
            out.tags = self.tags.apply(asset_id, tags)
            out.metadata["tags_applied"] = out.tags
        elif tags:
            out.metadata["tags_generated"] = tags
            out.metadata["tags_skipped"] = "GALLERY_AUTO_TAGS is off"

        action = metadata.description_action(
            metadata.asset_description(asset),
            description,
            row.get("description_written"),
            enabled=runtime.get_bool("auto_description", config.settings.auto_description),
        )
        out.metadata["description_action"] = action
        if action == "write":
            updated = self.immich.update_description(asset_id, description)
            out.description_written = description
            out.source_updated_at = updated.get("updatedAt") or out.source_updated_at
        elif action == "already":
            out.description_written = description

        out.metadata["models"] = {
            "vision": config.settings.vision_model if caption else None,
            "tags": config.settings.tag_model,
            # A silent clip still runs Whisper and reports a language; record it.
            "whisper": config.settings.whisper_model if (transcript or out.transcript_language) else None,
        }
        return out
