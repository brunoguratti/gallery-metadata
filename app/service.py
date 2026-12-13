"""Turn one Immich asset into a description, tags and a transcript."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import config, consistency, media, metadata, runtime, transcribe
from .db import (
    SKIP_HIDDEN_REASON,
    SKIP_LIVE_PHOTO_REASON,
    SKIP_OFFLINE_REASON,
    SKIP_TRASHED_REASON,
    Store,
)
from .gateway import GatewayClient, GatewayError
from .geocode import Geocoder, PlaceTags, asset_gps
from .immich import ImmichClient, ImmichError
from .tagvocab import TagVocabulary

log = logging.getLogger("gallery-metadata.service")


class ServiceError(RuntimeError):
    pass


def _previous_place_tags(row: dict[str, Any]) -> list[Any]:
    value = row.get("place_tags")
    return value if isinstance(value, list) else []


def _pending_place_tags(row: dict[str, Any]) -> list[Any]:
    value = row.get("place_tags_pending")
    return value if isinstance(value, list) else []


def _tag_names(value: Any) -> list[str]:
    return [str(tag) for tag in value if str(tag)] if isinstance(value, list) else []


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


@dataclass
class Outcome:
    status: str = "done"
    source_updated_at: str | None = None
    visual_caption: str | None = None
    generated_description: str | None = None
    description_written: str | None = None
    tags: list[str] = field(default_factory=list)
    place_tags: list[list[str]] | None = None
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
        self.geocoder = Geocoder(store=store)
        self.places = PlaceTags(immich)

    def close(self) -> None:
        self.geocoder.close()

    def _visual_caption(self, asset: dict[str, Any]) -> tuple[str | None, str | None]:
        asset_id = str(asset["id"])
        note_parts = [str(asset.get("originalFileName") or "")]
        captured = str(asset.get("localDateTime") or "")[:10]
        if captured:
            note_parts.append(captured)
        note = ", ".join(part for part in note_parts if part)
        try:
            image = self.immich.thumbnail(asset_id)
            return self.gateway.describe_image(image, note=note, language=runtime.get_str("ai_language", config.settings.ai_language)), None
        except (ImmichError, GatewayError) as exc:
            log.warning("visual caption failed for %s: %s", asset_id, exc)
            return None, f"{type(exc).__name__}: {exc}"

    def _maybe_translate(self, asset_id: str, description: str, out: Outcome) -> str:
        """Translate an English description into the configured language.

        The vision model only writes English, and the video summary path falls
        back to English captions when the summary model is unavailable. The
        local tag model translates; a failure keeps the English text instead
        of failing the asset.
        """
        language = runtime.get_str("ai_language", config.settings.ai_language)
        label = metadata.analysis_language(language)
        if label == "English" or not description.strip():
            return description
        if out.metadata.get("summary_model") not in (None, "fallback"):
            return description  # the summary model already wrote in the target language
        try:
            translated = self.gateway.chat_text(
                [
                    {
                        "role": "system",
                        "content": (
                            f"Translate the following image description from English to {label}. "
                            "Keep proper names, brand names and place names unchanged. "
                            "Return only the translation, no quotes or explanations."
                        ),
                    },
                    {"role": "user", "content": description},
                ],
                temperature=0.1,
                max_tokens=1000,
            ).strip()
        except GatewayError as exc:
            log.warning("description translation failed for %s: %s", asset_id, exc)
            return description
        if not translated:
            return description
        out.metadata["translated_from"] = "en"
        return metadata.clamp_text(translated, config.settings.description_max_chars)

    def _transcript_from_source(
        self,
        source: Path,
        asset_id: str,
        out: Outcome,
        tmp: Path,
    ) -> str | None:
        wav = tmp / "audio.wav"
        try:
            if not media.extract_audio(source, wav):
                out.metadata["transcript_error"] = "no audio track"
                return None
            result = transcribe.transcribe(wav)
        except Exception as exc:  # noqa: BLE001 — transcription is best-effort
            log.warning("transcription failed for %s: %s", asset_id, exc)
            out.metadata["transcript_error"] = f"{type(exc).__name__}: {exc}"
            return None
        finally:
            wav.unlink(missing_ok=True)

        out.transcript_language = result.get("language")
        if not out.duration_s and result.get("duration_s"):
            out.duration_s = float(result["duration_s"])
        text = str(result.get("text") or "").strip()
        return text or None

    def _thumbnail_caption(self, asset: dict[str, Any], out: Outcome) -> str | None:
        """Single-image fallback when the full video pipeline is skipped."""
        caption, error = self._visual_caption(asset)
        if error:
            out.metadata["caption_error"] = error
        return caption

    def _video_caption(self, asset: dict[str, Any], out: Outcome, tmp: Path) -> str | None:
        """Describe a whole video: several frames, then one consolidation pass."""
        asset_id = str(asset["id"])
        filename = str(asset.get("originalFileName") or asset_id)
        duration = out.duration_s

        if config.settings.max_video_seconds and duration and duration > config.settings.max_video_seconds:
            out.metadata["video_skipped"] = (
                f"video is {duration:.0f}s, limit is {config.settings.max_video_seconds:.0f}s"
            )
            return self._thumbnail_caption(asset, out)

        source = tmp / "source"
        try:
            self.immich.download_original(asset_id, source)
        except ImmichError as exc:
            out.metadata["frames_error"] = f"{type(exc).__name__}: {exc}"
            return self._thumbnail_caption(asset, out)

        if not duration:
            duration = media.probe_duration(source)
            if duration:
                out.duration_s = round(duration, 2)
        if config.settings.max_video_seconds and duration and duration > config.settings.max_video_seconds:
            out.metadata["video_skipped"] = (
                f"video is {duration:.0f}s, limit is {config.settings.max_video_seconds:.0f}s"
            )
            out.metadata["transcript_skipped"] = out.metadata["video_skipped"]
            return self._thumbnail_caption(asset, out)

        transcript = self._transcript_from_source(source, asset_id, out, tmp)
        out.transcript = transcript

        frame_captions: list[tuple[float, str]] = []
        if config.settings.video_summary and duration:
            count = media.frame_count_for(duration, config.settings.video_frames)
            frames = media.extract_frames(
                source,
                tmp / "frames",
                duration_s=duration,
                count=count,
                max_width=config.settings.video_frame_max_width,
            )
            out.metadata["frame_count"] = len(frames)
            out.metadata["frame_timestamps"] = [stamp for stamp, _ in frames]
            for stamp, path in frames:
                try:
                    caption = self.gateway.describe_image(
                        path.read_bytes(),
                        note=f"{filename}, {stamp:.0f}s",
                        language=runtime.get_str("ai_language", config.settings.ai_language),
                    )
                except (GatewayError, OSError) as exc:
                    log.warning("frame caption failed for %s at %.1fs: %s", asset_id, stamp, exc)
                    continue
                if caption.strip():
                    frame_captions.append((stamp, caption.strip()))
            out.metadata["frame_caption_count"] = len(frame_captions)

        summary: str | None = None
        ledger_block: str | None = None
        ledger: consistency.MergedLedger | None = None
        if runtime.get_bool("summary_ledger", config.settings.summary_ledger) and len(frame_captions) >= 2:
            ledger_block, ledger = self._continuity(asset, frame_captions, out)

        if frame_captions or transcript:
            try:
                messages = metadata.build_video_summary_messages(
                    asset,
                    frame_captions=frame_captions,
                    transcript=transcript,
                    language=runtime.get_str("ai_language", config.settings.ai_language),
                    max_chars=config.settings.description_max_chars,
                    max_transcript_chars=config.settings.max_transcript_chars,
                    ledger_block=ledger_block,
                )
                summary = self._write_summary(messages, ledger, out)
            except GatewayError as exc:
                log.warning("video summary failed for %s: %s", asset_id, exc)
                out.metadata["summary_error"] = f"{type(exc).__name__}: {exc}"

        if summary:
            cleaned = metadata.clean_summary(summary, config.settings.description_max_chars)
            if cleaned:
                out.metadata["summary_model"] = config.settings.summary_model
                return cleaned
            log.warning("video summary for %s looked like analysis; using fallback", asset_id)
            out.metadata["summary_error"] = "summary model returned analysis, not a description"

        fallback = metadata.video_fallback_description(
            [caption for _, caption in frame_captions],
            transcript,
            config.settings.description_max_chars,
        )
        if fallback:
            out.metadata["summary_model"] = "fallback"
            return fallback

        return self._thumbnail_caption(asset, out)

    def _continuity(
        self,
        asset: dict[str, Any],
        frame_captions: list[tuple[float, str]],
        out: Outcome,
    ) -> tuple[str | None, consistency.MergedLedger | None]:
        """Reconcile noisy frame captions into an authoritative continuity sheet.

        Best-effort: a ledger failure leaves the block empty and the summary
        falls back to the original single-pass prompt.
        """
        asset_id = str(asset["id"])
        model = config.settings.ledger_model or config.settings.summary_model
        try:
            raw = self.gateway.chat_json(
                consistency.build_ledger_messages(asset, frame_captions=frame_captions),
                model=model,
                temperature=0.0,
                max_tokens=2400,
            )
            ledger = consistency.parse_ledger(raw, frame_captions)
        except GatewayError as exc:
            log.warning("continuity ledger failed for %s: %s", asset_id, exc)
            out.metadata["ledger_error"] = f"{type(exc).__name__}: {exc}"
            return None, None

        if ledger.empty:
            out.metadata["ledger"] = "empty"
            return None, None

        # Near-identical wording ("red top" / "red shirt") collapses; distinct
        # values do not at the default threshold, so a real disagreement stays.
        vectors: dict[str, list[float]] | None = None
        values = sorted({fact.value for fact in ledger.appearances})
        if values:
            try:
                vectors = dict(zip(values, self.gateway.embed_texts(values), strict=False))
            except GatewayError as exc:
                log.warning("ledger embeddings failed for %s: %s", asset_id, exc)

        merged = consistency.merge_ledger(
            ledger,
            vectors=vectors,
            similarity=config.settings.ledger_value_similarity,
        )
        block = merged.block()
        out.metadata["ledger"] = {
            "setting": merged.setting,
            "attributes": len(merged.constants),
            "conflicts": [f"{item.subject}/{item.attribute}" for item in merged.conflicts],
            "disagreements": [f"{item.subject}/{item.attribute}" for item in merged.disagreements],
            "verified_changes": [change.frame for change in merged.changes],
            "rejected_changes": len(ledger.rejected_changes),
        }
        if not block:
            return None, None
        return block, merged

    def _write_summary(
        self,
        messages: list[dict[str, str]],
        ledger: consistency.MergedLedger | None,
        out: Outcome,
    ) -> str:
        """One writing call, plus at most one citation repair.

        Command A reasons before answering, and Cohere's compat endpoint only
        strips that trace from the content when the completion finishes. A low
        cap truncates it and the raw reasoning becomes the content, which
        clean_summary then rejects. The trace length varies run to run, so leave
        a generous ceiling: max_tokens is a cap, not a target.
        """
        model = config.settings.summary_model
        if ledger is None:
            return self.gateway.chat_text(
                messages,
                model=model,
                temperature=0.0,
                max_tokens=4096,
            ).strip()

        raw = self.gateway.chat_json(messages, model=model, temperature=0.0, max_tokens=4096)
        description, citations = consistency.read_summary_output(raw)
        accepted, rejected = consistency.validate_citations(citations, ledger)
        out.metadata["summary_changes"] = len(accepted)
        out.metadata["summary_repair"] = "none"
        if not rejected:
            return self._verify_summary(description, ledger, out)

        out.metadata["summary_rejected_citations"] = rejected
        repair = consistency.build_repair_messages(messages, raw, rejected)
        raw = self.gateway.chat_json(repair, model=model, temperature=0.0, max_tokens=4096)
        description, citations = consistency.read_summary_output(raw)
        accepted, rejected = consistency.validate_citations(citations, ledger)
        out.metadata["summary_changes"] = len(accepted)
        out.metadata["summary_repair"] = "retried"
        if rejected:
            out.metadata["summary_rejected_citations"] = rejected
        return self._verify_summary(description, ledger, out)

    def _verify_summary(
        self,
        description: str,
        ledger: consistency.MergedLedger,
        out: Outcome,
    ) -> str:
        """Local second opinion, only where the ledger saw a disagreement.

        This is the cheap check that stops an invented wardrobe change from
        reaching Immich when the writer ignored the sheet.
        """
        if not runtime.get_bool("summary_verify", config.settings.summary_verify):
            return description
        if not ledger.disagreements and not out.metadata.get("summary_rejected_citations"):
            return description
        try:
            raw = self.gateway.chat_json(
                consistency.build_verify_messages(description, ledger),
                model=config.settings.tag_model,
                temperature=0.0,
                max_tokens=500,
            )
        except GatewayError as exc:
            log.warning("summary verifier failed: %s", exc)
            out.metadata["summary_verify_error"] = f"{type(exc).__name__}: {exc}"
            return description

        unsupported = consistency.parse_verify_output(raw, description)
        out.metadata["summary_verified"] = not unsupported
        if not unsupported:
            return description
        out.metadata["summary_unsupported"] = unsupported
        out.metadata["summary_repair"] = "stripped"
        return consistency.strip_claims(description, unsupported)

    def _geocode(self, asset: dict[str, Any], row: dict[str, Any], out: Outcome) -> None:
        """Add place/street/area tags from the asset's EXIF GPS, best-effort.

        Geocoding never fails an asset: a geocoder outage leaves it untagged and
        the next process retries.
        """
        asset_id = str(asset["id"])
        gps = asset_gps(asset)
        previous = _previous_place_tags(row) + _pending_place_tags(row)
        if gps is None:
            if previous:
                out.place_tags = self.places.apply(
                    asset_id,
                    [],
                    previous=previous,
                    before_apply=lambda desired: self.store.set_pending_place_tags(asset_id, desired),
                )
            else:
                out.place_tags = []
            return
        lat, lon = gps
        try:
            pairs = self.geocoder.reverse(lat, lon)
        except Exception as exc:  # noqa: BLE001 — must not break the pipeline
            log.warning("geocoding failed for %s: %s", asset_id, exc)
            out.metadata["geocode_error"] = f"{type(exc).__name__}: {exc}"
            return
        if pairs is None:
            # A transient lookup failure is not an empty result: keep the
            # existing place tags and retry on the next processing pass.
            out.metadata["geocode_error"] = "geocoder lookup failed"
            return
        out.metadata["geocode"] = {"lat": lat, "lon": lon, "count": len(pairs or [])}
        try:
            applied = self.places.apply(
                asset_id,
                pairs,
                previous=previous,
                before_apply=lambda desired: self.store.set_pending_place_tags(asset_id, desired),
            )
        except Exception as exc:  # noqa: BLE001 — tags are best-effort too
            log.warning("place tagging failed for %s: %s", asset_id, exc)
            out.metadata["geocode_error"] = f"{type(exc).__name__}: {exc}"
            return
        out.place_tags = applied
        if applied:
            out.metadata["place_tags"] = applied

    def process(self, row: dict[str, Any]) -> Outcome:
        if not self.immich.configured:
            raise ServiceError("GALLERY_METADATA_IMMICH_API_KEY is not set")
        if not self.gateway.configured:
            raise ServiceError("GALLERY_AI_GATEWAY_TOKEN is not set")

        asset_id = str(row["asset_id"])

        # An iPhone Live Photo is a still image plus a motion clip. Immich shows
        # the still, so describing the clip would create metadata for an asset
        # the operator never sees. Sync records the link, and this check catches
        # a clip that was queued before the link existed.
        if self.store.is_live_photo_motion(asset_id):
            out = Outcome(source_updated_at=row.get("source_updated_at"))
            out.status = "skipped"
            out.skip_reason = SKIP_LIVE_PHOTO_REASON
            return out

        asset = self.immich.get_asset(asset_id)
        out = Outcome(source_updated_at=asset.get("updatedAt"))

        # Hidden assets are Immich internals (Live Photo motion clips, uploads the
        # operator hid). Immich never generates thumbnails for them, so the visual
        # caption cannot work; only a transcript would be left, which is not
        # enough to describe the asset. Skip them instead of retrying forever.
        if asset.get("visibility") == "hidden":
            out.status = "skipped"
            out.skip_reason = SKIP_HIDDEN_REASON
            return out

        # Trash is excluded from discovery, so this mostly covers an asset that
        # was moved to the trash after it was queued. Mirror Immich's state
        # locally and stop before any download or AI call.
        if asset.get("isTrashed"):
            out.status = "trashed"
            out.skip_reason = SKIP_TRASHED_REASON
            return out
        if asset.get("isOffline"):
            out.status = "skipped"
            out.skip_reason = SKIP_OFFLINE_REASON
            return out
        asset_type = str(asset.get("type") or "")
        if asset_type not in {"IMAGE", "VIDEO"}:
            out.status = "skipped"
            out.skip_reason = f"unsupported asset type: {asset_type or 'unknown'}"
            return out

        duration_ms = asset.get("duration")
        if isinstance(duration_ms, int | float) and duration_ms > 0:
            out.duration_s = round(float(duration_ms) / 1000.0, 2)

        transcript: str | None = None
        if asset_type == "VIDEO":
            # One download for the whole job: frames and audio come from the same
            # temporary original, which the context manager removes on exit.
            with tempfile.TemporaryDirectory(prefix="gallery-metadata-") as temp:
                caption = self._video_caption(asset, out, Path(temp))
                transcript = out.transcript
        else:
            caption, caption_error = self._visual_caption(asset)
            if caption_error:
                out.metadata["caption_error"] = caption_error

        if not caption and transcript:
            caption = metadata.clamp_text(transcript, config.settings.description_max_chars)
        out.visual_caption = caption

        if not caption and not transcript:
            raise ServiceError("no visual caption or transcript was produced")

        # The description is the single consolidated text. The tag model only
        # sees it as context; it does not write the description.
        description = metadata.clamp_text(caption, config.settings.description_max_chars)
        description = self._maybe_translate(asset_id, description, out)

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
        tags = metadata.extract_tags(
            metadata.parse_model_json(raw_text),
            max_tags=runtime.get_int("max_tags", config.settings.max_tags),
        )
        out.generated_description = description
        out.tags = tags

        previous_tags = _tag_names(row.get("tags"))
        pending_tags = _tag_names(row.get("tags_pending"))
        auto_tags = runtime.get_bool("auto_tags", config.settings.auto_tags)
        if auto_tags or row.get("tags_pending") is not None:
            tags_to_apply = tags if auto_tags else previous_tags
            out.tags = self.tags.apply(
                asset_id,
                tags_to_apply,
                previous_tags=_unique(previous_tags + pending_tags),
                before_apply=lambda desired: self.store.set_pending_tags(asset_id, desired),
            )
            if auto_tags:
                out.metadata["tags_applied"] = out.tags
                if previous_tags:
                    out.metadata["tags_replaced"] = previous_tags
            else:
                out.metadata["tags_reconciled"] = "previous interrupted tag update"
        else:
            # The DB field tracks associations made by this worker, not tags
            # suggested while automatic writes are disabled.
            out.tags = previous_tags
            if tags:
                out.metadata["tags_generated"] = tags
                out.metadata["tags_skipped"] = "GALLERY_AUTO_TAGS is off"

        if self.geocoder.configured:
            self._geocode(asset, row, out)

        action = metadata.description_action(
            metadata.asset_description(asset),
            description,
            row.get("description_written"),
            enabled=runtime.get_bool("auto_description", config.settings.auto_description),
        )
        if action == "write":
            # Analysis can take minutes for a video. Re-read just before the
            # write so a human description added during that time wins.
            latest_asset = self.immich.get_asset(asset_id)
            action = metadata.description_action(
                metadata.asset_description(latest_asset),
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
            "summary": out.metadata.get("summary_model"),
            "tags": config.settings.tag_model,
            # A silent clip still runs Whisper and reports a language; record it.
            "whisper": config.settings.whisper_model if (transcript or out.transcript_language) else None,
        }
        return out
