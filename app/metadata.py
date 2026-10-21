"""Pure helpers: prompt construction, output parsing, tag hygiene and policy.

Keeping these functions free of network and database access makes the risky
parts of the worker — what gets written back to Immich — easy to test.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Iterable

STOP_TAGS = {
    "ai",
    "asset",
    "atmosphere",
    "clip",
    "image",
    "moment",
    "photo",
    "photograph",
    "photography",
    "picture",
    "scene",
    "screenshot",
    "video",
}

_LANGUAGE_LABELS = {
    "en": "English",
    "pt": "Portuguese",
    "pt-br": "Brazilian Portuguese",
    "fr": "French",
    "es": "Spanish",
}


def clamp_text(value: str | None, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", (value or "").strip())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rstrip()
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "…"


def fallback_description(caption: str | None, max_chars: int) -> str:
    """A deterministic description when the text model is unavailable."""
    text = re.sub(r"\s+", " ", (caption or "").strip())
    if not text:
        return ""
    # Keep the first two sentences if the caption is unusually long.
    parts = re.split(r"(?<=[.!?])\s+", text)
    return clamp_text(" ".join(parts[:2]), max_chars)


def sanitize_tags(values: Any, *, limit: int = 8) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = re.split(r"[,;\n]", values)
    if isinstance(values, dict):
        values = list(values.keys())
    if not isinstance(values, Iterable):
        return []

    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, (str, int, float)):
            continue
        tag = unicodedata.normalize("NFKC", str(value)).casefold()
        tag = tag.replace("&", " and ")
        tag = re.sub(r"[^\w\s'’-]", " ", tag, flags=re.UNICODE)
        tag = re.sub(r"\s+", " ", tag).strip(" -'’")
        if not tag or tag in STOP_TAGS:
            continue
        if len(tag) > 40:
            tag = tag[:40].rstrip()
        if tag in seen:
            continue
        seen.add(tag)
        cleaned.append(tag)
        if len(cleaned) >= limit:
            break
    return cleaned


def parse_model_json(text: str) -> dict[str, Any]:
    """Pull a JSON object out of a small model response, tolerating fences."""
    if not text:
        return {}
    candidates: list[str] = []
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    candidates.append(text)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    return {}


def normalise_analysis(
    raw: dict[str, Any],
    *,
    caption: str | None,
    max_chars: int,
    max_tags: int,
) -> tuple[str, list[str]]:
    description = raw.get("description") or raw.get("caption") or raw.get("summary")
    if not isinstance(description, str) or not description.strip():
        description = fallback_description(caption, max_chars)
    tags = raw.get("tags") or raw.get("keywords") or []
    return clamp_text(description, max_chars), sanitize_tags(tags, limit=max_tags)


def description_action(
    current: str | None,
    generated: str | None,
    last_written: str | None,
    *,
    enabled: bool = True,
) -> str:
    """Decide whether the worker may overwrite Immich's description.

    Returns ``write``, ``already`` or ``skip``. A human-written description is
    never overwritten. An empty description, or one that still exactly matches
    the last value this worker wrote, is safe to replace.
    """
    if not enabled or not (generated or "").strip():
        return "skip"
    current_text = (current or "").strip()
    generated_text = (generated or "").strip()
    if not current_text:
        return "write"
    if current_text == generated_text:
        return "already"
    if last_written and current_text == last_written.strip():
        return "write"
    return "skip"


def analysis_language(value: str) -> str:
    return _LANGUAGE_LABELS.get(value.strip().lower(), value.strip() or "English")


def asset_description(asset: dict[str, Any]) -> str:
    """Immich exposes the asset description inside ``exifInfo``, not at the top level."""
    exif = asset.get("exifInfo") or {}
    if isinstance(exif, dict):
        value = exif.get("description")
        if isinstance(value, str):
            return value.strip()
    value = asset.get("description")
    return value.strip() if isinstance(value, str) else ""


def _people_names(asset: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for person in asset.get("people") or []:
        if not isinstance(person, dict) or person.get("isHidden"):
            continue
        name = str(person.get("name") or "").strip()
        if name:
            names.append(name)
    return names


def _existing_tags(asset: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    for tag in asset.get("tags") or []:
        if isinstance(tag, dict):
            value = str(tag.get("value") or tag.get("name") or "").strip()
            if value:
                tags.append(value)
    return tags


def build_analysis_messages(
    asset: dict[str, Any],
    *,
    caption: str | None,
    transcript: str | None,
    language: str,
    max_chars: int,
    max_tags: int,
    max_transcript_chars: int,
    vocabulary: list[str] | None = None,
) -> list[dict[str, str]]:
    language_label = analysis_language(language)
    notes = [
        f"File name: {asset.get('originalFileName') or 'unknown'}",
        f"Asset type: {asset.get('type') or 'unknown'}",
        f"Captured: {asset.get('localDateTime') or 'unknown'}",
    ]
    people = _people_names(asset)
    if people:
        notes.append("Named people: " + ", ".join(people))
    existing = _existing_tags(asset)
    if existing:
        notes.append("Existing tags: " + ", ".join(existing))
    current_description = asset_description(asset)
    if current_description:
        notes.append("Current description: " + current_description)

    transcript_text = (transcript or "").strip()
    if len(transcript_text) > max_transcript_chars:
        transcript_text = transcript_text[:max_transcript_chars].rsplit(" ", 1)[0] + "…"

    user = "\n".join(notes)
    if vocabulary:
        user += (
            "\n\nThis library's existing tag vocabulary — reuse a tag from this list whenever one fits:\n"
            + ", ".join(vocabulary)
        )
    user += "\n\nVisual caption:\n" + ((caption or "").strip() or "(none)")
    user += "\n\nTranscript:\n" + (transcript_text or "(none)")

    system = (
        "You maintain metadata for a private family photo and video library. "
        "Return exactly one JSON object and nothing else, with this shape: "
        '{"description": "one or two plain sentences", "tags": ["lowercase", "short", "labels"]}. '
        f"Write the description in {language_label}, at most {max_chars} characters. "
        f"Give at most {max_tags} tags. Tags must be lowercase singular nouns or 1-2 word concepts "
        "about objects, activities, places, or named people already present in the input. "
        "Reuse the supplied vocabulary aggressively and only invent a tag when nothing there fits. "
        "Never use words like photo, photography, image, scene, atmosphere, moment, video or screenshot. "
        "Never invent names, locations, or events. Never mention AI, models, or that the text "
        "was generated. Do not use slashes in tags."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
