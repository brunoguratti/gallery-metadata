"""Transcription through the lab's shared Whisper service.

The `whisper` service (home-platform ai layer, internal to lab_app) runs the same
faster-whisper model this worker used to load in-process. The WAV is posted as the
request body; the service deletes it after transcribing. One model in the lab
instead of one per app.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

from . import config

log = logging.getLogger("gallery-metadata.transcribe")


def transcribe(wav_path: Path) -> dict[str, Any]:
    """Transcribe a 16 kHz mono wav file."""
    s = config.settings
    with open(wav_path, "rb") as fh:
        response = httpx.post(
            f"{s.whisper_url}/transcribe",
            params={
                "model": s.whisper_model,
                "language": s.whisper_language or "",
                "vad": "1" if s.whisper_vad else "0",
                "beam_size": s.whisper_beam,
                "condition_on_previous_text": "0",
            },
            content=fh.read(),
            timeout=s.whisper_timeout_seconds,
        )
    response.raise_for_status()
    body = response.json()
    segments = [segment for segment in body.get("segments") or [] if segment.get("text")]
    return {
        "language": body.get("language") or s.whisper_language or None,
        "duration_s": round(float(body.get("duration_s") or 0.0), 2),
        "segments": segments,
        "text": str(body.get("text") or "").strip(),
    }
