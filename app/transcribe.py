"""Local transcription with faster-whisper.

Reuses the proven PyAV compatibility shim from the media-library project: some
PyAV builds reject the ``metadata_errors`` kwarg that faster-whisper passes.
The model is loaded once and guarded by a lock because it is not thread-safe.
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any

from . import config

log = logging.getLogger("gallery-metadata.transcribe")


def _patch_av_open() -> None:
    try:
        import av

        original = av.container.core.open

        def open_compat(file: Any, mode: str | None = None, **kwargs: Any) -> Any:
            kwargs.pop("metadata_errors", None)
            return original(file, mode=mode, **kwargs)

        av.open = open_compat  # type: ignore[assignment]
        av.container.core.open = open_compat  # type: ignore[assignment]
    except Exception as exc:  # noqa: BLE001 — never block startup on this
        print(f"[transcribe] could not patch av.open: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


_patch_av_open()

_model: Any = None
_model_lock = threading.Lock()
_transcribe_lock = threading.Lock()


def _get_model() -> Any:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from faster_whisper import WhisperModel  # heavy import, only when needed

                log.info("loading whisper model '%s'", config.settings.whisper_model)
                _model = WhisperModel(config.settings.whisper_model, device="cpu", compute_type="int8")
    return _model


def transcribe(wav_path: Path) -> dict[str, Any]:
    """Transcribe a 16 kHz mono wav file."""
    with _transcribe_lock:
        segments, info = _get_model().transcribe(
            str(wav_path),
            language=config.settings.whisper_language or None,
            vad_filter=config.settings.whisper_vad,
            beam_size=config.settings.whisper_beam,
            condition_on_previous_text=False,
        )
        out = [
            {
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": (segment.text or "").strip(),
            }
            for segment in segments
        ]
    out = [segment for segment in out if segment["text"]]
    text = " ".join(segment["text"] for segment in out).strip()
    return {
        "language": getattr(info, "language", None) or config.settings.whisper_language or None,
        "duration_s": round(getattr(info, "duration", 0.0) or 0.0, 2),
        "segments": out,
        "text": text,
    }


def warmup() -> None:
    try:
        _get_model()
    except Exception as exc:  # noqa: BLE001
        log.warning("whisper warmup failed: %s", exc)
