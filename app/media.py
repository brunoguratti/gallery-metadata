"""ffmpeg helpers for video assets."""

from __future__ import annotations

import subprocess
from pathlib import Path

from . import config


class MediaError(RuntimeError):
    pass


def has_audio_stream(source: Path, *, timeout: int = 30) -> bool:
    """True when the file has at least one audio stream.

    Probing first keeps a silent video (common for phone clips with the mic off)
    from turning into a confusing ffmpeg "matches no streams" error.
    """
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(source),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        # Let ffmpeg make the final call; it has the better error message.
        return True
    return result.returncode == 0 and bool(result.stdout.strip())


def extract_audio(source: Path, destination: Path, *, timeout: int | None = None) -> bool:
    """Extract a 16 kHz mono wav. Returns False when the file has no audio track."""
    if not has_audio_stream(source):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout or config.settings.ffmpeg_timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError("ffmpeg timed out extracting audio") from exc
    if result.returncode != 0:
        message = (result.stderr or "").strip().splitlines()
        detail = message[-1] if message else f"exit {result.returncode}"
        raise MediaError(f"ffmpeg could not extract audio: {detail}")
    return destination.exists() and destination.stat().st_size > 0
