"""ffmpeg helpers for video assets."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from . import config

log = logging.getLogger("gallery-metadata.media")


class MediaError(RuntimeError):
    pass


def probe_duration(source: Path, *, timeout: int = 30) -> float | None:
    """Return the container duration in seconds, or None when ffprobe cannot say."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(source),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    try:
        value = float((result.stdout or "").strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def frame_count_for(duration_s: float | None, cap: int) -> int:
    """How many frames to sample for a clip of this length.

    The cap is a safety valve, not the target: short clips get fewer frames
    because adjacent samples would be near-duplicates.
    """
    cap = max(1, cap)
    if not duration_s or duration_s <= 0:
        return min(cap, 3)
    if duration_s < 10:
        target = 3
    elif duration_s < 60:
        target = 4
    elif duration_s <= 300:
        target = 5
    else:
        target = 6
    return max(1, min(cap, target))


def extract_frames(
    source: Path,
    destination: Path,
    *,
    duration_s: float,
    count: int,
    max_width: int = 768,
    timeout: int | None = None,
    interval_s: float | None = None,
) -> list[tuple[float, Path]]:
    """Extract evenly spaced JPEG frames from ``source``.

    Returns ``(timestamp_seconds, path)`` pairs. A frame that ffmpeg cannot
    produce is skipped so one bad seek does not lose the whole video. The
    caller owns ``destination`` and must remove it when the job finishes.
    """
    if interval_s is not None and interval_s <= 0:
        raise ValueError("interval_s must be positive")
    if count <= 0 or duration_s <= 0:
        return []
    destination.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, Path]] = []
    limit = int(max_width)
    for index in range(count):
        # Midpoints, not edges: the first and last frames of a phone clip are
        # often black or mid-transition.
        stamp = (
            index * interval_s if interval_s is not None
            else duration_s * (index + 0.5) / count
        )
        stamp = min(max(stamp, 0.0), max(0.0, duration_s - 0.05))
        target = destination / f"frame-{index:02d}.jpg"
        command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{stamp:.3f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            f"scale={limit}:{limit}:force_original_aspect_ratio=decrease",
            "-q:v",
            "3",
            str(target),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout or config.settings.ffmpeg_timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("frame extraction failed at %.1fs: %s", stamp, exc)
            continue
        if result.returncode != 0 or not target.exists() or target.stat().st_size == 0:
            detail = (result.stderr or "").strip().splitlines()
            log.warning(
                "ffmpeg could not extract frame at %.1fs: %s",
                stamp,
                detail[-1] if detail else f"exit {result.returncode}",
            )
            target.unlink(missing_ok=True)
            continue
        frames.append((round(stamp, 2), target))
    return frames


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
