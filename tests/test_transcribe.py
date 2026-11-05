"""The worker sends audio to the shared whisper service with its configured options."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app import config, transcribe


def _reply(payload: dict, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload, request=httpx.Request("POST", "http://whisper:8098/transcribe"))


class TranscribeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.wav = Path(self.tmp.name) / "audio.wav"
        self.wav.write_bytes(b"RIFF-wav")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_posts_wav_with_the_previous_in_process_options(self) -> None:
        payload = {"language": "pt", "duration_s": 11.004, "text": " Tem uma coisa ",
                   "segments": [{"start": 0.0, "end": 2.0, "text": "Tem uma coisa"}, {"start": 2.0, "end": 3.0, "text": ""}]}
        with patch.object(transcribe.httpx, "post", return_value=_reply(payload)) as post:
            result = transcribe.transcribe(self.wav)
        s = config.settings
        self.assertEqual(post.call_args.args[0], f"{s.whisper_url}/transcribe")
        self.assertEqual(post.call_args.kwargs["params"], {
            "model": s.whisper_model, "language": s.whisper_language or "",
            "vad": "1" if s.whisper_vad else "0", "beam_size": s.whisper_beam,
            "condition_on_previous_text": "0",
        })
        self.assertEqual(post.call_args.kwargs["content"], b"RIFF-wav")
        self.assertEqual(result, {"language": "pt", "duration_s": 11.0, "text": "Tem uma coisa",
                                  "segments": [{"start": 0.0, "end": 2.0, "text": "Tem uma coisa"}]})

    def test_service_error_raises_so_the_job_records_it(self) -> None:
        with patch.object(transcribe.httpx, "post", return_value=_reply({"detail": "bad"}, 422)):
            with self.assertRaises(httpx.HTTPStatusError):
                transcribe.transcribe(self.wav)


if __name__ == "__main__":
    unittest.main()
