from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import media


class FrameCountTests(unittest.TestCase):
    def test_short_clips_get_fewer_frames(self) -> None:
        self.assertEqual(media.frame_count_for(4.0, 6), 3)
        self.assertEqual(media.frame_count_for(30.0, 6), 4)
        self.assertEqual(media.frame_count_for(120.0, 6), 5)
        self.assertEqual(media.frame_count_for(600.0, 6), 6)

    def test_cap_wins(self) -> None:
        self.assertEqual(media.frame_count_for(600.0, 4), 4)
        self.assertEqual(media.frame_count_for(4.0, 2), 2)
        self.assertEqual(media.frame_count_for(None, 6), 3)


class ExtractFramesTests(unittest.TestCase):
    def test_failed_frame_is_skipped(self) -> None:
        class Result:
            returncode = 1
            stderr = "bad seek"

        with TemporaryDirectory() as temp:
            with patch("app.media.subprocess.run", return_value=Result()):
                frames = media.extract_frames(
                    Path(temp) / "source.MOV",
                    Path(temp) / "frames",
                    duration_s=10.0,
                    count=3,
                )
            self.assertEqual(frames, [])
            self.assertEqual(list((Path(temp) / "frames").glob("*.jpg")), [])


if __name__ == "__main__":
    unittest.main()
