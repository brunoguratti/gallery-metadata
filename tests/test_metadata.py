from __future__ import annotations

import unittest

from app import metadata


class MetadataTests(unittest.TestCase):
    def test_sanitize_tags(self) -> None:
        tags = metadata.sanitize_tags(
            ["A dog/playing", "dog", "AI", "New York", "dog", "screenshot", "café"]
        )
        self.assertEqual(tags, ["a dog playing", "dog", "new york", "café"])

    def test_sanitize_tags_from_string(self) -> None:
        self.assertEqual(metadata.sanitize_tags("beach, sunset; family"), ["beach", "sunset", "family"])

    def test_parse_fenced_json(self) -> None:
        raw = '```json\n{"description": "A child running.", "tags": ["park"]}\n```'
        parsed = metadata.parse_model_json(raw)
        self.assertEqual(parsed["description"], "A child running.")
        self.assertEqual(parsed["tags"], ["park"])

    def test_parse_json_with_chatter(self) -> None:
        parsed = metadata.parse_model_json('Here you go:\n{"description":"x","tags":[]}\nThanks')
        self.assertEqual(parsed["description"], "x")

    def test_fallback_description_uses_caption(self) -> None:
        description, tags = metadata.normalise_analysis(
            {},
            caption="A red kayak on a calm lake. Trees in the background.",
            max_chars=80,
            max_tags=5,
        )
        self.assertIn("kayak", description)
        self.assertEqual(tags, [])

    def test_description_policy_never_overwrites_human_text(self) -> None:
        self.assertEqual(metadata.description_action("", "new", None), "write")
        self.assertEqual(metadata.description_action("human words", "new", None), "skip")
        self.assertEqual(metadata.description_action("AI old", "new", "AI old"), "write")
        self.assertEqual(metadata.description_action("new", "new", None), "already")
        self.assertEqual(metadata.description_action("", "new", None, enabled=False), "skip")

    def test_clamp_keeps_words(self) -> None:
        text = "one two three four five six"
        self.assertLessEqual(len(metadata.clamp_text(text, 18)), 19)
        self.assertFalse(metadata.clamp_text(text, 18).endswith(" "))

    def test_asset_description_reads_exif_info(self) -> None:
        self.assertEqual(metadata.asset_description({"exifInfo": {"description": "human"}}), "human")
        self.assertEqual(metadata.asset_description({"exifInfo": None}), "")
        self.assertEqual(metadata.asset_description({}), "")
        # A top-level value is only a fallback for older payloads.
        self.assertEqual(
            metadata.asset_description({"exifInfo": {"description": "exif"}, "description": "top"}),
            "exif",
        )

    def test_prompt_includes_vocabulary_and_rules(self) -> None:
        messages = metadata.build_analysis_messages(
            {"type": "IMAGE", "originalFileName": "x.jpg"},
            caption="A dog in a park.",
            transcript=None,
            language="en",
            max_chars=200,
            max_tags=8,
            max_transcript_chars=1000,
            vocabulary=["dog", "park", "ball"],
        )
        user = messages[1]["content"]
        self.assertIn("dog, park, ball", user)
        self.assertIn("Reuse the supplied vocabulary", messages[0]["content"])

    def test_prompt_carries_context_and_language(self) -> None:
        messages = metadata.build_analysis_messages(
            {
                "originalFileName": "IMG_0001.HEIC",
                "type": "IMAGE",
                "localDateTime": "2026-08-10T10:00:00Z",
                "people": [{"name": "Ana"}],
                "tags": [{"value": "AI/park"}],
                "description": "",
            },
            caption="A girl on a swing.",
            transcript=None,
            language="pt-br",
            max_chars=240,
            max_tags=6,
            max_transcript_chars=1000,
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Brazilian Portuguese", messages[0]["content"])
        self.assertIn("Ana", messages[1]["content"])
        self.assertIn("A girl on a swing.", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
