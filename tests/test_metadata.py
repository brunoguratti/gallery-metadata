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
            max_tags=6,
            max_transcript_chars=1000,
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Brazilian Portuguese", messages[0]["content"])
        self.assertIn("Ana", messages[1]["content"])
        self.assertIn("A girl on a swing.", messages[1]["content"])

    def test_video_summary_prompt_orders_frames_and_includes_transcript(self) -> None:
        messages = metadata.build_video_summary_messages(
            {
                "originalFileName": "IMG_0002.MOV",
                "duration": "12000",
                "localDateTime": "2026-08-10T10:00:00Z",
                "people": [{"name": "Ana"}],
            },
            frame_captions=[(2.0, "A girl runs."), (8.0, "She reaches a swing.")],
            transcript="Watch me!",
            language="pt-br",
            max_chars=1000,
            max_transcript_chars=1000,
        )
        self.assertIn("3 to 6 sentences", messages[0]["content"])
        self.assertIn("Brazilian Portuguese", messages[0]["content"])
        self.assertIn("Do not explain your reasoning", messages[0]["content"])
        # The instruction is repeated at the end of the user turn, where the model
        # attends to it most, so it answers with the description, not its analysis.
        self.assertIn("Write the description now", messages[1]["content"])
        self.assertIn("1. [2s] A girl runs.", messages[1]["content"])
        self.assertIn("2. [8s] She reaches a swing.", messages[1]["content"])
        self.assertIn("Watch me!", messages[1]["content"])
        self.assertIn("Ana", messages[1]["content"])

    def test_video_summary_prompt_uses_the_continuity_sheet(self) -> None:
        messages = metadata.build_video_summary_messages(
            {"originalFileName": "IMG_0003.MOV", "duration": "12000"},
            frame_captions=[(2.0, "A woman in a red shirt."), (9.0, "A woman in a pink shirt.")],
            transcript=None,
            language="en",
            max_chars=1000,
            max_transcript_chars=1000,
            ledger_block="- Frames disagree about the woman's shirt: red / pink.",
        )
        system = messages[0]["content"]
        user = messages[1]["content"]
        # The sheet wins over anything inferred from the captions.
        self.assertIn("continuity sheet is authoritative", system)
        self.assertIn('"changes"', system)
        self.assertIn("verified change", system)
        self.assertIn("Continuity sheet (authoritative):", user)
        self.assertIn("Frames disagree about the woman's shirt", user)
        self.assertIn('Return the JSON object now: {"description"', user)
        # Without a sheet the original plain-text contract is untouched.
        plain = metadata.build_video_summary_messages(
            {},
            frame_captions=[(1.0, "A woman cooks.")],
            transcript=None,
            language="en",
            max_chars=1000,
            max_transcript_chars=1000,
        )
        self.assertIn("Write the description now", plain[1]["content"])
        self.assertNotIn("Continuity sheet", plain[1]["content"])

    def test_video_fallback_description_is_deterministic(self) -> None:
        text = metadata.video_fallback_description(
            ["A girl runs.", "A girl runs.", "She reaches a swing."],
            "Watch me!",
            1000,
        )
        self.assertEqual(text, "A girl runs. She reaches a swing.")
        self.assertEqual(metadata.video_fallback_description([], "Only words.", 1000), "Only words.")

    def test_clean_summary_rejects_prompt_analysis(self) -> None:
        self.assertEqual(
            metadata.clean_summary(
                "We need to produce a description of the private family video. Must be 2-4 sentences.",
                1000,
            ),
            "",
        )
        self.assertEqual(
            metadata.clean_summary("The transcript is 'hello'. We need to describe it.", 1000),
            "",
        )
        self.assertEqual(
            metadata.clean_summary("Description: A child runs through a park.", 1000),
            "A child runs through a park.",
        )
        self.assertEqual(
            metadata.clean_summary("The video opens on a wooden boardwalk in autumn.", 1000),
            "A wooden boardwalk in autumn.",
        )
        self.assertEqual(
            metadata.clean_summary("As the camera moves, the view shifts to a tall tree.", 1000),
            "The view shifts to a tall tree.",
        )


if __name__ == "__main__":
    unittest.main()
