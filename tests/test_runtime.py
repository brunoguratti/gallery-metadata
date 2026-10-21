from __future__ import annotations

import unittest

from app import runtime


class RuntimeSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime._overrides = {}

    def tearDown(self) -> None:
        runtime._overrides = {}

    def test_typed_reads_and_defaults(self) -> None:
        runtime._overrides = {"auto_tags": "0", "max_tags": "6", "tag_match_threshold": "0.9"}
        self.assertFalse(runtime.get_bool("auto_tags", True))
        self.assertEqual(runtime.get_int("max_tags", 8), 6)
        self.assertAlmostEqual(runtime.get_float("tag_match_threshold", 0.84), 0.9)
        self.assertTrue(runtime.get_bool("missing", True))
        self.assertEqual(runtime.get_str("missing", "en"), "en")
        self.assertEqual(runtime.get_int("missing", 8), 8)

    def test_bad_values_fall_back(self) -> None:
        runtime._overrides = {"max_tags": "not-a-number", "tag_match_threshold": ""}
        self.assertEqual(runtime.get_int("max_tags", 8), 8)
        self.assertAlmostEqual(runtime.get_float("tag_match_threshold", 0.84), 0.84)


if __name__ == "__main__":
    unittest.main()
