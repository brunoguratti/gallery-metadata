"""The continuity ledger: evidence, frame support and merge guards.

These tests are network-free: the embedding vectors are supplied directly, just
like the tag-vocabulary tests supply their own vectors.
"""

from __future__ import annotations

import json
import unittest

from app import consistency

FRAMES = [
    (0.0, "A woman in a red shirt with glasses stands in a kitchen."),
    (3.0, "A woman in a red shirt with glasses near the fridge."),
    (6.0, "A woman has changed into a pink shirt and stands at the stove."),
    (9.0, "A woman in a red shirt with glasses holds a tray."),
]


def _ledger(
    *,
    appearance: list[dict] | None = None,
    changes: list[dict] | None = None,
    setting: dict | None = None,
) -> str:
    return json.dumps(
        {
            "setting": setting or {"text": "a kitchen with appliances", "frames": [0, 1, 2, 3]},
            "people": [
                {
                    "subject": "woman",
                    "frames": [0, 1, 2, 3],
                    "appearance": appearance
                    if appearance is not None
                    else [
                        {"attribute": "shirt", "value": "red shirt", "frames": [0, 1]},
                        {"attribute": "shirt", "value": "pink shirt", "frames": [2, 3]},
                        {"attribute": "eyewear", "value": "glasses", "frames": [0, 1, 2, 3]},
                    ],
                }
            ],
            "stated_changes": changes or [],
        }
    )


def _unit(index: int) -> list[float]:
    vector = [0.0] * 8
    vector[index] = 1.0
    return vector


class LedgerTests(unittest.TestCase):
    def test_keeps_a_change_only_when_the_evidence_is_verbatim(self) -> None:
        raw = _ledger(
            changes=[
                {
                    "frame": 2,
                    "what": "shirt",
                    "to": "pink shirt",
                    "evidence": "has changed into a pink shirt",
                },
                {
                    "frame": 1,
                    "what": "shirt",
                    "to": "blue shirt",
                    "evidence": "she is wearing a blue shirt",
                },
            ]
        )
        ledger = consistency.parse_ledger(raw, FRAMES)
        self.assertEqual([change.frame for change in ledger.changes], [2])
        self.assertEqual(len(ledger.rejected_changes), 1)
        self.assertEqual(ledger.rejected_changes[0]["reason"], "evidence is not a verbatim caption quote")

    def test_rejects_a_change_without_evidence(self) -> None:
        ledger = consistency.parse_ledger(
            _ledger(changes=[{"frame": 2, "what": "shirt", "to": "pink"}]),
            FRAMES,
        )
        self.assertEqual(ledger.changes, [])
        self.assertEqual(ledger.rejected_changes[0]["reason"], "missing evidence")

    def test_ignores_out_of_range_frames_and_missing_fields(self) -> None:
        raw = json.dumps(
            {
                "setting": {"text": "kitchen", "frames": [0, 99]},
                "people": [{"subject": "woman", "appearance": [{"attribute": "", "value": "x"}]}],
                "stated_changes": [{"frame": 42, "evidence": "x"}],
            }
        )
        ledger = consistency.parse_ledger(raw, FRAMES)
        self.assertEqual(ledger.setting_frames, (0,))
        self.assertEqual(ledger.appearances, [])
        self.assertEqual(ledger.changes, [])

    def test_empty_output_is_an_empty_ledger(self) -> None:
        self.assertTrue(consistency.parse_ledger("", FRAMES).empty)
        self.assertTrue(consistency.parse_ledger("not json", FRAMES).empty)


class MergeTests(unittest.TestCase):
    def test_unexplained_disagreement_becomes_a_conflict(self) -> None:
        merged = consistency.merge_ledger(consistency.parse_ledger(_ledger(), FRAMES))
        self.assertEqual(len(merged.conflicts), 1)
        conflict = merged.conflicts[0]
        self.assertEqual(conflict.subject, "woman")
        self.assertEqual(conflict.attribute, "shirt")
        self.assertEqual({value for value, _ in conflict.values}, {"red shirt", "pink shirt"})
        # The well-supported attribute stays a constant.
        eyewear = [item for item in merged.constants if item.attribute == "eyewear"]
        self.assertEqual(eyewear[0].value, "glasses")
        self.assertIn("do not present the difference as a change", merged.block())

    def test_verified_change_explains_the_disagreement(self) -> None:
        raw = _ledger(
            changes=[
                {
                    "frame": 2,
                    "what": "shirt",
                    "to": "pink shirt",
                    "evidence": "has changed into a pink shirt",
                }
            ]
        )
        merged = consistency.merge_ledger(consistency.parse_ledger(raw, FRAMES))
        self.assertEqual(merged.conflicts, [])
        self.assertEqual([change.frame for change in merged.changes], [2])
        self.assertIn("Verified change at frame 2", merged.block())

    def test_near_identical_values_collapse_with_embeddings(self) -> None:
        raw = _ledger(
            appearance=[
                {"attribute": "top", "value": "red top", "frames": [0, 1]},
                {"attribute": "top", "value": "red shirt", "frames": [2, 3]},
            ]
        )
        # Same direction means "the same garment described twice".
        merged = consistency.merge_ledger(
            consistency.parse_ledger(raw, FRAMES),
            vectors={"red top": _unit(0), "red shirt": _unit(0)},
        )
        self.assertEqual(merged.conflicts, [])
        self.assertEqual(len(merged.constants), 1)
        self.assertEqual(merged.constants[0].support, 4)

    def test_distinct_values_stay_distinct_at_default_similarity(self) -> None:
        raw = _ledger(
            appearance=[
                {"attribute": "top", "value": "red top", "frames": [0, 1]},
                {"attribute": "top", "value": "pink top", "frames": [2, 3]},
            ]
        )
        merged = consistency.merge_ledger(
            consistency.parse_ledger(raw, FRAMES),
            vectors={"red top": _unit(0), "pink top": _unit(1)},
        )
        self.assertEqual(len(merged.conflicts), 1)

    def test_clear_majority_drops_a_minority_mention(self) -> None:
        raw = _ledger(
            appearance=[
                {"attribute": "top", "value": "red top", "frames": [0, 1, 3]},
                {"attribute": "top", "value": "pink top", "frames": [2]},
            ]
        )
        merged = consistency.merge_ledger(consistency.parse_ledger(raw, FRAMES))
        # Three of four frames agree: the lone mention is noise, not a detail.
        self.assertEqual(merged.conflicts, [])
        self.assertEqual(len(merged.disagreements), 1)
        top = [item for item in merged.constants if item.attribute == "top"]
        self.assertEqual((top[0].value, top[0].support), ("red top", 3))

    def test_a_tie_is_a_conflict_and_names_the_majority(self) -> None:
        raw = _ledger(
            appearance=[
                {"attribute": "top", "value": "red top", "frames": [0, 1]},
                {"attribute": "top", "value": "pink top", "frames": [2, 3]},
            ]
        )
        merged = consistency.merge_ledger(consistency.parse_ledger(raw, FRAMES))
        self.assertEqual(len(merged.conflicts), 1)
        self.assertIn(merged.conflicts[0].winner, {"red top", "pink top"})

    def test_block_is_empty_when_there_is_nothing_to_reconcile(self) -> None:
        ledger = consistency.parse_ledger(json.dumps({"people": [], "stated_changes": []}), FRAMES)
        self.assertEqual(consistency.merge_ledger(ledger).block(), "")


class WriterContractTests(unittest.TestCase):
    def _merged(self) -> consistency.MergedLedger:
        raw = _ledger(
            changes=[
                {
                    "frame": 2,
                    "what": "shirt",
                    "to": "pink shirt",
                    "evidence": "has changed into a pink shirt",
                }
            ]
        )
        return consistency.merge_ledger(consistency.parse_ledger(raw, FRAMES))

    def test_citations_must_match_a_verified_change(self) -> None:
        accepted, rejected = consistency.validate_citations(
            [
                {"frame": 2, "text": "the shirt becomes pink"},
                {"frame": 0, "text": "the shirt becomes blue"},
            ],
            self._merged(),
        )
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)

    def test_citation_can_match_by_text_when_the_frame_is_absent(self) -> None:
        accepted, rejected = consistency.validate_citations(
            [{"frame": None, "text": "shirt becomes pink shirt"}],
            self._merged(),
        )
        self.assertEqual((len(accepted), len(rejected)), (1, 0))

    def test_summary_output_tolerates_plain_text(self) -> None:
        description, citations = consistency.read_summary_output("A woman cooks in a kitchen.")
        self.assertEqual(description, "A woman cooks in a kitchen.")
        self.assertEqual(citations, [])

    def test_summary_output_reads_citations(self) -> None:
        description, citations = consistency.read_summary_output(
            json.dumps({"description": "A woman cooks.", "changes": [{"frame": 2, "text": "shirt"}]})
        )
        self.assertEqual(description, "A woman cooks.")
        self.assertEqual(citations, [{"frame": 2, "text": "shirt"}])

    def test_json_without_a_description_does_not_become_the_description(self) -> None:
        description, citations = consistency.read_summary_output('{"error": "no description"}')
        self.assertEqual(description, "")
        self.assertEqual(citations, [])

    def test_repair_prompt_quotes_the_rejected_claim(self) -> None:
        messages = consistency.build_repair_messages(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            "previous reply",
            [{"frame": 0, "text": "she changes outfit"}],
        )
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn("she changes outfit", messages[-1]["content"])
        self.assertEqual(messages[-2], {"role": "assistant", "content": "previous reply"})


class VerifierTests(unittest.TestCase):
    def test_only_verbatim_claims_are_kept(self) -> None:
        description = "A woman changes into a pink shirt. She wears glasses."
        raw = json.dumps(
            {
                "unsupported": [
                    "A woman changes into a pink shirt.",
                    "She swaps clothes entirely.",
                ]
            }
        )
        self.assertEqual(
            consistency.parse_verify_output(raw, description),
            ["A woman changes into a pink shirt."],
        )

    def test_strip_claims_removes_the_offending_sentence_only(self) -> None:
        description = "A woman cooks. She changes into a pink shirt. She wears glasses."
        stripped = consistency.strip_claims(description, ["She changes into a pink shirt."])
        self.assertEqual(stripped, "A woman cooks. She wears glasses.")

    def test_strip_claims_is_a_no_op_without_claims(self) -> None:
        self.assertEqual(consistency.strip_claims("A woman cooks.", []), "A woman cooks.")


if __name__ == "__main__":
    unittest.main()
