from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from app import config, runtime
from app.gateway import GatewayError
from app.service import MetadataService, Outcome


class FakeStore:
    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}
        self.vectors: dict[str, list[float]] = {}
        self.uses: dict[str, int] = {}
        self.motion_ids: set[str] = set()
        self.pending_tags: list[str] | None = None
        self.pending_place_tags: list[list[str]] | None = None

    def set_pending_tags(self, asset_id: str, tags: list[str]) -> None:
        self.pending_tags = list(tags)

    def set_pending_place_tags(self, asset_id: str, tags: list[list[str]]) -> None:
        self.pending_place_tags = [list(pair) for pair in tags]

    def is_live_photo_motion(self, asset_id: str) -> bool:
        return asset_id in self.motion_ids

    def alias_map(self) -> dict[str, str]:
        return dict(self.aliases)

    def alias_put(self, alias: str, canonical: str, *, origin: str = "ai") -> None:
        self.aliases[alias] = canonical

    def vocabulary_embeddings(self) -> dict[str, list[float]]:
        return dict(self.vectors)

    def vocabulary_upsert(self, name: str, vector, model) -> None:
        if vector:
            self.vectors[name] = vector

    def vocabulary_bump(self, name: str) -> None:
        self.uses[name] = self.uses.get(name, 0) + 1

    def tag_usage_counts(self, *, limit: int = 200):
        return [{"name": n, "count": c} for n, c in sorted(self.uses.items(), key=lambda kv: -kv[1])[:limit]]


def _vector(text: str) -> list[float]:
    """Orthogonal unit vectors so unrelated tags never match; similar words share a dim."""
    groups = {
        "dog": 0, "dogs": 0, "canine": 0,
        "park": 1, "forest": 1, "tree": 1, "trees": 1,
        "autumn": 2, "fall": 2,
        "bowling": 3, "lane": 3,
    }
    dim = groups.get(text, (sum(ord(c) for c in text) % 60) + 4)
    vector = [0.0] * 64
    vector[dim % 64] = 1.0
    return vector


class FakeImmich:
    configured = True

    def __init__(self, asset: dict, tags: list[dict] | None = None) -> None:
        self.asset = asset
        self.tags = tags if tags is not None else []
        self.created: list[dict] = []
        self.attached: list[tuple[str, list[str]]] = []
        self.detached: list[tuple[str, list[str]]] = []
        self.updated: list[tuple[str, str]] = []
        self.fetched: list[str] = []
        self.asset_reads: list[dict] = []
        self.fail_update_description_once = False

    def get_asset(self, asset_id: str) -> dict:
        self.fetched.append(asset_id)
        if self.asset_reads:
            return self.asset_reads.pop(0)
        return self.asset

    def thumbnail(self, asset_id: str) -> bytes:
        return b"jpeg-bytes"

    def list_tags(self) -> list[dict]:
        return self.tags

    def create_tag(self, name: str, *, parent_id: str | None = None, color: str | None = None) -> dict:
        tag = {"id": f"tag-{name}", "name": name, "value": name}
        self.created.append(tag)
        self.tags.append(tag)
        return tag

    def tag_assets(self, asset_id: str, tag_ids: list[str]) -> None:
        self.attached.append((asset_id, tag_ids))

    def untag_assets(self, tag_id: str, asset_ids: list[str]) -> None:
        self.detached.append((tag_id, asset_ids))

    def update_description(self, asset_id: str, description: str) -> dict:
        if self.fail_update_description_once:
            self.fail_update_description_once = False
            raise RuntimeError("simulated description write failure")
        self.updated.append((asset_id, description))
        return {**self.asset, "description": description, "updatedAt": "2026-01-02T00:00:00Z"}

    def download_original(self, asset_id: str, destination) -> int:
        destination.write_bytes(b"original-video")
        return len(b"original-video")


class FakeGateway:
    configured = True

    def __init__(
        self,
        chat: str,
        *,
        summary: str = "A summary of the video.",
        ledger: str = "",
        summary_json: str | list[str] = "",
        verify: str = '{"unsupported": []}',
    ) -> None:
        self.chat = chat
        self.summary = summary
        self.ledger = ledger
        self.verify = verify
        if isinstance(summary_json, str):
            self.summary_texts = [summary_json] if summary_json else []
        else:
            self.summary_texts = list(summary_json)
        self.embedded: list[str] = []
        self.vision_notes: list[str] = []
        self.chat_models: list[str | None] = []
        self.json_models: list[str | None] = []

    def describe_image(self, image: bytes, *, note: str = "", model: str | None = None, **kwargs) -> str:
        self.vision_notes.append(note)
        if note and note.rstrip().endswith("s"):
            return f"A frame from {note}."
        return "A family walking through a park."

    def embed_texts(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        self.embedded.extend(texts)
        return [_vector(text) for text in texts]

    def chat_text(self, messages, *, model: str | None = None, **kwargs) -> str:
        self.chat_models.append(model)
        if model == config.settings.summary_model:
            return self.summary
        return self.chat

    def chat_json(self, messages, *, model: str | None = None, **kwargs) -> str:
        self.json_models.append(model)
        system = messages[0]["content"]
        if "continuity ledger" in system:
            return self.ledger
        if "You check one video description" in system:
            return self.verify
        if self.summary_texts:
            return self.summary_texts.pop(0) if len(self.summary_texts) > 1 else self.summary_texts[0]
        return self.summary


def _asset(asset_id: str, description: str = "") -> dict:
    return {
        "id": asset_id,
        "type": "IMAGE",
        "originalFileName": f"{asset_id}.HEIC",
        "localDateTime": "2026-01-01T12:00:00Z",
        "updatedAt": "2026-01-01T12:00:00Z",
        "exifInfo": {"description": description},
        "tags": [],
        "people": [],
    }


class ServiceTests(unittest.TestCase):
    def test_writes_description_and_adds_flat_tags(self) -> None:
        store = FakeStore()
        immich = FakeImmich(_asset("asset-1"), tags=[{"id": "tag-park", "name": "park", "value": "park"}])
        service = MetadataService(
            store,
            immich,
            FakeGateway('{"description":"Generated","tags":["park"]}'),
        )
        outcome = service.process({"asset_id": "asset-1", "description_written": None})
        self.assertEqual(outcome.status, "done")
        # Description now comes from the caption (via FakeGateway.describe_image -> "A family walking through a park.")
        self.assertEqual(outcome.description_written, "A family walking through a park.")
        self.assertEqual(outcome.tags, ["park"])
        self.assertEqual(immich.updated, [("asset-1", "A family walking through a park.")])
        # Existing flat tag reused, no "AI/" prefix.
        self.assertEqual(immich.attached[0][1], ["tag-park"])
        self.assertEqual(immich.created, [])

    def test_near_duplicate_maps_onto_existing_vocabulary(self) -> None:
        store = FakeStore()
        store.vectors["dog"] = _vector("dog")
        immich = FakeImmich(_asset("asset-2"), tags=[{"id": "tag-dog", "name": "dog", "value": "dog"}])
        service = MetadataService(
            store,
            immich,
            FakeGateway('{"description":"A dog.","tags":["dogs","canine"]}'),
        )
        outcome = service.process({"asset_id": "asset-2", "description_written": None})
        # "dogs" and "canine" both resolve to the existing "dog".
        self.assertEqual(outcome.tags, ["dog"])
        self.assertEqual(store.aliases.get("dogs"), "dog")
        self.assertEqual(store.aliases.get("canine"), "dog")
        self.assertEqual(immich.attached[0][1], ["tag-dog"])

    def test_hidden_assets_are_skipped(self) -> None:
        store = FakeStore()
        asset = _asset("asset-hidden")
        asset["visibility"] = "hidden"
        immich = FakeImmich(asset)
        service = MetadataService(store, immich, FakeGateway('{"description":"x","tags":[]}'))
        outcome = service.process({"asset_id": "asset-hidden", "description_written": None})
        self.assertEqual(outcome.status, "skipped")
        self.assertEqual(outcome.skip_reason, "asset is hidden")
        self.assertEqual(immich.updated, [])
        self.assertEqual(immich.attached, [])

    def test_trashed_assets_are_skipped_before_any_ai_work(self) -> None:
        store = FakeStore()
        asset = _asset("asset-trashed")
        asset["isTrashed"] = True
        immich = FakeImmich(asset)
        gateway = FakeGateway('{"description":"x","tags":[]}')
        service = MetadataService(store, immich, gateway)

        outcome = service.process({"asset_id": "asset-trashed", "description_written": None})

        self.assertEqual(outcome.status, "trashed")
        self.assertEqual(outcome.skip_reason, "asset is in the Immich trash")
        self.assertEqual(gateway.vision_notes, [])
        self.assertEqual(gateway.chat_models, [])
        self.assertEqual(immich.updated, [])
        self.assertEqual(immich.attached, [])

    def test_live_photo_motion_clip_is_skipped_without_fetching(self) -> None:
        store = FakeStore()
        store.motion_ids.add("asset-motion")
        asset = _asset("asset-motion")
        asset["type"] = "VIDEO"
        asset["originalFileName"] = "IMG_0001.MOV"
        immich = FakeImmich(asset)
        gateway = FakeGateway('{"description":"x","tags":[]}')
        service = MetadataService(store, immich, gateway)

        outcome = service.process({"asset_id": "asset-motion", "description_written": None})

        self.assertEqual(outcome.status, "skipped")
        self.assertEqual(outcome.skip_reason, "live photo motion clip of a still image")
        self.assertEqual(immich.fetched, [])
        self.assertEqual(gateway.vision_notes, [])
        self.assertEqual(immich.updated, [])

    def test_live_photo_still_is_processed_normally(self) -> None:
        asset = _asset("asset-still")
        asset["livePhotoVideoId"] = "asset-motion"
        immich = FakeImmich(asset)
        service = MetadataService(
            FakeStore(),
            immich,
            FakeGateway('{"description":"x","tags":[]}'),
        )

        outcome = service.process({"asset_id": "asset-still", "description_written": None})

        self.assertEqual(outcome.status, "done")
        self.assertEqual(outcome.description_written, "A family walking through a park.")
        self.assertEqual(immich.fetched, ["asset-still", "asset-still"])

    def test_never_overwrites_human_description(self) -> None:
        store = FakeStore()
        immich = FakeImmich(_asset("asset-3", description="Written by a human."))
        service = MetadataService(
            store,
            immich,
            FakeGateway('{"description":"Generated.","tags":[]}'),
        )
        outcome = service.process({"asset_id": "asset-3", "description_written": None})
        self.assertEqual(outcome.status, "done")
        self.assertIsNone(outcome.description_written)
        self.assertEqual(immich.updated, [])
        self.assertEqual(outcome.metadata["description_action"], "skip")

    def test_rechecks_description_before_write(self) -> None:
        store = FakeStore()
        initial = _asset("asset-race")
        latest = _asset("asset-race", description="Added by a human during analysis.")
        immich = FakeImmich(initial)
        immich.asset_reads = [initial, latest]
        service = MetadataService(
            store,
            immich,
            FakeGateway('{"description":"Generated.","tags":[]}'),
        )

        outcome = service.process({"asset_id": "asset-race", "description_written": None})

        self.assertEqual(outcome.metadata["description_action"], "skip")
        self.assertEqual(immich.updated, [])

    def test_failed_tag_update_is_journaled_and_reconciled_on_retry(self) -> None:
        store = FakeStore()
        asset = _asset("asset-retry")
        immich = FakeImmich(
            asset,
            tags=[
                {"id": "tag-old", "name": "old", "value": "old"},
                {"id": "tag-stale", "name": "stale", "value": "stale"},
            ],
        )
        immich.fail_update_description_once = True
        service = MetadataService(
            store,
            immich,
            FakeGateway('{"description":"Generated.","tags":["park"]}'),
        )
        row = {
            "asset_id": "asset-retry",
            "tags": ["old"],
            "tags_pending": None,
            "description_written": None,
        }

        with self.assertRaises(RuntimeError):
            service.process(row)

        self.assertEqual(store.pending_tags, ["park"])
        retry_row = {**row, "tags_pending": store.pending_tags}
        service.process(retry_row)
        detached_ids = [tag_id for tag_id, _ in immich.detached]
        self.assertIn("tag-old", detached_ids)
        self.assertIn("tag-park", detached_ids)
        self.assertEqual(store.pending_tags, ["park"])

    def test_auto_tags_off_keeps_record_of_applied_tags(self) -> None:
        store = FakeStore()
        immich = FakeImmich(_asset("asset-tags-off"))
        service = MetadataService(
            store,
            immich,
            FakeGateway('{"description":"Generated.","tags":["new suggestion"]}'),
        )
        with patch("app.service.runtime.get_bool", side_effect=lambda key, default: False if key == "auto_tags" else default):
            outcome = service.process(
                {
                    "asset_id": "asset-tags-off",
                    "tags": ["previously applied"],
                    "description_written": None,
                }
            )

        self.assertEqual(outcome.tags, ["previously applied"])
        self.assertEqual(immich.attached, [])
        self.assertEqual(outcome.metadata["tags_generated"], ["new suggestion"])

    def test_geocoder_outage_preserves_existing_place_tags(self) -> None:
        asset = _asset("asset-geocode")
        asset["exifInfo"].update({"latitude": 43.65, "longitude": -79.38})
        immich = FakeImmich(
            asset,
            tags=[
                {"id": "place-root", "name": "place"},
                {"id": "old-place", "name": "Old Park", "parentId": "place-root"},
            ],
        )
        service = MetadataService(
            FakeStore(),
            immich,
            FakeGateway('{"description":"Generated.","tags":[]}'),
        )
        service.geocoder.enabled = True
        service.geocoder.user_agent = "gallery-metadata-test/1.0"
        service.geocoder.reverse = lambda lat, lon: None  # type: ignore[method-assign]

        outcome = service.process(
            {
                "asset_id": "asset-geocode",
                "place_tags": [["place", "Old Park"]],
                "description_written": None,
            }
        )

        self.assertEqual(immich.detached, [])
        self.assertIsNone(outcome.place_tags)
        self.assertIn("geocode_error", outcome.metadata)

    def test_video_uses_frames_plus_transcript_and_replaces_tags(self) -> None:
        asset = _asset("asset-video")
        asset["type"] = "VIDEO"
        asset["duration"] = 12_000
        asset["originalFileName"] = "asset-video.MOV"
        immich = FakeImmich(
            asset,
            tags=[
                {"id": "tag-old", "name": "old tag", "value": "old tag"},
                {"id": "tag-park", "name": "park", "value": "park"},
            ],
        )
        gateway = FakeGateway(
            '{"description":"ignored","tags":["park"]}',
            summary="A child runs through a park while the family watches.",
        )
        service = MetadataService(FakeStore(), immich, gateway)
        captured: dict[str, object] = {}

        def fake_frames(source, destination, *, count, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            captured["temp"] = destination.parent
            frames = []
            for index in range(count):
                path = destination / f"frame-{index}.jpg"
                path.write_bytes(b"frame-jpeg")
                frames.append((float(index * 3), path))
            return frames

        with (
            patch("app.service.media.extract_audio", side_effect=lambda source, target: target.write_bytes(b"wav") or True),
            patch("app.service.media.extract_frames", side_effect=fake_frames),
            patch(
                "app.service.transcribe.transcribe",
                return_value={"text": "Look at that!", "language": "en", "duration_s": 12.0},
            ),
        ):
            outcome = service.process(
                {"asset_id": "asset-video", "description_written": None, "tags": ["old tag"]}
            )

        self.assertEqual(outcome.description_written, gateway.summary)
        self.assertEqual(outcome.transcript, "Look at that!")
        self.assertEqual(outcome.tags, ["park"])
        self.assertEqual(outcome.metadata["frame_count"], 4)
        self.assertEqual(outcome.metadata["summary_model"], config.settings.summary_model)
        # Old AI tags are detached from this asset before the new set is attached.
        self.assertEqual(immich.detached, [("tag-old", ["asset-video"])])
        self.assertEqual(immich.attached, [("asset-video", ["tag-park"])])
        # The temporary original, audio and frames are gone after the job.
        self.assertFalse(captured["temp"].exists())

    def test_empty_model_tags_still_detach_previous(self) -> None:
        """Regression: an empty model reply must not leave stale Immich tags."""
        immich = FakeImmich(
            _asset("asset-empty-tags"),
            tags=[{"id": "tag-old", "name": "old", "value": "old"}],
        )
        service = MetadataService(
            FakeStore(), immich, FakeGateway('{"description":"x","tags":[]}')
        )
        outcome = service.process(
            {"asset_id": "asset-empty-tags", "description_written": None, "tags": ["old"]}
        )
        self.assertEqual(outcome.tags, [])
        self.assertEqual(immich.detached, [("tag-old", ["asset-empty-tags"])])
        self.assertEqual(immich.attached, [])

    def test_unresolvable_tag_does_not_crash(self) -> None:
        """Regression: tagvocab logged `out` (NameError) on 409/hierarchical conflicts."""
        from app.immich import ImmichError
        from app.tagvocab import TagVocabulary

        class ConflictImmich(FakeImmich):
            def create_tag(self, name, *, parent_id=None, color=None):
                raise ImmichError("exists", status=409)

            def list_tags(self):
                return [
                    {"id": "p", "name": "AI", "value": "AI"},
                    {"id": "c", "name": "AI/x", "value": "AI/x", "parentId": "p"},
                ]

        vocab = TagVocabulary(FakeStore(), ConflictImmich(_asset("a2")), FakeGateway('{"tags":[]}'))
        self.assertEqual(vocab.apply("a2", ["forest"]), [])

    def test_video_falls_back_when_summary_model_fails(self) -> None:
        class FailingSummaryGateway(FakeGateway):
            def chat_text(self, messages, *, model=None, **kwargs):
                if model == config.settings.summary_model:
                    raise GatewayError("summary unavailable")
                return super().chat_text(messages, model=model, **kwargs)

        asset = _asset("asset-video-2")
        asset["type"] = "VIDEO"
        asset["duration"] = 5_000
        asset["originalFileName"] = "asset-video-2.MOV"
        immich = FakeImmich(asset)
        gateway = FailingSummaryGateway('{"description":"ignored","tags":[]}')
        service = MetadataService(FakeStore(), immich, gateway)

        def fake_frames(source, destination, *, count, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            frames = []
            for index in range(count):
                path = destination / f"frame-{index}.jpg"
                path.write_bytes(b"frame-jpeg")
                frames.append((float(index), path))
            return frames

        with (
            patch("app.service.media.extract_audio", return_value=False),
            patch("app.service.media.extract_frames", side_effect=fake_frames),
        ):
            outcome = service.process({"asset_id": "asset-video-2", "description_written": None})

        self.assertEqual(outcome.metadata["summary_model"], "fallback")
        self.assertIn("A frame from asset-video-2.MOV", outcome.description_written or "")
        self.assertEqual(immich.updated[0][0], "asset-video-2")


class VideoContinuityTests(unittest.TestCase):
    """The ledger and verifier keep noisy frame captions from becoming a story."""

    def _asset(self, asset_id: str, duration_ms: int = 12_000) -> dict:
        asset = _asset(asset_id)
        asset["type"] = "VIDEO"
        asset["duration"] = duration_ms
        asset["originalFileName"] = f"{asset_id}.MOV"
        return asset

    def _run(self, service, asset_id: str):
        def fake_frames(source, destination, *, count, **kwargs):
            destination.mkdir(parents=True, exist_ok=True)
            frames = []
            for index in range(count):
                path = destination / f"frame-{index}.jpg"
                path.write_bytes(b"frame-jpeg")
                frames.append((float(index * 3), path))
            return frames

        with (
            patch("app.service.media.extract_audio", return_value=False),
            patch("app.service.media.extract_frames", side_effect=fake_frames),
        ):
            return service.process({"asset_id": asset_id, "description_written": None})

    @staticmethod
    def _ledger(appearance: list[dict], changes: list[dict] | None = None) -> str:
        return json.dumps(
            {
                "setting": {"text": "a kitchen", "frames": [0, 1, 2, 3]},
                "people": [
                    {"subject": "woman", "frames": [0, 1, 2, 3], "appearance": appearance}
                ],
                "stated_changes": changes or [],
            }
        )

    def test_conflicting_frames_get_the_invented_change_stripped(self) -> None:
        ledger = self._ledger(
            [
                {"attribute": "shirt", "value": "red shirt", "frames": [0, 1]},
                {"attribute": "shirt", "value": "pink shirt", "frames": [2, 3]},
                {"attribute": "eyewear", "value": "glasses", "frames": [0, 1, 2, 3]},
            ]
        )
        gateway = FakeGateway(
            '{"description":"ignored","tags":[]}',
            ledger=ledger,
            summary_json=json.dumps(
                {
                    "description": "A woman in a red shirt changes into a pink shirt. She wears glasses.",
                    "changes": [],
                }
            ),
            verify=json.dumps(
                {"unsupported": ["A woman in a red shirt changes into a pink shirt."]}
            ),
        )
        service = MetadataService(FakeStore(), FakeImmich(self._asset("vid-conflict")), gateway)

        outcome = self._run(service, "vid-conflict")

        self.assertEqual(outcome.description_written, "She wears glasses.")
        self.assertEqual(outcome.metadata["summary_repair"], "stripped")
        self.assertFalse(outcome.metadata["summary_verified"])
        self.assertTrue(outcome.metadata["ledger"]["conflicts"])
        # ledger + writer + verifier
        self.assertEqual(len(gateway.json_models), 3)

    def test_consistent_frames_stay_at_two_calls(self) -> None:
        ledger = self._ledger(
            [{"attribute": "shirt", "value": "red shirt", "frames": [0, 1, 2, 3]}]
        )
        gateway = FakeGateway(
            '{"description":"ignored","tags":[]}',
            ledger=ledger,
            summary_json=json.dumps(
                {"description": "A woman in a red shirt cooks in a kitchen.", "changes": []}
            ),
        )
        service = MetadataService(FakeStore(), FakeImmich(self._asset("vid-clean")), gateway)

        outcome = self._run(service, "vid-clean")

        self.assertEqual(outcome.description_written, "A woman in a red shirt cooks in a kitchen.")
        self.assertEqual(outcome.metadata["summary_repair"], "none")
        self.assertNotIn("summary_verified", outcome.metadata)
        self.assertEqual(len(gateway.json_models), 2)

    def test_unbacked_citation_is_rewritten_once(self) -> None:
        class CaptionGateway(FakeGateway):
            def describe_image(self, image, *, note="", model=None, **kwargs):
                captions = [
                    "A woman in a red shirt stands by the sink.",
                    "A woman in a red shirt holds a tray.",
                    "She has changed into a pink shirt at the stove.",
                    "A woman in a pink shirt stirs a pot.",
                ]
                stamp = note.rsplit(" ", 1)[-1].rstrip("s")
                return captions[int(stamp) // 3]

        ledger = self._ledger(
            [
                {"attribute": "shirt", "value": "red shirt", "frames": [0, 1]},
                {"attribute": "shirt", "value": "pink shirt", "frames": [2, 3]},
            ],
            changes=[
                {
                    "frame": 2,
                    "what": "shirt",
                    "to": "pink shirt",
                    "evidence": "has changed into a pink shirt",
                }
            ],
        )
        gateway = CaptionGateway(
            '{"description":"ignored","tags":[]}',
            ledger=ledger,
            summary_json=[
                json.dumps(
                    {
                        "description": "A woman changes into a pink shirt at the stove.",
                        "changes": [{"frame": 0, "text": "shirt becomes pink"}],
                    }
                ),
                json.dumps(
                    {
                        "description": "A woman changes into a pink shirt at the stove.",
                        "changes": [{"frame": 2, "text": "shirt becomes pink"}],
                    }
                ),
            ],
        )
        service = MetadataService(FakeStore(), FakeImmich(self._asset("vid-change")), gateway)

        outcome = self._run(service, "vid-change")

        self.assertEqual(outcome.metadata["summary_repair"], "retried")
        self.assertEqual(outcome.metadata["summary_changes"], 1)
        self.assertTrue(outcome.metadata["summary_verified"])
        self.assertEqual(
            outcome.description_written, "A woman changes into a pink shirt at the stove."
        )
        # ledger + writer + repair + verifier (rejected citations trigger it)
        self.assertEqual(len(gateway.json_models), 4)

    def test_ledger_failure_degrades_to_the_old_summary(self) -> None:
        class FailingLedgerGateway(FakeGateway):
            def chat_json(self, messages, *, model=None, **kwargs):
                if "continuity ledger" in messages[0]["content"]:
                    raise GatewayError("ledger unavailable")
                return super().chat_json(messages, model=model, **kwargs)

        gateway = FailingLedgerGateway(
            '{"description":"ignored","tags":[]}',
            summary="A child runs through a park while the family watches.",
        )
        service = MetadataService(FakeStore(), FakeImmich(self._asset("vid-fallback")), gateway)

        outcome = self._run(service, "vid-fallback")

        self.assertEqual(
            outcome.description_written, "A child runs through a park while the family watches."
        )
        self.assertIn("ledger_error", outcome.metadata)
        self.assertEqual(outcome.metadata["summary_model"], config.settings.summary_model)


    def test_description_translated_when_language_is_not_english(self) -> None:
        calls: list[str] = []

        class PTGateway(FakeGateway):
            def chat_text(self, messages, *, model=None, **kwargs):  # noqa: ANN001, ANN002, ANN003
                calls.append(messages[0]["content"])
                return "Uma família caminhando pelo parque."

        service = MetadataService(FakeStore(), FakeImmich(_asset("t-pt")), PTGateway('{"tags":[]}'))
        with patch.dict(runtime._overrides, {"ai_language": "pt-br"}):  # noqa: SLF001
            out = Outcome()
            result = service._maybe_translate("t-pt", "A family walking through the park.", out)
        self.assertEqual(result, "Uma família caminhando pelo parque.")
        self.assertEqual(out.metadata.get("translated_from"), "en")
        self.assertTrue(any("Brazilian Portuguese" in system for system in calls))

    def test_description_not_translated_from_summary_model(self) -> None:
        service = MetadataService(FakeStore(), FakeImmich(_asset("t-sum")), FakeGateway('{"tags":[]}'))
        with patch.dict(runtime._overrides, {"ai_language": "pt-br"}):  # noqa: SLF001
            out = Outcome(metadata={"summary_model": "some-summary-model"})
            result = service._maybe_translate("t-sum", "A family walking through the park.", out)
        self.assertEqual(result, "A family walking through the park.")
        self.assertNotIn("translated_from", out.metadata)


if __name__ == "__main__":
    unittest.main()

