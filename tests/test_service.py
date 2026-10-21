from __future__ import annotations

import unittest

from app.service import MetadataService


class FakeStore:
    def __init__(self) -> None:
        self.cache: dict[str, str] = {}
        self.cleared = 0

    def tag_cache_get(self, name: str) -> str | None:
        return self.cache.get(name)

    def tag_cache_put(self, name: str, tag_id: str) -> None:
        self.cache[name] = tag_id

    def tag_cache_clear(self) -> None:
        self.cache.clear()
        self.cleared += 1


class FakeImmich:
    configured = True

    def __init__(self, asset: dict) -> None:
        self.asset = asset
        self.tags = [
            {"id": "tag-ai", "value": "AI", "name": "AI"},
            {"id": "tag-park", "value": "AI/park", "name": "park"},
        ]
        self.created: list[dict] = []
        self.attached: list[tuple[str, list[str]]] = []
        self.updated: list[tuple[str, str]] = []

    def get_asset(self, asset_id: str) -> dict:
        return self.asset

    def thumbnail(self, asset_id: str) -> bytes:
        return b"jpeg-bytes"

    def list_tags(self) -> list[dict]:
        return self.tags

    def create_tag(self, name: str, *, parent_id: str | None = None, color: str | None = None) -> dict:
        tag = {"id": f"new-{name}", "value": f"AI/{name}" if parent_id else name, "name": name}
        self.created.append(tag)
        return tag

    def tag_assets(self, asset_id: str, tag_ids: list[str]) -> None:
        self.attached.append((asset_id, tag_ids))

    def update_description(self, asset_id: str, description: str) -> dict:
        self.updated.append((asset_id, description))
        return {**self.asset, "description": description, "updatedAt": "2026-01-02T00:00:00Z"}

    def download_original(self, asset_id: str, destination) -> int:
        raise AssertionError("not used for images")


class FakeGateway:
    configured = True

    def __init__(self, chat: str) -> None:
        self.chat = chat

    def describe_image(self, image: bytes, *, note: str = "", model: str | None = None) -> str:
        return "A family walking through a park."

    def chat_text(self, messages, **kwargs) -> str:
        return self.chat


class ServiceTests(unittest.TestCase):
    def test_writes_description_and_adds_tags(self) -> None:
        asset = {
            "id": "asset-1",
            "type": "IMAGE",
            "originalFileName": "IMG_1.HEIC",
            "localDateTime": "2026-01-01T12:00:00Z",
            "updatedAt": "2026-01-01T12:00:00Z",
            "exifInfo": {"description": ""},
            "tags": [],
            "people": [],
        }
        store = FakeStore()
        immich = FakeImmich(asset)
        service = MetadataService(store, immich, FakeGateway('{"description":"A family in a park.","tags":["park"]}'))
        outcome = service.process({"asset_id": "asset-1", "description_written": None})
        self.assertEqual(outcome.status, "done")
        self.assertEqual(outcome.description_written, "A family in a park.")
        self.assertEqual(outcome.tags, ["park"])
        self.assertEqual(immich.updated, [("asset-1", "A family in a park.")])
        self.assertTrue(immich.attached)
        self.assertEqual(immich.attached[0][1], ["tag-park"])

    def test_never_overwrites_human_description(self) -> None:
        asset = {
            "id": "asset-2",
            "type": "IMAGE",
            "originalFileName": "IMG_2.HEIC",
            "localDateTime": "2026-01-01T12:00:00Z",
            "updatedAt": "2026-01-01T12:00:00Z",
            "exifInfo": {"description": "Written by a human."},
            "tags": [{"id": "tag-ai", "value": "AI"}],
            "people": [],
        }
        store = FakeStore()
        immich = FakeImmich(asset)
        service = MetadataService(store, immich, FakeGateway('{"description":"Generated.","tags":[]}'))
        outcome = service.process({"asset_id": "asset-2", "description_written": None})
        self.assertEqual(outcome.status, "done")
        self.assertIsNone(outcome.description_written)
        self.assertEqual(immich.updated, [])
        self.assertEqual(outcome.metadata["description_action"], "skip")


if __name__ == "__main__":
    unittest.main()
