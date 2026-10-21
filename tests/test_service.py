from __future__ import annotations

import unittest

from app.service import MetadataService


class FakeStore:
    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}
        self.vectors: dict[str, list[float]] = {}
        self.uses: dict[str, int] = {}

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
        self.updated: list[tuple[str, str]] = []

    def get_asset(self, asset_id: str) -> dict:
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

    def update_description(self, asset_id: str, description: str) -> dict:
        self.updated.append((asset_id, description))
        return {**self.asset, "description": description, "updatedAt": "2026-01-02T00:00:00Z"}

    def download_original(self, asset_id: str, destination) -> int:
        raise AssertionError("not used for images")


class FakeGateway:
    configured = True

    def __init__(self, chat: str) -> None:
        self.chat = chat
        self.embedded: list[str] = []

    def describe_image(self, image: bytes, *, note: str = "", model: str | None = None) -> str:
        return "A family walking through a park."

    def embed_texts(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        self.embedded.extend(texts)
        return [_vector(text) for text in texts]

    def chat_text(self, messages, **kwargs) -> str:
        return self.chat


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


if __name__ == "__main__":
    unittest.main()
