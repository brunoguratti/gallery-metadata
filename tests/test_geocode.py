"""Tests for GPS extraction, Nominatim mapping, the throttle/cache and Immich
place-tag creation. No network: the geocoder's ``_fetch`` is stubbed."""

from __future__ import annotations

import unittest
from typing import Any

from app.geocode import Geocoder, PlaceTags, asset_gps, coord_key, to_place_tags

ALL_FIELDS = {
    "place": True,
    "street": True,
    "area": True,
    "city": False,
    "region": False,
    "country": False,
}


class AssetGpsTests(unittest.TestCase):
    def test_reads_exif_lat_lon(self) -> None:
        asset = {"exifInfo": {"latitude": 43.6465, "longitude": -79.4637}}
        self.assertEqual(asset_gps(asset), (43.6465, -79.4637))

    def test_missing_or_zero_is_none(self) -> None:
        self.assertIsNone(asset_gps({}))
        self.assertIsNone(asset_gps({"exifInfo": None}))
        self.assertIsNone(asset_gps({"exifInfo": {"latitude": 0, "longitude": 0}}))
        self.assertIsNone(asset_gps({"exifInfo": {"latitude": "x", "longitude": 1}}))
        self.assertIsNone(asset_gps({"exifInfo": {"latitude": True, "longitude": 1}}))


class ToPlaceTagsTests(unittest.TestCase):
    def test_park_name_becomes_place_tag(self) -> None:
        payload = {
            "name": "High Park",
            "category": "leisure",
            "address": {"road": "Bloor Street West", "neighbourhood": "Swansea"},
        }
        pairs = to_place_tags(payload, fields=ALL_FIELDS)
        self.assertIn(["place", "High Park"], pairs)
        self.assertIn(["street", "Bloor Street West"], pairs)
        self.assertIn(["area", "Swansea"], pairs)

    def test_street_uses_house_number(self) -> None:
        payload = {"address": {"house_number": "100", "road": "Queen St W"}}
        self.assertIn(["street", "100 Queen St W"], to_place_tags(payload, fields=ALL_FIELDS))

    def test_street_falls_back_to_pedestrian(self) -> None:
        payload = {"address": {"pedestrian": "Distillery Lane"}}
        self.assertIn(["street", "Distillery Lane"], to_place_tags(payload, fields=ALL_FIELDS))

    def test_non_place_category_has_no_place_tag(self) -> None:
        payload = {"name": "Some House", "category": "highway", "address": {"road": "Main St"}}
        pairs = to_place_tags(payload, fields=ALL_FIELDS)
        self.assertEqual([p for p, _ in pairs], ["street"])

    def test_fields_toggle_off(self) -> None:
        payload = {
            "name": "High Park",
            "category": "leisure",
            "address": {"road": "Bloor St W", "neighbourhood": "Swansea"},
        }
        pairs = to_place_tags(payload, fields={"place": True, "street": False, "area": False})
        self.assertEqual(pairs, [["place", "High Park"]])

    def test_city_region_country_when_enabled(self) -> None:
        payload = {"address": {"city": "Toronto", "state": "Ontario", "country": "Canada"}}
        fields = {"place": False, "street": False, "area": False, "city": True, "region": True, "country": True}
        pairs = to_place_tags(payload, fields=fields)
        self.assertEqual(
            pairs,
            [["city", "Toronto"], ["region", "Ontario"], ["country", "Canada"]],
        )

    def test_overlong_values_are_dropped(self) -> None:
        payload = {"name": "x" * 60, "category": "leisure", "address": {}}
        self.assertEqual(to_place_tags(payload, fields=ALL_FIELDS), [])


class _FakeStore:
    def __init__(
        self,
        cached: list[list[str]] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.cached = cached
        self.payload = payload
        self.put: list[tuple[str, list[list[str]]]] = []

    def geocode_cache_get(
        self, coord: str
    ) -> tuple[list[list[str]], dict[str, Any] | None] | None:
        return (self.cached, self.payload) if self.cached is not None else None

    def geocode_cache_put(self, coord: str, pairs: list[list[str]], payload: Any) -> None:
        self.put.append((coord, pairs))


class GeocoderTests(unittest.TestCase):
    def _geocoder(self, *, store: _FakeStore | None = None) -> Geocoder:
        geocoder = Geocoder(store=store)
        geocoder.enabled = True
        geocoder.user_agent = "gallery-metadata-test/1.0"
        geocoder.min_interval = 0.0
        geocoder.fields = {"place": True, "street": True, "area": True}
        return geocoder

    def test_memoizes_within_a_process(self) -> None:
        geocoder = self._geocoder()
        calls: list[tuple[float, float]] = []

        def fake_fetch(lat: float, lon: float) -> dict[str, Any]:
            calls.append((lat, lon))
            return {"name": "High Park", "category": "leisure", "address": {}}

        geocoder._fetch = fake_fetch  # type: ignore[assignment]
        first = geocoder.reverse(43.6465, -79.4637)
        second = geocoder.reverse(43.6465, -79.4637)
        self.assertEqual(first, [["place", "High Park"]])
        self.assertEqual(second, first)
        self.assertEqual(len(calls), 1)
        geocoder.close()

    def test_uses_persistent_cache(self) -> None:
        store = _FakeStore(cached=[["street", "Queen St W"]])
        geocoder = self._geocoder(store=store)
        geocoder._fetch = lambda lat, lon: self.fail("network must not be used")  # type: ignore[assignment]
        self.assertEqual(geocoder.reverse(43.65, -79.38), [["street", "Queen St W"]])
        geocoder.close()

    def test_recomputes_cached_pairs_when_enabled_fields_change(self) -> None:
        payload = {
            "name": "High Park",
            "category": "leisure",
            "address": {"road": "Bloor St W", "city": "Toronto"},
        }
        store = _FakeStore(cached=[["place", "High Park"]], payload=payload)
        geocoder = self._geocoder(store=store)
        geocoder.fields["city"] = True
        geocoder._fetch = lambda lat, lon: self.fail("cached payload should be reused")  # type: ignore[assignment]

        self.assertEqual(
            geocoder.reverse(43.65, -79.38),
            [["place", "High Park"], ["street", "Bloor St W"], ["city", "Toronto"]],
        )
        self.assertEqual(store.put[-1][1][-1], ["city", "Toronto"])
        geocoder.close()

    def test_writes_through_to_cache(self) -> None:
        store = _FakeStore()
        geocoder = self._geocoder(store=store)
        geocoder._fetch = lambda lat, lon: {"address": {"road": "Queen St W"}}  # type: ignore[assignment]
        geocoder.reverse(43.65, -79.38)
        self.assertEqual(store.put[0][0], coord_key(43.65, -79.38, geocoder.decimals))
        self.assertEqual(store.put[0][1], [["street", "Queen St W"]])
        geocoder.close()

    def test_nearby_coordinates_share_a_cache_key(self) -> None:
        self.assertEqual(coord_key(43.64651, -79.46371, 4), coord_key(43.64649, -79.46369, 4))


class _FakeImmich:
    def __init__(self) -> None:
        self.tags: list[dict[str, Any]] = []
        self.applied: list[tuple[str, list[str]]] = []
        self.detached: list[tuple[str, list[str]]] = []
        self._next = 0

    def list_tags(self) -> list[dict[str, Any]]:
        return list(self.tags)

    def create_tag(self, name: str, *, parent_id: str | None = None, color: str | None = None) -> dict[str, Any]:
        self._next += 1
        tag = {"id": str(self._next), "name": name, "parentId": parent_id}
        self.tags.append(tag)
        return tag

    def tag_assets(self, asset_id: str, tag_ids: list[str]) -> None:
        self.applied.append((asset_id, tag_ids))

    def untag_assets(self, tag_id: str, asset_ids: list[str]) -> None:
        self.detached.append((tag_id, asset_ids))


class PlaceTagsTests(unittest.TestCase):
    def test_creates_parent_then_child_and_applies(self) -> None:
        immich = _FakeImmich()
        places = PlaceTags(immich)  # type: ignore[arg-type]
        applied = places.apply("a1", [["place", "High Park"], ["street", "Queen St W"]])
        self.assertEqual(applied, [["place", "High Park"], ["street", "Queen St W"]])
        names = sorted(tag["name"] for tag in immich.tags)
        self.assertEqual(names, ["High Park", "Queen St W", "place", "street"])
        # One parent tag per root, children carry the parent id.
        parents = {tag["name"]: tag["id"] for tag in immich.tags if tag["parentId"] is None}
        children = {tag["name"]: tag["parentId"] for tag in immich.tags if tag["parentId"]}
        self.assertEqual(children["High Park"], parents["place"])
        self.assertEqual(children["Queen St W"], parents["street"])
        self.assertEqual(len(immich.applied), 1)

    def test_reuses_existing_tags(self) -> None:
        immich = _FakeImmich()
        places = PlaceTags(immich)  # type: ignore[arg-type]
        places.apply("a1", [["place", "High Park"]])
        count = len(immich.tags)
        places.apply("a2", [["place", "High Park"]])
        self.assertEqual(len(immich.tags), count)

    def test_detaches_previous_before_applying(self) -> None:
        immich = _FakeImmich()
        places = PlaceTags(immich)  # type: ignore[arg-type]
        places.apply("a1", [["place", "Old Park"]])
        places.apply("a1", [["place", "New Park"]], previous=[["place", "Old Park"]])
        self.assertEqual(len(immich.detached), 1)
        self.assertEqual(immich.detached[0][1], ["a1"])

    def test_empty_pairs_detaches_only(self) -> None:
        immich = _FakeImmich()
        places = PlaceTags(immich)  # type: ignore[arg-type]
        places.apply("a1", [["place", "High Park"]])
        applied = places.apply("a1", [], previous=[["place", "High Park"]])
        self.assertEqual(applied, [])
        self.assertEqual(len(immich.detached), 1)
        self.assertEqual(immich.applied and len(immich.applied), 1)  # only the first apply


if __name__ == "__main__":
    unittest.main()
