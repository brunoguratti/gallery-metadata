"""Reverse geocoding for asset GPS, via an OpenStreetMap Nominatim endpoint.

Immich's own reverse geocoder only maps a coordinate to the nearest populated
place in the GeoNames ``cities500`` set (within 25 km), so an asset can never
show more than a city. This module adds richer, searchable detail by asking a
Nominatim endpoint and turning the answer into hierarchical Immich tags such as
``place/High Park`` and ``street/Queen St W``.

The public Nominatim instance is rate limited and requires a descriptive
User-Agent, so requests are throttled and cached (in memory and in Postgres).
Point ``GALLERY_GEOCODER_URL`` at a self-hosted instance to drop the throttle.
Immich itself is never modified: these are ordinary tags.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from . import config
from .immich import ImmichClient, ImmichError

log = logging.getLogger("gallery-metadata.geocode")

# Nominatim feature categories whose own name is worth a ``place/`` tag (parks,
# museums, landmarks). Roads and areas come from the ``address`` block instead.
_PLACE_CATEGORIES = {
    "leisure",
    "tourism",
    "natural",
    "historic",
    "amenity",
    "man_made",
    "shop",
}

# address keys, in order of preference, for each tag parent.
_STREET_KEYS = ("road", "pedestrian", "footway", "cycleway", "path")
_AREA_KEYS = ("neighbourhood", "suburb", "quarter", "city_district", "borough")
_CITY_KEYS = ("city", "town", "village", "hamlet", "municipality")
_REGION_KEYS = ("state", "province", "region", "state_district")


def asset_gps(asset: dict[str, Any]) -> tuple[float, float] | None:
    """Return ``(lat, lon)`` from an Immich asset's EXIF, or None when absent."""
    exif = asset.get("exifInfo")
    if not isinstance(exif, dict):
        return None
    lat = exif.get("latitude")
    lon = exif.get("longitude")
    if isinstance(lat, bool) or isinstance(lon, bool):
        return None
    if not isinstance(lat, int | float) or not isinstance(lon, int | float):
        return None
    if lat == 0 and lon == 0:
        return None
    return float(lat), float(lon)


def coord_key(lat: float, lon: float, decimals: int) -> str:
    """A rounded coordinate string, so nearby shots share one geocode."""
    return f"{round(lat, decimals)},{round(lon, decimals)}"


def _first(address: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = str(address.get(key) or "").strip()
        if value:
            return value
    return ""


def to_place_tags(
    payload: dict[str, Any],
    *,
    fields: dict[str, bool],
    max_len: int = 40,
) -> list[list[str]]:
    """Map a Nominatim response to a list of ``[parent, child]`` tag pairs.

    Pure and network-free, so the mapping is unit tested directly.
    """
    address = payload.get("address")
    if not isinstance(address, dict):
        address = {}

    pairs: list[list[str]] = []
    seen: set[str] = set()

    def add(parent: str, child: str) -> None:
        child = " ".join(str(child).split()).strip()
        if not child or len(child) > max_len:
            return
        marker = f"{parent}/{child}".casefold()
        if marker in seen:
            return
        seen.add(marker)
        pairs.append([parent, child])

    name = str(payload.get("name") or "").strip()
    category = str(payload.get("category") or "").strip().casefold()
    if fields.get("place") and name and category in _PLACE_CATEGORIES:
        add("place", name)

    if fields.get("street"):
        road = _first(address, _STREET_KEYS)
        if road:
            number = str(address.get("house_number") or "").strip()
            add("street", f"{number} {road}".strip())

    if fields.get("area"):
        add("area", _first(address, _AREA_KEYS))

    if fields.get("city"):
        add("city", _first(address, _CITY_KEYS))

    if fields.get("region"):
        add("region", _first(address, _REGION_KEYS))

    if fields.get("country"):
        add("country", str(address.get("country") or "").strip())

    return pairs


class Geocoder:
    """Throttled, cached Nominatim reverse geocoder."""

    def __init__(self, *, store: Any | None = None) -> None:
        s = config.settings
        self.enabled = s.geocode_enabled
        self.base_url = s.geocoder_url.rstrip("/")
        self.user_agent = s.geocoder_user_agent
        self.min_interval = s.geocoder_min_interval_seconds
        self.language = s.geocode_language
        self.zoom = s.geocode_zoom
        self.decimals = s.geocode_cache_decimals
        self.fields = {
            "place": s.geocode_place,
            "street": s.geocode_street,
            "area": s.geocode_area,
            "city": s.geocode_city,
            "region": s.geocode_region,
            "country": s.geocode_country,
        }
        self.store = store
        self._client = httpx.Client(timeout=httpx.Timeout(s.geocoder_timeout_seconds))
        self._memo: dict[str, list[list[str]] | None] = {}
        self._last_call = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.enabled and self.user_agent)

    def close(self) -> None:
        self._client.close()

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            self._last_call = time.monotonic()
            return
        wait = self.min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def reverse(self, lat: float, lon: float) -> list[list[str]] | None:
        key = coord_key(lat, lon, self.decimals)
        if key in self._memo:
            return self._memo[key]
        if self.store is not None:
            cached = self.store.geocode_cache_get(key)
            if cached is not None:
                cached_pairs, payload = cached
                pairs = (
                    to_place_tags(payload, fields=self.fields)
                    if payload is not None
                    else cached_pairs
                )
                self._memo[key] = pairs
                if payload is not None:
                    self.store.geocode_cache_put(key, pairs, payload)
                return pairs
        payload = self._fetch(lat, lon)
        if payload is None:
            # Remember the failure for this process only; a transient error must
            # not poison the persistent cache.
            self._memo[key] = None
            return None
        pairs = to_place_tags(payload, fields=self.fields)
        self._memo[key] = pairs
        if self.store is not None:
            self.store.geocode_cache_put(key, pairs, payload)
        return pairs

    def _fetch(self, lat: float, lon: float) -> dict[str, Any] | None:
        self._throttle()
        params: dict[str, Any] = {
            "format": "jsonv2",
            "lat": f"{lat:.7f}",
            "lon": f"{lon:.7f}",
            "zoom": self.zoom,
            "addressdetails": 1,
        }
        if self.language:
            params["accept-language"] = self.language
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            response = self._client.get(f"{self.base_url}/reverse", params=params, headers=headers)
        except httpx.HTTPError as exc:
            log.warning("geocoder request failed: %s: %s", type(exc).__name__, exc)
            return None
        if response.status_code == 429:
            log.warning("geocoder rate limited (429); skipping this coordinate")
            return None
        if response.status_code >= 400:
            log.warning("geocoder returned %s for %s,%s", response.status_code, lat, lon)
            return None
        try:
            data = response.json()
        except ValueError:
            return None
        return data if isinstance(data, dict) else None


def _pair(value: Any) -> tuple[str, str] | None:
    """Normalise a stored place tag to ``(parent, child)``."""
    if isinstance(value, list | tuple) and len(value) == 2:
        return str(value[0]), str(value[1])
    if isinstance(value, dict):
        parent = value.get("parent")
        child = value.get("child")
        if parent and child:
            return str(parent), str(child)
    if isinstance(value, str) and "/" in value:
        parent, child = value.split("/", 1)
        return parent, child
    return None


class PlaceTags:
    """Create and apply hierarchical ``parent/child`` place tags in Immich.

    Kept separate from :class:`~app.tagvocab.TagVocabulary` on purpose: these are
    hierarchy tags (a parent id is set), which the AI vocabulary ignores, so the
    two tag sets never interfere.
    """

    def __init__(self, immich: ImmichClient) -> None:
        self.immich = immich
        self.color = config.settings.geocode_parent_color or None
        self._parents: dict[str, dict[str, Any]] | None = None
        self._children: dict[tuple[str, str], dict[str, Any]] | None = None

    def _load(self, *, force: bool = False) -> None:
        if self._parents is not None and not force:
            return
        tags = self.immich.list_tags()
        by_id = {str(tag.get("id")): tag for tag in tags}
        # Only a tag that actually has children counts as a hierarchy parent.
        # Otherwise a flat AI tag that happens to be named "place" would be
        # reused as the parent of "place/High Park".
        parent_ids = {str(tag.get("parentId")) for tag in tags if tag.get("parentId")}
        parents: dict[str, dict[str, Any]] = {}
        children: dict[tuple[str, str], dict[str, Any]] = {}
        for tag in tags:
            parent_id = tag.get("parentId")
            name = str(tag.get("name") or tag.get("value") or "").strip()
            if not parent_id:
                if str(tag.get("id")) in parent_ids:
                    parents[name.casefold()] = tag
                continue
            parent_name = str((by_id.get(str(parent_id)) or {}).get("name") or "").strip()
            children[(parent_name.casefold(), name.casefold())] = tag
        self._parents = parents
        self._children = children

    def _parent(self, name: str) -> dict[str, Any] | None:
        self._load()
        assert self._parents is not None
        existing = self._parents.get(name.casefold())
        if existing:
            return existing
        try:
            created = self.immich.create_tag(name, color=self.color)
        except ImmichError as exc:
            if exc.status not in {400, 409}:
                log.warning("could not create place parent %s: %s", name, exc)
                return None
            self._load(force=True)
            assert self._parents is not None
            return self._parents.get(name.casefold())
        self._parents[name.casefold()] = created
        return created

    def _child(self, parent: str, child: str) -> dict[str, Any] | None:
        self._load()
        assert self._children is not None
        key = (parent.casefold(), child.casefold())
        existing = self._children.get(key)
        if existing:
            return existing
        parent_tag = self._parent(parent)
        if parent_tag is None:
            return None
        try:
            created = self.immich.create_tag(child, parent_id=str(parent_tag["id"]), color=self.color)
        except ImmichError as exc:
            if exc.status not in {400, 409}:
                log.warning("could not create place tag %s/%s: %s", parent, child, exc)
                return None
            self._load(force=True)
            assert self._children is not None
            return self._children.get(key)
        self._children[key] = created
        return created

    def _detach(self, asset_id: str, previous: list[Any]) -> None:
        self._load()
        assert self._children is not None
        for value in previous:
            pair = _pair(value)
            if pair is None:
                continue
            tag = self._children.get((pair[0].casefold(), pair[1].casefold()))
            if tag is None:
                continue
            try:
                self.immich.untag_assets(str(tag["id"]), [asset_id])
            except ImmichError as exc:
                if exc.status != 404:
                    raise

    def apply(
        self,
        asset_id: str,
        pairs: list[Any],
        *,
        previous: list[Any] | None = None,
        before_apply: Callable[[list[list[str]]], None] | None = None,
    ) -> list[list[str]]:
        ids: list[str] = []
        applied: list[list[str]] = []
        for value in pairs:
            pair = _pair(value)
            if pair is None:
                continue
            tag = self._child(pair[0], pair[1])
            if tag is None:
                continue
            ids.append(str(tag["id"]))
            applied.append([pair[0], pair[1]])
        # Journal intent before changing an asset's associations so a retry
        # can finish an interrupted place-tag replacement.
        if before_apply:
            before_apply(applied)
        if previous:
            self._detach(asset_id, previous)
        if ids:
            self.immich.tag_assets(asset_id, ids)
        return applied
