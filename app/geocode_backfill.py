"""Backfill place tags for assets that already have GPS.

Runs the same geocoder the worker uses, but without re-running the vision or tag
models, so an existing library can be enriched in place. Dry-run by default.

    docker compose -p lab-gallery exec gallery-metadata python -m app.geocode_backfill --limit 20
    docker compose -p lab-gallery exec gallery-metadata python -m app.geocode_backfill --apply
    docker compose -p lab-gallery exec gallery-metadata python -m app.geocode_backfill --all --apply
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from . import config
from .db import Store
from .geocode import Geocoder, PlaceTags, asset_gps
from .immich import ImmichClient, ImmichError

logging.basicConfig(level=logging.INFO, format="%(message)s")
# httpx logs every request at INFO; the CLI is noisy enough already.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("gallery-metadata.geocode-backfill")


def _pairs(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill place tags from EXIF GPS")
    parser.add_argument("--apply", action="store_true", help="write tags (default: dry run)")
    parser.add_argument("--limit", type=int, default=0, help="max assets to inspect (0 = all)")
    parser.add_argument(
        "--all",
        action="store_true",
        help="re-geocode assets that already have place tags (default: only missing)",
    )
    args = parser.parse_args(argv)

    if not config.settings.db_dsn or not config.settings.immich_api_key:
        log.error("GALLERY_METADATA_DB_DSN and GALLERY_METADATA_IMMICH_API_KEY must be set")
        return 2
    if not config.settings.geocode_enabled:
        log.error("GALLERY_GEOCODE_ENABLED is not set; enable it first")
        return 2
    if not config.settings.geocoder_user_agent:
        log.error("GALLERY_GEOCODER_USER_AGENT is required by the Nominatim usage policy")
        return 2

    store = Store(config.settings.db_dsn)
    store.open()
    immich = ImmichClient()
    geocoder = Geocoder(store=store)
    places = PlaceTags(immich)

    inspected = tagged = skipped = failed = 0
    try:
        rows = store.assets_for_geocode(limit=args.limit, only_missing=not args.all)
        log.info("%s asset(s) to inspect%s", len(rows), "" if args.apply else " (dry run)")
        for row in rows:
            asset_id = str(row["asset_id"])
            try:
                asset = immich.get_asset(asset_id)
            except ImmichError as exc:
                failed += 1
                log.warning("could not fetch %s: %s", asset_id, exc)
                continue
            inspected += 1
            gps = asset_gps(asset)
            if gps is None:
                skipped += 1
                continue
            lat, lon = gps
            pairs = geocoder.reverse(lat, lon) or []
            if not args.apply:
                if pairs:
                    log.info("%s -> %s", asset_id, ", ".join(f"{p}/{c}" for p, c in pairs))
                continue
            applied = places.apply(asset_id, pairs, previous=_pairs(row.get("place_tags")))
            store.set_place_tags(asset_id, applied)
            if applied:
                tagged += 1
                log.info("%s -> %s", asset_id, ", ".join(f"{p}/{c}" for p, c in applied))
    finally:
        geocoder.close()
        immich.close()
        store.close()

    log.info(
        "done: inspected=%s tagged=%s skipped=%s failed=%s%s",
        inspected,
        tagged,
        skipped,
        failed,
        "" if args.apply else " (dry run; re-run with --apply)",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
