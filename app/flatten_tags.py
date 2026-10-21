"""One-off migration: flatten the old ``AI/`` tag tree and consolidate the vocabulary.

The first version of this worker created a parent ``AI`` tag with children such as
``AI/forest``. This script rebuilds those tags as flat tags (``forest``), using the
embedding vocabulary to fold near-duplicates, then detaches and deletes the old
``AI`` subtree.

Run it inside the worker container:

    docker compose -p lab-gallery exec gallery-metadata python -m app.flatten_tags
    docker compose -p lab-gallery exec gallery-metadata python -m app.flatten_tags --apply

Without ``--apply`` it only reports what it would do. Deleting the ``AI`` tag itself
needs the ``tag.delete`` scope; without it the script detaches the old tags and
prints the one-click step in the Immich UI.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter

from . import config
from .db import Store
from .gateway import GatewayClient
from .immich import ImmichClient, ImmichError
from .tagvocab import TagVocabulary, normalize

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("gallery-metadata.flatten")

AI_PREFIX = "AI"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Flatten the AI/ tag tree")
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    parser.add_argument("--keep-ai", action="store_true", help="do not detach/delete the old AI tags")
    args = parser.parse_args(argv)

    if not config.settings.db_dsn:
        log.error("GALLERY_METADATA_DB_DSN is not set")
        return 2
    if not config.settings.immich_api_key:
        log.error("GALLERY_METADATA_IMMICH_API_KEY is not set")
        return 2

    store = Store(config.settings.db_dsn)
    store.open()
    immich = ImmichClient()
    gateway = GatewayClient()
    vocab = TagVocabulary(store, immich, gateway)

    try:
        rows = store.assets_with_tags()
        if not rows:
            log.info("no assets with stored tags; nothing to do")
            return 0

        raw_counts: Counter[str] = Counter()
        per_asset: dict[str, list[str]] = {}
        for row in rows:
            tags = [str(t) for t in (row["tags"] or []) if str(t).strip()]
            per_asset[row["asset_id"]] = tags
            raw_counts.update(normalize(t) for t in tags if normalize(t))

        log.info("%s assets, %s unique raw tags", len(per_asset), len(raw_counts))

        # Resolve the most-used spellings first so the canonical names are the
        # popular ones. All unique raw tags are embedded in a couple of calls.
        vocab.refresh()
        ordered_raw = [raw for raw, _ in raw_counts.most_common()]
        resolved_map = vocab.resolve_many(ordered_raw)
        canonical: dict[str, str] = {}
        for raw in ordered_raw:
            resolved = resolved_map.get(raw)
            if resolved:
                canonical[raw] = resolved
                if resolved != raw:
                    log.info("  %-28s -> %s  (%s uses)", raw, resolved, raw_counts[raw])

        resulting = sorted(set(canonical.values()))
        log.info("vocabulary would become %s tags", len(resulting))
        log.info("  %s", ", ".join(resulting[:60]) + (" …" if len(resulting) > 60 else ""))

        ai_tags = [
            tag
            for tag in immich.list_tags()
            if str(tag.get("value") or "") == AI_PREFIX
            or str(tag.get("value") or "").startswith(AI_PREFIX + "/")
        ]
        log.info("old AI tag tree: %s tags", len(ai_tags))

        if not args.apply:
            log.info("dry run only; re-run with --apply to write changes")
            return 0

        # 1. Re-tag every asset with flat, consolidated names.
        for asset_id, tags in per_asset.items():
            mapped: list[str] = []
            for tag in tags:
                name = canonical.get(normalize(tag), normalize(tag))
                if name and name not in mapped:
                    mapped.append(name)
            vocab.apply(asset_id, mapped)
            store.set_asset_tags(asset_id, mapped)
        log.info("re-tagged %s assets with flat tags", len(per_asset))

        # 2. Detach the old AI subtree from every asset.
        if not args.keep_ai and ai_tags:
            asset_ids = list(per_asset)
            for tag in ai_tags:
                try:
                    immich.untag_assets(str(tag["id"]), asset_ids)
                except ImmichError as exc:
                    log.warning("could not untag %s: %s", tag.get("value"), exc)
            log.info("detached the old AI tags from assets")

            # 3. Delete the now-empty tags. Children first, then the parent.
            deleted = 0
            blocked = False
            for tag in sorted(ai_tags, key=lambda t: str(t.get("value") or "").count("/"), reverse=True):
                try:
                    immich.delete_tag(str(tag["id"]))
                    deleted += 1
                except ImmichError as exc:
                    if exc.status == 403:
                        blocked = True
                        break
                    log.warning("could not delete %s: %s", tag.get("value"), exc)
            if blocked:
                log.warning(
                    "the API key lacks tag.delete. In Immich open Tags and delete the "
                    "'%s' tag; deleting it cascades to the (now empty) children.",
                    AI_PREFIX,
                )
            else:
                log.info("deleted %s old AI tags", deleted)

        log.info("done")
        return 0
    finally:
        immich.close()
        gateway.close()
        store.close()


if __name__ == "__main__":
    sys.exit(main())
