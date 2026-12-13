"""Embedding-based tag vocabulary, ported from the media-library project.

AI tagging naturally invents variants ("dog", "dogs", "canine"). This module keeps
the vocabulary stable without a hand-written synonym map: it embeds tag names
with the same text model used elsewhere in the lab, maps a new suggestion onto
the closest existing tag when the cosine similarity is high enough, and otherwise
creates a new flat Immich tag. The prompt is also given the current vocabulary so
the model reuses it before inventing anything.

Tags are flat: no ``AI/`` parent. Immich remains the tag store; this module only
remembers vectors and aliases in ``gallery_metadata_prod``.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from typing import Any

from . import config, metadata, runtime
from .db import Store
from .gateway import GatewayClient, GatewayError
from .immich import ImmichClient, ImmichError

log = logging.getLogger("gallery-metadata.tagvocab")


def normalize(name: str) -> str:
    """Lowercase and collapse separators. No stemming or synonym substitution.

    Mirrors :func:`app.metadata.sanitize_tags` (minus stop-words/length cap)
    so vocabulary keys and tag cleaning never drift apart.
    """
    import unicodedata

    text = unicodedata.normalize("NFKC", str(name or "")).casefold()
    text = text.replace("&", " and ")
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^\w\s'’-]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip(" -'’")


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class TagVocabulary:
    def __init__(self, store: Store, immich: ImmichClient, gateway: GatewayClient) -> None:
        self.store = store
        self.immich = immich
        self.gateway = gateway
        self._flat: dict[str, dict[str, Any]] | None = None
        self._vectors: dict[str, list[float]] | None = None
        self._aliases: dict[str, str] | None = None

    # -- caches ------------------------------------------------------------
    def refresh(self) -> None:
        self._flat = None
        self._vectors = None
        self._aliases = None

    def _load_tags(self, *, force: bool = False) -> dict[str, dict[str, Any]]:
        if self._flat is not None and not force:
            return self._flat
        tags = self.immich.list_tags()
        # A tag that is a parent of something is structural (the geocoder's
        # place/street/area roots) and must not become an AI tag candidate.
        parent_ids = {str(tag.get("parentId")) for tag in tags if tag.get("parentId")}
        flat: dict[str, dict[str, Any]] = {}
        for tag in tags:
            # Hierarchy tags (the old AI/ tree) are ignored: only flat tags are
            # candidates for reuse. Generic words are not offered back either.
            if tag.get("parentId"):
                continue
            if str(tag.get("id")) in parent_ids:
                continue
            name = normalize(str(tag.get("name") or tag.get("value") or ""))
            if name and name not in flat and name not in metadata.STOP_TAGS:
                flat[name] = tag
        self._flat = flat
        return flat

    def _aliases_now(self) -> dict[str, str]:
        if self._aliases is None:
            self._aliases = self.store.alias_map()
        return self._aliases

    def _ensure_vectors(self) -> dict[str, list[float]]:
        if self._vectors is not None:
            return self._vectors
        vectors = self.store.vocabulary_embeddings()
        flat = self._load_tags()
        missing = [name for name in flat if name not in vectors]
        if missing and self.gateway.configured:
            for start in range(0, len(missing), 64):
                batch = missing[start : start + 64]
                try:
                    embeddings = self.gateway.embed_texts(batch)
                except GatewayError as exc:
                    log.warning("tag vocabulary embedding failed: %s", exc)
                    break
                for name, vector in zip(batch, embeddings, strict=False):
                    if vector:
                        vectors[name] = vector
                        self.store.vocabulary_upsert(name, vector, config.settings.embed_model)
        self._vectors = vectors
        return vectors

    # -- Immich tags -------------------------------------------------------
    def ensure_tag(self, name: str) -> dict[str, Any] | None:
        """Return the Immich tag for ``name``, creating it when missing.

        Returns None when creation reports "already exists" but no matching
        tag can be resolved (e.g. a hierarchical tag with the same name that
        the flat vocabulary deliberately ignores). Callers skip that tag
        instead of failing the whole asset.
        """
        name = normalize(name)
        flat = self._load_tags()
        existing = flat.get(name)
        if existing:
            return existing
        try:
            created = self.immich.create_tag(name, color=config.settings.tag_color or None)
        except ImmichError as exc:
            if exc.status not in {400, 409}:
                raise
            flat = self._load_tags(force=True)
            existing = flat.get(name)
            if existing:
                return existing
            existing = self._find_any_tag(name)
            if existing is not None:
                return existing
            log.warning("tag %r exists in Immich but is not resolvable; skipping", name)
            return None
        flat[name] = created
        return created

    def _find_any_tag(self, name: str) -> dict[str, Any] | None:
        """Match ``name`` against every Immich tag, including hierarchical ones."""
        try:
            tags = self.immich.list_tags()
        except ImmichError as exc:
            log.warning("tag lookup failed for %r: %s", name, exc)
            return None
        for tag in tags:
            if normalize(str(tag.get("name") or tag.get("value") or "")) == name:
                return tag
        return None

    # -- resolution --------------------------------------------------------
    def resolve_many(self, raw_tags: list[str]) -> dict[str, str]:
        """Map each raw tag to a canonical flat tag, embedding the unknowns once."""
        aliases = self._aliases_now()
        flat = self._load_tags()
        mapping: dict[str, str] = {}
        pending: list[str] = []
        for raw in raw_tags:
            name = normalize(raw)
            if not name or name in mapping:
                continue
            if name in aliases:
                mapping[name] = aliases[name]
            elif name in flat:
                mapping[name] = name
            else:
                pending.append(name)

        if pending and self.gateway.configured:
            vectors = self._ensure_vectors()
            for start in range(0, len(pending), 64):
                batch = pending[start : start + 64]
                try:
                    embeddings = self.gateway.embed_texts(batch)
                except GatewayError as exc:
                    log.warning("tag embedding failed: %s", exc)
                    embeddings = []
                for name, query in zip(batch, embeddings, strict=False):
                    if not query:
                        mapping[name] = name
                        continue
                    best_name: str | None = None
                    best_sim = -1.0
                    for candidate, vector in vectors.items():
                        similarity = cosine(query, vector)
                        if similarity > best_sim:
                            best_sim, best_name = similarity, candidate
                    if best_name and best_name != name and best_sim >= runtime.get_float("tag_match_threshold", config.settings.tag_match_threshold):
                        self.store.alias_put(name, best_name)
                        aliases[name] = best_name
                        mapping[name] = best_name
                    else:
                        # New canonical tag: remember its vector immediately so
                        # later suggestions in the same run can match it.
                        vectors[name] = query
                        self.store.vocabulary_upsert(name, query, config.settings.embed_model)
                        mapping[name] = name
        for name in pending:
            mapping.setdefault(name, name)
        return mapping

    def _detach(self, asset_id: str, previous_tags: list[str]) -> None:
        """Detach the tags this worker applied last time, leaving the definitions."""
        if not previous_tags:
            return
        flat = self._load_tags()
        for name in previous_tags:
            tag = flat.get(normalize(name))
            if not tag:
                continue
            try:
                self.immich.untag_assets(str(tag["id"]), [asset_id])
            except ImmichError as exc:
                if exc.status != 404:
                    raise

    def apply(
        self,
        asset_id: str,
        raw_tags: list[str],
        *,
        previous_tags: list[str] | None = None,
        before_apply: Callable[[list[str]], None] | None = None,
    ) -> list[str]:
        cleaned = metadata.sanitize_tags(raw_tags, limit=runtime.get_int("max_tags", config.settings.max_tags))
        # One fresh vocabulary view per asset.
        self._aliases = None
        self._vectors = None

        mapping = self.resolve_many(cleaned)
        resolved: list[str] = []
        for raw in cleaned:
            final = mapping.get(normalize(raw))
            if final and final not in resolved:
                resolved.append(final)

        refs: list[dict[str, Any]] = []
        applied: list[str] = []
        skipped_conflict: list[str] = []
        for name in resolved:
            ref = self.ensure_tag(name)
            if ref is None:
                skipped_conflict.append(name)
            else:
                refs.append(ref)
                applied.append(name)

        # Persist intent before changing any asset/tag associations. If this
        # process dies midway, the next attempt can reconcile both the old and
        # intended tag sets instead of leaving orphaned AI assignments.
        if before_apply:
            before_apply(applied)
        if previous_tags:
            self._detach(asset_id, previous_tags)
        if refs:
            self.immich.tag_assets(asset_id, [str(ref["id"]) for ref in refs])
        if skipped_conflict:
            log.warning("tags skipped (unresolvable in Immich): %s", skipped_conflict)
        for name in applied:
            self.store.vocabulary_bump(name)
        return applied
