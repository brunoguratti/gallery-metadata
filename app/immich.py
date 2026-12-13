"""Typed-enough Immich API client.

Only the endpoints in the worker's scoped API key are used. Everything is a
normal HTTP call; the worker never touches Immich's database or filesystem.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from . import config

log = logging.getLogger("gallery-metadata.immich")


class ImmichError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class ImmichClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or config.settings.immich_url).rstrip("/")
        self.api_key = (api_key if api_key is not None else config.settings.immich_api_key).strip()
        timeout = httpx.Timeout(
            config.settings.immich_timeout_seconds,
            read=config.settings.download_timeout_seconds,
        )
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            follow_redirects=True,
            headers={"accept": "application/json"},
        )
        if self.api_key:
            self._client.headers.setdefault("x-api-key", self.api_key)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def close(self) -> None:
        self._client.close()

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key} if self.api_key else {}

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        try:
            response = self._client.request(method, f"{self.base_url}{path}", headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise ImmichError(f"Immich request failed: {type(exc).__name__}: {exc}") from exc
        if response.status_code >= 400:
            body = response.text[:500]
            raise ImmichError(
                f"Immich {method} {path} returned {response.status_code}: {body}",
                status=response.status_code,
                body=body,
            )
        return response

    def ping(self) -> bool:
        try:
            response = self._client.get(f"{self.base_url}/api/server/ping", timeout=4.0)
        except httpx.HTTPError:
            return False
        # Immich answers {"res":"pong"}; older versions answer plain "pong".
        return response.status_code < 400 and "pong" in response.text.lower()

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/assets/{asset_id}").json()

    def iter_inventory(self, *, page_size: int = 500) -> Iterator[dict[str, Any]]:
        """Walk every asset Immich returns, including hidden and offline ones.

        The page shape is stable in v3.3 and much easier to reason about than the
        cursor shape. It is used only for inventory; no asset fields are cached.
        Trashed assets are excluded by Immich itself (``withDeleted: false``).

        The worker classifies each item itself: an asset absent from this walk
        was trashed or deleted, while a hidden or offline item is still present
        but not eligible for metadata.
        """
        page = 1
        while True:
            payload = {
                "page": page,
                "size": max(1, min(1000, page_size)),
                "order": "asc",
                "withPeople": True,
                "withDeleted": False,
            }
            data = self._request("POST", "/api/search/metadata", json=payload).json()
            if not isinstance(data, dict) or not isinstance(data.get("assets"), dict):
                raise ImmichError("Immich inventory response is missing the assets object")
            assets = data["assets"]
            items = assets.get("items")
            if not isinstance(items, list):
                raise ImmichError("Immich inventory response is missing the assets.items list")
            yield from items
            if "nextPage" not in assets:
                raise ImmichError("Immich inventory response is missing assets.nextPage")
            next_page = assets.get("nextPage")
            if next_page is None:
                return
            if isinstance(next_page, bool):
                raise ImmichError(f"Immich returned invalid inventory nextPage: {next_page!r}")
            try:
                next_page_number = int(next_page)
            except (TypeError, ValueError):
                raise ImmichError(f"Immich returned invalid inventory nextPage: {next_page!r}") from None
            if next_page_number <= page:
                raise ImmichError(
                    f"Immich returned non-advancing inventory nextPage: {next_page_number}"
                )
            page = next_page_number

    def thumbnail(self, asset_id: str) -> bytes:
        response = self._request(
            "GET",
            f"/api/assets/{asset_id}/thumbnail",
            params={"size": "preview"},
        )
        if not response.content:
            raise ImmichError(f"empty thumbnail for asset {asset_id}")
        return response.content

    def download_original(self, asset_id: str, destination: Path) -> int:
        destination.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        try:
            with self._client.stream(
                "GET",
                f"{self.base_url}/api/assets/{asset_id}/original",
                headers=self._headers(),
            ) as response:
                if response.status_code >= 400:
                    raise ImmichError(
                        f"Immich original download returned {response.status_code}",
                        status=response.status_code,
                    )
                with destination.open("wb") as handle:
                    for chunk in response.iter_bytes(1024 * 1024):
                        handle.write(chunk)
                        written += len(chunk)
        except httpx.HTTPError as exc:
            raise ImmichError(f"Immich original download failed: {type(exc).__name__}: {exc}") from exc
        if written == 0:
            raise ImmichError(f"empty original for asset {asset_id}")
        return written

    def list_tags(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/tags").json()

    def create_tag(
        self,
        name: str,
        *,
        parent_id: str | None = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": name}
        if parent_id:
            payload["parentId"] = parent_id
        if color:
            payload["color"] = color
        return self._request("POST", "/api/tags", json=payload).json()

    def update_description(self, asset_id: str, description: str) -> dict[str, Any]:
        payload = {"description": description}
        try:
            return self._request("PATCH", f"/api/assets/{asset_id}", json=payload).json()
        except ImmichError as exc:
            if exc.status not in {404, 405, 501}:
                raise
            return self._request("PUT", f"/api/assets/{asset_id}", json=payload).json()

    def tag_assets(self, asset_id: str, tag_ids: list[str]) -> None:
        if not tag_ids:
            return
        self._request(
            "PUT",
            "/api/tags/assets",
            json={"assetIds": [asset_id], "tagIds": tag_ids},
        )

    def untag_assets(self, tag_id: str, asset_ids: list[str]) -> None:
        if not asset_ids:
            return
        self._request("DELETE", f"/api/tags/{tag_id}/assets", json={"ids": asset_ids})

    def delete_tag(self, tag_id: str) -> None:
        self._request("DELETE", f"/api/tags/{tag_id}")
