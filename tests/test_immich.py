from __future__ import annotations

import json
import unittest

import httpx

from app.immich import ImmichClient, ImmichError


class ImmichClientTests(unittest.TestCase):
    def test_ping_accepts_immich_json(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"res": "pong"})

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        self.assertTrue(client.ping())
        client.close()

    def test_ping_false_when_down(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="down")

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        self.assertFalse(client.ping())
        client.close()

    def test_search_pagination_and_api_key(self) -> None:
        seen_pages: list[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers.get("x-api-key"), "secret")
            body = json.loads(request.content)
            seen_pages.append(body["page"])
            if body["page"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "assets": {
                            "items": [{"id": "a", "type": "IMAGE"}],
                            "nextPage": "2",
                        }
                    },
                )
            return httpx.Response(200, json={"assets": {"items": [{"id": "b", "type": "VIDEO"}], "nextPage": None}})

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        items = list(client.iter_inventory(page_size=2))
        self.assertEqual([item["id"] for item in items], ["a", "b"])
        self.assertEqual(seen_pages, [1, 2])
        client.close()

    def test_invalid_next_page_fails_instead_of_truncating_inventory(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "items": [{"id": "a", "type": "IMAGE"}],
                        "nextPage": "not-a-page",
                    }
                },
            )

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        with self.assertRaisesRegex(ImmichError, "invalid inventory nextPage"):
            list(client.iter_inventory())
        client.close()

    def test_missing_inventory_page_marker_fails(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"assets": {"items": [{"id": "a", "type": "IMAGE"}]}})

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        with self.assertRaisesRegex(ImmichError, "missing assets.nextPage"):
            list(client.iter_inventory())
        client.close()

    def test_inventory_includes_hidden_assets_for_worker_classification(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "items": [
                            {"id": "visible", "type": "IMAGE", "visibility": "timeline"},
                            {"id": "motion", "type": "VIDEO", "visibility": "hidden"},
                        ],
                        "nextPage": None,
                    }
                },
            )

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        self.assertEqual(
            [item["id"] for item in client.iter_inventory()], ["visible", "motion"]
        )
        client.close()

    def test_inventory_includes_offline_and_trashed_for_worker_classification(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "items": [
                            {"id": "visible", "type": "IMAGE"},
                            {"id": "offline", "type": "IMAGE", "isOffline": True},
                            {"id": "trashed", "type": "IMAGE", "isTrashed": True},
                        ],
                        "nextPage": None,
                    }
                },
            )

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        self.assertEqual(
            [item["id"] for item in client.iter_inventory()],
            ["visible", "offline", "trashed"],
        )
        client.close()

    def test_inventory_includes_hidden_and_offline_assets(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "items": [
                            {"id": "visible", "type": "IMAGE"},
                            {"id": "hidden", "type": "VIDEO", "visibility": "hidden"},
                            {"id": "offline", "type": "IMAGE", "isOffline": True},
                        ],
                        "nextPage": None,
                    }
                },
            )

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        self.assertEqual(
            [item["id"] for item in client.iter_inventory()],
            ["visible", "hidden", "offline"],
        )
        client.close()

    def test_description_falls_back_to_put(self) -> None:
        methods: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            methods.append(request.method)
            if request.method == "PATCH":
                return httpx.Response(405, json={"message": "use PUT"})
            return httpx.Response(200, json={"id": "asset", "updatedAt": "2026-01-01T00:00:00Z"})

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        result = client.update_description("asset", "new description")
        self.assertEqual(methods, ["PATCH", "PUT"])
        self.assertEqual(result["id"], "asset")
        client.close()

    def test_non_405_is_not_retried(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://immich")
        client = ImmichClient("http://immich", "secret", client=http)
        with self.assertRaises(ImmichError):
            client.update_description("asset", "new description")
        client.close()


if __name__ == "__main__":
    unittest.main()
