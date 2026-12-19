"""A fake omi-selfhost-bridge implementing the read-API contract (api_version 1).

It follows the documented semantics the real bridge guarantees: ``updated_since`` is
exclusive, ``order=updated_asc`` sorts by ``received_at``, every write gets a
strictly greater ``received_at``, ``limit`` is honoured.
"""

from __future__ import annotations

import json

import httpx

TOKEN = "bridge-token"


class FakeBridge:
    def __init__(self, api_version: int | None = 1, *, segments_supported: bool = True) -> None:
        self.api_version = api_version
        self.segments_supported = segments_supported
        self.rows: dict[str, dict] = {}
        self.clock = 1000.0
        self.requests: list[httpx.Request] = []

    def put(self, conv_id: str, **fields) -> None:
        self.clock += 1.0
        row = {"id": conv_id, "uid": "u1", "title": "", "overview": "", "category": "other",
               "started_at": "2026-03-01T10:00:00+00:00", "finished_at": None,
               "duration_seconds": None, "source": "omi-webhook", "transcript_text": ""}
        row.update(self.rows.get(conv_id, {}))
        row.update(fields)
        row["received_at"] = self.clock
        self.rows[conv_id] = row

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/healthz":
            body = {"status": "ok", "version": "0.2.0"}
            if self.api_version is not None:
                body["api_version"] = self.api_version
            return httpx.Response(200, json=body)
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"detail": "Invalid or missing token"})
        if path == "/api/conversations":
            q = request.url.params
            if q.get("order", "newest") not in ("newest", "updated_asc"):
                return httpx.Response(422, json={"detail": "bad order"})
            rows = sorted(self.rows.values(), key=lambda r: r["received_at"])
            if "updated_since" in q:
                rows = [r for r in rows if r["received_at"] > float(q["updated_since"])]
            include = set(filter(None, q.get("include", "").split(",")))
            if "segments" in include and not self.segments_supported:
                return httpx.Response(422, json={"detail": "Unknown include value(s): segments"})
            out = []
            for r in rows[: int(q.get("limit", 50))]:
                item = {k: v for k, v in r.items()
                        if k not in ("transcript_text", "received_at", "segments")}
                item.pop("segments", None)
                if "transcript" in include:
                    item["transcript_text"] = r["transcript_text"]
                if "segments" in include:
                    item["transcript_segments"] = r.get("segments", [])
                if "received_at" in include or q.get("order") == "updated_asc":
                    item["received_at"] = r["received_at"]
                out.append(item)
            return httpx.Response(200, content=json.dumps(out),
                                  headers={"content-type": "application/json"})
        return httpx.Response(404, json={"detail": "Not found"})

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
