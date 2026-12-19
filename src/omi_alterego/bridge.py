"""Client for the omi-selfhost-bridge read API (HTTP only, no code shared with the bridge).

Compatibility is declared by ``api_version`` in the bridge's ``/healthz``. This
project supports the versions in :data:`SUPPORTED_API_VERSIONS`; see
``docs/compatibility.md`` for the bridge release each one corresponds to.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .config import Settings

SUPPORTED_API_VERSIONS = frozenset({1})

# A conversation from the bridge is data from outside: sizes are bounded here.
MAX_TEXT_CHARS = 2_000_000


class BridgeError(RuntimeError):
    """The bridge could not be read. Messages never contain the token."""


class ContractError(BridgeError):
    """The bridge speaks an API version this project does not support."""


def _text(value: Any, limit: int = MAX_TEXT_CHARS) -> str:
    return "" if value is None else str(value)[:limit]


def normalize_conversation(row: dict[str, Any]) -> dict[str, Any]:
    """Coerce one bridge row into the shape we store (tolerant, bounded)."""
    conv_id = _text(row.get("id"), 200)
    if not conv_id:
        raise BridgeError("The bridge returned a conversation without an id")
    received = row.get("received_at")
    if (
        isinstance(received, bool)
        or not isinstance(received, (int, float))
        or not math.isfinite(received)
        or received < 0
    ):
        raise BridgeError("The bridge returned a conversation without a valid received_at")
    return {
        "id": conv_id,
        "uid": _text(row.get("uid"), 200) or None,
        "title": _text(row.get("title"), 2_000),
        "overview": _text(row.get("overview"), 50_000),
        "category": _text(row.get("category"), 200),
        "started_at": _text(row.get("started_at"), 100) or None,
        "finished_at": _text(row.get("finished_at"), 100) or None,
        "transcript_text": _text(row.get("transcript_text")),
        "source": _text(row.get("source"), 100),
        "received_at": float(received),
    }


MAX_SEGMENTS_PER_CONVERSATION = 5_000
MAX_SEGMENT_TEXT = 20_000


def _finite(value: Any) -> float | None:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return float(value) if ok else None


def normalize_segments(raw: Any) -> list[dict[str, Any]]:
    """Coerce the bridge's per-speaker segments into plain, bounded values."""
    out: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        text = _text(item.get("text"), MAX_SEGMENT_TEXT).strip()
        if not text:
            continue
        flag = item.get("is_user")
        out.append({
            "text": text,
            "speaker": _text(item.get("speaker"), 100),
            "is_user": flag if isinstance(flag, bool) else None,
            "start": _finite(item.get("start")),
            "end": _finite(item.get("end")),
        })
        if len(out) >= MAX_SEGMENTS_PER_CONVERSATION:
            break
    return out


class BridgeClient:
    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None) -> None:
        self.base_url = settings.bridge_url.rstrip("/")
        token = settings.bridge_token.get_secret_value()
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = client or httpx.AsyncClient(timeout=30.0)
        self._page_size = settings.sync_page_size

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        try:
            resp = await self._http.get(
                self.base_url + path, params=params, headers=self._headers
            )
        except httpx.TimeoutException:
            raise BridgeError("The bridge did not answer in time") from None
        except httpx.HTTPError as exc:
            raise BridgeError(f"Could not reach the bridge: {type(exc).__name__}") from None
        if resp.status_code in (401, 403):
            raise BridgeError("The bridge rejected the token (check ALTEREGO_BRIDGE_TOKEN)")
        if resp.status_code == 422:
            raise ContractError(
                "The bridge does not understand the sync parameters: it is older than "
                "this project needs (upgrade omi-selfhost-bridge)"
            )
        if resp.status_code >= 400:
            raise BridgeError(f"The bridge answered HTTP {resp.status_code}")
        try:
            return resp.json()
        except ValueError:
            raise BridgeError("The bridge returned a non-JSON response") from None

    async def check_contract(self) -> dict[str, Any]:
        """Verify the bridge is reachable and speaks a supported ``api_version``."""
        data = await self._get("/healthz")
        version = data.get("api_version") if isinstance(data, dict) else None
        if version is None:
            raise ContractError(
                "The bridge reports no api_version: it is older than this project needs "
                "(upgrade omi-selfhost-bridge to 0.2.0 or newer)"
            )
        if version not in SUPPORTED_API_VERSIONS:
            raise ContractError(
                f"The bridge speaks api_version {version!r}; this project supports "
                f"{sorted(SUPPORTED_API_VERSIONS)}"
            )
        return data

    async def updated_since(self, cursor: float | None) -> AsyncIterator[dict[str, Any]]:
        """Yield conversations written after ``cursor`` (epoch), oldest write first."""
        while True:
            params: dict[str, Any] = {
                "order": "updated_asc",
                "include": "transcript,received_at",
                "limit": self._page_size,
            }
            if cursor is not None:
                params["updated_since"] = repr(cursor)  # repr keeps full float precision
            page = await self._get("/api/conversations", params)
            if not isinstance(page, list):
                raise BridgeError("The bridge returned an unexpected list shape")
            if not page:
                return
            for row in page:
                if not isinstance(row, dict):
                    raise BridgeError("The bridge returned an unexpected row shape")
                conv = normalize_conversation(row)
                if cursor is not None and conv["received_at"] <= cursor:
                    raise BridgeError("The bridge ignored updated_since (cursor did not advance)")
                cursor = conv["received_at"]
                yield conv
            if len(page) < self._page_size:
                return

    async def segments_since(
        self, cursor: float | None, *, up_to: float | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield ``{id, received_at, segments}`` for conversations written after ``cursor``.

        Needs a bridge that supports ``include=segments`` (omi-selfhost-bridge 0.3.0+).
        Stops after ``up_to`` (the main sync position) so segments never run ahead of the
        mirrored conversations.
        """
        page_size = min(self._page_size, 50)
        while True:
            params: dict[str, Any] = {
                "order": "updated_asc", "include": "segments,received_at", "limit": page_size}
            if cursor is not None:
                params["updated_since"] = repr(cursor)
            try:
                page = await self._get("/api/conversations", params)
            except ContractError:
                raise ContractError(
                    "The bridge does not serve speaker segments: the twin needs "
                    "omi-selfhost-bridge 0.3.0 or newer"
                ) from None
            if not isinstance(page, list):
                raise BridgeError("The bridge returned an unexpected list shape")
            if not page:
                return
            for row in page:
                if not isinstance(row, dict):
                    raise BridgeError("The bridge returned an unexpected row shape")
                conv = normalize_conversation(row)
                if cursor is not None and conv["received_at"] <= cursor:
                    raise BridgeError("The bridge ignored updated_since (cursor did not advance)")
                cursor = conv["received_at"]
                if up_to is not None and cursor > up_to:
                    return
                yield {"id": conv["id"], "received_at": cursor,
                       "segments": normalize_segments(row.get("transcript_segments"))}
            if len(page) < page_size:
                return
