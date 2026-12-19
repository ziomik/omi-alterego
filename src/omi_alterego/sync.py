"""Incremental sync: bridge -> local mirror (``ae_conversations``)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from .bridge import BridgeClient
from .config import Settings
from .db import Database
from .twin_store import SEGMENT_CURSOR_KEY, ensure_twin_schema, store_segments

CURSOR_KEY = "bridge_cursor"


def local_day(conv: dict[str, Any], tz: ZoneInfo) -> str | None:
    """Calendar day (in ``tz``) of a conversation: its start time, else when we received it."""
    started = conv.get("started_at")
    if isinstance(started, str) and started:
        try:
            parsed = datetime.fromisoformat(started.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(tz).strftime("%Y-%m-%d")
    received = conv.get("received_at")
    if isinstance(received, (int, float)):
        return datetime.fromtimestamp(received, tz=timezone.utc).astimezone(tz).strftime("%Y-%m-%d")
    return None


@dataclass
class SyncResult:
    fetched: int = 0
    changed: int = 0


async def sync_from_bridge(bridge: BridgeClient, db: Database, settings: Settings) -> SyncResult:
    """Pull everything the bridge wrote since the last run. Safe to repeat.

    The cursor only moves forward after a row is stored, so a crash mid-way
    re-reads at most the row in flight, and re-reading is idempotent.
    """
    await bridge.check_contract()
    tz = ZoneInfo(settings.timezone)
    raw = await db.get_meta(CURSOR_KEY)
    cursor = float(raw) if raw else None
    result = SyncResult()
    async for conv in bridge.updated_since(cursor):
        result.fetched += 1
        if await db.upsert_conversation(conv, local_day(conv, tz)):
            result.changed += 1
        await db.set_meta(CURSOR_KEY, repr(conv["received_at"]))
    return result


async def sync_segments(bridge: BridgeClient, db: Database, settings: Settings) -> int:
    """Twin only: fetch per-speaker segments for the conversations already mirrored.

    Uses its own cursor and never runs ahead of the main sync position. Safe to repeat.
    """
    await ensure_twin_schema(db)
    main = await db.get_meta(CURSOR_KEY)
    if not main:
        return 0
    await bridge.check_contract()
    raw = await db.get_meta(SEGMENT_CURSOR_KEY)
    cursor = float(raw) if raw else None
    stored = 0
    async for item in bridge.segments_since(cursor, up_to=float(main)):
        if await store_segments(db, item["id"], item["received_at"], item["segments"]):
            stored += 1
        await db.set_meta(SEGMENT_CURSOR_KEY, repr(item["received_at"]))
    return stored
