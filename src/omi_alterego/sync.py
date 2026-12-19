"""Incremental sync: bridge -> local mirror (``ae_conversations``)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from .bridge import BridgeClient
from .config import Settings
from .db import Database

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
