"""This project's own SQLite database (never the bridge's)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS ae_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- One row per UTC day: how many LLM calls were made (the daily budget guard).
CREATE TABLE IF NOT EXISTS ae_llm_usage (
    day           TEXT PRIMARY KEY,
    calls         INTEGER NOT NULL DEFAULT 0,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0
);
"""


def utc_day(epoch: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() if epoch is None else epoch))


class Database:
    def __init__(self, path: str) -> None:
        self.path = path

    async def init(self) -> None:
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        async with self.connect() as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.executescript(SCHEMA)
            await db.execute(
                "INSERT OR IGNORE INTO ae_meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            await db.commit()

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            yield db

    # ── LLM budget ───────────────────────────────────────────────────────────

    async def reserve_llm_call(self, day: str, limit: int) -> bool:
        """Atomically count one call for ``day``; False if the budget is used up."""
        if limit <= 0:
            return False
        async with self.connect() as db:
            await db.execute("INSERT OR IGNORE INTO ae_llm_usage (day) VALUES (?)", (day,))
            cur = await db.execute(
                "UPDATE ae_llm_usage SET calls = calls + 1 WHERE day = ? AND calls < ?",
                (day, limit),
            )
            await db.commit()
            return cur.rowcount == 1

    async def add_llm_tokens(self, day: str, input_tokens: int, output_tokens: int) -> None:
        async with self.connect() as db:
            await db.execute(
                "UPDATE ae_llm_usage SET input_tokens = input_tokens + ?, "
                "output_tokens = output_tokens + ? WHERE day = ?",
                (max(0, input_tokens), max(0, output_tokens), day),
            )
            await db.commit()

    async def llm_usage(self, day: str) -> dict[str, int]:
        async with self.connect() as db:
            cur = await db.execute(
                "SELECT calls, input_tokens, output_tokens FROM ae_llm_usage WHERE day = ?",
                (day,),
            )
            row = await cur.fetchone()
        if row is None:
            return {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        return {k: int(row[k]) for k in ("calls", "input_tokens", "output_tokens")}
