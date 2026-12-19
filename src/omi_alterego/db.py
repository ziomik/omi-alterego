"""This project's own SQLite database (never the bridge's)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite

SCHEMA_VERSION = 2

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

-- Local mirror of the conversations read from the bridge. The bridge stays the
-- source of truth; this copy is what the features here work on.
CREATE TABLE IF NOT EXISTS ae_conversations (
    id               TEXT PRIMARY KEY,
    uid              TEXT,
    title            TEXT NOT NULL DEFAULT '',
    overview         TEXT NOT NULL DEFAULT '',
    category         TEXT NOT NULL DEFAULT '',
    started_at       TEXT,
    finished_at      TEXT,
    transcript_text  TEXT NOT NULL DEFAULT '',
    source           TEXT NOT NULL DEFAULT '',
    day              TEXT,            -- local calendar day (ALTEREGO_TIMEZONE)
    source_received  REAL NOT NULL,   -- the bridge's received_at (sync cursor)
    synced_at        REAL NOT NULL,
    tagged           INTEGER NOT NULL DEFAULT 0,
    tag_attempts     INTEGER NOT NULL DEFAULT 0   -- failed tagging tries (quarantine)
);
CREATE INDEX IF NOT EXISTS idx_ae_conv_day ON ae_conversations(day);
CREATE INDEX IF NOT EXISTS idx_ae_conv_untagged ON ae_conversations(tagged);

CREATE TABLE IF NOT EXISTS ae_tags (
    conv_id TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    tag     TEXT NOT NULL,
    PRIMARY KEY (conv_id, tag)
);
CREATE INDEX IF NOT EXISTS idx_ae_tags_tag ON ae_tags(tag);

CREATE TABLE IF NOT EXISTS ae_daily_summaries (
    day                 TEXT PRIMARY KEY,
    headline            TEXT NOT NULL,
    overview            TEXT NOT NULL,
    highlights          TEXT NOT NULL,   -- JSON array of strings
    action_items        TEXT NOT NULL,   -- JSON array of strings
    conversation_count  INTEGER NOT NULL,
    source_hash         TEXT NOT NULL,   -- which conversations/versions it was built from
    generated_at        REAL NOT NULL
);
"""


def utc_day(epoch: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() if epoch is None else epoch))


def _prepare_private_file(path: Path) -> None:
    """Create the database directory (if new) as 0700 and the file as 0600.

    The database holds full transcripts, i.e. other people's speech: it must not be
    readable by other users of the machine.
    """
    parent = path.parent
    existed = parent.exists()
    parent.mkdir(parents=True, exist_ok=True)
    if not existed:
        _chmod(parent, 0o700)
    if not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)


def _restrict_permissions(path: Path) -> None:
    """Make the database and its WAL/SHM side files owner-only, even if they pre-existed."""
    for suffix in ("", "-wal", "-shm"):
        target = Path(str(path) + suffix)
        if target.exists():
            _chmod(target, 0o600)


def _chmod(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:  # e.g. a filesystem without permissions: nothing more we can do
        pass


class Database:
    def __init__(self, path: str) -> None:
        self.path = path

    async def init(self) -> None:
        if self.path != ":memory:":
            _prepare_private_file(Path(self.path))
        async with self.connect() as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.executescript(SCHEMA)
            await db.execute(
                "INSERT INTO ae_meta (key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
            await db.commit()
        if self.path != ":memory:":
            _restrict_permissions(Path(self.path))

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA foreign_keys=ON")
            yield db

    # ── meta ─────────────────────────────────────────────────────────────────

    async def get_meta(self, key: str) -> str | None:
        async with self.connect() as db:
            cur = await db.execute("SELECT value FROM ae_meta WHERE key = ?", (key,))
            row = await cur.fetchone()
        return None if row is None else str(row[0])

    async def set_meta(self, key: str, value: str) -> None:
        async with self.connect() as db:
            await db.execute(
                "INSERT INTO ae_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            await db.commit()

    # ── conversations ────────────────────────────────────────────────────────

    async def upsert_conversation(self, conv: dict[str, Any], day: str | None) -> bool:
        """Store a conversation read from the bridge.

        Returns True if it is new or changed (enrichment is then redone).
        """
        async with self.connect() as db:
            cur = await db.execute(
                "SELECT source_received FROM ae_conversations WHERE id = ?", (conv["id"],)
            )
            existing = await cur.fetchone()
            # "Unchanged" means the very same version. A *lower* received_at (the bridge was
            # restored from a backup) is treated as a change too, never silently ignored.
            if existing is not None and existing[0] == conv["received_at"]:
                return False
            await db.execute(
                """INSERT INTO ae_conversations
                     (id, uid, title, overview, category, started_at, finished_at,
                      transcript_text, source, day, source_received, synced_at, tagged)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0)
                   ON CONFLICT(id) DO UPDATE SET
                     uid=excluded.uid, title=excluded.title, overview=excluded.overview,
                     category=excluded.category, started_at=excluded.started_at,
                     finished_at=excluded.finished_at, transcript_text=excluded.transcript_text,
                     source=excluded.source, day=excluded.day,
                     source_received=excluded.source_received, synced_at=excluded.synced_at,
                     tagged=0, tag_attempts=0""",
                (conv["id"], conv["uid"], conv["title"], conv["overview"], conv["category"],
                 conv["started_at"], conv["finished_at"], conv["transcript_text"],
                 conv["source"], day, conv["received_at"], time.time()),
            )
            await db.execute("DELETE FROM ae_tags WHERE conv_id = ?", (conv["id"],))
            await db.commit()
        return True

    async def untagged_conversations(
        self, limit: int, *, max_attempts: int = 3
    ) -> list[dict[str, Any]]:
        """Conversations still to tag. Ones that failed ``max_attempts`` times are skipped."""
        async with self.connect() as db:
            cur = await db.execute(
                "SELECT id, title, overview, transcript_text, source_received "
                "FROM ae_conversations WHERE tagged = 0 AND tag_attempts < ? "
                "ORDER BY source_received LIMIT ?",
                (max_attempts, limit),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def set_tags(
        self, conv_id: str, tags: list[str], *, version: float | None = None
    ) -> bool:
        """Store tags. With ``version`` (the ``source_received`` the tags were computed
        from) nothing is written if the conversation changed meanwhile; returns whether
        the tags were stored."""
        async with self.connect() as db:
            cur = await db.execute(
                "UPDATE ae_conversations SET tagged = 1 WHERE id = ? "
                "AND (? IS NULL OR source_received = ?)",
                (conv_id, version, version),
            )
            if cur.rowcount != 1:
                await db.rollback()
                return False
            await db.execute("DELETE FROM ae_tags WHERE conv_id = ?", (conv_id,))
            await db.executemany(
                "INSERT OR IGNORE INTO ae_tags (conv_id, tag) VALUES (?, ?)",
                [(conv_id, t) for t in tags],
            )
            await db.commit()
            return True

    async def record_tag_failure(self, conv_id: str, version: float) -> None:
        async with self.connect() as db:
            await db.execute(
                "UPDATE ae_conversations SET tag_attempts = tag_attempts + 1 "
                "WHERE id = ? AND source_received = ?",
                (conv_id, version),
            )
            await db.commit()

    async def reset_tag_failures(self) -> int:
        async with self.connect() as db:
            cur = await db.execute(
                "UPDATE ae_conversations SET tag_attempts = 0 WHERE tagged = 0 AND tag_attempts > 0"
            )
            await db.commit()
            return cur.rowcount

    async def quarantined_tag_count(self, max_attempts: int = 3) -> int:
        async with self.connect() as db:
            cur = await db.execute(
                "SELECT COUNT(*) FROM ae_conversations WHERE tagged = 0 AND tag_attempts >= ?",
                (max_attempts,),
            )
            return int((await cur.fetchone())[0])

    async def tag_counts(self, since_day: str | None) -> list[tuple[str, int]]:
        sql = (
            "SELECT t.tag, COUNT(*) AS n FROM ae_tags t "
            "JOIN ae_conversations c ON c.id = t.conv_id "
        )
        args: tuple[Any, ...] = ()
        if since_day:
            sql += "WHERE c.day >= ? "
            args = (since_day,)
        sql += "GROUP BY t.tag ORDER BY n DESC, t.tag ASC"
        async with self.connect() as db:
            cur = await db.execute(sql, args)
            return [(r[0], int(r[1])) for r in await cur.fetchall()]

    async def conversations_for_day(self, day: str) -> list[dict[str, Any]]:
        async with self.connect() as db:
            cur = await db.execute(
                "SELECT id, title, overview, category, started_at, source_received "
                "FROM ae_conversations WHERE day = ? ORDER BY started_at, id",
                (day,),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def conversation_days(self) -> list[str]:
        async with self.connect() as db:
            cur = await db.execute(
                "SELECT DISTINCT day FROM ae_conversations WHERE day IS NOT NULL ORDER BY day"
            )
            return [r[0] for r in await cur.fetchall()]

    # ── summaries ────────────────────────────────────────────────────────────

    async def get_summary(self, day: str) -> dict[str, Any] | None:
        async with self.connect() as db:
            cur = await db.execute("SELECT * FROM ae_daily_summaries WHERE day = ?", (day,))
            row = await cur.fetchone()
        if row is None:
            return None
        data = dict(row)
        for col in ("highlights", "action_items"):
            data[col] = json.loads(data[col])
        return data

    async def save_summary(self, day: str, summary: dict[str, Any], count: int, src: str) -> None:
        async with self.connect() as db:
            await db.execute(
                """INSERT INTO ae_daily_summaries
                     (day, headline, overview, highlights, action_items, conversation_count,
                      source_hash, generated_at)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(day) DO UPDATE SET
                     headline=excluded.headline, overview=excluded.overview,
                     highlights=excluded.highlights, action_items=excluded.action_items,
                     conversation_count=excluded.conversation_count,
                     source_hash=excluded.source_hash, generated_at=excluded.generated_at""",
                (day, summary["headline"], summary["overview"],
                 json.dumps(summary["highlights"]), json.dumps(summary["action_items"]),
                 count, src, time.time()),
            )
            await db.commit()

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
