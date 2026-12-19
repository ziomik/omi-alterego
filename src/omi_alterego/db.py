"""This project's own SQLite database (never the bridge's)."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite

SCHEMA_VERSION = 5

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
    tag_attempts     INTEGER NOT NULL DEFAULT 0,   -- failed tagging tries (quarantine)
    extracted        INTEGER NOT NULL DEFAULT 0,
    extract_attempts INTEGER NOT NULL DEFAULT 0   -- failed extraction tries (quarantine)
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

-- Memory: short statements extracted from conversations. "episode" = something that
-- happened; "fact" = something that is (or was said to be) true. Searchable with FTS5.
CREATE TABLE IF NOT EXISTS ae_facts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id    TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL CHECK (kind IN ('episode', 'fact')),
    text       TEXT NOT NULL,
    day        TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ae_facts_conv ON ae_facts(conv_id);
CREATE VIRTUAL TABLE IF NOT EXISTS ae_facts_fts USING fts5(
    text, content='ae_facts', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS ae_facts_ai AFTER INSERT ON ae_facts BEGIN
    INSERT INTO ae_facts_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS ae_facts_ad AFTER DELETE ON ae_facts BEGIN
    INSERT INTO ae_facts_fts(ae_facts_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

-- Knowledge graph: entities, where they were mentioned, and typed relations with
-- a validity period (valid_to NULL = still believed true).
CREATE TABLE IF NOT EXISTS ae_entities (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name     TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,   -- casefolded, whitespace-collapsed
    type     TEXT NOT NULL DEFAULT 'other'
);
CREATE TABLE IF NOT EXISTS ae_entity_mentions (
    entity_id INTEGER NOT NULL REFERENCES ae_entities(id) ON DELETE CASCADE,
    conv_id   TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    PRIMARY KEY (entity_id, conv_id)
);
CREATE INDEX IF NOT EXISTS idx_ae_mentions_conv ON ae_entity_mentions(conv_id);
CREATE TABLE IF NOT EXISTS ae_relations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id  INTEGER NOT NULL REFERENCES ae_entities(id) ON DELETE CASCADE,
    predicate   TEXT NOT NULL,
    object_id   INTEGER NOT NULL REFERENCES ae_entities(id) ON DELETE CASCADE,
    source_conv TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    valid_from  TEXT,
    valid_to    TEXT,
    UNIQUE (subject_id, predicate, object_id, source_conv)
);
CREATE INDEX IF NOT EXISTS idx_ae_rel_subject ON ae_relations(subject_id);
CREATE INDEX IF NOT EXISTS idx_ae_rel_object ON ae_relations(object_id);
CREATE INDEX IF NOT EXISTS idx_ae_rel_source ON ae_relations(source_conv);
-- Manual "this is no longer true" decisions. Kept separately so that re-extracting a
-- conversation does not bring an ended relation back.
CREATE TABLE IF NOT EXISTS ae_invalidations (
    subject_key TEXT NOT NULL,
    predicate   TEXT NOT NULL,
    object_key  TEXT NOT NULL,
    valid_to    TEXT NOT NULL,
    PRIMARY KEY (subject_key, predicate, object_key)
);

-- Action items proposed from conversations. Nothing here is acted on automatically:
-- a human approves or discards each one.
CREATE TABLE IF NOT EXISTS ae_tasks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    conv_id    TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    text       TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'pending'
               CHECK (status IN ('pending', 'approved', 'done', 'discarded')),
    created_at REAL NOT NULL,
    decided_at REAL
);
CREATE INDEX IF NOT EXISTS idx_ae_tasks_status ON ae_tasks(status);
CREATE INDEX IF NOT EXISTS idx_ae_tasks_conv ON ae_tasks(conv_id);

-- Goals are entered by you. Progress changes only when you change it; the model may
-- attach evidence notes ("mentioned on this day") but never edits a goal.
CREATE TABLE IF NOT EXISTS ae_goals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    description   TEXT NOT NULL DEFAULT '',
    target        REAL,                      -- NULL = a yes/no goal
    current       REAL NOT NULL DEFAULT 0,
    unit          TEXT NOT NULL DEFAULT '',
    deadline      TEXT,
    status        TEXT NOT NULL DEFAULT 'active'
                  CHECK (status IN ('active', 'done', 'dropped')),
    last_mention  TEXT,
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS ae_goal_notes (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id  INTEGER NOT NULL REFERENCES ae_goals(id) ON DELETE CASCADE,
    conv_id  TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    day      TEXT,
    note     TEXT NOT NULL,
    UNIQUE (goal_id, conv_id)
);

CREATE TABLE IF NOT EXISTS ae_suggestions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    text       TEXT NOT NULL,
    category   TEXT NOT NULL DEFAULT 'general',
    reasoning  TEXT NOT NULL DEFAULT '',
    dismissed  INTEGER NOT NULL DEFAULT 0,
    day        TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def local_today(settings: Any) -> date:
    """Today's date in the configured time zone (``ALTEREGO_TIMEZONE``), not the host's."""
    return datetime.now(ZoneInfo(settings.timezone)).date()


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


async def clear_extraction(db: aiosqlite.Connection, conv_id: str) -> None:
    """Drop what was derived from a conversation (it changed, or is being re-extracted)."""
    await db.execute("DELETE FROM ae_facts WHERE conv_id = ?", (conv_id,))
    # Proposed (undecided) action items are derived data too; decided ones are kept.
    await db.execute("DELETE FROM ae_tasks WHERE conv_id = ? AND status = 'pending'", (conv_id,))
    await db.execute("DELETE FROM ae_goal_notes WHERE conv_id = ?", (conv_id,))
    await db.execute("DELETE FROM ae_relations WHERE source_conv = ?", (conv_id,))
    await db.execute("DELETE FROM ae_entity_mentions WHERE conv_id = ?", (conv_id,))
    await db.execute(
        "DELETE FROM ae_entities WHERE id NOT IN (SELECT entity_id FROM ae_entity_mentions)"
    )


async def _ensure_column(db: aiosqlite.Connection, table: str, column: str, decl: str) -> None:
    """Add a column to a table created by an older schema version."""
    cur = await db.execute(f"PRAGMA table_info({table})")
    if column not in {row[1] for row in await cur.fetchall()}:
        await db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


class Database:
    def __init__(self, path: str) -> None:
        self.path = path

    async def init(self) -> None:
        if self.path != ":memory:":
            _prepare_private_file(Path(self.path))
        async with self.connect() as db:
            await db.execute("PRAGMA journal_mode=WAL")
            try:
                await db.executescript(SCHEMA)
            except sqlite3.OperationalError as exc:
                if "fts5" in str(exc).lower():
                    raise RuntimeError(
                        "This Python's SQLite was built without FTS5, which memory search "
                        "needs. Use the official python.org / Docker python images or a "
                        "distribution Python."
                    ) from None
                raise
            for column in ("extracted", "tag_attempts", "extract_attempts"):
                await _ensure_column(db, "ae_conversations", column, "INTEGER NOT NULL DEFAULT 0")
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
                     tagged=0, tag_attempts=0, extracted=0, extract_attempts=0""",
                (conv["id"], conv["uid"], conv["title"], conv["overview"], conv["category"],
                 conv["started_at"], conv["finished_at"], conv["transcript_text"],
                 conv["source"], day, conv["received_at"], time.time()),
            )
            await db.execute("DELETE FROM ae_tags WHERE conv_id = ?", (conv["id"],))
            await clear_extraction(db, conv["id"])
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

    async def recent_summaries(self, limit: int) -> list[dict[str, Any]]:
        async with self.connect() as db:
            cur = await db.execute(
                "SELECT day FROM ae_daily_summaries ORDER BY day DESC LIMIT ?",
                (max(1, min(limit, 366)),),
            )
            days = [r[0] for r in await cur.fetchall()]
        return [s for d in days if (s := await self.get_summary(d)) is not None]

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
