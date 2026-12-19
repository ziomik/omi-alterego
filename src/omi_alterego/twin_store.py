"""Storage for the opt-in twin: the owner's speech segments and who-is-who labels.

These tables exist only when the twin is enabled (``ensure_twin_schema`` is called by twin
code paths, never by the normal startup). Nothing here ever stores or serves another
speaker's words as part of a profile: the owner-only selection lives in
:func:`owner_segments`.
"""

from __future__ import annotations

import re
from typing import Any

from .config import Settings
from .db import Database

TWIN_SCHEMA = """
-- Per-speaker segments of mirrored conversations (as served by the bridge).
CREATE TABLE IF NOT EXISTS ae_segments (
    conv_id  TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    idx      INTEGER NOT NULL,
    speaker  TEXT NOT NULL DEFAULT '',
    is_user  INTEGER,                      -- Omi's own flag: 1, 0 or NULL (unknown)
    text     TEXT NOT NULL,
    start    REAL,
    "end"    REAL,
    PRIMARY KEY (conv_id, idx)
);
-- Which version of the conversation the stored segments belong to.
CREATE TABLE IF NOT EXISTS ae_segment_versions (
    conv_id  TEXT PRIMARY KEY REFERENCES ae_conversations(id) ON DELETE CASCADE,
    received REAL NOT NULL
);
-- Manual, textual "this speaker is me / someone else" decisions. No voice data, ever.
CREATE TABLE IF NOT EXISTS ae_speaker_roles (
    conv_id  TEXT NOT NULL REFERENCES ae_conversations(id) ON DELETE CASCADE,
    speaker  TEXT NOT NULL,
    role     TEXT NOT NULL CHECK (role IN ('owner', 'other')),
    PRIMARY KEY (conv_id, speaker)
);

-- The profile of the owner: short statements, each with the owner's own words as evidence.
CREATE TABLE IF NOT EXISTS ae_twin_profile (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    section    TEXT NOT NULL CHECK (section IN ('style','topics','opinions','facts','habits')),
    text       TEXT NOT NULL,
    origin     TEXT NOT NULL CHECK (origin IN ('model','user')),
    sources    TEXT NOT NULL DEFAULT '[]',   -- JSON: [{conv_id, day, quote}]
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
-- Items the owner deleted: a rebuild must not bring them back.
CREATE TABLE IF NOT EXISTS ae_twin_rejected (
    section  TEXT NOT NULL,
    text_key TEXT NOT NULL,
    PRIMARY KEY (section, text_key)
);
"""

SEGMENT_CURSOR_KEY = "bridge_cursor_segments"


async def ensure_twin_schema(db: Database) -> None:
    async with db.connect() as conn:
        await conn.executescript(TWIN_SCHEMA)
        await conn.commit()


async def store_segments(
    db: Database, conv_id: str, received: float, segments: list[dict[str, Any]]
) -> bool:
    """Replace the segments of one conversation. False if it is not mirrored (yet)."""
    async with db.connect() as conn:
        cur = await conn.execute("SELECT 1 FROM ae_conversations WHERE id = ?", (conv_id,))
        if await cur.fetchone() is None:
            return False
        await conn.execute("DELETE FROM ae_segments WHERE conv_id = ?", (conv_id,))
        await conn.executemany(
            'INSERT INTO ae_segments (conv_id, idx, speaker, is_user, text, start, "end") '
            "VALUES (?,?,?,?,?,?,?)",
            [(conv_id, i, s["speaker"], None if s["is_user"] is None else int(s["is_user"]),
              s["text"], s["start"], s["end"]) for i, s in enumerate(segments)],
        )
        await conn.execute(
            "INSERT INTO ae_segment_versions (conv_id, received) VALUES (?, ?) "
            "ON CONFLICT(conv_id) DO UPDATE SET received = excluded.received",
            (conv_id, received),
        )
        await conn.commit()
    return True


async def list_speakers(db: Database, conv_id: str, settings: Settings) -> list[dict[str, Any]]:
    """Speakers of a conversation with their role and a short sample, for labelling."""
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT s.speaker, COUNT(*) AS segments, "
            "MAX(CASE WHEN s.is_user = 1 THEN 1 ELSE 0 END) AS omi_says_user, "
            "(SELECT text FROM ae_segments x WHERE x.conv_id = s.conv_id "
            " AND x.speaker = s.speaker ORDER BY x.idx LIMIT 1) AS sample, "
            "(SELECT role FROM ae_speaker_roles r WHERE r.conv_id = s.conv_id "
            " AND r.speaker = s.speaker) AS role "
            f"FROM ae_segments s {CURRENT} WHERE s.conv_id = ? "
            "GROUP BY s.speaker ORDER BY s.speaker",
            (conv_id,),
        )
        rows = [dict(r) for r in await cur.fetchall()]
    for row in rows:
        row["sample"] = (row["sample"] or "")[:120]
        row["omi_says_user"] = bool(row["omi_says_user"])
        trusted = settings.twin_trust_is_user and row["omi_says_user"] and row["role"] is None
        row["effective_role"] = row["role"] or ("owner" if trusted else None)
    return rows


async def set_role(
    db: Database, conv_id: str, speaker: str, role: str | None
) -> bool:
    """Label a speaker of a conversation as 'owner' or 'other' (None removes the label)."""
    if role not in ("owner", "other", None):
        raise ValueError("role must be 'owner', 'other' or None")
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT 1 FROM ae_segments s "
            "JOIN ae_conversations c ON c.id = s.conv_id "
            "JOIN ae_segment_versions v ON v.conv_id = s.conv_id "
            "AND v.received = c.source_received "
            "WHERE s.conv_id = ? AND s.speaker = ? LIMIT 1",
            (conv_id, speaker),
        )
        if await cur.fetchone() is None:
            return False  # unknown conversation/speaker: never create labels for nothing
        if role is None:
            await conn.execute(
                "DELETE FROM ae_speaker_roles WHERE conv_id = ? AND speaker = ?",
                (conv_id, speaker),
            )
        else:
            await conn.execute(
                "INSERT INTO ae_speaker_roles (conv_id, speaker, role) VALUES (?,?,?) "
                "ON CONFLICT(conv_id, speaker) DO UPDATE SET role = excluded.role",
                (conv_id, speaker, role),
            )
        await conn.commit()
    return True


# Diarization labels ("SPEAKER_00", "0", "Speaker 1"...) are numbered per conversation: the same
# label in two conversations is usually two different people.
_DIARIZATION_INDEX = re.compile(r"^\s*((speaker|spk|s)[ _-]*)?\d+\s*$|^\s*$", re.IGNORECASE)


def is_diarization_index(speaker: str) -> bool:
    return bool(_DIARIZATION_INDEX.match(speaker))


async def label_everywhere(
    db: Database, speaker: str, role: str, *, conversations: list[str] | None = None
) -> int:
    """Apply a label to every conversation that has ``speaker`` and no decision yet.

    Refuses generated diarization names such as ``SPEAKER_00``: they are re-numbered in every
    conversation, so one label could attach a stranger's words to the owner. Use it only for
    stable names (for example a name the Omi app assigned), or restrict it with
    ``conversations``.
    """
    if role not in ("owner", "other"):
        raise ValueError("role must be 'owner' or 'other'")
    if is_diarization_index(speaker) and not conversations:
        raise ValueError(
            f"{speaker!r} is a diarization number: it means a different person in each "
            "conversation. Label it per conversation (`twin label`) or pass the conversation "
            "ids explicitly."
        )
    sql = (
        "INSERT OR IGNORE INTO ae_speaker_roles (conv_id, speaker, role) "
        "SELECT DISTINCT conv_id, speaker, ? FROM ae_segments WHERE speaker = ?"
    )
    args: list[Any] = [role, speaker]
    if conversations:
        sql += f" AND conv_id IN ({','.join('?' for _ in conversations)})"
        args += list(conversations)
    async with db.connect() as conn:
        cur = await conn.execute(sql, args)
        await conn.commit()
        return cur.rowcount


# Segments only count while they belong to the *current* version of their conversation:
# if the conversation was rewritten (new received_at), the old segments are ignored until
# the next segment sync replaces them.
CURRENT = (
    "JOIN ae_conversations c ON c.id = s.conv_id "
    "JOIN ae_segment_versions v ON v.conv_id = s.conv_id AND v.received = c.source_received"
)


def _owner_clause(settings: Settings) -> str:
    """SQL condition selecting segments the owner said (explicit label, or trusted is_user)."""
    explicit = (
        "EXISTS (SELECT 1 FROM ae_speaker_roles r WHERE r.conv_id = s.conv_id "
        "AND r.speaker = s.speaker AND r.role = 'owner')"
    )
    if not settings.twin_trust_is_user:
        return explicit
    undecided = (
        "NOT EXISTS (SELECT 1 FROM ae_speaker_roles r WHERE r.conv_id = s.conv_id "
        "AND r.speaker = s.speaker)"
    )
    return f"({explicit} OR (s.is_user = 1 AND {undecided}))"


async def owner_segments(
    db: Database, settings: Settings, *, limit: int | None = None
) -> list[dict[str, Any]]:
    """The owner's own utterances: the ONLY text a twin profile may be built from.

    Segments of speakers labelled 'other' (or unlabelled, unless ``twin_trust_is_user``
    applies to them) are never returned.
    """
    sql = (
        f"SELECT s.conv_id, s.idx, s.text, c.day, c.title FROM ae_segments s {CURRENT} "
        f"WHERE {_owner_clause(settings)} ORDER BY c.day, s.conv_id, s.idx"
    )
    args: tuple[Any, ...] = ()
    if limit is not None:
        sql += " LIMIT ?"
        args = (limit,)
    async with db.connect() as conn:
        cur = await conn.execute(sql, args)
        return [dict(r) for r in await cur.fetchall()]


async def twin_status(db: Database, settings: Settings) -> dict[str, int]:
    async with db.connect() as conn:
        out: dict[str, int] = {}
        for key, sql in (
            ("conversations_with_segments", "SELECT COUNT(*) FROM ae_segment_versions"),
            ("labelled_speakers_owner", "SELECT COUNT(*) FROM ae_speaker_roles WHERE role='owner'"),
            ("labelled_speakers_other", "SELECT COUNT(*) FROM ae_speaker_roles WHERE role='other'"),
        ):
            out[key] = int((await (await conn.execute(sql)).fetchone())[0])
        out["owner_segments"] = int((await (await conn.execute(
            f"SELECT COUNT(*) FROM ae_segments s {CURRENT} "
            f"WHERE {_owner_clause(settings)}")).fetchone())[0])
    return out


