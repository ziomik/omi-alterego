"""Memory (searchable statements) and the knowledge graph.

Everything here is stored from *validated* model output: the extraction step
(:mod:`omi_alterego.extract`) passes data through :func:`clean_extraction`, and
all SQL is parameterised. Statements and relations always remember which
conversation they came from, so they can be traced back and are rebuilt when
that conversation changes.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from .db import Database
from .tasks import replace_pending_in
from .textsafe import strip_controls

ENTITY_TYPES = ("person", "place", "organization", "project", "topic", "event", "thing", "other")

MAX_EPISODES = 10
MAX_FACTS = 15
MAX_ACTION_ITEMS = 5
MAX_ENTITIES = 20
MAX_RELATIONS = 30
MAX_TEXT = 500
MAX_NAME = 100

_PREDICATE = re.compile(r"^[a-z][a-z0-9_]{1,38}[a-z0-9]$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def name_key(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().casefold()


def _clean_text(value: Any, limit: int = MAX_TEXT) -> str:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return ""
    # Control characters become spaces (they separate words); format characters such as
    # bidi overrides and zero-width joiners are removed outright.
    spaced = _CONTROL.sub(" ", str(value))
    return re.sub(r"\s+", " ", strip_controls(spaced)).strip()[:limit]


def _clean_name(value: Any) -> str:
    text = _clean_text(value, MAX_NAME)
    return text if len(text) >= 2 or (text and not text.isascii()) else ""


def _clean_predicate(value: Any) -> str:
    text = re.sub(r"[\s-]+", "_", _clean_text(value, 60).lower())
    return text if _PREDICATE.match(text) else ""


@dataclass
class Extraction:
    episodes: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    entities: dict[str, str] = field(default_factory=dict)  # name -> type
    relations: list[tuple[str, str, str]] = field(default_factory=list)  # (subject, pred, object)

    def is_empty(self) -> bool:
        return not (
            self.episodes or self.facts or self.action_items or self.entities or self.relations
        )


def clean_extraction(data: dict[str, Any]) -> Extraction:
    """Validate and bound what the model returned. Unknown/garbled parts are dropped."""
    out = Extraction()

    def texts(key: str, limit: int) -> list[str]:
        raw = data.get(key)
        items: list[str] = []
        for item in raw if isinstance(raw, list) else []:
            text = _clean_text(item)
            if text and text not in items:
                items.append(text)
            if len(items) >= limit:
                break
        return items

    out.episodes = texts("episodes", MAX_EPISODES)
    out.facts = texts("facts", MAX_FACTS)
    out.action_items = texts("action_items", MAX_ACTION_ITEMS)

    raw_entities = data.get("entities")
    for item in raw_entities if isinstance(raw_entities, list) else []:
        if not isinstance(item, dict):
            continue
        name = _clean_name(item.get("name"))
        kind = _clean_text(item.get("type"), 20).lower()
        if name and name_key(name) not in {name_key(n) for n in out.entities}:
            out.entities[name] = kind if kind in ENTITY_TYPES else "other"
        if len(out.entities) >= MAX_ENTITIES:
            break

    raw_relations = data.get("relations")
    for item in raw_relations if isinstance(raw_relations, list) else []:
        if not isinstance(item, dict):
            continue
        subject = _clean_name(item.get("subject"))
        predicate = _clean_predicate(item.get("predicate"))
        obj = _clean_name(item.get("object"))
        if not (subject and predicate and obj) or name_key(subject) == name_key(obj):
            continue
        triple = (subject, predicate, obj)
        if triple not in out.relations:
            out.relations.append(triple)
        if len(out.relations) >= MAX_RELATIONS:
            break
    return out


# ── storing ──────────────────────────────────────────────────────────────────


async def store_extraction(
    db: Database,
    conv_id: str,
    day: str | None,
    extraction: Extraction,
    *,
    version: float | None = None,
) -> bool:
    """Replace everything derived from ``conv_id`` with ``extraction`` (one transaction).

    With ``version`` (the ``source_received`` the extraction was computed from) nothing
    is written if the conversation was rewritten meanwhile; returns whether it was stored.
    """
    from .db import clear_extraction

    async with db.connect() as conn:
        cur = await conn.execute(
            "UPDATE ae_conversations SET extracted = 1 WHERE id = ? "
            "AND (? IS NULL OR source_received = ?)",
            (conv_id, version, version),
        )
        if cur.rowcount != 1:
            await conn.rollback()
            return False
        await clear_extraction(conn, conv_id)
        now = time.time()
        await replace_pending_in(conn, conv_id, extraction.action_items)
        for kind, items in (("episode", extraction.episodes), ("fact", extraction.facts)):
            await conn.executemany(
                "INSERT INTO ae_facts (conv_id, kind, text, day, created_at) VALUES (?,?,?,?,?)",
                [(conv_id, kind, text, day, now) for text in items],
            )

        entity_ids: dict[str, int] = {}

        async def entity(name: str, kind: str) -> int:
            key = name_key(name)
            if key in entity_ids:
                return entity_ids[key]
            await conn.execute(
                "INSERT INTO ae_entities (name, name_key, type) VALUES (?,?,?) "
                "ON CONFLICT(name_key) DO UPDATE SET "
                "type = CASE WHEN ae_entities.type = 'other' THEN excluded.type "
                "ELSE ae_entities.type END",
                (name, key, kind),
            )
            cur = await conn.execute("SELECT id FROM ae_entities WHERE name_key = ?", (key,))
            entity_ids[key] = (await cur.fetchone())[0]
            await conn.execute(
                "INSERT OR IGNORE INTO ae_entity_mentions (entity_id, conv_id) VALUES (?,?)",
                (entity_ids[key], conv_id),
            )
            return entity_ids[key]

        for name, kind in extraction.entities.items():
            await entity(name, kind)
        for subject, predicate, obj in extraction.relations:
            sid = await entity(subject, extraction.entities.get(subject, "other"))
            oid = await entity(obj, extraction.entities.get(obj, "other"))
            await conn.execute(
                "INSERT OR IGNORE INTO ae_relations "
                "(subject_id, predicate, object_id, source_conv, valid_from) VALUES (?,?,?,?,?)",
                (sid, predicate, oid, conv_id, day),
            )
        # Re-apply decisions made with `kg invalidate`, so they survive re-extraction.
        await conn.execute(
            "UPDATE ae_relations SET valid_to = (SELECT i.valid_to FROM ae_invalidations i "
            "WHERE i.predicate = ae_relations.predicate "
            "AND i.subject_key = (SELECT name_key FROM ae_entities WHERE id = subject_id) "
            "AND i.object_key = (SELECT name_key FROM ae_entities WHERE id = object_id)) "
            "WHERE source_conv = ? AND valid_to IS NULL AND EXISTS ("
            "SELECT 1 FROM ae_invalidations i WHERE i.predicate = ae_relations.predicate "
            "AND i.subject_key = (SELECT name_key FROM ae_entities WHERE id = subject_id) "
            "AND i.object_key = (SELECT name_key FROM ae_entities WHERE id = object_id))",
            (conv_id,),
        )
        await conn.commit()
    return True


async def unextracted_conversations(
    db: Database, limit: int, *, max_attempts: int = 3
) -> list[dict[str, Any]]:
    """Conversations still to process; ones that failed ``max_attempts`` times are skipped."""
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT id, title, overview, transcript_text, day, source_received "
            "FROM ae_conversations WHERE extracted = 0 AND extract_attempts < ? "
            "ORDER BY source_received LIMIT ?",
            (max_attempts, limit),
        )
        return [dict(r) for r in await cur.fetchall()]


async def record_extract_failure(db: Database, conv_id: str, version: float) -> None:
    async with db.connect() as conn:
        await conn.execute(
            "UPDATE ae_conversations SET extract_attempts = extract_attempts + 1 "
            "WHERE id = ? AND source_received = ?",
            (conv_id, version),
        )
        await conn.commit()


async def reset_extract_failures(db: Database) -> int:
    async with db.connect() as conn:
        cur = await conn.execute(
            "UPDATE ae_conversations SET extract_attempts = 0 "
            "WHERE extracted = 0 AND extract_attempts > 0"
        )
        await conn.commit()
        return cur.rowcount


async def quarantined_extract_count(db: Database, max_attempts: int = 3) -> int:
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT COUNT(*) FROM ae_conversations WHERE extracted = 0 AND extract_attempts >= ?",
            (max_attempts,),
        )
        return int((await cur.fetchone())[0])


# ── searching ────────────────────────────────────────────────────────────────

_WORD = re.compile(r"\w+", re.UNICODE)


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: every word quoted, all required (AND)."""
    words = _WORD.findall(text)[:12]
    return " ".join(f'"{w}"' for w in words)


async def search_memory(db: Database, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
    """Full-text search over extracted statements, best match first."""
    match = fts_query(query)
    if not match:
        return []
    limit = max(1, min(limit, 100))
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT f.id, f.conv_id, f.kind, f.text, f.day, c.title "
            "FROM ae_facts_fts JOIN ae_facts f ON f.id = ae_facts_fts.rowid "
            "JOIN ae_conversations c ON c.id = f.conv_id "
            "WHERE ae_facts_fts MATCH ? ORDER BY bm25(ae_facts_fts), f.id LIMIT ?",
            (match, limit),
        )
        return [dict(r) for r in await cur.fetchall()]


async def find_entities(
    db: Database, text: str, *, kind: str | None = None, limit: int = 20
) -> list[dict[str, Any]]:
    """Entities whose name contains ``text`` (case-insensitive), most mentioned first."""
    like = "%" + re.sub(r"([\\%_])", r"\\\1", name_key(text)) + "%"
    sql = (
        "SELECT e.id, e.name, e.type, COUNT(m.conv_id) AS mentions FROM ae_entities e "
        "LEFT JOIN ae_entity_mentions m ON m.entity_id = e.id WHERE e.name_key LIKE ? ESCAPE '\\' "
    )
    args: list[Any] = [like]
    if kind:
        sql += "AND e.type = ? "
        args.append(kind)
    sql += "GROUP BY e.id ORDER BY mentions DESC, e.name LIMIT ?"
    args.append(max(1, min(limit, 200)))
    async with db.connect() as conn:
        cur = await conn.execute(sql, args)
        return [dict(r) for r in await cur.fetchall()]


async def entity_graph(
    db: Database, name: str, *, include_ended: bool = False
) -> dict[str, Any] | None:
    """One entity with its relations (both directions) and the conversations it appears in."""
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT id, name, type FROM ae_entities WHERE name_key = ?", (name_key(name),)
        )
        row = await cur.fetchone()
        if row is None:
            return None
        ent = dict(row)
        ended = "" if include_ended else "AND r.valid_to IS NULL "
        cur = await conn.execute(
            "SELECT 'out' AS direction, r.predicate, o.name AS other, o.type AS other_type, "
            "r.valid_from, r.valid_to, r.source_conv FROM ae_relations r "
            "JOIN ae_entities o ON o.id = r.object_id WHERE r.subject_id = ? " + ended +
            "UNION ALL "
            "SELECT 'in', r.predicate, s.name, s.type, r.valid_from, r.valid_to, r.source_conv "
            "FROM ae_relations r JOIN ae_entities s ON s.id = r.subject_id "
            "WHERE r.object_id = ? " + ended + "ORDER BY 1, 2, 3",
            (ent["id"], ent["id"]),
        )
        ent["relations"] = [dict(r) for r in await cur.fetchall()]
        cur = await conn.execute(
            "SELECT m.conv_id, c.title, c.day FROM ae_entity_mentions m "
            "JOIN ae_conversations c ON c.id = m.conv_id WHERE m.entity_id = ? "
            "ORDER BY c.day DESC, c.id LIMIT 50",
            (ent["id"],),
        )
        ent["conversations"] = [dict(r) for r in await cur.fetchall()]
    return ent


async def invalidate_relation(
    db: Database, subject: str, predicate: str, obj: str, valid_to: str
) -> int:
    """Mark matching relations as no longer true as of ``valid_to`` (YYYY-MM-DD)."""
    pred = _clean_predicate(predicate)
    if not pred or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", valid_to):
        return 0
    async with db.connect() as conn:
        # Remember the decision so that re-extracting the source conversation keeps it.
        await conn.execute(
            "INSERT INTO ae_invalidations (subject_key, predicate, object_key, valid_to) "
            "VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
            (name_key(subject), pred, name_key(obj), valid_to),
        )
        cur = await conn.execute(
            "UPDATE ae_relations SET valid_to = ? WHERE valid_to IS NULL AND predicate = ? "
            "AND subject_id = (SELECT id FROM ae_entities WHERE name_key = ?) "
            "AND object_id = (SELECT id FROM ae_entities WHERE name_key = ?)",
            (valid_to, pred, name_key(subject), name_key(obj)),
        )
        await conn.commit()
        return cur.rowcount


async def entity_salience(db: Database, *, cap: int = 10) -> dict[str, float]:
    """Weight 0-5 per entity name (casefolded) from how many conversations mention it.

    Fed into the tag cloud so tags that name a known entity rank higher.
    """
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT e.name_key, COUNT(m.conv_id) FROM ae_entities e "
            "JOIN ae_entity_mentions m ON m.entity_id = e.id GROUP BY e.id"
        )
        return {k: min(int(n), cap) / cap * 5.0 for k, n in await cur.fetchall()}
