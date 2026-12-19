"""The twin's profile of its owner: built only from the owner's own words, owned by the owner.

* Input to the model: the owner's utterances (see :func:`twin_store.owner_segments`) and
  nothing else. Other speakers' words are never sent for profile building.
* Every item must cite at least one real utterance of the owner; items without valid
  evidence are dropped. Items that mention a named *other person* known to the knowledge
  graph are dropped too (no profiling of third parties; a heuristic, stated as such).
* The owner can see, add, edit and delete every item. Deleted model items do not come back;
  items written by the owner are never overwritten by a rebuild.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Any

from .config import Settings
from .db import Database
from .llm import LLMClient, LLMError, QuotaExceeded, untrusted_block
from .llm.client import UNTRUSTED_NOTICE
from .textsafe import redact_pii, strip_controls
from .twin_store import ensure_twin_schema, owner_segments

log = logging.getLogger(__name__)

SECTIONS = ("style", "topics", "opinions", "facts", "habits")
MAX_PER_SECTION = 5
MAX_ITEM_TEXT = 300
MAX_QUOTE = 160
MAX_UTTERANCES = 400
MIN_UTTERANCE_CHARS = 12
HASH_KEY = "twin_profile_hash"

_PII = re.compile(r"@|\d{7,}|https?://", re.IGNORECASE)


class ProfileError(ValueError):
    """Invalid profile input (the message is safe to show)."""


def _line(value: Any, limit: int) -> str:
    return strip_controls(" ".join(str(value or "").split()))[:limit].strip()


def text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


# ── reading and editing ──────────────────────────────────────────────────────


async def list_items(db: Database, section: str | None = None) -> list[dict[str, Any]]:
    await ensure_twin_schema(db)
    sql = "SELECT * FROM ae_twin_profile "
    args: tuple[Any, ...] = ()
    if section:
        if section not in SECTIONS:
            raise ProfileError(f"section must be one of: {', '.join(SECTIONS)}")
        sql += "WHERE section = ? "
        args = (section,)
    async with db.connect() as conn:
        cur = await conn.execute(sql + "ORDER BY section, id", args)
        rows = [dict(r) for r in await cur.fetchall()]
    for row in rows:
        row["sources"] = json.loads(row["sources"])
    return rows


async def add_item(db: Database, section: str, text: str) -> int:
    """The owner writes an item by hand (origin 'user': never overwritten by a rebuild)."""
    await ensure_twin_schema(db)
    if section not in SECTIONS:
        raise ProfileError(f"section must be one of: {', '.join(SECTIONS)}")
    clean = _line(text, MAX_ITEM_TEXT)
    if not clean:
        raise ProfileError("an item needs text")
    now = time.time()
    async with db.connect() as conn:
        cur = await conn.execute(
            "INSERT INTO ae_twin_profile (section, text, origin, created_at, updated_at) "
            "VALUES (?, ?, 'user', ?, ?)",
            (section, clean, now, now),
        )
        await conn.commit()
        return int(cur.lastrowid)


async def edit_item(db: Database, item_id: int, text: str) -> bool:
    """Change an item's text. An edited model item becomes the owner's own (origin 'user')."""
    await ensure_twin_schema(db)
    clean = _line(text, MAX_ITEM_TEXT)
    if not clean:
        raise ProfileError("an item needs text")
    async with db.connect() as conn:
        cur = await conn.execute(
            "UPDATE ae_twin_profile SET text = ?, origin = 'user', updated_at = ? WHERE id = ?",
            (clean, time.time(), item_id),
        )
        await conn.commit()
        return cur.rowcount == 1


async def delete_item(db: Database, item_id: int) -> bool:
    """Delete one item. A deleted model item is remembered so a rebuild does not restore it."""
    await ensure_twin_schema(db)
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT section, text, origin FROM ae_twin_profile WHERE id = ?", (item_id,)
        )
        row = await cur.fetchone()
        if row is None:
            return False
        if row["origin"] == "model":
            await conn.execute(
                "INSERT OR IGNORE INTO ae_twin_rejected (section, text_key) VALUES (?, ?)",
                (row["section"], text_key(row["text"])),
            )
        await conn.execute("DELETE FROM ae_twin_profile WHERE id = ?", (item_id,))
        await conn.commit()
        return True


async def clear_profile(db: Database) -> int:
    """Delete the whole profile, including what the owner wrote and the deletion memory."""
    await ensure_twin_schema(db)
    async with db.connect() as conn:
        cur = await conn.execute("DELETE FROM ae_twin_profile")
        await conn.execute("DELETE FROM ae_twin_rejected")
        await conn.commit()
    await db.set_meta(HASH_KEY, "")
    return cur.rowcount


# ── style samples (deterministic, no model) ──────────────────────────────────


def pick_style_samples(utterances: list[dict[str, Any]], count: int = 6) -> list[str]:
    """A few of the owner's own sentences to show the model how they write.

    Deterministic: mid-length sentences, de-duplicated, spread evenly over time. Anything
    that looks like contact data (e-mail, long digit runs, links) is skipped.
    """
    seen: set[str] = set()
    pool: list[str] = []
    for u in utterances:
        text = _line(u["text"], 400)
        if not 40 <= len(text) <= 200 or _PII.search(text) or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        pool.append(text)
    if len(pool) <= count:
        return pool
    step = len(pool) / count
    return [pool[int(i * step)] for i in range(count)]


# ── building ─────────────────────────────────────────────────────────────────


def build_prompt(
    utterances: list[dict[str, Any]], settings: Settings, max_chars: int
) -> tuple[str, str]:
    system = (
        "You describe how one person writes and what they say about themselves, using ONLY "
        f"their own numbered sentences, in {settings.language}. Return only a JSON object: "
        '{"items": [{"section": one of ' + ", ".join(SECTIONS) + ', "text": <one short '
        'neutral statement about this person>, "evidence": [<sentence numbers>]}]}. '
        f"At most {MAX_PER_SECTION} items per section. Sections: style = how they write and "
        "phrase things; topics = what they often talk about; opinions = views they stated "
        "themselves; facts = things they stated about themselves; habits = routines they "
        "described. Every item must be supported by the cited sentences; never guess or "
        "generalise beyond them. Describe ONLY the speaker: never describe, judge or profile "
        "anyone else, even if the sentences mention other people. " + UNTRUSTED_NOTICE
    )
    lines = "\n".join(f"{i}: {redact_pii(u['text'])}" for i, u in enumerate(utterances))
    return system, untrusted_block("owner sentences", lines, max_chars=max_chars)


async def _person_names(db: Database, owner_name: str) -> list[str]:
    async with db.connect() as conn:
        cur = await conn.execute("SELECT name_key FROM ae_entities WHERE type = 'person'")
        names = [r[0] for r in await cur.fetchall()]
    return [n for n in names if len(n) >= 2 and n != owner_name.strip().casefold()]


def mentions_other_person(text: str, names: list[str]) -> bool:
    folded = text.casefold()
    return any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", folded) for n in names)


async def build_profile(
    db: Database, llm: LLMClient, settings: Settings, *, force: bool = False
) -> dict[str, Any]:
    """(Re)build the model-written part of the profile from the owner's labelled speech.

    Returns ``{"status": ..., "items": n}``; status is ``built``, ``unchanged``,
    ``no-owner-segments``, ``quota`` or ``failed``.
    """
    await ensure_twin_schema(db)
    spoken = [
        u for u in await owner_segments(db, settings)
        if len(u["text"].strip()) >= MIN_UTTERANCE_CHARS
    ][-MAX_UTTERANCES:]
    if not spoken:
        return {"status": "no-owner-segments", "items": 0}
    digest = hashlib.sha256(
        "\n".join(f"{u['conv_id']}:{u['idx']}:{u['text']}" for u in spoken).encode()
    ).hexdigest()
    if not force and await db.get_meta(HASH_KEY) == digest:
        return {"status": "unchanged", "items": 0}

    system, user = build_prompt(spoken, settings, llm.max_input_chars)
    try:
        data = await llm.complete_json(system, user, max_tokens=900)
    except QuotaExceeded:
        return {"status": "quota", "items": 0}
    except LLMError as exc:
        log.warning("profile build failed: %s", exc)
        return {"status": "failed", "items": 0}

    others = await _person_names(db, settings.twin_owner_name)
    counts = dict.fromkeys(SECTIONS, 0)
    accepted: list[tuple[str, str, list[dict[str, Any]]]] = []
    raw_items = data.get("items")
    for item in raw_items if isinstance(raw_items, list) else []:
        if not isinstance(item, dict):
            continue
        section = item.get("section")
        text = _line(item.get("text"), MAX_ITEM_TEXT)
        if section not in SECTIONS or not text or counts[section] >= MAX_PER_SECTION:
            continue
        if mentions_other_person(text, others):
            continue  # statements about named third parties are not part of a self-profile
        evidence = item.get("evidence")
        sources: list[dict[str, Any]] = []
        for n in evidence if isinstance(evidence, list) else []:
            if isinstance(n, int) and not isinstance(n, bool) and 0 <= n < len(spoken):
                u = spoken[n]
                src = {"conv_id": u["conv_id"], "day": u["day"],
                       "quote": _line(redact_pii(u["text"]), MAX_QUOTE)}
                if src not in sources:
                    sources.append(src)
        if not sources:
            continue  # unsupported claims are dropped
        counts[section] += 1
        accepted.append((section, text, sources[:4]))

    now = time.time()
    async with db.connect() as conn:
        cur = await conn.execute("SELECT section, text_key FROM ae_twin_rejected")
        rejected = {(r[0], r[1]) for r in await cur.fetchall()}
        cur = await conn.execute("SELECT section, text FROM ae_twin_profile WHERE origin='user'")
        mine = {(r[0], text_key(r[1])) for r in await cur.fetchall()}
        await conn.execute("DELETE FROM ae_twin_profile WHERE origin = 'model'")
        stored = 0
        for section, text, sources in accepted:
            key = (section, text_key(text))
            if key in rejected or key in mine:
                continue
            await conn.execute(
                "INSERT INTO ae_twin_profile (section, text, origin, sources, created_at, "
                "updated_at) VALUES (?, ?, 'model', ?, ?, ?)",
                (section, text, json.dumps(sources), now, now),
            )
            stored += 1
        await conn.commit()
    await db.set_meta(HASH_KEY, digest)
    return {"status": "built", "items": stored}
