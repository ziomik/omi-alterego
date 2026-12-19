"""Goals: entered by you, tracked by you. The model can only attach evidence notes."""

from __future__ import annotations

import logging
import math
import re
import time
from datetime import date
from typing import Any

from .config import Settings
from .db import Database, local_today
from .llm import LLMClient, LLMError, QuotaExceeded, untrusted_block
from .llm.client import UNTRUSTED_NOTICE
from .textsafe import strip_controls

log = logging.getLogger(__name__)

MAX_TITLE = 200
MAX_DESCRIPTION = 1000
MAX_NOTE = 300
EVIDENCE_WINDOW_DAYS = 14
MAX_EVIDENCE_LINES = 200


class GoalError(ValueError):
    """Invalid goal input (the message is safe to show)."""


def _one_line(text: str, limit: int) -> str:
    return strip_controls(" ".join(str(text).split()))[:limit].strip()


def _valid_date(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise GoalError("deadline must be YYYY-MM-DD")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise GoalError("deadline is not a real date") from None
    return value


def _finite(value: float, what: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GoalError(f"{what} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise GoalError(f"{what} must be {'positive' if positive else 'not negative'}")
    return float(value)


async def add_goal(
    db: Database,
    title: str,
    *,
    description: str = "",
    target: float | None = None,
    unit: str = "",
    deadline: str | None = None,
) -> int:
    title = _one_line(title, MAX_TITLE)
    if not title:
        raise GoalError("a goal needs a title")
    tgt = None if target is None else _finite(target, "target", positive=True)
    async with db.connect() as conn:
        cur = await conn.execute(
            "INSERT INTO ae_goals (title, description, target, unit, deadline, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (title, _one_line(description, MAX_DESCRIPTION), tgt, _one_line(unit, 20),
             _valid_date(deadline), time.time()),
        )
        await conn.commit()
        return int(cur.lastrowid)


async def list_goals(db: Database, status: str | None = "active") -> list[dict[str, Any]]:
    sql = "SELECT * FROM ae_goals "
    args: tuple[Any, ...] = ()
    if status:
        sql += "WHERE status = ? "
        args = (status,)
    async with db.connect() as conn:
        cur = await conn.execute(sql + "ORDER BY COALESCE(deadline, '9999'), id", args)
        return [dict(r) for r in await cur.fetchall()]


async def set_progress(db: Database, goal_id: int, value: float) -> bool:
    """Set the current value of a numeric goal (a human decision). Completes it on target."""
    value = _finite(value, "progress")
    async with db.connect() as conn:
        cur = await conn.execute(
            "UPDATE ae_goals SET current = ?, "
            "status = CASE WHEN target IS NOT NULL AND ? >= target THEN 'done' ELSE status END "
            "WHERE id = ? AND status = 'active' AND target IS NOT NULL",
            (value, value, goal_id),
        )
        await conn.commit()
        return cur.rowcount == 1


async def set_status(db: Database, goal_id: int, status: str) -> bool:
    if status not in ("active", "done", "dropped"):
        raise GoalError("status must be active, done or dropped")
    async with db.connect() as conn:
        cur = await conn.execute("UPDATE ae_goals SET status = ? WHERE id = ?", (status, goal_id))
        await conn.commit()
        return cur.rowcount == 1


async def goal_notes(db: Database, goal_id: int) -> list[dict[str, Any]]:
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT day, note, conv_id FROM ae_goal_notes WHERE goal_id = ? ORDER BY day DESC, id",
            (goal_id,),
        )
        return [dict(r) for r in await cur.fetchall()]


# ── evidence from conversations ──────────────────────────────────────────────


async def _recent_statements(db: Database, since_day: str) -> list[dict[str, Any]]:
    async with db.connect() as conn:
        cur = await conn.execute(
            "SELECT f.conv_id, f.day, f.text FROM ae_facts f "
            "WHERE f.day >= ? ORDER BY f.day, f.id LIMIT ?",
            (since_day, MAX_EVIDENCE_LINES),
        )
        return [dict(r) for r in await cur.fetchall()]


def build_prompt(
    goals: list[dict], lines: list[dict], settings: Settings, max_chars: int
) -> tuple[str, str]:
    system = (
        "You check whether recent statements from someone's recorded conversations are "
        "evidence about their goals, writing notes in "
        f"{settings.language}. Return only a JSON object: "
        '{"matches": [{"goal_id": <number from the list>, "statement": <number from the '
        'statements>, "note": <one short sentence>}]}. Only include a match when the '
        "statement clearly concerns that goal. Do not judge or score progress. "
        + UNTRUSTED_NOTICE
    )
    goal_text = "\n".join(f"{g['id']}: {g['title']}" for g in goals)
    statements = "\n".join(f"{i}: {line['text']}" for i, line in enumerate(lines))
    user = (
        "Goals (ids):\n" + goal_text + "\n\n"
        + untrusted_block("statements", statements, max_chars=max_chars)
    )
    return system, user


async def check_goals(
    db: Database, llm: LLMClient, settings: Settings, *, today: date | None = None
) -> dict[str, Any]:
    """Attach evidence notes from recent conversations to active goals. Never edits progress."""
    goals = await list_goals(db, "active")
    if not goals:
        return {"status": "no-goals", "notes": 0}
    since = (today or local_today(settings)).toordinal() - EVIDENCE_WINDOW_DAYS
    lines = await _recent_statements(db, date.fromordinal(since).isoformat())
    if not lines:
        return {"status": "no-evidence", "notes": 0}
    system, user = build_prompt(goals, lines, settings, llm.max_input_chars)
    try:
        data = await llm.complete_json(system, user, max_tokens=600)
    except QuotaExceeded:
        return {"status": "quota", "notes": 0}
    except LLMError as exc:
        log.warning("goal check failed: %s", exc)
        return {"status": "failed", "notes": 0}
    valid_goals = {g["id"] for g in goals}
    matches = data.get("matches")
    stored = 0
    async with db.connect() as conn:
        for item in matches if isinstance(matches, list) else []:
            if not isinstance(item, dict):
                continue
            gid, idx = item.get("goal_id"), item.get("statement")
            if (isinstance(gid, bool) or not isinstance(gid, int) or gid not in valid_goals
                    or isinstance(idx, bool) or not isinstance(idx, int)
                    or not 0 <= idx < len(lines)):
                continue
            note = _one_line(item.get("note") or "", MAX_NOTE)
            if not note:
                continue
            line = lines[idx]
            cur = await conn.execute(
                "INSERT OR IGNORE INTO ae_goal_notes (goal_id, conv_id, day, note) "
                "VALUES (?,?,?,?)",
                (gid, line["conv_id"], line["day"], note),
            )
            if cur.rowcount:
                stored += 1
                await conn.execute(
                    "UPDATE ae_goals SET last_mention = MAX(COALESCE(last_mention, ''), ?) "
                    "WHERE id = ?",
                    (line["day"] or "", gid),
                )
        await conn.commit()
    return {"status": "checked", "notes": stored}
