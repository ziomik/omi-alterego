"""Occasional suggestions, generated from your goals, open tasks and recent summaries."""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import Any

from .config import Settings
from .db import Database, local_today
from .llm import LLMClient, LLMError, QuotaExceeded, untrusted_block
from .llm.client import UNTRUSTED_NOTICE
from .textsafe import strip_controls

log = logging.getLogger(__name__)

MAX_SUGGESTIONS = 3
CATEGORIES = ("planning", "follow-up", "health-habits", "learning", "social", "general")
LAST_RUN_KEY = "last_suggestion_day"


def _line(value: Any, limit: int) -> str:
    return strip_controls(" ".join(str(value or "").split()))[:limit].strip()


def clean_suggestions(data: dict[str, Any]) -> list[dict[str, str]]:
    raw = data.get("suggestions")
    out: list[dict[str, str]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        text = _line(item.get("text"), 300)
        if not text:
            continue
        category = _line(item.get("category"), 30).lower()
        out.append({
            "text": text,
            "category": category if category in CATEGORIES else "general",
            "reasoning": _line(item.get("reasoning"), 400),
        })
        if len(out) >= MAX_SUGGESTIONS:
            break
    return out


def _goal_line(goal: Any) -> str:
    line = str(goal["title"])
    if goal["target"] is not None:
        unit = f" {goal['unit']}" if goal["unit"] else ""
        line += f" ({goal['current']:g} of {goal['target']:g}{unit})"
    if goal["deadline"]:
        line += f", due {goal['deadline']}"
    return line


async def _context(db: Database, today: date) -> dict[str, list[str]]:
    since = (today - timedelta(days=7)).isoformat()
    async with db.connect() as conn:
        goals = await (await conn.execute(
            "SELECT title, current, target, unit, deadline FROM ae_goals WHERE status='active' "
            "ORDER BY COALESCE(deadline,'9999') LIMIT 10")).fetchall()
        tasks = await (await conn.execute(
            "SELECT text FROM ae_tasks WHERE status='approved' ORDER BY id LIMIT 15")).fetchall()
        recaps = await (await conn.execute(
            "SELECT day, headline FROM ae_daily_summaries WHERE day >= ? ORDER BY day LIMIT 8",
            (since,))).fetchall()
    return {
        "goals": [_goal_line(g) for g in goals],
        "tasks": [t["text"] for t in tasks],
        "recaps": [f"{r['day']}: {r['headline']}" for r in recaps],
    }


def build_prompt(ctx: dict[str, list[str]], settings: Settings, max_chars: int) -> tuple[str, str]:
    system = (
        f"You suggest up to {MAX_SUGGESTIONS} small, concrete next steps for a person, in "
        f"{settings.language}, based on their goals, approved tasks and daily recaps. "
        "Return only a JSON object: "
        '{"suggestions": [{"text": ..., "category": one of '
        f'{", ".join(CATEGORIES)}, "reasoning": one sentence}}]}}. '
        "Stay practical and low-stakes. Do not give medical, legal or financial instructions. "
        "Do not invent facts. If nothing useful follows from the material, return an empty "
        "list. " + UNTRUSTED_NOTICE
    )
    body = "\n\n".join(
        f"{name.upper()}:\n" + ("\n".join(f"- {x}" for x in items) or "- (none)")
        for name, items in ctx.items()
    )
    return system, untrusted_block("material", body, max_chars=max_chars)


async def generate(
    db: Database, llm: LLMClient, settings: Settings, *, today: date | None = None,
    force: bool = False,
) -> str:
    """Generate today's suggestions (at most once per day unless ``force``).

    Returns ``generated`` | ``already-done`` | ``nothing-to-go-on`` | ``failed`` | ``quota``.
    """
    today = today or local_today(settings)
    day = today.isoformat()
    if not force and await db.get_meta(LAST_RUN_KEY) == day:
        return "already-done"
    ctx = await _context(db, today)
    if not any(ctx.values()):
        return "nothing-to-go-on"
    system, user = build_prompt(ctx, settings, llm.max_input_chars)
    try:
        data = await llm.complete_json(system, user, max_tokens=500)
    except QuotaExceeded:
        return "quota"
    except LLMError as exc:
        log.warning("suggestions failed: %s", exc)
        return "failed"
    items = clean_suggestions(data)
    async with db.connect() as conn:
        await conn.executemany(
            "INSERT INTO ae_suggestions (text, category, reasoning, day, created_at) "
            "VALUES (?,?,?,?,?)",
            [(i["text"], i["category"], i["reasoning"], day, time.time()) for i in items],
        )
        await conn.commit()
    await db.set_meta(LAST_RUN_KEY, day)
    return "generated"


async def list_suggestions(db: Database, include_dismissed: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM ae_suggestions "
    if not include_dismissed:
        sql += "WHERE dismissed = 0 "
    async with db.connect() as conn:
        cur = await conn.execute(sql + "ORDER BY day DESC, id")
        return [dict(r) for r in await cur.fetchall()]


async def dismiss(db: Database, suggestion_id: int) -> bool:
    async with db.connect() as conn:
        cur = await conn.execute(
            "UPDATE ae_suggestions SET dismissed = 1 WHERE id = ?", (suggestion_id,)
        )
        await conn.commit()
        return cur.rowcount == 1


