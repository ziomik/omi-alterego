"""Action items proposed from conversations, held for a human decision."""

from __future__ import annotations

import re
import time
from typing import Any

import aiosqlite

from .db import Database

STATUSES = ("pending", "approved", "done", "discarded")
MAX_ITEMS_PER_CONVERSATION = 5
MAX_TASK_TEXT = 300


def task_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


async def replace_pending_in(conn: aiosqlite.Connection, conv_id: str, texts: list[str]) -> int:
    """Refresh the *pending* proposals of one conversation (inside the caller's transaction).

    Decisions already taken (approved, done, discarded) are never touched, and a
    proposal that matches an existing task of that conversation is not duplicated.
    """
    await conn.execute("DELETE FROM ae_tasks WHERE conv_id = ? AND status = 'pending'", (conv_id,))
    cur = await conn.execute("SELECT text FROM ae_tasks WHERE conv_id = ?", (conv_id,))
    known = {task_key(r[0]) for r in await cur.fetchall()}
    now = time.time()
    added = 0
    for text in texts[:MAX_ITEMS_PER_CONVERSATION]:
        if task_key(text) in known:
            continue
        known.add(task_key(text))
        await conn.execute(
            "INSERT INTO ae_tasks (conv_id, text, created_at) VALUES (?,?,?)",
            (conv_id, text, now),
        )
        added += 1
    return added


async def list_tasks(db: Database, status: str | None = "pending") -> list[dict[str, Any]]:
    sql = (
        "SELECT t.id, t.text, t.status, t.conv_id, c.title, c.day FROM ae_tasks t "
        "JOIN ae_conversations c ON c.id = t.conv_id "
    )
    args: tuple[Any, ...] = ()
    if status:
        sql += "WHERE t.status = ? "
        args = (status,)
    async with db.connect() as conn:
        cur = await conn.execute(sql + "ORDER BY c.day DESC, t.id", args)
        return [dict(r) for r in await cur.fetchall()]


_ALLOWED = {
    "approve": ("approved", ("pending",)),
    "discard": ("discarded", ("pending", "approved")),
    "done": ("done", ("approved",)),
    "reopen": ("pending", ("discarded", "done", "approved")),
}


async def decide(db: Database, task_id: int, action: str) -> bool:
    """Apply a human decision: approve, discard, done or reopen. False if not allowed."""
    if action not in _ALLOWED:
        raise ValueError(f"unknown action {action!r}")
    new_status, from_statuses = _ALLOWED[action]
    marks = ",".join("?" for _ in from_statuses)
    async with db.connect() as conn:
        cur = await conn.execute(
            f"UPDATE ae_tasks SET status = ?, decided_at = ? WHERE id = ? AND status IN ({marks})",
            (new_status, time.time(), task_id, *from_statuses),
        )
        await conn.commit()
        return cur.rowcount == 1
